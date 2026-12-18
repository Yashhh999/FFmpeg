//! `trace_headers` bitstream filter
//! (`libavcodec/bsf/trace_headers.c`, release/9.1).
//!
//! Logs the syntax elements of every coded bitstream unit of a packet through
//! the Coded Bitstream layer, then passes the packet through unchanged.  The
//! log format is the one of `ff_cbs_trace_read_log` (`libavcodec/cbs.c`):
//!
//! ```text
//! <position>  <name><padding><bits> = <value>
//! ```
//!
//! with `position` left-justified in 10 columns, the element name, the raw
//! bits right-aligned to `61 - strlen(name)` columns (or `bits + 2` when the
//! name and bits together do not fit in 60), and the decoded value.  `[i]`
//! placeholders in element names are replaced by the subscript arguments of
//! the element.  Section headers ("Sequence Parameter Set", ...) are logged
//! without a position, exactly like `ff_cbs_trace_header`.
//!
//! The filter is log-only: [`TraceHeadersBsf::filter`] returns the input
//! packet unchanged.  Collected log lines (extradata trace from `init` plus
//! every packet) are exposed through [`TraceHeadersBsf::log_lines`] /
//! [`TraceHeadersBsf::take_log_lines`]; the av_log prefix of the C output
//! (`[trace_headers @ 0x...] `) has no Rust equivalent and is not part of
//! the lines.
//!
//! # Covered codecs
//!
//! * H.264: every unit type of the C CBS implementation is decomposed and
//!   traced (SPS, SPS extension, PPS, slice headers, AUD, SEI, filler,
//!   end of sequence/stream), including the SEI message types of
//!   `cbs_h264.c` / `cbs_sei.c` (buffering period, picture timing, pan-scan
//!   rectangle, recovery point, film grain, frame packing, display
//!   orientation, filler, user data, decoded picture hash, mastering display,
//!   content light level, alternative transfer characteristics, ambient
//!   viewing environment).
//! * HEVC: NAL unit header, VPS, SPS, AUD and filler data are decomposed and
//!   traced, with the same `profile_tier_level`, HRD, VUI, short-term RPS and
//!   scaling list syntax as C.
//! * MPEG-2: every unit type of the C CBS implementation (sequence header,
//!   sequence/sequence display/quant matrix/picture display/picture coding
//!   extensions, picture header, group of pictures, user data, sequence end
//!   and slice headers), with the same context-dependent fields.
//!
//! The `nal_unit_type: ...` debug lines that `ff_h2645_packet_split` emits
//! before the syntax trace are reproduced for H.264 and HEVC.
//!
//! # Documented limits
//!
//! * AV1 and VVC are accepted by `init` (the C filter lists all CBS codec
//!   ids) but their units are not traced: the local CBS modules only parse
//!   the subsets used by the metadata filters, and a partial trace cannot
//!   match the oracle.  Only the packet header line is logged for them.
//! * HEVC PPS, slice segment headers and SEI messages are not decomposed
//!   (nothing is traced for those units).
//! * Units that the C CBS layer does not decompose either (`ENOSYS`) are
//!   reported with the same `Decomposition unimplemented for unit ...`
//!   verbose message as C.
//! * An empty extradata is treated as absent (C tests the pointer, which
//!   Rust's `Vec` cannot distinguish).
//! * The verbose/warning lines of the NAL splitting for units dropped before
//!   the fragment is built (empty NAL units, invalid NAL headers) and the
//!   "bytes left at end of AVCC header" warning are not reproduced.
//! * Packet timestamps/flags shown in the `Packet:` line come from the
//!   [`AVPacket`] fields; the av_log prefix is not part of the log lines.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AV1, AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_VVC,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::error::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, averror};
use rustmpeg_util::{AV_NOPTS_VALUE, AVPacket};

use crate::filter_units::{h2645_packet_split, split_avcc_extradata};
use crate::h264_cbs::{
    H264_MAX_DPB_FRAMES, H264_MAX_HEIGHT, H264_MAX_MB_HEIGHT, H264_MAX_MB_PIC_SIZE,
    H264_MAX_MB_WIDTH, H264_MAX_WIDTH, H264RawHrd, H264RawNalUnitHeader, H264RawSps, H264RawVui,
    max_uint_bits,
};
use crate::h265_cbs::{HEVC_MAX_HEIGHT, HEVC_MAX_WIDTH};

// ---------------------------------------------------------------------------
// Trace log
// ---------------------------------------------------------------------------

/// One syntax element trace (`ff_cbs_trace_read_log`).
///
/// `bits` is the raw bit string of the element, `value` the decoded value.
fn format_trace(position: i32, name: &str, bits: &str, value: i64) -> String {
    let name_len = name.len() as i32;
    let bits_len = bits.len() as i32;
    let pad = if name_len + bits_len > 60 {
        bits_len + 2
    } else {
        61 - name_len
    };
    if pad >= 0 {
        format!(
            "{position:<10}  {name}{bits:>pad$} = {value}",
            pad = pad as usize
        )
    } else {
        // C `%*s` with a negative width left-justifies.
        format!(
            "{position:<10}  {name}{bits:<pad$} = {value}",
            pad = (-pad) as usize
        )
    }
}

/// Substitutes `[i]` placeholders in a syntax element name by the subscript
/// values, literal port of the loop in `ff_cbs_trace_read_log`: `subscripts`
/// holds the count first, then the values.
fn substitute_name(name: &str, subscripts: &[i32]) -> String {
    let count = subscripts.first().copied().unwrap_or(0);
    let src = name.as_bytes();
    let mut out = String::with_capacity(name.len());
    let mut n = 0i32;
    let mut i = 0usize;
    while i < src.len() {
        if src[i] == b'[' {
            if n < count {
                n += 1;
                out.push('[');
                out.push_str(&subscripts[n as usize].to_string());
                i += 1;
                while i < src.len() && src[i] != b']' {
                    i += 1;
                }
            } else {
                while i < src.len() && src[i] != b']' {
                    out.push(src[i] as char);
                    i += 1;
                }
            }
        } else {
            out.push(src[i] as char);
            i += 1;
        }
    }
    out
}

/// Bit reader carrying the trace log of one coded bitstream unit.
struct Tr<'a> {
    gb: GetBitContext<'a>,
    lines: Vec<String>,
}

impl<'a> Tr<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            gb: GetBitContext::init_get_bits(data),
            lines: Vec::new(),
        }
    }

    /// Sub-reader over the same buffer limited to `end_bit` (C
    /// `init_get_bits(&payload_gbc, rw->buffer, end_bit)` followed by a skip
    /// to `start_bit`).
    fn sub_limited(&self, start_bit: i32, end_bit: i32) -> Self {
        let end_byte = ((end_bit / 8) as usize).min(self.gb.buffer().len());
        let mut gb = GetBitContext::init_get_bits(&self.gb.buffer()[..end_byte]);
        gb.skip_bits_long(start_bit);
        Self {
            gb,
            lines: Vec::new(),
        }
    }

    fn position(&self) -> i32 {
        self.gb.get_bits_count()
    }

    fn bits_left(&self) -> i32 {
        self.gb.bits_left()
    }

    fn byte_alignment(&self) -> i32 {
        self.gb.get_bits_count() % 8
    }

    fn show_bits(&self, n: i32) -> u32 {
        self.gb.show_bits(n)
    }

    fn skip_bits_long(&mut self, n: i32) {
        self.gb.skip_bits_long(n);
    }

    /// `ff_cbs_h2645_read_more_rbsp_data`.
    fn more_rbsp_data(&self) -> bool {
        let bits_left = self.gb.bits_left();
        if bits_left > 8 {
            return true;
        }
        if bits_left == 0 {
            return false;
        }
        (self.gb.show_bits(bits_left) & max_uint_bits(bits_left - 1)) != 0
    }

    /// `ff_cbs_trace_header`.
    fn header(&mut self, name: &str) {
        self.lines.push(name.to_owned());
    }

    /// `ff_cbs_trace_read_log`: re-reads the bits from the saved start
    /// context and formats one element line.
    fn trace_element(
        &mut self,
        start: GetBitContext<'a>,
        length: i32,
        name: &str,
        subscripts: &[i32],
        value: i64,
    ) {
        let position = start.get_bits_count();
        debug_assert!(length < 256);
        let mut g = start;
        let mut bits = String::with_capacity(length.max(0) as usize);
        for _ in 0..length {
            bits.push(if g.get_bits1() != 0 { '1' } else { '0' });
        }
        let name = substitute_name(name, subscripts);
        self.lines.push(format_trace(position, &name, &bits, value));
    }

    /// `ff_cbs_read_unsigned` (`u(width, name, range_min, range_max)`).
    fn u(
        &mut self,
        width: i32,
        name: &str,
        subscripts: &[i32],
        range_min: u32,
        range_max: u32,
    ) -> Result<u32, i32> {
        debug_assert!(width > 0 && width <= 32);
        let start = self.gb.clone_ctx();
        if self.gb.bits_left() < width {
            self.lines
                .push(format!("Invalid value at {name}: bitstream ended."));
            return Err(AVERROR_INVALIDDATA);
        }
        let value = self.gb.get_bits_long(width);
        self.trace_element(
            start,
            self.gb.get_bits_count() - start.get_bits_count(),
            name,
            subscripts,
            i64::from(value),
        );
        if value < range_min || value > range_max {
            self.lines.push(format!(
                "{name} out of range: {value}, but must be in [{range_min},{range_max}]."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(value)
    }

    /// `ub(width, name)` (`ff_cbs_read_simple_unsigned`).
    fn ub(&mut self, width: i32, name: &str, subscripts: &[i32]) -> Result<u32, i32> {
        self.u(width, name, subscripts, 0, u32::MAX)
    }

    /// `flag(name)`.
    fn flag(&mut self, name: &str) -> Result<u8, i32> {
        Ok(self.ub(1, name, &[])? as u8)
    }

    /// `fixed(width, name, value)`.
    fn fixed(&mut self, width: i32, name: &str, value: u32) -> Result<(), i32> {
        self.u(width, name, &[], value, value)?;
        Ok(())
    }

    /// `ff_cbs_read_signed` (`i(width, name, range_min, range_max)`).
    fn i(
        &mut self,
        width: i32,
        name: &str,
        subscripts: &[i32],
        range_min: i32,
        range_max: i32,
    ) -> Result<i32, i32> {
        debug_assert!(width > 0 && width <= 32);
        let start = self.gb.clone_ctx();
        if self.gb.bits_left() < width {
            self.lines
                .push(format!("Invalid value at {name}: bitstream ended."));
            return Err(AVERROR_INVALIDDATA);
        }
        let value = self.gb.get_sbits(width);
        self.trace_element(
            start,
            self.gb.get_bits_count() - start.get_bits_count(),
            name,
            subscripts,
            i64::from(value),
        );
        if value < range_min || value > range_max {
            self.lines.push(format!(
                "{name} out of range: {value}, but must be in [{range_min},{range_max}]."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(value)
    }

    /// `ff_cbs_read_ue_golomb`.
    fn ue(
        &mut self,
        name: &str,
        subscripts: &[i32],
        range_min: u32,
        range_max: u32,
    ) -> Result<u32, i32> {
        let start = self.gb.clone_ctx();
        let max_length = self.gb.bits_left().min(32);
        let leading_bits = if max_length > 0 {
            self.gb.show_bits_long(max_length)
        } else {
            0
        };
        if leading_bits == 0 {
            if max_length >= 32 {
                self.lines.push(format!(
                    "Invalid ue-golomb code at {name}: more than 31 zeroes."
                ));
            } else {
                self.lines.push(format!(
                    "Invalid ue-golomb code at {name}: bitstream ended."
                ));
            }
            return Err(AVERROR_INVALIDDATA);
        }
        let leading_zeroes = max_length - 1 - av_log2(leading_bits);
        self.gb.skip_bits_long(leading_zeroes);
        if self.gb.bits_left() < leading_zeroes + 1 {
            self.lines.push(format!(
                "Invalid ue-golomb code at {name}: bitstream ended."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        let value = self.gb.get_bits_long(leading_zeroes + 1) - 1;
        self.trace_element(
            start,
            self.gb.get_bits_count() - start.get_bits_count(),
            name,
            subscripts,
            i64::from(value),
        );
        if value < range_min || value > range_max {
            self.lines.push(format!(
                "{name} out of range: {value}, but must be in [{range_min},{range_max}]."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(value)
    }

    /// `ff_cbs_read_se_golomb`.
    fn se(
        &mut self,
        name: &str,
        subscripts: &[i32],
        range_min: i32,
        range_max: i32,
    ) -> Result<i32, i32> {
        let start = self.gb.clone_ctx();
        let max_length = self.gb.bits_left().min(32);
        let leading_bits = if max_length > 0 {
            self.gb.show_bits_long(max_length)
        } else {
            0
        };
        if leading_bits == 0 {
            if max_length >= 32 {
                self.lines.push(format!(
                    "Invalid se-golomb code at {name}: more than 31 zeroes."
                ));
            } else {
                self.lines.push(format!(
                    "Invalid se-golomb code at {name}: bitstream ended."
                ));
            }
            return Err(AVERROR_INVALIDDATA);
        }
        let leading_zeroes = max_length - 1 - av_log2(leading_bits);
        self.gb.skip_bits_long(leading_zeroes);
        if self.gb.bits_left() < leading_zeroes + 1 {
            self.lines.push(format!(
                "Invalid se-golomb code at {name}: bitstream ended."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        let unsigned_value = self.gb.get_bits_long(leading_zeroes + 1);
        let value: i32 = if unsigned_value & 1 != 0 {
            ((unsigned_value / 2) as i32).wrapping_neg()
        } else {
            (unsigned_value / 2) as i32
        };
        self.trace_element(
            start,
            self.gb.get_bits_count() - start.get_bits_count(),
            name,
            subscripts,
            i64::from(value),
        );
        if value < range_min || value > range_max {
            self.lines.push(format!(
                "{name} out of range: {value}, but must be in [{range_min},{range_max}]."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(value)
    }
}

/// `av_log2()` for non-zero values.
fn av_log2(v: u32) -> i32 {
    debug_assert!(v != 0);
    31 - v.leading_zeros() as i32
}

/// Subscript list helper: `SUBSCRIPTS(subs, ...)` in the C syntax macros.
fn subs(values: &[i32]) -> Vec<i32> {
    if values.is_empty() {
        Vec::new()
    } else {
        let mut out = Vec::with_capacity(values.len() + 1);
        out.push(values.len() as i32);
        out.extend_from_slice(values);
        out
    }
}

// ---------------------------------------------------------------------------
// H.264
// ---------------------------------------------------------------------------

const H264_NAL_PPS: u32 = 8;
const H264_NAL_END_SEQUENCE: u32 = 10;
const H264_NAL_END_STREAM: u32 = 11;
const H264_NAL_SPS_EXT: u32 = 13;

const H264_MAX_SPS_COUNT: usize = 32;
const H264_MAX_PPS_COUNT: usize = 256;
const H264_MAX_RPLM_COUNT: usize = 32;
const H264_MAX_MMCO_COUNT: usize = 66;

// SEI payload types (`libavcodec/sei.h`).
const SEI_TYPE_BUFFERING_PERIOD: u32 = 0;
const SEI_TYPE_PIC_TIMING: u32 = 1;
const SEI_TYPE_PAN_SCAN_RECT: u32 = 2;
const SEI_TYPE_FILLER_PAYLOAD: u32 = 3;
const SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35: u32 = 4;
const SEI_TYPE_USER_DATA_UNREGISTERED: u32 = 5;
const SEI_TYPE_RECOVERY_POINT: u32 = 6;
const SEI_TYPE_FILM_GRAIN_CHARACTERISTICS: u32 = 19;
const SEI_TYPE_FRAME_PACKING_ARRANGEMENT: u32 = 45;
const SEI_TYPE_DISPLAY_ORIENTATION: u32 = 47;
const SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME: u32 = 137;
const SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO: u32 = 144;
const SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS: u32 = 147;
const SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT: u32 = 148;
const SEI_TYPE_DECODED_PICTURE_HASH: u32 = 132;

const MAX_FRAGMENT_SEI_MESSAGES: u32 = 1024;

/// `H264RawPPS` fields used after the PPS is stored (by the slice header).
#[derive(Clone, Debug, Default)]
struct H264Pps {
    pic_parameter_set_id: u32,
    seq_parameter_set_id: u32,
    entropy_coding_mode_flag: u8,
    bottom_field_pic_order_in_frame_present_flag: u8,
    num_slice_groups_minus1: u32,
    slice_group_map_type: u32,
    slice_group_change_rate_minus1: u32,
    num_ref_idx_l0_default_active_minus1: u32,
    num_ref_idx_l1_default_active_minus1: u32,
    weighted_pred_flag: u8,
    weighted_bipred_idc: u8,
    chroma_qp_index_offset: i32,
    deblocking_filter_control_present_flag: u8,
    redundant_pic_cnt_present_flag: u8,
}

/// `H264RawSliceHeader` fields needed by the trace and later elements.
#[derive(Clone, Debug, Default)]
struct H264SliceHeader {
    nal_unit_header: H264RawNalUnitHeader,
    first_mb_in_slice: u32,
    slice_type: u32,
    pic_parameter_set_id: u32,
    frame_num: u32,
    field_pic_flag: u8,
    bottom_field_flag: u8,
    num_ref_idx_l0_active_minus1: u32,
    num_ref_idx_l1_active_minus1: u32,
    disable_deblocking_filter_idc: u32,
}

/// H.264 CBS state shared between the units of a fragment (and between
/// fragments, like `CodedBitstreamH264Context`).
#[derive(Clone, Debug)]
struct H264State {
    sps: [Option<Box<H264RawSps>>; H264_MAX_SPS_COUNT],
    pps: [Option<Box<H264Pps>>; H264_MAX_PPS_COUNT],
    active_sps: Option<usize>,
    active_pps: Option<usize>,
    last_slice_nal_unit_type: u8,
    sei_count: u32,
    mp4: bool,
    nal_length_size: usize,
}

impl Default for H264State {
    fn default() -> Self {
        Self {
            sps: std::array::from_fn(|_| None),
            pps: std::array::from_fn(|_| None),
            active_sps: None,
            active_pps: None,
            last_slice_nal_unit_type: 0,
            sei_count: 0,
            mp4: false,
            nal_length_size: 0,
        }
    }
}

impl H264State {
    fn replace_sps(&mut self, id: usize, sps: Box<H264RawSps>) {
        // cbs_h2645_replace_ps: an active parameter set that is replaced is
        // cleared.
        if self.active_sps == Some(id) {
            self.active_sps = None;
        }
        self.sps[id] = Some(sps);
    }

    fn replace_pps(&mut self, id: usize, pps: Box<H264Pps>) {
        if self.active_pps == Some(id) {
            self.active_pps = None;
        }
        self.pps[id] = Some(pps);
    }
}

/// `h264_nal_type_name` (`libavcodec/h2645_parse.c`).
fn h264_nal_type_name(nal_type: i32) -> &'static str {
    const NAMES: [&str; 32] = [
        "Unspecified 0",
        "Coded slice of a non-IDR picture",
        "Coded slice data partition A",
        "Coded slice data partition B",
        "Coded slice data partition C",
        "IDR",
        "SEI",
        "SPS",
        "PPS",
        "AUD",
        "End of sequence",
        "End of stream",
        "Filler data",
        "SPS extension",
        "Prefix",
        "Subset SPS",
        "Depth parameter set",
        "Reserved 17",
        "Reserved 18",
        "Auxiliary coded picture without partitioning",
        "Slice extension",
        "Slice extension for a depth view or a 3D-AVC texture view",
        "Reserved 22",
        "Reserved 23",
        "Unspecified 24",
        "Unspecified 25",
        "Unspecified 26",
        "Unspecified 27",
        "Unspecified 28",
        "Unspecified 29",
        "Unspecified 30",
        "Unspecified 31",
    ];
    NAMES[nal_type.clamp(0, 31) as usize]
}

// ---------------------------------------------------------------------------
// H.264 syntax (cbs_h264_syntax_template.c, READ side)
// ---------------------------------------------------------------------------

fn h264_rbsp_trailing_bits(tr: &mut Tr) -> Result<(), i32> {
    tr.fixed(1, "rbsp_stop_one_bit", 1)?;
    while tr.byte_alignment() != 0 {
        tr.fixed(1, "rbsp_alignment_zero_bit", 0)?;
    }
    Ok(())
}

fn h264_nal_unit_header(
    tr: &mut Tr,
    header: &mut H264RawNalUnitHeader,
    valid_type_mask: u32,
) -> Result<(), i32> {
    tr.fixed(1, "forbidden_zero_bit", 0)?;
    header.nal_ref_idc = tr.ub(2, "nal_ref_idc", &[])? as u8;
    header.nal_unit_type = tr.ub(5, "nal_unit_type", &[])? as u8;

    if (1u32 << header.nal_unit_type) & valid_type_mask == 0 {
        tr.lines
            .push(format!("Invalid NAL unit type {}.", header.nal_unit_type));
        return Err(AVERROR_INVALIDDATA);
    }

    if header.nal_unit_type == 14 || header.nal_unit_type == 20 || header.nal_unit_type == 21 {
        if header.nal_unit_type != 21 {
            header.svc_extension_flag = tr.flag("svc_extension_flag")?;
        } else {
            header.avc_3d_extension_flag = tr.flag("avc_3d_extension_flag")?;
        }
        if header.svc_extension_flag != 0 {
            tr.lines.push("SVC not supported.".to_owned());
            return Err(AVERROR_PATCHWELCOME);
        } else if header.avc_3d_extension_flag != 0 {
            tr.lines.push("3DAVC not supported.".to_owned());
            return Err(AVERROR_PATCHWELCOME);
        } else {
            tr.lines.push("MVC not supported.".to_owned());
            return Err(AVERROR_PATCHWELCOME);
        }
    }
    Ok(())
}

fn h264_scaling_list(
    tr: &mut Tr,
    delta_scale: &mut [i8; 64],
    size_of_scaling_list: i32,
) -> Result<(), i32> {
    let mut scale = 8i32;
    for i in 0..size_of_scaling_list as usize {
        delta_scale[i] = tr.se("delta_scale[i]", &subs(&[i as i32]), -128, 127)? as i8;
        scale = (scale + i32::from(delta_scale[i]) + 256) % 256;
        if scale == 0 {
            break;
        }
    }
    Ok(())
}

fn h264_hrd_parameters(tr: &mut Tr, hrd: &mut H264RawHrd) -> Result<(), i32> {
    hrd.cpb_cnt_minus1 = tr.ue("cpb_cnt_minus1", &[], 0, 31)? as u8;
    hrd.bit_rate_scale = tr.ub(4, "bit_rate_scale", &[])? as u8;
    hrd.cpb_size_scale = tr.ub(4, "cpb_size_scale", &[])? as u8;

    for i in 0..=hrd.cpb_cnt_minus1 as usize {
        hrd.bit_rate_value_minus1[i] = tr.ue(
            "bit_rate_value_minus1[i]",
            &subs(&[i as i32]),
            0,
            u32::MAX - 1,
        )?;
        hrd.cpb_size_value_minus1[i] = tr.ue(
            "cpb_size_value_minus1[i]",
            &subs(&[i as i32]),
            0,
            u32::MAX - 1,
        )?;
        hrd.cbr_flag[i] = tr.ub(1, "cbr_flag[i]", &subs(&[i as i32]))? as u8;
    }

    hrd.initial_cpb_removal_delay_length_minus1 =
        tr.ub(5, "initial_cpb_removal_delay_length_minus1", &[])? as u8;
    hrd.cpb_removal_delay_length_minus1 = tr.ub(5, "cpb_removal_delay_length_minus1", &[])? as u8;
    hrd.dpb_output_delay_length_minus1 = tr.ub(5, "dpb_output_delay_length_minus1", &[])? as u8;
    hrd.time_offset_length = tr.ub(5, "time_offset_length", &[])? as u8;
    Ok(())
}

fn h264_vui_parameters(
    tr: &mut Tr,
    vui: &mut H264RawVui,
    profile_idc: u8,
    constraint_set3_flag: u8,
) -> Result<(), i32> {
    vui.aspect_ratio_info_present_flag = tr.flag("aspect_ratio_info_present_flag")?;
    if vui.aspect_ratio_info_present_flag != 0 {
        vui.aspect_ratio_idc = tr.ub(8, "aspect_ratio_idc", &[])? as u8;
        if vui.aspect_ratio_idc == 255 {
            vui.sar_width = tr.ub(16, "sar_width", &[])? as u16;
            vui.sar_height = tr.ub(16, "sar_height", &[])? as u16;
        }
    }

    vui.overscan_info_present_flag = tr.flag("overscan_info_present_flag")?;
    if vui.overscan_info_present_flag != 0 {
        vui.overscan_appropriate_flag = tr.flag("overscan_appropriate_flag")?;
    }

    vui.video_signal_type_present_flag = tr.flag("video_signal_type_present_flag")?;
    if vui.video_signal_type_present_flag != 0 {
        vui.video_format = tr.ub(3, "video_format", &[])? as u8;
        vui.video_full_range_flag = tr.flag("video_full_range_flag")?;
        vui.colour_description_present_flag = tr.flag("colour_description_present_flag")?;
        if vui.colour_description_present_flag != 0 {
            vui.colour_primaries = tr.ub(8, "colour_primaries", &[])? as u8;
            vui.transfer_characteristics = tr.ub(8, "transfer_characteristics", &[])? as u8;
            vui.matrix_coefficients = tr.ub(8, "matrix_coefficients", &[])? as u8;
        }
    }

    vui.chroma_loc_info_present_flag = tr.flag("chroma_loc_info_present_flag")?;
    if vui.chroma_loc_info_present_flag != 0 {
        vui.chroma_sample_loc_type_top_field =
            tr.ue("chroma_sample_loc_type_top_field", &[], 0, 5)? as u8;
        vui.chroma_sample_loc_type_bottom_field =
            tr.ue("chroma_sample_loc_type_bottom_field", &[], 0, 5)? as u8;
    }

    vui.timing_info_present_flag = tr.flag("timing_info_present_flag")?;
    if vui.timing_info_present_flag != 0 {
        vui.num_units_in_tick = tr.u(32, "num_units_in_tick", &[], 1, u32::MAX)?;
        vui.time_scale = tr.u(32, "time_scale", &[], 1, u32::MAX)?;
        vui.fixed_frame_rate_flag = tr.flag("fixed_frame_rate_flag")?;
    }

    vui.nal_hrd_parameters_present_flag = tr.flag("nal_hrd_parameters_present_flag")?;
    if vui.nal_hrd_parameters_present_flag != 0 {
        h264_hrd_parameters(tr, &mut vui.nal_hrd_parameters)?;
    }

    vui.vcl_hrd_parameters_present_flag = tr.flag("vcl_hrd_parameters_present_flag")?;
    if vui.vcl_hrd_parameters_present_flag != 0 {
        h264_hrd_parameters(tr, &mut vui.vcl_hrd_parameters)?;
    }

    if vui.nal_hrd_parameters_present_flag != 0 || vui.vcl_hrd_parameters_present_flag != 0 {
        vui.low_delay_hrd_flag = tr.flag("low_delay_hrd_flag")?;
    }

    vui.pic_struct_present_flag = tr.flag("pic_struct_present_flag")?;

    vui.bitstream_restriction_flag = tr.flag("bitstream_restriction_flag")?;
    if vui.bitstream_restriction_flag != 0 {
        vui.motion_vectors_over_pic_boundaries_flag =
            tr.flag("motion_vectors_over_pic_boundaries_flag")?;
        vui.max_bytes_per_pic_denom = tr.ue("max_bytes_per_pic_denom", &[], 0, 16)? as u8;
        vui.max_bits_per_mb_denom = tr.ue("max_bits_per_mb_denom", &[], 0, 16)? as u8;
        vui.log2_max_mv_length_horizontal =
            tr.ue("log2_max_mv_length_horizontal", &[], 0, 16)? as u8;
        vui.log2_max_mv_length_vertical = tr.ue("log2_max_mv_length_vertical", &[], 0, 16)? as u8;
        vui.max_num_reorder_frames =
            tr.ue("max_num_reorder_frames", &[], 0, H264_MAX_DPB_FRAMES)? as u8;
        vui.max_dec_frame_buffering =
            tr.ue("max_dec_frame_buffering", &[], 0, H264_MAX_DPB_FRAMES)? as u8;
    } else {
        vui.motion_vectors_over_pic_boundaries_flag = 1;
        vui.max_bytes_per_pic_denom = 2;
        vui.max_bits_per_mb_denom = 1;
        vui.log2_max_mv_length_horizontal = 15;
        vui.log2_max_mv_length_vertical = 15;
        let (reorder, buffering) = h264_default_dpb_values(profile_idc, constraint_set3_flag);
        vui.max_num_reorder_frames = reorder;
        vui.max_dec_frame_buffering = buffering;
    }
    Ok(())
}

fn h264_default_dpb_values(profile_idc: u8, constraint_set3_flag: u8) -> (u8, u8) {
    if (profile_idc == 44
        || profile_idc == 86
        || profile_idc == 100
        || profile_idc == 110
        || profile_idc == 122
        || profile_idc == 244)
        && constraint_set3_flag != 0
    {
        (0, 0)
    } else {
        (H264_MAX_DPB_FRAMES as u8, H264_MAX_DPB_FRAMES as u8)
    }
}

fn h264_vui_parameters_default(vui: &mut H264RawVui, profile_idc: u8, constraint_set3_flag: u8) {
    vui.aspect_ratio_idc = 0;
    vui.video_format = 5;
    vui.video_full_range_flag = 0;
    vui.colour_primaries = 2;
    vui.transfer_characteristics = 2;
    vui.matrix_coefficients = 2;
    vui.chroma_sample_loc_type_top_field = 0;
    vui.chroma_sample_loc_type_bottom_field = 0;
    vui.fixed_frame_rate_flag = 0;
    vui.low_delay_hrd_flag = 1;
    vui.pic_struct_present_flag = 0;
    vui.motion_vectors_over_pic_boundaries_flag = 1;
    vui.max_bytes_per_pic_denom = 2;
    vui.max_bits_per_mb_denom = 1;
    vui.log2_max_mv_length_horizontal = 15;
    vui.log2_max_mv_length_vertical = 15;
    let (reorder, buffering) = h264_default_dpb_values(profile_idc, constraint_set3_flag);
    vui.max_num_reorder_frames = reorder;
    vui.max_dec_frame_buffering = buffering;
}

fn h264_sps(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    let mut s = H264RawSps::default();

    tr.header("Sequence Parameter Set");

    h264_nal_unit_header(
        tr,
        &mut s.nal_unit_header,
        1 << crate::h264_cbs::H264_NAL_SPS,
    )?;

    s.profile_idc = tr.ub(8, "profile_idc", &[])? as u8;
    s.constraint_set0_flag = tr.flag("constraint_set0_flag")?;
    s.constraint_set1_flag = tr.flag("constraint_set1_flag")?;
    s.constraint_set2_flag = tr.flag("constraint_set2_flag")?;
    s.constraint_set3_flag = tr.flag("constraint_set3_flag")?;
    s.constraint_set4_flag = tr.flag("constraint_set4_flag")?;
    s.constraint_set5_flag = tr.flag("constraint_set5_flag")?;
    s.reserved_zero_2bits = tr.u(2, "reserved_zero_2bits", &[], 0, 0)? as u8;
    s.level_idc = tr.ub(8, "level_idc", &[])? as u8;

    s.seq_parameter_set_id = tr.ue("seq_parameter_set_id", &[], 0, 31)? as u8;

    if s.profile_idc == 100
        || s.profile_idc == 110
        || s.profile_idc == 122
        || s.profile_idc == 244
        || s.profile_idc == 44
        || s.profile_idc == 83
        || s.profile_idc == 86
        || s.profile_idc == 118
        || s.profile_idc == 128
        || s.profile_idc == 138
    {
        s.chroma_format_idc = tr.ue("chroma_format_idc", &[], 0, 3)? as u8;
        if s.chroma_format_idc == 3 {
            s.separate_colour_plane_flag = tr.flag("separate_colour_plane_flag")?;
        }
        s.bit_depth_luma_minus8 = tr.ue("bit_depth_luma_minus8", &[], 0, 6)? as u8;
        s.bit_depth_chroma_minus8 = tr.ue("bit_depth_chroma_minus8", &[], 0, 6)? as u8;
        s.qpprime_y_zero_transform_bypass_flag = tr.flag("qpprime_y_zero_transform_bypass_flag")?;
        s.seq_scaling_matrix_present_flag = tr.flag("seq_scaling_matrix_present_flag")?;
        if s.seq_scaling_matrix_present_flag != 0 {
            for i in 0..(if s.chroma_format_idc != 3 { 8 } else { 12 }) {
                s.seq_scaling_list_present_flag[i] =
                    tr.ub(1, "seq_scaling_list_present_flag[i]", &subs(&[i as i32]))? as u8;
                if s.seq_scaling_list_present_flag[i] != 0 {
                    if i < 6 {
                        h264_scaling_list(tr, &mut s.scaling_list_4x4[i].delta_scale, 16)?;
                    } else {
                        h264_scaling_list(tr, &mut s.scaling_list_8x8[i - 6].delta_scale, 64)?;
                    }
                }
            }
        }
    }

    s.log2_max_frame_num_minus4 = tr.ue("log2_max_frame_num_minus4", &[], 0, 12)? as u8;
    s.pic_order_cnt_type = tr.ue("pic_order_cnt_type", &[], 0, 2)? as u8;
    if s.pic_order_cnt_type == 0 {
        s.log2_max_pic_order_cnt_lsb_minus4 =
            tr.ue("log2_max_pic_order_cnt_lsb_minus4", &[], 0, 12)? as u8;
    } else if s.pic_order_cnt_type == 1 {
        s.delta_pic_order_always_zero_flag = tr.flag("delta_pic_order_always_zero_flag")?;
        s.offset_for_non_ref_pic = tr.se("offset_for_non_ref_pic", &[], i32::MIN + 1, i32::MAX)?;
        s.offset_for_top_to_bottom_field = tr.se(
            "offset_for_top_to_bottom_field",
            &[],
            i32::MIN + 1,
            i32::MAX,
        )?;
        s.num_ref_frames_in_pic_order_cnt_cycle =
            tr.ue("num_ref_frames_in_pic_order_cnt_cycle", &[], 0, 255)? as u8;
        for i in 0..s.num_ref_frames_in_pic_order_cnt_cycle as usize {
            s.offset_for_ref_frame[i] = tr.se(
                "offset_for_ref_frame[i]",
                &subs(&[i as i32]),
                i32::MIN + 1,
                i32::MAX,
            )?;
        }
    }

    s.max_num_ref_frames = tr.ue("max_num_ref_frames", &[], 0, H264_MAX_DPB_FRAMES)? as u8;
    s.gaps_in_frame_num_allowed_flag = tr.flag("gaps_in_frame_num_allowed_flag")?;

    s.pic_width_in_mbs_minus1 = tr.ue("pic_width_in_mbs_minus1", &[], 0, H264_MAX_MB_WIDTH)? as u16;
    s.pic_height_in_map_units_minus1 =
        tr.ue("pic_height_in_map_units_minus1", &[], 0, H264_MAX_MB_HEIGHT)? as u16;

    s.frame_mbs_only_flag = tr.flag("frame_mbs_only_flag")?;
    if s.frame_mbs_only_flag == 0 {
        s.mb_adaptive_frame_field_flag = tr.flag("mb_adaptive_frame_field_flag")?;
    }

    s.direct_8x8_inference_flag = tr.flag("direct_8x8_inference_flag")?;

    s.frame_cropping_flag = tr.flag("frame_cropping_flag")?;
    if s.frame_cropping_flag != 0 {
        s.frame_crop_left_offset = tr.ue("frame_crop_left_offset", &[], 0, H264_MAX_WIDTH)? as u16;
        s.frame_crop_right_offset =
            tr.ue("frame_crop_right_offset", &[], 0, H264_MAX_WIDTH)? as u16;
        s.frame_crop_top_offset = tr.ue("frame_crop_top_offset", &[], 0, H264_MAX_HEIGHT)? as u16;
        s.frame_crop_bottom_offset =
            tr.ue("frame_crop_bottom_offset", &[], 0, H264_MAX_HEIGHT)? as u16;
    }

    s.vui_parameters_present_flag = tr.flag("vui_parameters_present_flag")?;
    if s.vui_parameters_present_flag != 0 {
        h264_vui_parameters(tr, &mut s.vui, s.profile_idc, s.constraint_set3_flag)?;
    } else {
        h264_vui_parameters_default(&mut s.vui, s.profile_idc, s.constraint_set3_flag);
    }

    h264_rbsp_trailing_bits(tr)?;

    st.replace_sps(s.seq_parameter_set_id as usize, Box::new(s));
    Ok(())
}

fn h264_sps_extension(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Sequence Parameter Set Extension");
    let mut header = H264RawNalUnitHeader::default();
    h264_nal_unit_header(tr, &mut header, 1 << H264_NAL_SPS_EXT)?;

    let _seq_parameter_set_id = tr.ue("seq_parameter_set_id", &[], 0, 31)?;
    let aux_format_idc = tr.ue("aux_format_idc", &[], 0, 3)?;
    if aux_format_idc != 0 {
        let bit_depth_aux_minus8 = tr.ue("bit_depth_aux_minus8", &[], 0, 4)?;
        let _alpha_incr_flag = tr.flag("alpha_incr_flag")?;
        let bits = bit_depth_aux_minus8 + 9;
        let _alpha_opaque_value = tr.ub(bits as i32, "alpha_opaque_value", &[])?;
        let _alpha_transparent_value = tr.ub(bits as i32, "alpha_transparent_value", &[])?;
    }
    let _additional_extension_flag = tr.flag("additional_extension_flag")?;

    h264_rbsp_trailing_bits(tr)
}

fn h264_pps(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    let mut p = H264Pps::default();

    tr.header("Picture Parameter Set");

    let mut header = H264RawNalUnitHeader::default();
    h264_nal_unit_header(tr, &mut header, 1 << H264_NAL_PPS)?;

    p.pic_parameter_set_id = tr.ue("pic_parameter_set_id", &[], 0, 255)?;
    p.seq_parameter_set_id = tr.ue("seq_parameter_set_id", &[], 0, 31)?;

    let sps = st.sps[p.seq_parameter_set_id as usize]
        .as_deref()
        .ok_or_else(|| AVERROR_INVALIDDATA)?
        .clone();

    p.entropy_coding_mode_flag = tr.flag("entropy_coding_mode_flag")?;
    p.bottom_field_pic_order_in_frame_present_flag =
        tr.flag("bottom_field_pic_order_in_frame_present_flag")?;

    p.num_slice_groups_minus1 = tr.ue("num_slice_groups_minus1", &[], 0, 7)?;
    if p.num_slice_groups_minus1 > 0 {
        let pic_size = (u32::from(sps.pic_width_in_mbs_minus1) + 1)
            * (u32::from(sps.pic_height_in_map_units_minus1) + 1);

        p.slice_group_map_type = tr.ue("slice_group_map_type", &[], 0, 6)?;
        if p.slice_group_map_type == 0 {
            for i_group in 0..=p.num_slice_groups_minus1 {
                let _run_length_minus1 = tr.ue(
                    "run_length_minus1[i]",
                    &subs(&[i_group as i32]),
                    0,
                    pic_size - 1,
                )?;
            }
        } else if p.slice_group_map_type == 2 {
            for i_group in 0..p.num_slice_groups_minus1 {
                let top_left = tr.ue("top_left[i]", &subs(&[i_group as i32]), 0, pic_size - 1)?;
                let _bottom_right = tr.ue(
                    "bottom_right[i]",
                    &subs(&[i_group as i32]),
                    top_left,
                    pic_size - 1,
                )?;
            }
        } else if p.slice_group_map_type == 3
            || p.slice_group_map_type == 4
            || p.slice_group_map_type == 5
        {
            let _slice_group_change_direction_flag =
                tr.flag("slice_group_change_direction_flag")?;
            p.slice_group_change_rate_minus1 =
                tr.ue("slice_group_change_rate_minus1", &[], 0, pic_size - 1)?;
        } else if p.slice_group_map_type == 6 {
            let pic_size_in_map_units_minus1 = tr.ue(
                "pic_size_in_map_units_minus1",
                &[],
                pic_size - 1,
                pic_size - 1,
            )?;
            for i in 0..=pic_size_in_map_units_minus1 {
                let _slice_group_id = tr.ub(
                    av_log2(2 * p.num_slice_groups_minus1 + 1),
                    "slice_group_id[i]",
                    &subs(&[i as i32]),
                )?;
            }
        }
    }

    p.num_ref_idx_l0_default_active_minus1 =
        tr.ue("num_ref_idx_l0_default_active_minus1", &[], 0, 31)?;
    p.num_ref_idx_l1_default_active_minus1 =
        tr.ue("num_ref_idx_l1_default_active_minus1", &[], 0, 31)?;

    p.weighted_pred_flag = tr.flag("weighted_pred_flag")?;
    p.weighted_bipred_idc = tr.u(2, "weighted_bipred_idc", &[], 0, 2)? as u8;

    let _pic_init_qp_minus26 = tr.se(
        "pic_init_qp_minus26",
        &[],
        -26 - 6 * i32::from(sps.bit_depth_luma_minus8),
        25,
    )?;
    let _pic_init_qs_minus26 = tr.se("pic_init_qs_minus26", &[], -26, 25)?;
    p.chroma_qp_index_offset = tr.se("chroma_qp_index_offset", &[], -12, 12)?;

    p.deblocking_filter_control_present_flag = tr.flag("deblocking_filter_control_present_flag")?;
    let _constrained_intra_pred_flag = tr.flag("constrained_intra_pred_flag")?;
    p.redundant_pic_cnt_present_flag = tr.flag("redundant_pic_cnt_present_flag")?;

    if tr.more_rbsp_data() {
        let _transform_8x8_mode_flag = tr.flag("transform_8x8_mode_flag")?;
        let pic_scaling_matrix_present_flag = tr.flag("pic_scaling_matrix_present_flag")?;
        if pic_scaling_matrix_present_flag != 0 {
            let count = 6
                + (if sps.chroma_format_idc != 3 { 2 } else { 6 })
                    * i32::from(_transform_8x8_mode_flag != 0);
            for i in 0..count {
                let present = tr.ub(1, "pic_scaling_list_present_flag[i]", &subs(&[i]))?;
                if present != 0 {
                    if i < 6 {
                        let mut list = [0i8; 64];
                        h264_scaling_list(tr, &mut list, 16)?;
                    } else {
                        let mut list = [0i8; 64];
                        h264_scaling_list(tr, &mut list, 64)?;
                    }
                }
            }
        }
        let _second_chroma_qp_index_offset =
            tr.se("second_chroma_qp_index_offset", &[], -12, 12)?;
    }

    h264_rbsp_trailing_bits(tr)?;

    st.replace_pps(p.pic_parameter_set_id as usize, Box::new(p));
    Ok(())
}

fn h264_aud(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Access Unit Delimiter");
    let mut header = H264RawNalUnitHeader::default();
    h264_nal_unit_header(tr, &mut header, 1 << crate::h264_cbs::H264_NAL_AUD)?;
    let _primary_pic_type = tr.ub(3, "primary_pic_type", &[])?;
    h264_rbsp_trailing_bits(tr)
}

fn h264_filler(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Filler Data");
    let mut header = H264RawNalUnitHeader::default();
    h264_nal_unit_header(tr, &mut header, 1 << crate::h264_cbs::H264_NAL_FILLER_DATA)?;
    while tr.show_bits(8) == 0xff {
        tr.fixed(8, "ff_byte", 0xff)?;
    }
    h264_rbsp_trailing_bits(tr)
}

fn h264_end_of_sequence(tr: &mut Tr) -> Result<(), i32> {
    tr.header("End of Sequence");
    let mut header = H264RawNalUnitHeader::default();
    h264_nal_unit_header(tr, &mut header, 1 << H264_NAL_END_SEQUENCE)
}

fn h264_end_of_stream(tr: &mut Tr) -> Result<(), i32> {
    tr.header("End of Stream");
    let mut header = H264RawNalUnitHeader::default();
    h264_nal_unit_header(tr, &mut header, 1 << H264_NAL_END_STREAM)
}

// ---------------------------------------------------------------------------
// H.264 SEI messages (cbs_h264_syntax_template.c / cbs_sei_syntax_template.c)
// ---------------------------------------------------------------------------

fn h264_sei(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    tr.header("Supplemental Enhancement Information");
    let mut header = H264RawNalUnitHeader::default();
    h264_nal_unit_header(tr, &mut header, 1 << crate::h264_cbs::H264_NAL_SEI)?;
    sei_message_list(tr, st)?;
    h264_rbsp_trailing_bits(tr)
}

fn sei_message_list(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    loop {
        let mut payload_type = 0u32;
        let mut payload_size = 0u32;

        while tr.show_bits(8) == 0xff {
            tr.fixed(8, "ff_byte", 0xff)?;
            payload_type += 255;
        }
        payload_type += tr.u(8, "last_payload_type_byte", &[], 0, 254)?;

        while tr.show_bits(8) == 0xff {
            tr.fixed(8, "ff_byte", 0xff)?;
            payload_size += 255;
        }
        payload_size += tr.u(8, "last_payload_size_byte", &[], 0, 254)?;

        // There must be space remaining for both the payload and the
        // trailing bits on the SEI NAL unit.
        if i64::from(payload_size) + 1 > i64::from(tr.bits_left() / 8) {
            tr.lines.push(format!(
                "Invalid SEI message: payload_size too large ({payload_size} bytes)."
            ));
            return Err(AVERROR_INVALIDDATA);
        }

        // C: init_get_bits(&payload_gbc, rw->buffer, get_bits_count(rw) +
        // 8 * payload_size); skip_bits_long(&payload_gbc, get_bits_count(rw));
        let payload_start = tr.position();
        let payload_end = payload_start + 8 * payload_size as i32;
        let mut payload = tr.sub_limited(payload_start, payload_end);

        if st.sei_count >= MAX_FRAGMENT_SEI_MESSAGES {
            tr.lines
                .push("Too many SEI messages in a fragment.".to_owned());
            return Err(AVERROR_PATCHWELCOME);
        }
        st.sei_count += 1;

        sei_message(st, payload_type, payload_size, &mut payload)?;
        tr.lines.append(&mut payload.lines);

        tr.skip_bits_long(8 * payload_size as i32);

        if !tr.more_rbsp_data() {
            break;
        }
    }
    Ok(())
}

/// `cbs_sei_read_message` (`message()` in cbs_sei_syntax_template.c).
fn sei_message(
    st: &mut H264State,
    payload_type: u32,
    payload_size: u32,
    payload: &mut Tr,
) -> Result<(), i32> {
    let start_position = payload.position();

    let result = match payload_type {
        SEI_TYPE_BUFFERING_PERIOD => sei_buffering_period(payload, st),
        SEI_TYPE_PIC_TIMING => sei_pic_timing(payload, st),
        SEI_TYPE_PAN_SCAN_RECT => sei_pan_scan_rect(payload),
        SEI_TYPE_RECOVERY_POINT => sei_recovery_point(payload),
        SEI_TYPE_FILM_GRAIN_CHARACTERISTICS => sei_film_grain_characteristics(payload, st),
        SEI_TYPE_FRAME_PACKING_ARRANGEMENT => sei_frame_packing_arrangement(payload),
        SEI_TYPE_DISPLAY_ORIENTATION => sei_display_orientation(payload),
        SEI_TYPE_FILLER_PAYLOAD => sei_filler_payload(payload, payload_size),
        SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35 => sei_user_data_registered(payload, payload_size),
        SEI_TYPE_USER_DATA_UNREGISTERED => sei_user_data_unregistered(payload, payload_size),
        SEI_TYPE_DECODED_PICTURE_HASH => sei_decoded_picture_hash(payload),
        SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME => sei_mastering_display_colour_volume(payload),
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO => sei_content_light_level_info(payload),
        SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS => {
            sei_alternative_transfer_characteristics(payload)
        }
        SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT => sei_ambient_viewing_environment(payload),
        _ => {
            // No type descriptor: the payload is carried as raw bytes.
            for i in 0..payload_size {
                let _ = payload.ub(8, "payload_byte[i]", &subs(&[i as i32]))?;
            }
            return Ok(());
        }
    };
    result?;

    let current_position = payload.position();
    let bits_written = current_position - start_position;

    if payload.byte_alignment() != 0 || bits_written < 8 * payload_size as i32 {
        let mut bits_left = 8 * payload_size as i32 - bits_written;
        if bits_left < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut tmp = payload.gb.clone_ctx();
        if bits_left > 8 {
            tmp.skip_bits_long(bits_left - 8);
        }
        let trailing_bits = tmp.get_bits(bits_left.min(8));
        if trailing_bits == 0 {
            // The trailing bits must contain a bit_equal_to_one, so they
            // can't all be zero.
            return Err(AVERROR_INVALIDDATA);
        }
        let trailing_zero_bits = trailing_bits.trailing_zeros();
        let extension_bit_length = bits_left - 1 - trailing_zero_bits as i32;

        bits_left = extension_bit_length;
        while bits_left > 0 {
            let length = bits_left.min(8);
            let _ = payload.u(
                length,
                "reserved_payload_extension_data",
                &[],
                0,
                max_uint_bits(length),
            )?;
            bits_left -= length;
        }

        payload.fixed(1, "bit_equal_to_one", 1)?;
        while payload.byte_alignment() != 0 {
            payload.fixed(1, "bit_equal_to_zero", 0)?;
        }
    }

    Ok(())
}

fn sei_buffering_period(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    tr.header("Buffering Period");

    let seq_parameter_set_id = tr.ue("seq_parameter_set_id", &[], 0, 31)? as usize;
    let Some(sps) = st.sps[seq_parameter_set_id].as_deref().cloned() else {
        tr.lines
            .push(format!("SPS id {seq_parameter_set_id} not available."));
        return Err(AVERROR_INVALIDDATA);
    };
    st.active_sps = Some(seq_parameter_set_id);

    if sps.vui.nal_hrd_parameters_present_flag != 0 {
        for i in 0..=sps.vui.nal_hrd_parameters.cpb_cnt_minus1 as usize {
            let length = i32::from(
                sps.vui
                    .nal_hrd_parameters
                    .initial_cpb_removal_delay_length_minus1,
            ) + 1;
            let _ = tr.u(
                length,
                "initial_cpb_removal_delay[SchedSelIdx]",
                &subs(&[i as i32]),
                1,
                max_uint_bits(length),
            )?;
            let _ = tr.u(
                length,
                "initial_cpb_removal_delay_offset[SchedSelIdx]",
                &subs(&[i as i32]),
                0,
                max_uint_bits(length),
            )?;
        }
    }

    if sps.vui.vcl_hrd_parameters_present_flag != 0 {
        for i in 0..=sps.vui.vcl_hrd_parameters.cpb_cnt_minus1 as usize {
            let length = i32::from(
                sps.vui
                    .vcl_hrd_parameters
                    .initial_cpb_removal_delay_length_minus1,
            ) + 1;
            let _ = tr.u(
                length,
                "initial_cpb_removal_delay[SchedSelIdx]",
                &subs(&[i as i32]),
                1,
                max_uint_bits(length),
            )?;
            let _ = tr.u(
                length,
                "initial_cpb_removal_delay_offset[SchedSelIdx]",
                &subs(&[i as i32]),
                0,
                max_uint_bits(length),
            )?;
        }
    }

    Ok(())
}

fn sei_pic_timestamp(tr: &mut Tr, sps: &H264RawSps) -> Result<(), i32> {
    let _ct_type = tr.u(2, "ct_type", &[], 0, 2)?;
    let _nuit_field_based_flag = tr.flag("nuit_field_based_flag")?;
    let _counting_type = tr.u(5, "counting_type", &[], 0, 6)?;
    let full_timestamp_flag = tr.flag("full_timestamp_flag")?;
    let _discontinuity_flag = tr.flag("discontinuity_flag")?;
    let _cnt_dropped_flag = tr.flag("cnt_dropped_flag")?;
    let _n_frames = tr.ub(8, "n_frames", &[])?;
    if full_timestamp_flag != 0 {
        let _seconds_value = tr.u(6, "seconds_value", &[], 0, 59)?;
        let _minutes_value = tr.u(6, "minutes_value", &[], 0, 59)?;
        let _hours_value = tr.u(5, "hours_value", &[], 0, 23)?;
    } else {
        let seconds_flag = tr.flag("seconds_flag")?;
        if seconds_flag != 0 {
            let _seconds_value = tr.u(6, "seconds_value", &[], 0, 59)?;
            let minutes_flag = tr.flag("minutes_flag")?;
            if minutes_flag != 0 {
                let _minutes_value = tr.u(6, "minutes_value", &[], 0, 59)?;
                let hours_flag = tr.flag("hours_flag")?;
                if hours_flag != 0 {
                    let _hours_value = tr.u(5, "hours_value", &[], 0, 23)?;
                }
            }
        }
    }

    let time_offset_length = if sps.vui.nal_hrd_parameters_present_flag != 0 {
        sps.vui.nal_hrd_parameters.time_offset_length
    } else if sps.vui.vcl_hrd_parameters_present_flag != 0 {
        sps.vui.vcl_hrd_parameters.time_offset_length
    } else {
        24
    };

    if time_offset_length > 0 {
        let _time_offset = tr.i(
            i32::from(time_offset_length),
            "time_offset",
            &[],
            -(1i32 << (time_offset_length - 1)),
            (1i32 << (time_offset_length - 1)) - 1,
        )?;
    }

    Ok(())
}

fn sei_pic_timing(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    tr.header("Picture Timing");

    let sps = match st.active_sps.and_then(|i| st.sps[i].as_deref().cloned()) {
        Some(sps) => Some(sps),
        None => {
            // If there is exactly one possible SPS but it is not yet active
            // then just assume that it should be the active one.
            let mut k: Option<usize> = None;
            let mut unique = true;
            for (i, entry) in st.sps.iter().enumerate() {
                if entry.is_some() {
                    if k.is_some() {
                        unique = false;
                        break;
                    }
                    k = Some(i);
                }
            }
            if unique {
                k.and_then(|i| st.sps[i].as_deref().cloned())
            } else {
                None
            }
        }
    };
    let Some(sps) = sps else {
        tr.lines.push("No active SPS for pic_timing.".to_owned());
        return Err(AVERROR_INVALIDDATA);
    };

    if sps.vui.nal_hrd_parameters_present_flag != 0 || sps.vui.vcl_hrd_parameters_present_flag != 0
    {
        let hrd: &H264RawHrd = if sps.vui.nal_hrd_parameters_present_flag != 0 {
            &sps.vui.nal_hrd_parameters
        } else {
            &sps.vui.vcl_hrd_parameters
        };
        let _cpb_removal_delay = tr.ub(
            i32::from(hrd.cpb_removal_delay_length_minus1) + 1,
            "cpb_removal_delay",
            &[],
        )?;
        let _dpb_output_delay = tr.ub(
            i32::from(hrd.dpb_output_delay_length_minus1) + 1,
            "dpb_output_delay",
            &[],
        )?;
    }

    if sps.vui.pic_struct_present_flag != 0 {
        const NUM_CLOCK_TS: [u8; 9] = [1, 1, 1, 2, 2, 3, 3, 2, 3];
        let pic_struct = tr.u(4, "pic_struct", &[], 0, 8)?;
        if pic_struct > 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..NUM_CLOCK_TS[pic_struct as usize] as usize {
            let clock_timestamp_flag = tr.ub(1, "clock_timestamp_flag[i]", &subs(&[i as i32]))?;
            if clock_timestamp_flag != 0 {
                sei_pic_timestamp(tr, &sps)?;
            }
        }
    }

    Ok(())
}

fn sei_pan_scan_rect(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Pan-Scan Rectangle");
    let _pan_scan_rect_id = tr.ue("pan_scan_rect_id", &[], 0, u32::MAX - 1)?;
    let cancel_flag = tr.flag("pan_scan_rect_cancel_flag")?;
    if cancel_flag == 0 {
        let pan_scan_cnt_minus1 = tr.ue("pan_scan_cnt_minus1", &[], 0, 2)?;
        for i in 0..=pan_scan_cnt_minus1 as usize {
            let _ = tr.se(
                "pan_scan_rect_left_offset[i]",
                &subs(&[i as i32]),
                i32::MIN + 1,
                i32::MAX,
            )?;
            let _ = tr.se(
                "pan_scan_rect_right_offset[i]",
                &subs(&[i as i32]),
                i32::MIN + 1,
                i32::MAX,
            )?;
            let _ = tr.se(
                "pan_scan_rect_top_offset[i]",
                &subs(&[i as i32]),
                i32::MIN + 1,
                i32::MAX,
            )?;
            let _ = tr.se(
                "pan_scan_rect_bottom_offset[i]",
                &subs(&[i as i32]),
                i32::MIN + 1,
                i32::MAX,
            )?;
        }
        let _ = tr.ue("pan_scan_rect_repetition_period", &[], 0, 16384)?;
    }
    Ok(())
}

fn sei_recovery_point(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Recovery Point");
    let _recovery_frame_cnt = tr.ue("recovery_frame_cnt", &[], 0, 65535)?;
    let _exact_match_flag = tr.flag("exact_match_flag")?;
    let _broken_link_flag = tr.flag("broken_link_flag")?;
    let _changing_slice_group_idc = tr.u(2, "changing_slice_group_idc", &[], 0, 2)?;
    Ok(())
}

fn sei_film_grain_characteristics(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    tr.header("Film Grain Characteristics");

    // Film grain needs the active SPS (or the single available one).
    let sps = match st.active_sps.and_then(|i| st.sps[i].as_deref().cloned()) {
        Some(sps) => Some(sps),
        None => {
            let mut k: Option<usize> = None;
            let mut unique = true;
            for (i, entry) in st.sps.iter().enumerate() {
                if entry.is_some() {
                    if k.is_some() {
                        unique = false;
                        break;
                    }
                    k = Some(i);
                }
            }
            if unique {
                k.and_then(|i| st.sps[i].as_deref().cloned())
            } else {
                None
            }
        }
    };

    let cancel_flag = tr.flag("film_grain_characteristics_cancel_flag")?;
    if cancel_flag == 0 {
        let film_grain_model_id = tr.u(2, "film_grain_model_id", &[], 0, 1)?;
        let separate_colour_description_present_flag =
            tr.flag("separate_colour_description_present_flag")?;
        let (film_grain_bit_depth_luma_minus8, film_grain_bit_depth_chroma_minus8) =
            if separate_colour_description_present_flag != 0 {
                let luma = tr.ub(3, "film_grain_bit_depth_luma_minus8", &[])?;
                let chroma = tr.ub(3, "film_grain_bit_depth_chroma_minus8", &[])?;
                let _film_grain_full_range_flag = tr.flag("film_grain_full_range_flag")?;
                let _film_grain_colour_primaries = tr.ub(8, "film_grain_colour_primaries", &[])?;
                let _film_grain_transfer_characteristics =
                    tr.ub(8, "film_grain_transfer_characteristics", &[])?;
                let _film_grain_matrix_coefficients =
                    tr.ub(8, "film_grain_matrix_coefficients", &[])?;
                (luma, chroma)
            } else if let Some(sps) = &sps {
                (
                    u32::from(sps.bit_depth_luma_minus8),
                    u32::from(sps.bit_depth_chroma_minus8),
                )
            } else {
                tr.lines
                    .push("No active SPS for film_grain_characteristics.".to_owned());
                return Err(AVERROR_INVALIDDATA);
            };

        let film_grain_bit_depth = [
            film_grain_bit_depth_luma_minus8 + 8,
            film_grain_bit_depth_chroma_minus8 + 8,
            film_grain_bit_depth_chroma_minus8 + 8,
        ];

        let _blending_mode_id = tr.u(2, "blending_mode_id", &[], 0, 1)?;
        let _log2_scale_factor = tr.ub(4, "log2_scale_factor", &[])?;
        let mut comp_model_present_flag = [0u8; 3];
        for c in 0..3 {
            comp_model_present_flag[c] =
                tr.ub(1, "comp_model_present_flag[c]", &subs(&[c as i32]))? as u8;
        }
        for c in 0..3 {
            if comp_model_present_flag[c] != 0 {
                let num_intensity_intervals_minus1 =
                    tr.ub(8, "num_intensity_intervals_minus1[c]", &subs(&[c as i32]))?;
                let num_model_values_minus1 =
                    tr.ub(3, "num_model_values_minus1[c]", &subs(&[c as i32]))?;
                for i in 0..=num_intensity_intervals_minus1 {
                    let _ = tr.ub(
                        8,
                        "intensity_interval_lower_bound[c][i]",
                        &subs(&[c as i32, i as i32]),
                    )?;
                    let _ = tr.ub(
                        8,
                        "intensity_interval_upper_bound[c][i]",
                        &subs(&[c as i32, i as i32]),
                    )?;
                    for j in 0..=num_model_values_minus1 {
                        let depth = film_grain_bit_depth[c as usize];
                        let _ = tr.se(
                            "comp_model_value[c][i][j]",
                            &subs(&[c as i32, i as i32, j as i32]),
                            0i64.wrapping_sub(i64::from(film_grain_model_id) * (1 << (depth - 1)))
                                as i32,
                            ((1i64 << depth)
                                - 1
                                - i64::from(film_grain_model_id) * (1 << (depth - 1)))
                                as i32,
                        )?;
                    }
                }
            }
        }
        let _ = tr.ue(
            "film_grain_characteristics_repetition_period",
            &[],
            0,
            16384,
        )?;
    }
    Ok(())
}

fn sei_frame_packing_arrangement(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Frame Packing Arrangement");
    let _frame_packing_arrangement_id =
        tr.ue("frame_packing_arrangement_id", &[], 0, max_uint_bits(31))?;
    let cancel_flag = tr.flag("frame_packing_arrangement_cancel_flag")?;
    if cancel_flag == 0 {
        let _frame_packing_arrangement_type =
            tr.u(7, "frame_packing_arrangement_type", &[], 0, 7)?;
        let quincunx_sampling_flag = tr.flag("quincunx_sampling_flag")?;
        let _content_interpretation_type = tr.u(6, "content_interpretation_type", &[], 0, 2)?;
        let _spatial_flipping_flag = tr.flag("spatial_flipping_flag")?;
        let _frame0_flipped_flag = tr.flag("frame0_flipped_flag")?;
        let _field_views_flag = tr.flag("field_views_flag")?;
        let _current_frame_is_frame0_flag = tr.flag("current_frame_is_frame0_flag")?;
        let _frame0_self_contained_flag = tr.flag("frame0_self_contained_flag")?;
        let _frame1_self_contained_flag = tr.flag("frame1_self_contained_flag")?;
        if quincunx_sampling_flag == 0 && _frame_packing_arrangement_type != 5 {
            let _ = tr.ub(4, "frame0_grid_position_x", &[])?;
            let _ = tr.ub(4, "frame0_grid_position_y", &[])?;
            let _ = tr.ub(4, "frame1_grid_position_x", &[])?;
            let _ = tr.ub(4, "frame1_grid_position_y", &[])?;
        }
        tr.fixed(8, "frame_packing_arrangement_reserved_byte", 0)?;
        let _ = tr.ue("frame_packing_arrangement_repetition_period", &[], 0, 16384)?;
    }
    let _frame_packing_arrangement_extension_flag =
        tr.flag("frame_packing_arrangement_extension_flag")?;
    Ok(())
}

fn sei_display_orientation(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Display Orientation");
    let display_orientation_cancel_flag = tr.flag("display_orientation_cancel_flag")?;
    if display_orientation_cancel_flag == 0 {
        let _hor_flip = tr.flag("hor_flip")?;
        let _ver_flip = tr.flag("ver_flip")?;
        let _anticlockwise_rotation = tr.ub(16, "anticlockwise_rotation", &[])?;
        let _display_orientation_repetition_period =
            tr.ue("display_orientation_repetition_period", &[], 0, 16384)?;
        let _display_orientation_extension_flag = tr.flag("display_orientation_extension_flag")?;
    }
    Ok(())
}

fn sei_filler_payload(tr: &mut Tr, payload_size: u32) -> Result<(), i32> {
    tr.header("Filler Payload");
    for _ in 0..payload_size {
        tr.fixed(8, "ff_byte", 0xff)?;
    }
    Ok(())
}

fn sei_user_data_registered(tr: &mut Tr, payload_size: u32) -> Result<(), i32> {
    tr.header("User Data Registered ITU-T T.35");
    let itu_t_t35_country_code = tr.u(8, "itu_t_t35_country_code", &[], 0, 0xff)?;
    let i = if itu_t_t35_country_code != 0xff {
        1
    } else {
        let _itu_t_t35_country_code_extension_byte =
            tr.u(8, "itu_t_t35_country_code_extension_byte", &[], 0, 0xff)?;
        2
    };
    if payload_size < i {
        tr.lines
            .push("Invalid SEI user data registered payload.".to_owned());
        return Err(AVERROR_INVALIDDATA);
    }
    let data_length = payload_size - i;
    for j in 0..data_length {
        let _ = tr.u(
            8,
            "itu_t_t35_payload_byte[]",
            &subs(&[(i + j) as i32]),
            0,
            0xff,
        )?;
    }
    Ok(())
}

fn sei_user_data_unregistered(tr: &mut Tr, payload_size: u32) -> Result<(), i32> {
    tr.header("User Data Unregistered");
    if payload_size < 16 {
        tr.lines
            .push("Invalid SEI user data unregistered payload.".to_owned());
        return Err(AVERROR_INVALIDDATA);
    }
    let data_length = payload_size - 16;
    for i in 0..16 {
        let _ = tr.u(8, "uuid_iso_iec_11578[i]", &subs(&[i]), 0, 0xff)?;
    }
    for i in 0..data_length {
        let _ = tr.u(8, "user_data_payload_byte[i]", &subs(&[i as i32]), 0, 0xff)?;
    }
    Ok(())
}

fn sei_decoded_picture_hash(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Decoded Picture Hash");
    let hash_type = tr.u(8, "dph_sei_hash_type", &[], 0, 2)?;
    let single_component_flag = tr.flag("dph_sei_single_component_flag")?;
    let _reserved = tr.ub(7, "dph_sei_reserved_zero_7bits", &[])?;
    for c_idx in 0..(if single_component_flag != 0 { 1 } else { 3 }) {
        if hash_type == 0 {
            for i in 0..16 {
                let _ = tr.ub(
                    8,
                    "dph_sei_picture_md5[c_idx][i]",
                    &subs(&[c_idx as i32, i as i32]),
                )?;
            }
        } else if hash_type == 1 {
            let _ = tr.u(
                16,
                "dph_sei_picture_crc[c_idx]",
                &subs(&[c_idx as i32]),
                0,
                0xffff,
            )?;
        } else if hash_type == 2 {
            let _ = tr.u(
                32,
                "dph_sei_picture_checksum[c_idx]",
                &subs(&[c_idx as i32]),
                0,
                0xffff_ffff,
            )?;
        }
    }
    Ok(())
}

fn sei_mastering_display_colour_volume(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Mastering Display Colour Volume");
    for c in 0..3 {
        let _ = tr.ub(16, "display_primaries_x[c]", &subs(&[c as i32]))?;
        let _ = tr.ub(16, "display_primaries_y[c]", &subs(&[c as i32]))?;
    }
    let _white_point_x = tr.ub(16, "white_point_x", &[])?;
    let _white_point_y = tr.ub(16, "white_point_y", &[])?;
    let _max_display_mastering_luminance = tr.ub(32, "max_display_mastering_luminance", &[])?;
    let _min_display_mastering_luminance = tr.ub(32, "min_display_mastering_luminance", &[])?;
    Ok(())
}

fn sei_content_light_level_info(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Content Light Level Information");
    let _max_content_light_level = tr.ub(16, "max_content_light_level", &[])?;
    let _max_pic_average_light_level = tr.ub(16, "max_pic_average_light_level", &[])?;
    Ok(())
}

fn sei_alternative_transfer_characteristics(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Alternative Transfer Characteristics");
    let _preferred_transfer_characteristics =
        tr.ub(8, "preferred_transfer_characteristics", &[])?;
    Ok(())
}

fn sei_ambient_viewing_environment(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Ambient Viewing Environment");
    let _ambient_illuminance = tr.u(32, "ambient_illuminance", &[], 1, max_uint_bits(32))?;
    let _ambient_light_x = tr.u(16, "ambient_light_x", &[], 0, 50_000)?;
    let _ambient_light_y = tr.u(16, "ambient_light_y", &[], 0, 50_000)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// H.264 slice header
// ---------------------------------------------------------------------------

fn h264_ref_pic_list_modification(
    tr: &mut Tr,
    slice_type: u32,
    field_pic_flag: u8,
    sps: &H264RawSps,
) -> Result<(), i32> {
    if slice_type % 5 != 2 && slice_type % 5 != 4 {
        let flag = tr.flag("ref_pic_list_modification_flag_l0")?;
        if flag != 0 {
            for _ in 0..H264_MAX_RPLM_COUNT {
                let mopn = tr.ue("modification_of_pic_nums_idc", &[], 0, 3)?;
                if mopn == 3 {
                    break;
                }
                if mopn == 0 || mopn == 1 {
                    let _ = tr.ue(
                        "abs_diff_pic_num_minus1",
                        &[],
                        0,
                        (1 + u32::from(field_pic_flag))
                            * (1 << (sps.log2_max_frame_num_minus4 + 4)),
                    )?;
                } else if mopn == 2 {
                    let _ = tr.ue(
                        "long_term_pic_num",
                        &[],
                        0,
                        u32::from(sps.max_num_ref_frames).wrapping_sub(1),
                    )?;
                }
            }
        }
    }

    if slice_type % 5 == 1 {
        let flag = tr.flag("ref_pic_list_modification_flag_l1")?;
        if flag != 0 {
            for _ in 0..H264_MAX_RPLM_COUNT {
                let mopn = tr.ue("modification_of_pic_nums_idc", &[], 0, 3)?;
                if mopn == 3 {
                    break;
                }
                if mopn == 0 || mopn == 1 {
                    let _ = tr.ue(
                        "abs_diff_pic_num_minus1",
                        &[],
                        0,
                        (1 + u32::from(field_pic_flag))
                            * (1 << (sps.log2_max_frame_num_minus4 + 4)),
                    )?;
                } else if mopn == 2 {
                    let _ = tr.ue(
                        "long_term_pic_num",
                        &[],
                        0,
                        u32::from(sps.max_num_ref_frames).wrapping_sub(1),
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn h264_pred_weight_table(
    tr: &mut Tr,
    hdr: &mut H264SliceHeader,
    sps: &H264RawSps,
) -> Result<(), i32> {
    let _luma_log2_weight_denom = tr.ue("luma_log2_weight_denom", &[], 0, 7)?;
    let chroma = sps.separate_colour_plane_flag == 0 && sps.chroma_format_idc != 0;
    if chroma {
        let _chroma_log2_weight_denom = tr.ue("chroma_log2_weight_denom", &[], 0, 7)?;
    }

    for i in 0..=hdr.num_ref_idx_l0_active_minus1 as usize {
        let luma_weight_l0_flag = tr.ub(1, "luma_weight_l0_flag[i]", &subs(&[i as i32]))?;
        if luma_weight_l0_flag != 0 {
            let _ = tr.se("luma_weight_l0[i]", &subs(&[i as i32]), -128, 127)?;
            let _ = tr.se("luma_offset_l0[i]", &subs(&[i as i32]), -128, 127)?;
        }
        if chroma {
            let chroma_weight_l0_flag = tr.ub(1, "chroma_weight_l0_flag[i]", &subs(&[i as i32]))?;
            if chroma_weight_l0_flag != 0 {
                for j in 0..2 {
                    let _ = tr.se("chroma_weight_l0[i][j]", &subs(&[i as i32, j]), -128, 127)?;
                    let _ = tr.se("chroma_offset_l0[i][j]", &subs(&[i as i32, j]), -128, 127)?;
                }
            }
        }
    }

    if hdr.slice_type % 5 == 1 {
        for i in 0..=hdr.num_ref_idx_l1_active_minus1 as usize {
            let luma_weight_l1_flag = tr.ub(1, "luma_weight_l1_flag[i]", &subs(&[i as i32]))?;
            if luma_weight_l1_flag != 0 {
                let _ = tr.se("luma_weight_l1[i]", &subs(&[i as i32]), -128, 127)?;
                let _ = tr.se("luma_offset_l1[i]", &subs(&[i as i32]), -128, 127)?;
            }
            if chroma {
                let chroma_weight_l1_flag =
                    tr.ub(1, "chroma_weight_l1_flag[i]", &subs(&[i as i32]))?;
                if chroma_weight_l1_flag != 0 {
                    for j in 0..2 {
                        let _ =
                            tr.se("chroma_weight_l1[i][j]", &subs(&[i as i32, j]), -128, 127)?;
                        let _ =
                            tr.se("chroma_offset_l1[i][j]", &subs(&[i as i32, j]), -128, 127)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn h264_dec_ref_pic_marking(tr: &mut Tr, sps: &H264RawSps, idr_pic_flag: bool) -> Result<(), i32> {
    if idr_pic_flag {
        let _no_output_of_prior_pics_flag = tr.flag("no_output_of_prior_pics_flag")?;
        let _long_term_reference_flag = tr.flag("long_term_reference_flag")?;
    } else {
        let adaptive = tr.flag("adaptive_ref_pic_marking_mode_flag")?;
        if adaptive != 0 {
            let mut broke = false;
            for _ in 0..H264_MAX_MMCO_COUNT {
                let mmco = tr.ue("memory_management_control_operation", &[], 0, 6)?;
                if mmco == 0 {
                    broke = true;
                    break;
                }
                if mmco == 1 || mmco == 3 {
                    let _ = tr.ue("difference_of_pic_nums_minus1", &[], 0, i32::MAX as u32)?;
                }
                if mmco == 2 {
                    let _ = tr.ue(
                        "long_term_pic_num",
                        &[],
                        0,
                        u32::from(sps.max_num_ref_frames).wrapping_sub(1),
                    )?;
                }
                if mmco == 3 || mmco == 6 {
                    let _ = tr.ue(
                        "long_term_frame_idx",
                        &[],
                        0,
                        u32::from(sps.max_num_ref_frames).wrapping_sub(1),
                    )?;
                }
                if mmco == 4 {
                    let _ = tr.ue(
                        "max_long_term_frame_idx_plus1",
                        &[],
                        0,
                        u32::from(sps.max_num_ref_frames),
                    )?;
                }
            }
            if !broke {
                tr.lines
                    .push("Too many memory management control operations.".to_owned());
                return Err(AVERROR_INVALIDDATA);
            }
        }
    }
    Ok(())
}

fn h264_slice_header(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    let mut hdr = H264SliceHeader::default();

    tr.header("Slice Header");

    h264_nal_unit_header(
        tr,
        &mut hdr.nal_unit_header,
        (1 << crate::h264_cbs::H264_NAL_SLICE)
            | (1 << crate::h264_cbs::H264_NAL_IDR_SLICE)
            | (1 << crate::h264_cbs::H264_NAL_AUXILIARY_SLICE),
    )?;

    let idr_pic_flag =
        if hdr.nal_unit_header.nal_unit_type == crate::h264_cbs::H264_NAL_AUXILIARY_SLICE as u8 {
            if st.last_slice_nal_unit_type == 0 {
                tr.lines.push(
                "Auxiliary slice is not decodable without the main picture in the same access unit."
                    .to_owned(),
            );
                return Err(AVERROR_INVALIDDATA);
            }
            st.last_slice_nal_unit_type == crate::h264_cbs::H264_NAL_IDR_SLICE as u8
        } else {
            hdr.nal_unit_header.nal_unit_type == crate::h264_cbs::H264_NAL_IDR_SLICE as u8
        };

    hdr.first_mb_in_slice = tr.ue("first_mb_in_slice", &[], 0, H264_MAX_MB_PIC_SIZE - 1)?;
    hdr.slice_type = tr.ue("slice_type", &[], 0, 9)?;

    let slice_type_i = hdr.slice_type % 5 == 2;
    let slice_type_p = hdr.slice_type % 5 == 0;
    let slice_type_b = hdr.slice_type % 5 == 1;
    let slice_type_si = hdr.slice_type % 5 == 4;
    let slice_type_sp = hdr.slice_type % 5 == 3;

    if idr_pic_flag && !(slice_type_i || slice_type_si) {
        tr.lines.push(format!(
            "Invalid slice type {} for IDR picture.",
            hdr.slice_type
        ));
        return Err(AVERROR_INVALIDDATA);
    }

    hdr.pic_parameter_set_id = tr.ue("pic_parameter_set_id", &[], 0, 255)?;

    let Some(pps) = st.pps[hdr.pic_parameter_set_id as usize]
        .as_deref()
        .cloned()
    else {
        tr.lines.push(format!(
            "PPS id {} not available.",
            hdr.pic_parameter_set_id
        ));
        return Err(AVERROR_INVALIDDATA);
    };
    st.active_pps = Some(hdr.pic_parameter_set_id as usize);

    let Some(sps) = st.sps[pps.seq_parameter_set_id as usize]
        .as_deref()
        .cloned()
    else {
        tr.lines.push(format!(
            "SPS id {} not available.",
            pps.seq_parameter_set_id
        ));
        return Err(AVERROR_INVALIDDATA);
    };
    st.active_sps = Some(pps.seq_parameter_set_id as usize);

    if sps.separate_colour_plane_flag != 0 {
        let _colour_plane_id = tr.u(2, "colour_plane_id", &[], 0, 2)?;
    }

    hdr.frame_num = tr.ub(
        i32::from(sps.log2_max_frame_num_minus4) + 4,
        "frame_num",
        &[],
    )?;

    if sps.frame_mbs_only_flag == 0 {
        hdr.field_pic_flag = tr.flag("field_pic_flag")?;
        if hdr.field_pic_flag != 0 {
            hdr.bottom_field_flag = tr.flag("bottom_field_flag")?;
        }
    }

    if idr_pic_flag {
        let _idr_pic_id = tr.ue("idr_pic_id", &[], 0, 65535)?;
    }

    if sps.pic_order_cnt_type == 0 {
        let _pic_order_cnt_lsb = tr.ub(
            i32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4,
            "pic_order_cnt_lsb",
            &[],
        )?;
        if pps.bottom_field_pic_order_in_frame_present_flag != 0 && hdr.field_pic_flag == 0 {
            let _ = tr.se("delta_pic_order_cnt_bottom", &[], i32::MIN + 1, i32::MAX)?;
        }
    } else if sps.pic_order_cnt_type == 1 {
        if sps.delta_pic_order_always_zero_flag == 0 {
            let _ = tr.se(
                "delta_pic_order_cnt[0]",
                &subs(&[0]),
                i32::MIN + 1,
                i32::MAX,
            )?;
            if pps.bottom_field_pic_order_in_frame_present_flag != 0 && hdr.field_pic_flag == 0 {
                let _ = tr.se(
                    "delta_pic_order_cnt[1]",
                    &subs(&[1]),
                    i32::MIN + 1,
                    i32::MAX,
                )?;
            }
        }
    }

    let redundant_pic_cnt = if pps.redundant_pic_cnt_present_flag != 0 {
        tr.ue("redundant_pic_cnt", &[], 0, 127)?
    } else {
        0
    };

    if hdr.nal_unit_header.nal_unit_type != crate::h264_cbs::H264_NAL_AUXILIARY_SLICE as u8
        && redundant_pic_cnt == 0
    {
        st.last_slice_nal_unit_type = hdr.nal_unit_header.nal_unit_type;
    }

    if slice_type_b {
        let _direct_spatial_mv_pred_flag = tr.flag("direct_spatial_mv_pred_flag")?;
    }

    if slice_type_p || slice_type_sp || slice_type_b {
        let override_flag = tr.flag("num_ref_idx_active_override_flag")?;
        if override_flag != 0 {
            hdr.num_ref_idx_l0_active_minus1 = tr.ue("num_ref_idx_l0_active_minus1", &[], 0, 31)?;
            if slice_type_b {
                hdr.num_ref_idx_l1_active_minus1 =
                    tr.ue("num_ref_idx_l1_active_minus1", &[], 0, 31)?;
            }
        } else {
            hdr.num_ref_idx_l0_active_minus1 = pps.num_ref_idx_l0_default_active_minus1;
            hdr.num_ref_idx_l1_active_minus1 = pps.num_ref_idx_l1_default_active_minus1;
        }
    }

    if hdr.nal_unit_header.nal_unit_type == 20 || hdr.nal_unit_header.nal_unit_type == 21 {
        tr.lines.push("MVC / 3DAVC not supported.".to_owned());
        return Err(AVERROR_PATCHWELCOME);
    }
    h264_ref_pic_list_modification(tr, hdr.slice_type, hdr.field_pic_flag, &sps)?;

    if (pps.weighted_pred_flag != 0 && (slice_type_p || slice_type_sp))
        || (pps.weighted_bipred_idc == 1 && slice_type_b)
    {
        h264_pred_weight_table(tr, &mut hdr, &sps)?;
    }

    if hdr.nal_unit_header.nal_ref_idc != 0 {
        h264_dec_ref_pic_marking(tr, &sps, idr_pic_flag)?;
    }

    if pps.entropy_coding_mode_flag != 0 && !slice_type_i && !slice_type_si {
        let _cabac_init_idc = tr.ue("cabac_init_idc", &[], 0, 2)?;
    }

    let _slice_qp_delta = tr.se(
        "slice_qp_delta",
        &[],
        -51 - 6 * i32::from(sps.bit_depth_luma_minus8),
        51 + 6 * i32::from(sps.bit_depth_luma_minus8),
    )?;
    if slice_type_sp || slice_type_si {
        if slice_type_sp {
            let _sp_for_switch_flag = tr.flag("sp_for_switch_flag")?;
        }
        let _slice_qs_delta = tr.se("slice_qs_delta", &[], -51, 51)?;
    }

    if pps.deblocking_filter_control_present_flag != 0 {
        hdr.disable_deblocking_filter_idc = tr.ue("disable_deblocking_filter_idc", &[], 0, 2)?;
        if hdr.disable_deblocking_filter_idc != 1 {
            let _slice_alpha_c0_offset_div2 = tr.se("slice_alpha_c0_offset_div2", &[], -6, 6)?;
            let _slice_beta_offset_div2 = tr.se("slice_beta_offset_div2", &[], -6, 6)?;
        }
    }

    if pps.num_slice_groups_minus1 > 0
        && pps.slice_group_map_type >= 3
        && pps.slice_group_map_type <= 5
    {
        let pic_size = (u32::from(sps.pic_width_in_mbs_minus1) + 1)
            * (u32::from(sps.pic_height_in_map_units_minus1) + 1);
        let max = (pic_size + pps.slice_group_change_rate_minus1)
            / (pps.slice_group_change_rate_minus1 + 1);
        let bits = crate::av_ceil_log2((max + 1) as i32);
        let _slice_group_change_cycle = tr.u(bits, "slice_group_change_cycle", &[], 0, max)?;
    }

    if pps.entropy_coding_mode_flag != 0 {
        while tr.byte_alignment() != 0 {
            tr.fixed(1, "cabac_alignment_one_bit", 1)?;
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// H.264 unit / fragment dispatch
// ---------------------------------------------------------------------------

impl H264State {
    /// `cbs_h264_read_nal_unit`: decompose one unit, returning the trace
    /// lines produced so far and the C return value.
    fn read_unit(
        &mut self,
        index: usize,
        unit: &crate::filter_units::NalUnit,
    ) -> (Result<(), i32>, Vec<String>) {
        let mut tr = Tr::new(&unit.data);
        let result = match unit.type_ {
            crate::h264_cbs::H264_NAL_SPS => h264_sps(&mut tr, self),
            H264_NAL_SPS_EXT => h264_sps_extension(&mut tr),
            H264_NAL_PPS => h264_pps(&mut tr, self),
            crate::h264_cbs::H264_NAL_SLICE
            | crate::h264_cbs::H264_NAL_IDR_SLICE
            | crate::h264_cbs::H264_NAL_AUXILIARY_SLICE => {
                let r = h264_slice_header(&mut tr, self);
                if r.is_ok() && !tr.more_rbsp_data() {
                    Err(AVERROR_INVALIDDATA)
                } else {
                    r
                }
            }
            crate::h264_cbs::H264_NAL_AUD => h264_aud(&mut tr),
            crate::h264_cbs::H264_NAL_SEI => h264_sei(&mut tr, self),
            crate::h264_cbs::H264_NAL_FILLER_DATA => h264_filler(&mut tr),
            H264_NAL_END_SEQUENCE => h264_end_of_sequence(&mut tr),
            H264_NAL_END_STREAM => h264_end_of_stream(&mut tr),
            _ => {
                tr.lines.push(format!(
                    "Decomposition unimplemented for unit {index} (type {}).",
                    unit.type_
                ));
                Ok(())
            }
        };
        (result, tr.lines)
    }
}

// ---------------------------------------------------------------------------
// The bitstream filter
// ---------------------------------------------------------------------------

/// `av_strlcat` into the 256-byte `tmp` buffer of the C filter.
fn append_limited(dst: &mut String, src: &str) {
    let room = 255usize.saturating_sub(dst.len());
    if room == 0 {
        return;
    }
    let take = src.len().min(room);
    dst.push_str(&src[..take]);
}

/// `"Packet: %d bytes%s.\n"` with the flags/timestamps suffix of C.
fn packet_log_line(pkt: &AVPacket) -> String {
    let mut tmp = String::new();
    if pkt.flags & 1 != 0 {
        // AV_PKT_FLAG_KEY
        append_limited(&mut tmp, ", key frame");
    }
    if pkt.flags & 2 != 0 {
        // AV_PKT_FLAG_CORRUPT
        append_limited(&mut tmp, ", corrupt");
    }
    if pkt.pts != AV_NOPTS_VALUE {
        append_limited(&mut tmp, &format!(", pts {}", pkt.pts));
    } else {
        append_limited(&mut tmp, ", no pts");
    }
    if pkt.dts != AV_NOPTS_VALUE {
        append_limited(&mut tmp, &format!(", dts {}", pkt.dts));
    } else {
        append_limited(&mut tmp, ", no dts");
    }
    if pkt.duration > 0 {
        append_limited(&mut tmp, &format!(", duration {}", pkt.duration));
    }
    format!("Packet: {} bytes{}.", pkt.size(), tmp)
}

/// `trace_headers` bitstream filter (`libavcodec/bsf/trace_headers.c`).
#[derive(Clone, Debug, Default)]
pub struct TraceHeadersBsf {
    codec_id: i32,
    lines: Vec<String>,
    h264: H264State,
    h265: H265State,
    mpeg2: Mpeg2State,
}

impl TraceHeadersBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Collected log lines: no av_log prefix, no trailing newline.
    #[must_use]
    pub fn log_lines(&self) -> &[String] {
        &self.lines
    }

    /// Takes the collected log lines.
    pub fn take_log_lines(&mut self) -> Vec<String> {
        std::mem::take(&mut self.lines)
    }

    /// `cbs_h264_split_fragment` + `cbs_read_fragment_content`.
    fn h264_read_fragment(&mut self, data: &[u8], header: bool) -> Result<(), i32> {
        self.h264.sei_count = 0;
        if data.is_empty() {
            return Ok(());
        }
        let units = if header && data[0] != 0 {
            // AVCC header.
            self.h264.mp4 = true;
            let mut nal_length_size = 0usize;
            let units = split_avcc_extradata(data, &mut nal_length_size)?;
            self.h264.nal_length_size = nal_length_size;
            units
        } else {
            // Annex B, or later MP4 with already-known parameters.
            h2645_packet_split(data, self.h264.nal_length_size, self.h264.mp4)?
        };

        // ff_h2645_packet_split logs every parsed NAL header at debug level.
        for u in &units {
            self.lines.push(format!(
                "nal_unit_type: {}({}), nal_ref_idc: {}",
                u.type_,
                h264_nal_type_name(u.type_ as i32),
                u.ref_idc
            ));
        }

        for (i, u) in units.iter().enumerate() {
            let (result, mut lines) = self.h264.read_unit(i, u);
            self.lines.append(&mut lines);
            if let Err(err) = result {
                // cbs.c: "Failed to read unit %d (type %u): %s."
                self.lines.push(format!(
                    "Failed to read unit {i} (type {}): {}.",
                    u.type_,
                    rustmpeg_util::error::av_err2str(err)
                ));
                return Err(err);
            }
        }
        Ok(())
    }

    /// `ff_cbs_read_extradata` for HEVC (`header = 1`) / `ff_cbs_read_packet`.
    fn h265_read_fragment(&mut self, data: &[u8], header: bool) -> Result<(), i32> {
        if data.is_empty() {
            return Ok(());
        }
        let units = if header && data[0] != 0 {
            // HVCC header.
            crate::h265_cbs::split_hvcc_extradata(
                data,
                &mut self.h265.mp4,
                &mut self.h265.nal_length_size,
            )?
        } else {
            crate::h265_cbs::hevc_packet_split(data, self.h265.nal_length_size, self.h265.mp4)?
        };

        // ff_h2645_packet_split logs every parsed NAL header at debug level.
        for u in &units {
            self.lines.push(format!(
                "nal_unit_type: {}({}), nuh_layer_id: {}, temporal_id: {}",
                u.type_,
                hevc_nal_type_name(u.type_ as i32),
                u.layer_id,
                u.temporal_id_plus1 - 1
            ));
        }

        for (i, u) in units.iter().enumerate() {
            let (result, mut lines) = self.h265.read_unit(i, u);
            self.lines.append(&mut lines);
            if let Err(err) = result {
                self.lines.push(format!(
                    "Failed to read unit {i} (type {}): {}.",
                    u.type_,
                    rustmpeg_util::error::av_err2str(err)
                ));
                return Err(err);
            }
        }
        Ok(())
    }

    /// `ff_cbs_read_extradata` for MPEG-2 (`header` is ignored by the splitter)
    /// / `ff_cbs_read_packet`.
    fn mpeg2_read_fragment(&mut self, data: &[u8]) -> Result<(), i32> {
        if data.is_empty() {
            return Ok(());
        }
        let units = mpeg2_split_fragment(data)?;
        for (i, u) in units.iter().enumerate() {
            let (result, mut lines) = self.mpeg2.read_unit(i, u);
            self.lines.append(&mut lines);
            if let Err(err) = result {
                self.lines.push(format!(
                    "Failed to read unit {i} (type {}): {}.",
                    u.type_,
                    rustmpeg_util::error::av_err2str(err)
                ));
                return Err(err);
            }
        }
        Ok(())
    }

    /// `ff_cbs_read_extradata` (`header = 1`) / `ff_cbs_read_packet`.
    fn read_fragment(&mut self, data: &[u8], header: bool) -> Result<(), i32> {
        match self.codec_id {
            AV_CODEC_ID_H264 => self.h264_read_fragment(data, header),
            AV_CODEC_ID_HEVC => self.h265_read_fragment(data, header),
            AV_CODEC_ID_MPEG2VIDEO => self.mpeg2_read_fragment(data),
            // The other codecs are accepted but their units are not traced
            // (see the module documentation).
            AV_CODEC_ID_VVC | AV_CODEC_ID_AV1 => Ok(()),
            _ => Err(averror(22)),
        }
    }
}

impl BitstreamFilter for TraceHeadersBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.codec_id = par.codec_id;
        match par.codec_id {
            AV_CODEC_ID_H264
            | AV_CODEC_ID_HEVC
            | AV_CODEC_ID_VVC
            | AV_CODEC_ID_MPEG2VIDEO
            | AV_CODEC_ID_AV1 => {}
            _ => return Err(averror(22)),
        }

        if !par.extradata.is_empty() {
            self.lines.push("Extradata".to_owned());
            self.read_fragment(&par.extradata, true)?;
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        self.lines.push(packet_log_line(packet));

        if crate::get_side_data(packet, crate::AV_PKT_DATA_NEW_EXTRADATA).is_some() {
            self.lines.push("Side data:".to_owned());
            let side = crate::get_side_data(packet, crate::AV_PKT_DATA_NEW_EXTRADATA)
                .unwrap_or_default()
                .to_vec();
            self.read_fragment(&side, true)?;
            self.lines.push("Payload:".to_owned());
        }

        self.read_fragment(packet.data(), false)?;

        // The C filter returns the packet reference unchanged.
        Ok(Some(packet.clone()))
    }

    fn name(&self) -> &'static str {
        "trace_headers"
    }
}

// HEVC (cbs_h265_syntax_template.c, READ side)
// ---------------------------------------------------------------------------

const HEVC_NAL_VPS: u32 = 32;
const HEVC_NAL_SPS: u32 = 33;
const HEVC_NAL_PPS: u32 = 34;
const HEVC_NAL_AUD: u32 = 35;
const HEVC_NAL_FD_NUT: u32 = 38;

const HEVC_MAX_LAYERS: usize = 63;
const HEVC_MAX_SUB_LAYERS: usize = 7;
const HEVC_MAX_LAYER_SETS: usize = 1024;
const HEVC_MAX_DPB_SIZE: usize = 16;
const HEVC_MAX_REFS: usize = HEVC_MAX_DPB_SIZE;
const HEVC_MAX_SHORT_TERM_REF_PIC_SETS: usize = 64;
const HEVC_MAX_LONG_TERM_REF_PICS: usize = 32;
const HEVC_MAX_VPS_COUNT: usize = 16;
const HEVC_MAX_SPS_COUNT: usize = 16;

/// `hevc_nal_type_name` (`libavcodec/h2645_parse.c`).
fn hevc_nal_type_name(nal_type: i32) -> &'static str {
    const NAMES: [&str; 64] = [
        "TRAIL_N",
        "TRAIL_R",
        "TSA_N",
        "TSA_R",
        "STSA_N",
        "STSA_R",
        "RADL_N",
        "RADL_R",
        "RASL_N",
        "RASL_R",
        "RSV_VCL_N10",
        "RSV_VCL_R11",
        "RSV_VCL_N12",
        "RSV_VLC_R13",
        "RSV_VCL_N14",
        "RSV_VCL_R15",
        "BLA_W_LP",
        "BLA_W_RADL",
        "BLA_N_LP",
        "IDR_W_RADL",
        "IDR_N_LP",
        "CRA_NUT",
        "RSV_IRAP_VCL22",
        "RSV_IRAP_VCL23",
        "RSV_VCL24",
        "RSV_VCL25",
        "RSV_VCL26",
        "RSV_VCL27",
        "RSV_VCL28",
        "RSV_VCL29",
        "RSV_VCL30",
        "RSV_VCL31",
        "VPS",
        "SPS",
        "PPS",
        "AUD",
        "EOS_NUT",
        "EOB_NUT",
        "FD_NUT",
        "SEI_PREFIX",
        "SEI_SUFFIX",
        "RSV_NVCL41",
        "RSV_NVCL42",
        "RSV_NVCL43",
        "RSV_NVCL44",
        "RSV_NVCL45",
        "RSV_NVCL46",
        "RSV_NVCL47",
        "UNSPEC48",
        "UNSPEC49",
        "UNSPEC50",
        "UNSPEC51",
        "UNSPEC52",
        "UNSPEC53",
        "UNSPEC54",
        "UNSPEC55",
        "UNSPEC56",
        "UNSPEC57",
        "UNSPEC58",
        "UNSPEC59",
        "UNSPEC60",
        "UNSPEC61",
        "UNSPEC62",
        "UNSPEC63",
    ];
    NAMES[nal_type.clamp(0, 63) as usize]
}

fn h265_nal_unit_header(
    tr: &mut Tr,
    header: &mut crate::h265_cbs::H265RawNalUnitHeader,
    expected_nal_unit_type: i32,
) -> Result<(), i32> {
    tr.fixed(1, "forbidden_zero_bit", 0)?;
    if expected_nal_unit_type >= 0 {
        let v = expected_nal_unit_type as u32;
        header.nal_unit_type = tr.u(6, "nal_unit_type", &[], v, v)? as u8;
    } else {
        header.nal_unit_type = tr.ub(6, "nal_unit_type", &[])? as u8;
    }
    header.nuh_layer_id = tr.u(6, "nuh_layer_id", &[], 0, 62)? as u8;
    header.nuh_temporal_id_plus1 = tr.u(3, "nuh_temporal_id_plus1", &[], 1, 7)? as u8;
    Ok(())
}

fn h265_rbsp_trailing_bits(tr: &mut Tr) -> Result<(), i32> {
    tr.fixed(1, "rbsp_stop_one_bit", 1)?;
    while tr.byte_alignment() != 0 {
        tr.fixed(1, "rbsp_alignment_zero_bit", 0)?;
    }
    Ok(())
}

/// `extension_data()`: the C read side counts the remaining bits, rewinds and
/// traces every bit as `extension_data`.
fn h265_extension_data(tr: &mut Tr) -> Result<(), i32> {
    let start = tr.gb.clone_ctx();
    let mut k = 0usize;
    while tr.more_rbsp_data() {
        tr.gb.skip_bits(1);
        k += 1;
    }
    tr.gb = start;
    for _ in 0..k {
        let _ = tr.ub(1, "extension_data", &[])?;
    }
    Ok(())
}

fn profile_compatible(p: &crate::h265_cbs::H265RawProfileTierLevel, x: usize) -> bool {
    p.general_profile_idc as usize == x || p.general_profile_compatibility_flag[x] != 0
}

fn sub_layer_profile_compatible(
    p: &crate::h265_cbs::H265RawProfileTierLevel,
    i: usize,
    x: usize,
) -> bool {
    p.sub_layer_profile_idc[i] as usize == x || p.sub_layer_profile_compatibility_flag[i][x] != 0
}

fn h265_profile_tier_level(
    tr: &mut Tr,
    p: &mut crate::h265_cbs::H265RawProfileTierLevel,
    profile_present_flag: bool,
    max_num_sub_layers_minus1: u8,
) -> Result<(), i32> {
    if profile_present_flag {
        p.general_profile_space = tr.u(2, "general_profile_space", &[], 0, 0)? as u8;
        p.general_tier_flag = tr.flag("general_tier_flag")?;
        p.general_profile_idc = tr.ub(5, "general_profile_idc", &[])? as u8;

        for j in 0..32 {
            p.general_profile_compatibility_flag[j] = tr.ub(
                1,
                "general_profile_compatibility_flag[j]",
                &subs(&[j as i32]),
            )? as u8;
        }

        p.general_progressive_source_flag = tr.flag("general_progressive_source_flag")?;
        p.general_interlaced_source_flag = tr.flag("general_interlaced_source_flag")?;
        p.general_non_packed_constraint_flag = tr.flag("general_non_packed_constraint_flag")?;
        p.general_frame_only_constraint_flag = tr.flag("general_frame_only_constraint_flag")?;

        if profile_compatible(p, 4)
            || profile_compatible(p, 5)
            || profile_compatible(p, 6)
            || profile_compatible(p, 7)
            || profile_compatible(p, 8)
            || profile_compatible(p, 9)
            || profile_compatible(p, 10)
            || profile_compatible(p, 11)
        {
            p.general_max_12bit_constraint_flag = tr.flag("general_max_12bit_constraint_flag")?;
            p.general_max_10bit_constraint_flag = tr.flag("general_max_10bit_constraint_flag")?;
            p.general_max_8bit_constraint_flag = tr.flag("general_max_8bit_constraint_flag")?;
            p.general_max_422chroma_constraint_flag =
                tr.flag("general_max_422chroma_constraint_flag")?;
            p.general_max_420chroma_constraint_flag =
                tr.flag("general_max_420chroma_constraint_flag")?;
            p.general_max_monochrome_constraint_flag =
                tr.flag("general_max_monochrome_constraint_flag")?;
            p.general_intra_constraint_flag = tr.flag("general_intra_constraint_flag")?;
            p.general_one_picture_only_constraint_flag =
                tr.flag("general_one_picture_only_constraint_flag")?;
            p.general_lower_bit_rate_constraint_flag =
                tr.flag("general_lower_bit_rate_constraint_flag")?;

            if profile_compatible(p, 5)
                || profile_compatible(p, 9)
                || profile_compatible(p, 10)
                || profile_compatible(p, 11)
            {
                p.general_max_14bit_constraint_flag =
                    tr.flag("general_max_14bit_constraint_flag")?;
                tr.fixed(24, "general_reserved_zero_33bits", 0)?;
                tr.fixed(9, "general_reserved_zero_33bits", 0)?;
            } else {
                tr.fixed(24, "general_reserved_zero_34bits", 0)?;
                tr.fixed(10, "general_reserved_zero_34bits", 0)?;
            }
        } else if profile_compatible(p, 2) {
            tr.fixed(7, "general_reserved_zero_7bits", 0)?;
            p.general_one_picture_only_constraint_flag =
                tr.flag("general_one_picture_only_constraint_flag")?;
            tr.fixed(24, "general_reserved_zero_35bits", 0)?;
            tr.fixed(11, "general_reserved_zero_35bits", 0)?;
        } else {
            tr.fixed(24, "general_reserved_zero_43bits", 0)?;
            tr.fixed(19, "general_reserved_zero_43bits", 0)?;
        }

        if profile_compatible(p, 1)
            || profile_compatible(p, 2)
            || profile_compatible(p, 3)
            || profile_compatible(p, 4)
            || profile_compatible(p, 5)
            || profile_compatible(p, 9)
            || profile_compatible(p, 11)
        {
            p.general_inbld_flag = tr.flag("general_inbld_flag")?;
        } else {
            tr.fixed(1, "general_reserved_zero_bit", 0)?;
        }
    }

    p.general_level_idc = tr.ub(8, "general_level_idc", &[])? as u8;

    for i in 0..max_num_sub_layers_minus1 as usize {
        p.sub_layer_profile_present_flag[i] =
            tr.ub(1, "sub_layer_profile_present_flag[i]", &subs(&[i as i32]))? as u8;
        p.sub_layer_level_present_flag[i] =
            tr.ub(1, "sub_layer_level_present_flag[i]", &subs(&[i as i32]))? as u8;
    }

    if max_num_sub_layers_minus1 > 0 {
        for _ in max_num_sub_layers_minus1..8 {
            tr.fixed(2, "reserved_zero_2bits", 0)?;
        }
    }

    for i in 0..max_num_sub_layers_minus1 as usize {
        if p.sub_layer_profile_present_flag[i] != 0 {
            p.sub_layer_profile_space[i] =
                tr.u(2, "sub_layer_profile_space[i]", &subs(&[i as i32]), 0, 0)? as u8;
            p.sub_layer_tier_flag[i] =
                tr.ub(1, "sub_layer_tier_flag[i]", &subs(&[i as i32]))? as u8;
            p.sub_layer_profile_idc[i] =
                tr.ub(5, "sub_layer_profile_idc[i]", &subs(&[i as i32]))? as u8;

            for j in 0..32 {
                p.sub_layer_profile_compatibility_flag[i][j] = tr.ub(
                    1,
                    "sub_layer_profile_compatibility_flag[i][j]",
                    &subs(&[i as i32, j as i32]),
                )? as u8;
            }

            p.sub_layer_progressive_source_flag[i] = tr.ub(
                1,
                "sub_layer_progressive_source_flag[i]",
                &subs(&[i as i32]),
            )? as u8;
            p.sub_layer_interlaced_source_flag[i] =
                tr.ub(1, "sub_layer_interlaced_source_flag[i]", &subs(&[i as i32]))? as u8;
            p.sub_layer_non_packed_constraint_flag[i] = tr.ub(
                1,
                "sub_layer_non_packed_constraint_flag[i]",
                &subs(&[i as i32]),
            )? as u8;
            p.sub_layer_frame_only_constraint_flag[i] = tr.ub(
                1,
                "sub_layer_frame_only_constraint_flag[i]",
                &subs(&[i as i32]),
            )? as u8;

            if sub_layer_profile_compatible(p, i, 4)
                || sub_layer_profile_compatible(p, i, 5)
                || sub_layer_profile_compatible(p, i, 6)
                || sub_layer_profile_compatible(p, i, 7)
                || sub_layer_profile_compatible(p, i, 8)
                || sub_layer_profile_compatible(p, i, 9)
                || sub_layer_profile_compatible(p, i, 10)
                || sub_layer_profile_compatible(p, i, 11)
            {
                p.sub_layer_max_12bit_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_max_12bit_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                p.sub_layer_max_10bit_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_max_10bit_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                p.sub_layer_max_8bit_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_max_8bit_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                p.sub_layer_max_422chroma_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_max_422chroma_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                p.sub_layer_max_420chroma_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_max_420chroma_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                p.sub_layer_max_monochrome_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_max_monochrome_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                p.sub_layer_intra_constraint_flag[i] =
                    tr.ub(1, "sub_layer_intra_constraint_flag[i]", &subs(&[i as i32]))? as u8;
                p.sub_layer_one_picture_only_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_one_picture_only_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                p.sub_layer_lower_bit_rate_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_lower_bit_rate_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;

                if sub_layer_profile_compatible(p, i, 5)
                    || sub_layer_profile_compatible(p, i, 9)
                    || sub_layer_profile_compatible(p, i, 10)
                    || sub_layer_profile_compatible(p, i, 11)
                {
                    p.sub_layer_max_14bit_constraint_flag[i] = tr.ub(
                        1,
                        "sub_layer_max_14bit_constraint_flag[i]",
                        &subs(&[i as i32]),
                    )? as u8;
                    tr.fixed(24, "sub_layer_reserved_zero_33bits", 0)?;
                    tr.fixed(9, "sub_layer_reserved_zero_33bits", 0)?;
                } else {
                    tr.fixed(24, "sub_layer_reserved_zero_34bits", 0)?;
                    tr.fixed(10, "sub_layer_reserved_zero_34bits", 0)?;
                }
            } else if sub_layer_profile_compatible(p, i, 2) {
                tr.fixed(7, "sub_layer_reserved_zero_7bits", 0)?;
                p.sub_layer_one_picture_only_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_one_picture_only_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                tr.fixed(24, "sub_layer_reserved_zero_43bits", 0)?;
                tr.fixed(11, "sub_layer_reserved_zero_43bits", 0)?;
            } else {
                tr.fixed(24, "sub_layer_reserved_zero_43bits", 0)?;
                tr.fixed(19, "sub_layer_reserved_zero_43bits", 0)?;
            }

            if sub_layer_profile_compatible(p, i, 1)
                || sub_layer_profile_compatible(p, i, 2)
                || sub_layer_profile_compatible(p, i, 3)
                || sub_layer_profile_compatible(p, i, 4)
                || sub_layer_profile_compatible(p, i, 5)
                || sub_layer_profile_compatible(p, i, 9)
                || sub_layer_profile_compatible(p, i, 11)
            {
                p.sub_layer_inbld_flag[i] =
                    tr.ub(1, "sub_layer_inbld_flag[i]", &subs(&[i as i32]))? as u8;
            } else {
                tr.fixed(1, "sub_layer_reserved_zero_bit", 0)?;
            }
        }
        if p.sub_layer_level_present_flag[i] != 0 {
            p.sub_layer_level_idc[i] =
                tr.ub(8, "sub_layer_level_idc[i]", &subs(&[i as i32]))? as u8;
        }
    }

    Ok(())
}

fn h265_sub_layer_hrd_parameters(
    tr: &mut Tr,
    hrd: &mut crate::h265_cbs::H265RawHrdParameters,
    nal: bool,
    sub_layer_id: usize,
) -> Result<(), i32> {
    let cpb_cnt_minus1 = hrd.cpb_cnt_minus1[sub_layer_id];
    for i in 0..=cpb_cnt_minus1 as usize {
        let _ = tr.ue(
            "bit_rate_value_minus1[i]",
            &subs(&[i as i32]),
            0,
            u32::MAX - 1,
        )?;
        let _ = tr.ue(
            "cpb_size_value_minus1[i]",
            &subs(&[i as i32]),
            0,
            u32::MAX - 1,
        )?;
        if hrd.sub_pic_hrd_params_present_flag != 0 {
            let _ = tr.ue(
                "cpb_size_du_value_minus1[i]",
                &subs(&[i as i32]),
                0,
                u32::MAX - 1,
            )?;
            let _ = tr.ue(
                "bit_rate_du_value_minus1[i]",
                &subs(&[i as i32]),
                0,
                u32::MAX - 1,
            )?;
        }
        let cbr = tr.ub(1, "cbr_flag[i]", &subs(&[i as i32]))? as u8;
        if nal {
            hrd.nal_sub_layer_hrd_parameters[sub_layer_id].cbr_flag[i] = cbr;
        } else {
            hrd.vcl_sub_layer_hrd_parameters[sub_layer_id].cbr_flag[i] = cbr;
        }
    }
    Ok(())
}

fn h265_hrd_parameters(
    tr: &mut Tr,
    hrd: &mut crate::h265_cbs::H265RawHrdParameters,
    common_inf_present_flag: bool,
    max_num_sub_layers_minus1: u8,
) -> Result<(), i32> {
    if common_inf_present_flag {
        hrd.nal_hrd_parameters_present_flag = tr.flag("nal_hrd_parameters_present_flag")?;
        hrd.vcl_hrd_parameters_present_flag = tr.flag("vcl_hrd_parameters_present_flag")?;

        if hrd.nal_hrd_parameters_present_flag != 0 || hrd.vcl_hrd_parameters_present_flag != 0 {
            hrd.sub_pic_hrd_params_present_flag = tr.flag("sub_pic_hrd_params_present_flag")?;
            if hrd.sub_pic_hrd_params_present_flag != 0 {
                hrd.tick_divisor_minus2 = tr.ub(8, "tick_divisor_minus2", &[])? as u8;
                hrd.du_cpb_removal_delay_increment_length_minus1 =
                    tr.ub(5, "du_cpb_removal_delay_increment_length_minus1", &[])? as u8;
                hrd.sub_pic_cpb_params_in_pic_timing_sei_flag =
                    tr.flag("sub_pic_cpb_params_in_pic_timing_sei_flag")?;
                hrd.dpb_output_delay_du_length_minus1 =
                    tr.ub(5, "dpb_output_delay_du_length_minus1", &[])? as u8;
            }

            hrd.bit_rate_scale = tr.ub(4, "bit_rate_scale", &[])? as u8;
            hrd.cpb_size_scale = tr.ub(4, "cpb_size_scale", &[])? as u8;
            if hrd.sub_pic_hrd_params_present_flag != 0 {
                hrd.cpb_size_du_scale = tr.ub(4, "cpb_size_du_scale", &[])? as u8;
            }

            hrd.initial_cpb_removal_delay_length_minus1 =
                tr.ub(5, "initial_cpb_removal_delay_length_minus1", &[])? as u8;
            hrd.au_cpb_removal_delay_length_minus1 =
                tr.ub(5, "au_cpb_removal_delay_length_minus1", &[])? as u8;
            hrd.dpb_output_delay_length_minus1 =
                tr.ub(5, "dpb_output_delay_length_minus1", &[])? as u8;
        }
    }

    for i in 0..=max_num_sub_layers_minus1 as usize {
        hrd.fixed_pic_rate_general_flag[i] =
            tr.ub(1, "fixed_pic_rate_general_flag[i]", &subs(&[i as i32]))? as u8;

        if hrd.fixed_pic_rate_general_flag[i] == 0 {
            hrd.fixed_pic_rate_within_cvs_flag[i] =
                tr.ub(1, "fixed_pic_rate_within_cvs_flag[i]", &subs(&[i as i32]))? as u8;
        } else {
            hrd.fixed_pic_rate_within_cvs_flag[i] = 1;
        }

        if hrd.fixed_pic_rate_within_cvs_flag[i] != 0 {
            hrd.elemental_duration_in_tc_minus1[i] = tr.ue(
                "elemental_duration_in_tc_minus1[i]",
                &subs(&[i as i32]),
                0,
                2047,
            )? as u16;
            hrd.low_delay_hrd_flag[i] = 0;
        } else {
            hrd.low_delay_hrd_flag[i] =
                tr.ub(1, "low_delay_hrd_flag[i]", &subs(&[i as i32]))? as u8;
        }

        if hrd.low_delay_hrd_flag[i] == 0 {
            hrd.cpb_cnt_minus1[i] = tr.ue("cpb_cnt_minus1[i]", &subs(&[i as i32]), 0, 31)? as u8;
        } else {
            hrd.cpb_cnt_minus1[i] = 0;
        }

        if hrd.nal_hrd_parameters_present_flag != 0 {
            h265_sub_layer_hrd_parameters(tr, hrd, false, i)?;
        }
        if hrd.vcl_hrd_parameters_present_flag != 0 {
            h265_sub_layer_hrd_parameters(tr, hrd, true, i)?;
        }
    }

    Ok(())
}

fn h265_vui_parameters(
    tr: &mut Tr,
    vui: &mut crate::h265_cbs::H265RawVui,
    sps_max_sub_layers_minus1: u8,
) -> Result<(), i32> {
    vui.aspect_ratio_info_present_flag = tr.flag("aspect_ratio_info_present_flag")?;
    if vui.aspect_ratio_info_present_flag != 0 {
        vui.aspect_ratio_idc = tr.ub(8, "aspect_ratio_idc", &[])? as u8;
        if vui.aspect_ratio_idc == 255 {
            vui.sar_width = tr.ub(16, "sar_width", &[])? as u16;
            vui.sar_height = tr.ub(16, "sar_height", &[])? as u16;
        }
    }

    vui.overscan_info_present_flag = tr.flag("overscan_info_present_flag")?;
    if vui.overscan_info_present_flag != 0 {
        vui.overscan_appropriate_flag = tr.flag("overscan_appropriate_flag")?;
    }

    vui.video_signal_type_present_flag = tr.flag("video_signal_type_present_flag")?;
    if vui.video_signal_type_present_flag != 0 {
        vui.video_format = tr.ub(3, "video_format", &[])? as u8;
        vui.video_full_range_flag = tr.flag("video_full_range_flag")?;
        vui.colour_description_present_flag = tr.flag("colour_description_present_flag")?;
        if vui.colour_description_present_flag != 0 {
            vui.colour_primaries = tr.ub(8, "colour_primaries", &[])? as u8;
            vui.transfer_characteristics = tr.ub(8, "transfer_characteristics", &[])? as u8;
            vui.matrix_coefficients = tr.ub(8, "matrix_coefficients", &[])? as u8;
        }
    }

    vui.chroma_loc_info_present_flag = tr.flag("chroma_loc_info_present_flag")?;
    if vui.chroma_loc_info_present_flag != 0 {
        vui.chroma_sample_loc_type_top_field =
            tr.ue("chroma_sample_loc_type_top_field", &[], 0, 5)? as u8;
        vui.chroma_sample_loc_type_bottom_field =
            tr.ue("chroma_sample_loc_type_bottom_field", &[], 0, 5)? as u8;
    }

    vui.neutral_chroma_indication_flag = tr.flag("neutral_chroma_indication_flag")?;
    vui.field_seq_flag = tr.flag("field_seq_flag")?;
    vui.frame_field_info_present_flag = tr.flag("frame_field_info_present_flag")?;

    vui.default_display_window_flag = tr.flag("default_display_window_flag")?;
    if vui.default_display_window_flag != 0 {
        let _ = tr.ue("def_disp_win_left_offset", &[], 0, 16384)?;
        let _ = tr.ue("def_disp_win_right_offset", &[], 0, 16384)?;
        let _ = tr.ue("def_disp_win_top_offset", &[], 0, 16384)?;
        let _ = tr.ue("def_disp_win_bottom_offset", &[], 0, 16384)?;
    }

    vui.vui_timing_info_present_flag = tr.flag("vui_timing_info_present_flag")?;
    if vui.vui_timing_info_present_flag != 0 {
        let _ = tr.u(32, "vui_num_units_in_tick", &[], 1, u32::MAX)?;
        let _ = tr.u(32, "vui_time_scale", &[], 1, u32::MAX)?;
        vui.vui_poc_proportional_to_timing_flag = tr.flag("vui_poc_proportional_to_timing_flag")?;
        if vui.vui_poc_proportional_to_timing_flag != 0 {
            let _ = tr.ue("vui_num_ticks_poc_diff_one_minus1", &[], 0, u32::MAX - 1)?;
        }

        vui.vui_hrd_parameters_present_flag = tr.flag("vui_hrd_parameters_present_flag")?;
        if vui.vui_hrd_parameters_present_flag != 0 {
            h265_hrd_parameters(tr, &mut vui.hrd_parameters, true, sps_max_sub_layers_minus1)?;
        }
    }

    vui.bitstream_restriction_flag = tr.flag("bitstream_restriction_flag")?;
    if vui.bitstream_restriction_flag != 0 {
        vui.tiles_fixed_structure_flag = tr.flag("tiles_fixed_structure_flag")?;
        vui.motion_vectors_over_pic_boundaries_flag =
            tr.flag("motion_vectors_over_pic_boundaries_flag")?;
        vui.restricted_ref_pic_lists_flag = tr.flag("restricted_ref_pic_lists_flag")?;
        let _ = tr.ue("min_spatial_segmentation_idc", &[], 0, 4095)?;
        let _ = tr.ue("max_bytes_per_pic_denom", &[], 0, 16)?;
        let _ = tr.ue("max_bits_per_min_cu_denom", &[], 0, 16)?;
        let _ = tr.ue("log2_max_mv_length_horizontal", &[], 0, 16)?;
        let _ = tr.ue("log2_max_mv_length_vertical", &[], 0, 16)?;
    }

    Ok(())
}

/// Delta-step form of one short-term reference picture set
/// (mirrors `H265RawSTRefPicSet`, as reconstructed by `st_ref_pic_set()`).
#[derive(Clone, Debug, Default)]
struct StRps {
    num_negative_pics: u8,
    num_positive_pics: u8,
    delta_poc_s0_minus1: [u16; HEVC_MAX_REFS],
    delta_poc_s1_minus1: [u16; HEVC_MAX_REFS],
}

fn h265_st_ref_pic_set(
    tr: &mut Tr,
    sets: &mut [StRps],
    st_rps_idx: usize,
    num_short_term_ref_pic_sets: usize,
) -> Result<(), i32> {
    let mut cur = StRps::default();

    let inter_ref_pic_set_prediction_flag = if st_rps_idx != 0 {
        tr.flag("inter_ref_pic_set_prediction_flag")?
    } else {
        0
    };

    if inter_ref_pic_set_prediction_flag != 0 {
        let delta_idx_minus1 = if st_rps_idx == num_short_term_ref_pic_sets {
            tr.ue("delta_idx_minus1", &[], 0, (st_rps_idx - 1) as u32)?
        } else {
            0
        };

        let ref_rps_idx = st_rps_idx - (delta_idx_minus1 as usize + 1);
        let ref_set = sets[ref_rps_idx].clone();
        let num_delta_pocs =
            ref_set.num_negative_pics as usize + ref_set.num_positive_pics as usize;

        let delta_rps_sign = tr.flag("delta_rps_sign")?;
        let abs_delta_rps_minus1 = tr.ue("abs_delta_rps_minus1", &[], 0, i16::MAX as u32)?;
        let delta_rps = (1 - 2 * i32::from(delta_rps_sign)) * (abs_delta_rps_minus1 as i32 + 1);

        let mut used_by_curr_pic_flag = [0u8; 64];
        let mut use_delta_flag = [0u8; 64];
        let mut num_ref_pics = 0;
        for j in 0..=num_delta_pocs {
            used_by_curr_pic_flag[j] =
                tr.ub(1, "used_by_curr_pic_flag[j]", &subs(&[j as i32]))? as u8;
            if used_by_curr_pic_flag[j] == 0 {
                use_delta_flag[j] = tr.ub(1, "use_delta_flag[j]", &subs(&[j as i32]))? as u8;
            } else {
                use_delta_flag[j] = 1;
            }
            if use_delta_flag[j] != 0 {
                num_ref_pics += 1;
            }
        }
        if num_ref_pics >= HEVC_MAX_DPB_SIZE {
            tr.lines.push(format!(
                "Invalid stream: short-term ref pic set {st_rps_idx} contains too many pictures."
            ));
            return Err(AVERROR_INVALIDDATA);
        }

        let mut ref_delta_poc_s0 = [0i32; HEVC_MAX_REFS];
        let mut ref_delta_poc_s1 = [0i32; HEVC_MAX_REFS];
        let mut d_poc = 0i32;
        for i in 0..ref_set.num_negative_pics as usize {
            d_poc -= i32::from(ref_set.delta_poc_s0_minus1[i]) + 1;
            ref_delta_poc_s0[i] = d_poc;
        }
        d_poc = 0;
        for i in 0..ref_set.num_positive_pics as usize {
            d_poc += i32::from(ref_set.delta_poc_s1_minus1[i]) + 1;
            ref_delta_poc_s1[i] = d_poc;
        }

        let mut delta_poc_s0 = [0i32; 64];
        let mut delta_poc_s1 = [0i32; 64];

        let mut i = 0usize;
        for j in (0..ref_set.num_positive_pics as usize).rev() {
            d_poc = ref_delta_poc_s1[j] + delta_rps;
            if d_poc < 0 && use_delta_flag[ref_set.num_negative_pics as usize + j] != 0 {
                delta_poc_s0[i] = d_poc;
                i += 1;
            }
        }
        if delta_rps < 0 && use_delta_flag[num_delta_pocs] != 0 {
            delta_poc_s0[i] = delta_rps;
            i += 1;
        }
        for j in 0..ref_set.num_negative_pics as usize {
            d_poc = ref_delta_poc_s0[j] + delta_rps;
            if d_poc < 0 && use_delta_flag[j] != 0 {
                delta_poc_s0[i] = d_poc;
                i += 1;
            }
        }

        if i > HEVC_MAX_REFS {
            return Err(AVERROR_INVALIDDATA);
        }
        cur.num_negative_pics = i as u8;
        for i in 0..cur.num_negative_pics as usize {
            cur.delta_poc_s0_minus1[i] =
                (-(delta_poc_s0[i] - (if i == 0 { 0 } else { delta_poc_s0[i - 1] })) - 1) as u16;
        }

        i = 0;
        for j in (0..ref_set.num_negative_pics as usize).rev() {
            d_poc = ref_delta_poc_s0[j] + delta_rps;
            if d_poc > 0 && use_delta_flag[j] != 0 {
                delta_poc_s1[i] = d_poc;
                i += 1;
            }
        }
        if delta_rps > 0 && use_delta_flag[num_delta_pocs] != 0 {
            delta_poc_s1[i] = delta_rps;
            i += 1;
        }
        for j in 0..ref_set.num_positive_pics as usize {
            d_poc = ref_delta_poc_s1[j] + delta_rps;
            if d_poc > 0 && use_delta_flag[ref_set.num_negative_pics as usize + j] != 0 {
                delta_poc_s1[i] = d_poc;
                i += 1;
            }
        }

        if i > HEVC_MAX_REFS {
            return Err(AVERROR_INVALIDDATA);
        }
        cur.num_positive_pics = i as u8;
        for i in 0..cur.num_positive_pics as usize {
            cur.delta_poc_s1_minus1[i] =
                (delta_poc_s1[i] - (if i == 0 { 0 } else { delta_poc_s1[i - 1] }) - 1) as u16;
        }
    } else {
        cur.num_negative_pics = tr.ue("num_negative_pics", &[], 0, 15)? as u8;
        cur.num_positive_pics = tr.ue(
            "num_positive_pics",
            &[],
            0,
            15 - u32::from(cur.num_negative_pics),
        )? as u8;

        for i in 0..cur.num_negative_pics as usize {
            cur.delta_poc_s0_minus1[i] = tr.ue(
                "delta_poc_s0_minus1[i]",
                &subs(&[i as i32]),
                0,
                i16::MAX as u32,
            )? as u16;
            let _ = tr.ub(1, "used_by_curr_pic_s0_flag[i]", &subs(&[i as i32]))?;
        }
        for i in 0..cur.num_positive_pics as usize {
            cur.delta_poc_s1_minus1[i] = tr.ue(
                "delta_poc_s1_minus1[i]",
                &subs(&[i as i32]),
                0,
                i16::MAX as u32,
            )? as u16;
            let _ = tr.ub(1, "used_by_curr_pic_s1_flag[i]", &subs(&[i as i32]))?;
        }
    }

    sets[st_rps_idx] = cur;
    Ok(())
}

fn h265_scaling_list_data(tr: &mut Tr) -> Result<(), i32> {
    for size_id in 0..4i32 {
        let mut matrix_id = 0i32;
        while matrix_id < 6 {
            let pred_mode = tr.ub(
                1,
                "scaling_list_pred_mode_flag[sizeId][matrixId]",
                &subs(&[size_id, matrix_id]),
            )?;
            if pred_mode == 0 {
                let _ = tr.ue(
                    "scaling_list_pred_matrix_id_delta[sizeId][matrixId]",
                    &subs(&[size_id, matrix_id]),
                    0,
                    if size_id == 3 {
                        (matrix_id / 3) as u32
                    } else {
                        matrix_id as u32
                    },
                )?;
            } else {
                let n = 64.min(1i32 << (4 + (size_id << 1)));
                if size_id > 1 {
                    let _ = tr.se(
                        "scaling_list_dc_coef_minus8[sizeId-2][matrixId]",
                        &subs(&[size_id - 2, matrix_id]),
                        -7,
                        247,
                    )?;
                }
                for i in 0..n {
                    let _ = tr.se(
                        "scaling_list_delta_coeff[sizeId][matrixId][i]",
                        &subs(&[size_id, matrix_id, i]),
                        -128,
                        127,
                    )?;
                }
            }
            matrix_id += if size_id == 3 { 3 } else { 1 };
        }
    }
    Ok(())
}

fn h265_sps_range_extension(tr: &mut Tr) -> Result<(), i32> {
    let _ = tr.flag("transform_skip_rotation_enabled_flag")?;
    let _ = tr.flag("transform_skip_context_enabled_flag")?;
    let _ = tr.flag("implicit_rdpcm_enabled_flag")?;
    let _ = tr.flag("explicit_rdpcm_enabled_flag")?;
    let _ = tr.flag("extended_precision_processing_flag")?;
    let _ = tr.flag("intra_smoothing_disabled_flag")?;
    let _ = tr.flag("high_precision_offsets_enabled_flag")?;
    let _ = tr.flag("persistent_rice_adaptation_enabled_flag")?;
    let _ = tr.flag("cabac_bypass_alignment_enabled_flag")?;
    Ok(())
}

fn h265_sps_scc_extension(
    tr: &mut Tr,
    chroma_format_idc: u8,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
) -> Result<(), i32> {
    let _ = tr.flag("sps_curr_pic_ref_enabled_flag")?;

    let palette_mode_enabled_flag = tr.flag("palette_mode_enabled_flag")?;
    if palette_mode_enabled_flag != 0 {
        let _ = tr.ue("palette_max_size", &[], 0, 64)?;
        let _ = tr.ue("delta_palette_max_predictor_size", &[], 0, 128)?;

        let sps_palette_predictor_initializer_present_flag =
            tr.flag("sps_palette_predictor_initializer_present_flag")?;
        if sps_palette_predictor_initializer_present_flag != 0 {
            let sps_num_palette_predictor_initializer_minus1 =
                tr.ue("sps_num_palette_predictor_initializer_minus1", &[], 0, 127)?;
            for comp in 0..(if chroma_format_idc != 0 { 3 } else { 1 }) {
                let bit_depth = if comp == 0 {
                    i32::from(bit_depth_luma_minus8) + 8
                } else {
                    i32::from(bit_depth_chroma_minus8) + 8
                };
                for i in 0..=sps_num_palette_predictor_initializer_minus1 {
                    let _ = tr.ub(
                        bit_depth,
                        "sps_palette_predictor_initializers[comp][i]",
                        &subs(&[comp, i as i32]),
                    )?;
                }
            }
        }
    }

    let _ = tr.u(2, "motion_vector_resolution_control_idc", &[], 0, 2)?;
    let _ = tr.flag("intra_boundary_filtering_disable_flag")?;
    Ok(())
}

fn h265_sps_multilayer_extension(tr: &mut Tr) -> Result<(), i32> {
    let _ = tr.flag("inter_view_mv_vert_constraint_flag")?;
    Ok(())
}

fn h265_sps(tr: &mut Tr, st: &mut H265State) -> Result<(), i32> {
    let mut s = crate::h265_cbs::H265RawSps::default();

    tr.header("Sequence Parameter Set");

    h265_nal_unit_header(tr, &mut s.nal_unit_header, HEVC_NAL_SPS as i32)?;

    s.sps_video_parameter_set_id = tr.ub(4, "sps_video_parameter_set_id", &[])? as u8;
    let Some(vps) = st.vps[s.sps_video_parameter_set_id as usize]
        .as_deref()
        .cloned()
    else {
        tr.lines.push(format!(
            "VPS id {} not available.",
            s.sps_video_parameter_set_id
        ));
        return Err(AVERROR_INVALIDDATA);
    };
    st.active_vps = Some(s.sps_video_parameter_set_id as usize);

    if s.nal_unit_header.nuh_layer_id == 0 {
        s.sps_max_sub_layers_minus1 = tr.u(
            3,
            "sps_max_sub_layers_minus1",
            &[],
            0,
            u32::from(vps.vps_max_sub_layers_minus1),
        )? as u8;
    } else {
        s.sps_ext_or_max_sub_layers_minus1 = tr.u(
            3,
            "sps_ext_or_max_sub_layers_minus1",
            &[],
            0,
            HEVC_MAX_SUB_LAYERS as u32,
        )? as u8;
        s.sps_max_sub_layers_minus1 =
            if s.sps_ext_or_max_sub_layers_minus1 as usize == HEVC_MAX_SUB_LAYERS {
                vps.vps_max_sub_layers_minus1
            } else {
                s.sps_ext_or_max_sub_layers_minus1
            };
    }
    let multi_layer_ext_sps_flag = s.nal_unit_header.nuh_layer_id != 0
        && s.sps_ext_or_max_sub_layers_minus1 as usize == HEVC_MAX_SUB_LAYERS;
    if !multi_layer_ext_sps_flag {
        s.sps_temporal_id_nesting_flag = tr.flag("sps_temporal_id_nesting_flag")?;

        if vps.vps_temporal_id_nesting_flag != 0 && s.sps_temporal_id_nesting_flag == 0 {
            tr.lines.push(
                "Invalid stream: sps_temporal_id_nesting_flag must be 1 if vps_temporal_id_nesting_flag is 1."
                    .to_owned(),
            );
            return Err(AVERROR_INVALIDDATA);
        }
        if s.sps_max_sub_layers_minus1 == 0 && s.sps_temporal_id_nesting_flag != 1 {
            tr.lines.push(
                "Invalid stream: sps_temporal_id_nesting_flag must be 1 if sps_max_sub_layers_minus1 is 0."
                    .to_owned(),
            );
            return Err(AVERROR_INVALIDDATA);
        }

        h265_profile_tier_level(
            tr,
            &mut s.profile_tier_level,
            true,
            s.sps_max_sub_layers_minus1,
        )?;
    }

    s.sps_seq_parameter_set_id = tr.ue("sps_seq_parameter_set_id", &[], 0, 15)? as u8;

    if multi_layer_ext_sps_flag {
        s.update_rep_format_flag = tr.flag("update_rep_format_flag")?;
        if s.update_rep_format_flag != 0 {
            s.sps_rep_format_idx = tr.ub(8, "sps_rep_format_idx", &[])? as u8;
        }
    } else {
        s.chroma_format_idc = tr.ue("chroma_format_idc", &[], 0, 3)? as u8;
        if s.chroma_format_idc == 3 {
            s.separate_colour_plane_flag = tr.flag("separate_colour_plane_flag")?;
        }

        s.pic_width_in_luma_samples =
            tr.ue("pic_width_in_luma_samples", &[], 1, HEVC_MAX_WIDTH)? as u16;
        s.pic_height_in_luma_samples =
            tr.ue("pic_height_in_luma_samples", &[], 1, HEVC_MAX_HEIGHT)? as u16;

        s.conformance_window_flag = tr.flag("conformance_window_flag")?;
        if s.conformance_window_flag != 0 {
            let width = u32::from(s.pic_width_in_luma_samples);
            let height = u32::from(s.pic_height_in_luma_samples);
            s.conf_win_left_offset = tr.ue("conf_win_left_offset", &[], 0, width)? as u16;
            s.conf_win_right_offset = tr.ue("conf_win_right_offset", &[], 0, width)? as u16;
            s.conf_win_top_offset = tr.ue("conf_win_top_offset", &[], 0, height)? as u16;
            s.conf_win_bottom_offset = tr.ue("conf_win_bottom_offset", &[], 0, height)? as u16;
        }

        s.bit_depth_luma_minus8 = tr.ue("bit_depth_luma_minus8", &[], 0, 8)? as u8;
        s.bit_depth_chroma_minus8 = tr.ue("bit_depth_chroma_minus8", &[], 0, 8)? as u8;
    }

    s.log2_max_pic_order_cnt_lsb_minus4 =
        tr.ue("log2_max_pic_order_cnt_lsb_minus4", &[], 0, 12)? as u8;

    if !multi_layer_ext_sps_flag {
        s.sps_sub_layer_ordering_info_present_flag =
            tr.flag("sps_sub_layer_ordering_info_present_flag")?;
        let start = if s.sps_sub_layer_ordering_info_present_flag != 0 {
            0
        } else {
            s.sps_max_sub_layers_minus1 as usize
        };
        for i in start..=s.sps_max_sub_layers_minus1 as usize {
            s.sps_max_dec_pic_buffering_minus1[i] = tr.ue(
                "sps_max_dec_pic_buffering_minus1[i]",
                &subs(&[i as i32]),
                0,
                HEVC_MAX_DPB_SIZE as u32 - 1,
            )? as u8;
            s.sps_max_num_reorder_pics[i] = tr.ue(
                "sps_max_num_reorder_pics[i]",
                &subs(&[i as i32]),
                0,
                u32::from(s.sps_max_dec_pic_buffering_minus1[i]),
            )? as u8;
            s.sps_max_latency_increase_plus1[i] = tr.ue(
                "sps_max_latency_increase_plus1[i]",
                &subs(&[i as i32]),
                0,
                u32::MAX - 1,
            )?;
        }
    }

    s.log2_min_luma_coding_block_size_minus3 =
        tr.ue("log2_min_luma_coding_block_size_minus3", &[], 0, 3)? as u8;
    let min_cb_log2_size_y = i32::from(s.log2_min_luma_coding_block_size_minus3) + 3;

    s.log2_diff_max_min_luma_coding_block_size =
        tr.ue("log2_diff_max_min_luma_coding_block_size", &[], 0, 3)? as u8;
    let ctb_log2_size_y =
        min_cb_log2_size_y + i32::from(s.log2_diff_max_min_luma_coding_block_size);

    let min_cb_size_y = 1i32 << min_cb_log2_size_y;
    if i32::from(s.pic_width_in_luma_samples) % min_cb_size_y != 0
        || i32::from(s.pic_height_in_luma_samples) % min_cb_size_y != 0
    {
        tr.lines.push(format!(
            "Invalid dimensions: {}x{} not divisible by MinCbSizeY = {}.",
            s.pic_width_in_luma_samples, s.pic_height_in_luma_samples, min_cb_size_y
        ));
        return Err(AVERROR_INVALIDDATA);
    }

    s.log2_min_luma_transform_block_size_minus2 = tr.ue(
        "log2_min_luma_transform_block_size_minus2",
        &[],
        0,
        (min_cb_log2_size_y - 3) as u32,
    )? as u8;
    let min_tb_log2_size_y = i32::from(s.log2_min_luma_transform_block_size_minus2) + 2;

    s.log2_diff_max_min_luma_transform_block_size = tr.ue(
        "log2_diff_max_min_luma_transform_block_size",
        &[],
        0,
        (ctb_log2_size_y.min(5) - min_tb_log2_size_y) as u32,
    )? as u8;

    s.max_transform_hierarchy_depth_inter = tr.ue(
        "max_transform_hierarchy_depth_inter",
        &[],
        0,
        (ctb_log2_size_y - min_tb_log2_size_y) as u32,
    )? as u8;
    s.max_transform_hierarchy_depth_intra = tr.ue(
        "max_transform_hierarchy_depth_intra",
        &[],
        0,
        (ctb_log2_size_y - min_tb_log2_size_y) as u32,
    )? as u8;

    s.scaling_list_enabled_flag = tr.flag("scaling_list_enabled_flag")?;
    if s.scaling_list_enabled_flag != 0 {
        if multi_layer_ext_sps_flag {
            s.sps_infer_scaling_list_flag = tr.flag("sps_infer_scaling_list_flag")?;
        }
        if s.sps_infer_scaling_list_flag != 0 {
            s.sps_scaling_list_ref_layer_id = tr.ub(6, "sps_scaling_list_ref_layer_id", &[])? as u8;
        } else {
            s.sps_scaling_list_data_present_flag = tr.flag("sps_scaling_list_data_present_flag")?;
            if s.sps_scaling_list_data_present_flag != 0 {
                h265_scaling_list_data(tr)?;
            }
        }
    }

    s.amp_enabled_flag = tr.flag("amp_enabled_flag")?;
    s.sample_adaptive_offset_enabled_flag = tr.flag("sample_adaptive_offset_enabled_flag")?;

    s.pcm_enabled_flag = tr.flag("pcm_enabled_flag")?;
    if s.pcm_enabled_flag != 0 {
        s.pcm_sample_bit_depth_luma_minus1 = tr.u(
            4,
            "pcm_sample_bit_depth_luma_minus1",
            &[],
            0,
            u32::from(s.bit_depth_luma_minus8) + 8 - 1,
        )? as u8;
        s.pcm_sample_bit_depth_chroma_minus1 = tr.u(
            4,
            "pcm_sample_bit_depth_chroma_minus1",
            &[],
            0,
            u32::from(s.bit_depth_chroma_minus8) + 8 - 1,
        )? as u8;

        s.log2_min_pcm_luma_coding_block_size_minus3 = tr.ue(
            "log2_min_pcm_luma_coding_block_size_minus3",
            &[],
            (min_cb_log2_size_y.min(5) - 3) as u32,
            (ctb_log2_size_y.min(5) - 3) as u32,
        )? as u8;

        s.log2_diff_max_min_pcm_luma_coding_block_size = tr.ue(
            "log2_diff_max_min_pcm_luma_coding_block_size",
            &[],
            0,
            (ctb_log2_size_y.min(5) - (i32::from(s.log2_min_pcm_luma_coding_block_size_minus3) + 3))
                as u32,
        )? as u8;

        s.pcm_loop_filter_disabled_flag = tr.flag("pcm_loop_filter_disabled_flag")?;
    }

    s.num_short_term_ref_pic_sets = tr.ue(
        "num_short_term_ref_pic_sets",
        &[],
        0,
        HEVC_MAX_SHORT_TERM_REF_PIC_SETS as u32,
    )? as u8;
    let mut sets: Vec<StRps> = vec![StRps::default(); s.num_short_term_ref_pic_sets as usize];
    for i in 0..s.num_short_term_ref_pic_sets as usize {
        h265_st_ref_pic_set(tr, &mut sets, i, s.num_short_term_ref_pic_sets as usize)?;
    }

    s.long_term_ref_pics_present_flag = tr.flag("long_term_ref_pics_present_flag")?;
    if s.long_term_ref_pics_present_flag != 0 {
        s.num_long_term_ref_pics_sps = tr.ue(
            "num_long_term_ref_pics_sps",
            &[],
            0,
            HEVC_MAX_LONG_TERM_REF_PICS as u32,
        )? as u8;
        for i in 0..s.num_long_term_ref_pics_sps as usize {
            s.lt_ref_pic_poc_lsb_sps[i] = tr.ub(
                i32::from(s.log2_max_pic_order_cnt_lsb_minus4) + 4,
                "lt_ref_pic_poc_lsb_sps[i]",
                &subs(&[i as i32]),
            )? as u16;
            s.used_by_curr_pic_lt_sps_flag[i] =
                tr.ub(1, "used_by_curr_pic_lt_sps_flag[i]", &subs(&[i as i32]))? as u8;
        }
    }

    s.sps_temporal_mvp_enabled_flag = tr.flag("sps_temporal_mvp_enabled_flag")?;
    s.strong_intra_smoothing_enabled_flag = tr.flag("strong_intra_smoothing_enabled_flag")?;

    s.vui_parameters_present_flag = tr.flag("vui_parameters_present_flag")?;
    if s.vui_parameters_present_flag != 0 {
        h265_vui_parameters(tr, &mut s.vui, s.sps_max_sub_layers_minus1)?;
    }

    s.sps_extension_present_flag = tr.flag("sps_extension_present_flag")?;
    if s.sps_extension_present_flag != 0 {
        s.sps_range_extension_flag = tr.flag("sps_range_extension_flag")?;
        s.sps_multilayer_extension_flag = tr.flag("sps_multilayer_extension_flag")?;
        s.sps_3d_extension_flag = tr.flag("sps_3d_extension_flag")?;
        s.sps_scc_extension_flag = tr.flag("sps_scc_extension_flag")?;
        s.sps_extension_4bits = tr.ub(4, "sps_extension_4bits", &[])? as u8;
    }

    if s.sps_range_extension_flag != 0 {
        h265_sps_range_extension(tr)?;
    }
    if s.sps_multilayer_extension_flag != 0 {
        h265_sps_multilayer_extension(tr)?;
    }
    if s.sps_3d_extension_flag != 0 {
        return Err(AVERROR_PATCHWELCOME);
    }
    if s.sps_scc_extension_flag != 0 {
        h265_sps_scc_extension(
            tr,
            s.chroma_format_idc,
            s.bit_depth_luma_minus8,
            s.bit_depth_chroma_minus8,
        )?;
    }
    if s.sps_extension_4bits != 0 {
        h265_extension_data(tr)?;
    }

    h265_rbsp_trailing_bits(tr)?;

    st.replace_sps(s.sps_seq_parameter_set_id as usize, Box::new(s));
    Ok(())
}

fn h265_vps(tr: &mut Tr, st: &mut H265State) -> Result<(), i32> {
    let mut v = crate::h265_cbs::H265RawVps::default();

    tr.header("Video Parameter Set");

    h265_nal_unit_header(tr, &mut v.nal_unit_header, HEVC_NAL_VPS as i32)?;

    v.vps_video_parameter_set_id = tr.ub(4, "vps_video_parameter_set_id", &[])? as u8;

    v.vps_base_layer_internal_flag = tr.flag("vps_base_layer_internal_flag")?;
    v.vps_base_layer_available_flag = tr.flag("vps_base_layer_available_flag")?;
    v.vps_max_layers_minus1 = tr.u(
        6,
        "vps_max_layers_minus1",
        &[],
        0,
        HEVC_MAX_LAYERS as u32 - 1,
    )? as u8;
    v.vps_max_sub_layers_minus1 = tr.u(
        3,
        "vps_max_sub_layers_minus1",
        &[],
        0,
        HEVC_MAX_SUB_LAYERS as u32 - 1,
    )? as u8;
    v.vps_temporal_id_nesting_flag = tr.flag("vps_temporal_id_nesting_flag")?;

    if v.vps_max_sub_layers_minus1 == 0 && v.vps_temporal_id_nesting_flag != 1 {
        tr.lines.push(
            "Invalid stream: vps_temporal_id_nesting_flag must be 1 if vps_max_sub_layers_minus1 is 0."
                .to_owned(),
        );
        return Err(AVERROR_INVALIDDATA);
    }

    tr.fixed(16, "vps_reserved_0xffff_16bits", 0xffff)?;

    h265_profile_tier_level(
        tr,
        &mut v.profile_tier_level,
        true,
        v.vps_max_sub_layers_minus1,
    )?;

    v.vps_sub_layer_ordering_info_present_flag =
        tr.flag("vps_sub_layer_ordering_info_present_flag")?;
    let start = if v.vps_sub_layer_ordering_info_present_flag != 0 {
        0
    } else {
        v.vps_max_sub_layers_minus1 as usize
    };
    for i in start..=v.vps_max_sub_layers_minus1 as usize {
        v.vps_max_dec_pic_buffering_minus1[i] = tr.ue(
            "vps_max_dec_pic_buffering_minus1[i]",
            &subs(&[i as i32]),
            0,
            HEVC_MAX_DPB_SIZE as u32 - 1,
        )? as u8;
        v.vps_max_num_reorder_pics[i] = tr.ue(
            "vps_max_num_reorder_pics[i]",
            &subs(&[i as i32]),
            0,
            u32::from(v.vps_max_dec_pic_buffering_minus1[i]),
        )? as u8;
        v.vps_max_latency_increase_plus1[i] = tr.ue(
            "vps_max_latency_increase_plus1[i]",
            &subs(&[i as i32]),
            0,
            u32::MAX - 1,
        )?;
    }

    v.vps_max_layer_id = tr.u(6, "vps_max_layer_id", &[], 0, HEVC_MAX_LAYERS as u32 - 1)? as u8;
    v.vps_num_layer_sets_minus1 = tr.ue(
        "vps_num_layer_sets_minus1",
        &[],
        0,
        HEVC_MAX_LAYER_SETS as u32 - 1,
    )? as u16;
    v.layer_id_included_flag =
        vec![vec![0u8; v.vps_max_layer_id as usize + 1]; v.vps_num_layer_sets_minus1 as usize + 1];
    for i in 1..=v.vps_num_layer_sets_minus1 as usize {
        for j in 0..=v.vps_max_layer_id as usize {
            v.layer_id_included_flag[i][j] = tr.ub(
                1,
                "layer_id_included_flag[i][j]",
                &subs(&[i as i32, j as i32]),
            )? as u8;
        }
    }

    v.vps_timing_info_present_flag = tr.flag("vps_timing_info_present_flag")?;
    if v.vps_timing_info_present_flag != 0 {
        v.vps_num_units_in_tick = tr.u(32, "vps_num_units_in_tick", &[], 1, u32::MAX)?;
        v.vps_time_scale = tr.u(32, "vps_time_scale", &[], 1, u32::MAX)?;
        v.vps_poc_proportional_to_timing_flag = tr.flag("vps_poc_proportional_to_timing_flag")?;
        if v.vps_poc_proportional_to_timing_flag != 0 {
            v.vps_num_ticks_poc_diff_one_minus1 =
                tr.ue("vps_num_ticks_poc_diff_one_minus1", &[], 0, u32::MAX - 1)?;
        }
        v.vps_num_hrd_parameters = tr.ue(
            "vps_num_hrd_parameters",
            &[],
            0,
            u32::from(v.vps_num_layer_sets_minus1) + 1,
        )? as u16;
        v.hrd_layer_set_idx = vec![0u16; v.vps_num_hrd_parameters as usize];
        v.cprms_present_flag = vec![0u8; v.vps_num_hrd_parameters as usize];
        v.hrd_parameters = vec![
            crate::h265_cbs::H265RawHrdParameters::default();
            v.vps_num_hrd_parameters as usize
        ];
        for i in 0..v.vps_num_hrd_parameters as usize {
            let min = if v.vps_base_layer_internal_flag != 0 {
                0
            } else {
                1
            };
            v.hrd_layer_set_idx[i] = tr.ue(
                "hrd_layer_set_idx[i]",
                &subs(&[i as i32]),
                min,
                u32::from(v.vps_num_layer_sets_minus1),
            )? as u16;
            if i > 0 {
                v.cprms_present_flag[i] =
                    tr.ub(1, "cprms_present_flag[i]", &subs(&[i as i32]))? as u8;
            } else {
                v.cprms_present_flag[0] = 1;
            }

            let mut hrd = std::mem::take(&mut v.hrd_parameters[i]);
            h265_hrd_parameters(
                tr,
                &mut hrd,
                v.cprms_present_flag[i] != 0,
                v.vps_max_sub_layers_minus1,
            )?;
            v.hrd_parameters[i] = hrd;
        }
    }

    v.vps_extension_flag = tr.flag("vps_extension_flag")?;
    if v.vps_extension_flag != 0 {
        h265_extension_data(tr)?;
    }

    h265_rbsp_trailing_bits(tr)?;

    st.replace_vps(v.vps_video_parameter_set_id as usize, Box::new(v));
    Ok(())
}

fn h265_aud(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Access Unit Delimiter");
    let mut header = crate::h265_cbs::H265RawNalUnitHeader::default();
    h265_nal_unit_header(tr, &mut header, HEVC_NAL_AUD as i32)?;
    let _pic_type = tr.u(3, "pic_type", &[], 0, 2)?;
    h265_rbsp_trailing_bits(tr)
}

fn h265_filler(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Filler Data");
    let mut header = crate::h265_cbs::H265RawNalUnitHeader::default();
    h265_nal_unit_header(tr, &mut header, HEVC_NAL_FD_NUT as i32)?;
    while tr.show_bits(8) == 0xff {
        tr.fixed(8, "ff_byte", 0xff)?;
    }
    h265_rbsp_trailing_bits(tr)
}

// ---------------------------------------------------------------------------
// HEVC state / unit dispatch
// ---------------------------------------------------------------------------

/// HEVC CBS state shared between units (`CodedBitstreamH265Context`).
#[derive(Clone, Debug)]
struct H265State {
    vps: [Option<Box<crate::h265_cbs::H265RawVps>>; HEVC_MAX_VPS_COUNT],
    sps: [Option<Box<crate::h265_cbs::H265RawSps>>; HEVC_MAX_SPS_COUNT],
    active_vps: Option<usize>,
    active_sps: Option<usize>,
    mp4: bool,
    nal_length_size: usize,
}

impl Default for H265State {
    fn default() -> Self {
        Self {
            vps: std::array::from_fn(|_| None),
            sps: std::array::from_fn(|_| None),
            active_vps: None,
            active_sps: None,
            mp4: false,
            nal_length_size: 0,
        }
    }
}

impl H265State {
    fn replace_vps(&mut self, id: usize, vps: Box<crate::h265_cbs::H265RawVps>) {
        if self.active_vps == Some(id) {
            self.active_vps = None;
        }
        self.vps[id] = Some(vps);
    }

    fn replace_sps(&mut self, id: usize, sps: Box<crate::h265_cbs::H265RawSps>) {
        if self.active_sps == Some(id) {
            self.active_sps = None;
        }
        self.sps[id] = Some(sps);
    }

    /// `cbs_h265_read_nal_unit` for the unit types this subset decomposes.
    fn read_unit(
        &mut self,
        index: usize,
        unit: &crate::h265_cbs::HevcNalUnit,
    ) -> (Result<(), i32>, Vec<String>) {
        let mut tr = Tr::new(&unit.data);
        let result = match unit.type_ {
            HEVC_NAL_VPS => h265_vps(&mut tr, self),
            HEVC_NAL_SPS => h265_sps(&mut tr, self),
            HEVC_NAL_AUD => h265_aud(&mut tr),
            HEVC_NAL_FD_NUT => h265_filler(&mut tr),
            HEVC_NAL_PPS => {
                // PPS is not decomposed by this subset (documented limit):
                // nothing is traced for it.
                Ok(())
            }
            // PPS, slice segments and SEI are not decomposed by this subset
            // (documented limit): nothing is traced for them.
            _ => {
                let _ = index;
                Ok(())
            }
        };
        (result, tr.lines)
    }
}

// ---------------------------------------------------------------------------
// MPEG-2 (cbs_mpeg2_syntax_template.c, READ side)
// ---------------------------------------------------------------------------

const MPEG2_START_PICTURE: u8 = 0x00;
const MPEG2_START_SLICE_MAX: u8 = 0xaf;
const MPEG2_START_USER_DATA: u8 = 0xb2;
const MPEG2_START_SEQUENCE_HEADER: u8 = 0xb3;
const MPEG2_START_EXTENSION: u8 = 0xb5;
const MPEG2_START_SEQUENCE_END: u8 = 0xb7;
const MPEG2_START_GROUP: u8 = 0xb8;

const MPEG2_EXTENSION_SEQUENCE: u32 = 0x1;
const MPEG2_EXTENSION_SEQUENCE_DISPLAY: u32 = 0x2;
const MPEG2_EXTENSION_QUANT_MATRIX: u32 = 0x3;
const MPEG2_EXTENSION_PICTURE_DISPLAY: u32 = 0x7;
const MPEG2_EXTENSION_PICTURE_CODING: u32 = 0x8;

/// `CodedBitstreamMPEG2Context`.
#[derive(Clone, Debug, Default)]
struct Mpeg2State {
    horizontal_size: u16,
    vertical_size: u16,
    scalable: u8,
    scalable_mode: u8,
    progressive_sequence: u8,
    number_of_frame_centre_offsets: u8,
}

/// `ui(width, name)`: simple unsigned read.
fn mpeg2_ui(tr: &mut Tr, width: i32, name: &str) -> Result<u32, i32> {
    tr.u(width, name, &[], 0, u32::MAX)
}

/// `uir(width, name)`.
fn mpeg2_uir(tr: &mut Tr, width: i32, name: &str) -> Result<u32, i32> {
    tr.u(width, name, &[], 1, max_uint_bits(width))
}

/// `uis(width, name, subs, ...)`.
fn mpeg2_uis(tr: &mut Tr, width: i32, name: &str, subs: &[i32]) -> Result<u32, i32> {
    tr.u(width, name, subs, 0, max_uint_bits(width))
}

/// `uirs(width, name, subs, ...)`.
fn mpeg2_uirs(tr: &mut Tr, width: i32, name: &str, subs: &[i32]) -> Result<u32, i32> {
    tr.u(width, name, subs, 1, max_uint_bits(width))
}

/// `sis(width, name, subs, ...)`.
fn mpeg2_sis(tr: &mut Tr, width: i32, name: &str, subs: &[i32]) -> Result<i32, i32> {
    tr.i(
        width,
        name,
        subs,
        -(1i32 << (width - 1)),
        (1i32 << (width - 1)) - 1,
    )
}

fn mpeg2_marker_bit(tr: &mut Tr) -> Result<(), i32> {
    tr.fixed(1, "marker_bit", 1)
}

fn mpeg2_sequence_header(tr: &mut Tr, st: &mut Mpeg2State) -> Result<(), i32> {
    tr.header("Sequence Header");

    let _ = mpeg2_ui(tr, 8, "sequence_header_code")?;

    let horizontal_size_value = mpeg2_uir(tr, 12, "horizontal_size_value")? as u16;
    let vertical_size_value = mpeg2_uir(tr, 12, "vertical_size_value")? as u16;

    st.horizontal_size = horizontal_size_value;
    st.vertical_size = vertical_size_value;

    let _ = mpeg2_uir(tr, 4, "aspect_ratio_information")?;
    let _ = mpeg2_uir(tr, 4, "frame_rate_code")?;
    let _ = mpeg2_ui(tr, 18, "bit_rate_value")?;

    mpeg2_marker_bit(tr)?;

    let _ = mpeg2_ui(tr, 10, "vbv_buffer_size_value")?;
    let _ = mpeg2_ui(tr, 1, "constrained_parameters_flag")?;

    let load_intra_quantiser_matrix = mpeg2_ui(tr, 1, "load_intra_quantiser_matrix")?;
    if load_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let _ = mpeg2_uirs(tr, 8, "intra_quantiser_matrix[i]", &subs(&[i]))?;
        }
    }

    let load_non_intra_quantiser_matrix = mpeg2_ui(tr, 1, "load_non_intra_quantiser_matrix")?;
    if load_non_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let _ = mpeg2_uirs(tr, 8, "non_intra_quantiser_matrix[i]", &subs(&[i]))?;
        }
    }

    Ok(())
}

fn mpeg2_user_data(tr: &mut Tr) -> Result<(), i32> {
    tr.header("User Data");

    let _ = mpeg2_ui(tr, 8, "user_data_start_code")?;

    let k = tr.bits_left();
    debug_assert!(k % 8 == 0);
    let user_data_length = k / 8;

    for k in 0..user_data_length {
        let _ = mpeg2_uis(tr, 8, "user_data[k]", &subs(&[k]))?;
    }

    Ok(())
}

fn mpeg2_sequence_extension(tr: &mut Tr, st: &mut Mpeg2State) -> Result<(), i32> {
    tr.header("Sequence Extension");

    let _ = mpeg2_ui(tr, 8, "profile_and_level_indication")?;
    let progressive_sequence = mpeg2_ui(tr, 1, "progressive_sequence")?;
    let _ = mpeg2_ui(tr, 2, "chroma_format")?;
    let horizontal_size_extension = mpeg2_ui(tr, 2, "horizontal_size_extension")?;
    let vertical_size_extension = mpeg2_ui(tr, 2, "vertical_size_extension")?;

    st.horizontal_size = (st.horizontal_size & 0xfff) | ((horizontal_size_extension as u16) << 12);
    st.vertical_size = (st.vertical_size & 0xfff) | ((vertical_size_extension as u16) << 12);
    st.progressive_sequence = progressive_sequence as u8;

    let _ = mpeg2_ui(tr, 12, "bit_rate_extension")?;
    mpeg2_marker_bit(tr)?;
    let _ = mpeg2_ui(tr, 8, "vbv_buffer_size_extension")?;
    let _ = mpeg2_ui(tr, 1, "low_delay")?;
    let _ = mpeg2_ui(tr, 2, "frame_rate_extension_n")?;
    let _ = mpeg2_ui(tr, 5, "frame_rate_extension_d")?;

    Ok(())
}

fn mpeg2_sequence_display_extension(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Sequence Display Extension");

    let _ = mpeg2_ui(tr, 3, "video_format")?;

    let colour_description = mpeg2_ui(tr, 1, "colour_description")?;
    if colour_description != 0 {
        // READ_AND_PATCH: a zero value is patched to 2 with a warning.
        let colour_primaries = mpeg2_ui(tr, 8, "colour_primaries")?;
        if colour_primaries == 0 {
            tr.lines.push(
                "colour_primaries in a sequence display extension had the invalid value 0. Setting it to 2 (meaning unknown) instead."
                    .to_owned(),
            );
        }
        let transfer_characteristics = mpeg2_ui(tr, 8, "transfer_characteristics")?;
        if transfer_characteristics == 0 {
            tr.lines.push(
                "transfer_characteristics in a sequence display extension had the invalid value 0. Setting it to 2 (meaning unknown) instead."
                    .to_owned(),
            );
        }
        let matrix_coefficients = mpeg2_ui(tr, 8, "matrix_coefficients")?;
        if matrix_coefficients == 0 {
            tr.lines.push(
                "matrix_coefficients in a sequence display extension had the invalid value 0. Setting it to 2 (meaning unknown) instead."
                    .to_owned(),
            );
        }
    }

    let _ = mpeg2_ui(tr, 14, "display_horizontal_size")?;
    mpeg2_marker_bit(tr)?;
    let _ = mpeg2_ui(tr, 14, "display_vertical_size")?;

    Ok(())
}

fn mpeg2_group_of_pictures_header(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Group of Pictures Header");

    let _ = mpeg2_ui(tr, 8, "group_start_code")?;

    let _ = mpeg2_ui(tr, 25, "time_code")?;
    let _ = mpeg2_ui(tr, 1, "closed_gop")?;
    let _ = mpeg2_ui(tr, 1, "broken_link")?;

    Ok(())
}

fn mpeg2_extra_information(tr: &mut Tr, element_name: &str, marker_name: &str) -> Result<(), i32> {
    // C: for (k = 0; nextbits(1, 1, bit); k++) skip_bits(rw, 1 + 8);
    let start = tr.gb.clone_ctx();
    let mut k = 0usize;
    while tr.bits_left() >= 1 && tr.show_bits(1) == 1 {
        tr.gb.skip_bits(1 + 8);
        k += 1;
    }
    tr.gb = start;

    for k in 0..k {
        tr.fixed(1, marker_name, 1)?;
        let _ = tr.u(8, element_name, &subs(&[k as i32]), 0, 255)?;
    }

    tr.fixed(1, marker_name, 0)?;

    Ok(())
}

fn mpeg2_picture_header(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Picture Header");

    let _ = mpeg2_ui(tr, 8, "picture_start_code")?;

    let _ = mpeg2_ui(tr, 10, "temporal_reference")?;
    let picture_coding_type = mpeg2_uir(tr, 3, "picture_coding_type")?;
    let _ = mpeg2_ui(tr, 16, "vbv_delay")?;

    if picture_coding_type == 2 || picture_coding_type == 3 {
        let _ = mpeg2_ui(tr, 1, "full_pel_forward_vector")?;
        let _ = mpeg2_ui(tr, 3, "forward_f_code")?;
    }

    if picture_coding_type == 3 {
        let _ = mpeg2_ui(tr, 1, "full_pel_backward_vector")?;
        let _ = mpeg2_ui(tr, 3, "backward_f_code")?;
    }

    mpeg2_extra_information(tr, "extra_information_picture[k]", "extra_bit_picture")?;

    Ok(())
}

fn mpeg2_picture_coding_extension(tr: &mut Tr, st: &mut Mpeg2State) -> Result<(), i32> {
    tr.header("Picture Coding Extension");

    for i in 0..2 {
        for j in 0..2 {
            let _ = mpeg2_uirs(tr, 4, "f_code[i][j]", &subs(&[i, j]))?;
        }
    }

    let _ = mpeg2_ui(tr, 2, "intra_dc_precision")?;
    let picture_structure = mpeg2_ui(tr, 2, "picture_structure")?;
    let top_field_first = mpeg2_ui(tr, 1, "top_field_first")?;
    let _ = mpeg2_ui(tr, 1, "frame_pred_frame_dct")?;
    let _ = mpeg2_ui(tr, 1, "concealment_motion_vectors")?;
    let _ = mpeg2_ui(tr, 1, "q_scale_type")?;
    let _ = mpeg2_ui(tr, 1, "intra_vlc_format")?;
    let _ = mpeg2_ui(tr, 1, "alternate_scan")?;
    let repeat_first_field = mpeg2_ui(tr, 1, "repeat_first_field")?;
    let _ = mpeg2_ui(tr, 1, "chroma_420_type")?;
    let _ = mpeg2_ui(tr, 1, "progressive_frame")?;

    if st.progressive_sequence != 0 {
        if repeat_first_field != 0 {
            st.number_of_frame_centre_offsets = if top_field_first != 0 { 3 } else { 2 };
        } else {
            st.number_of_frame_centre_offsets = 1;
        }
    } else if picture_structure == 1 || picture_structure == 2 {
        // Top field or bottom field.
        st.number_of_frame_centre_offsets = 1;
    } else {
        st.number_of_frame_centre_offsets = if repeat_first_field != 0 { 3 } else { 2 };
    }

    let composite_display_flag = mpeg2_ui(tr, 1, "composite_display_flag")?;
    if composite_display_flag != 0 {
        let _ = mpeg2_ui(tr, 1, "v_axis")?;
        let _ = mpeg2_ui(tr, 3, "field_sequence")?;
        let _ = mpeg2_ui(tr, 1, "sub_carrier")?;
        let _ = mpeg2_ui(tr, 7, "burst_amplitude")?;
        let _ = mpeg2_ui(tr, 8, "sub_carrier_phase")?;
    }

    Ok(())
}

fn mpeg2_quant_matrix_extension(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Quant Matrix Extension");

    let load_intra_quantiser_matrix = mpeg2_ui(tr, 1, "load_intra_quantiser_matrix")?;
    if load_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let _ = mpeg2_uirs(tr, 8, "intra_quantiser_matrix[i]", &subs(&[i]))?;
        }
    }

    let load_non_intra_quantiser_matrix = mpeg2_ui(tr, 1, "load_non_intra_quantiser_matrix")?;
    if load_non_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let _ = mpeg2_uirs(tr, 8, "non_intra_quantiser_matrix[i]", &subs(&[i]))?;
        }
    }

    let load_chroma_intra_quantiser_matrix = mpeg2_ui(tr, 1, "load_chroma_intra_quantiser_matrix")?;
    if load_chroma_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let _ = mpeg2_uirs(tr, 8, "intra_quantiser_matrix[i]", &subs(&[i]))?;
        }
    }

    let load_chroma_non_intra_quantiser_matrix =
        mpeg2_ui(tr, 1, "load_chroma_non_intra_quantiser_matrix")?;
    if load_chroma_non_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let _ = mpeg2_uirs(tr, 8, "chroma_non_intra_quantiser_matrix[i]", &subs(&[i]))?;
        }
    }

    Ok(())
}

fn mpeg2_picture_display_extension(tr: &mut Tr, st: &Mpeg2State) -> Result<(), i32> {
    tr.header("Picture Display Extension");

    for i in 0..st.number_of_frame_centre_offsets as usize {
        let _ = mpeg2_sis(
            tr,
            16,
            "frame_centre_horizontal_offset[i]",
            &subs(&[i as i32]),
        )?;
        mpeg2_marker_bit(tr)?;
        let _ = mpeg2_sis(
            tr,
            16,
            "frame_centre_vertical_offset[i]",
            &subs(&[i as i32]),
        )?;
        mpeg2_marker_bit(tr)?;
    }

    Ok(())
}

fn mpeg2_extension_data(tr: &mut Tr, st: &mut Mpeg2State) -> Result<(), i32> {
    tr.header("Extension Data");

    let _ = mpeg2_ui(tr, 8, "extension_start_code")?;
    let extension_start_code_identifier = mpeg2_ui(tr, 4, "extension_start_code_identifier")?;

    match extension_start_code_identifier {
        MPEG2_EXTENSION_SEQUENCE => mpeg2_sequence_extension(tr, st),
        MPEG2_EXTENSION_SEQUENCE_DISPLAY => mpeg2_sequence_display_extension(tr),
        MPEG2_EXTENSION_QUANT_MATRIX => mpeg2_quant_matrix_extension(tr),
        MPEG2_EXTENSION_PICTURE_DISPLAY => mpeg2_picture_display_extension(tr, st),
        MPEG2_EXTENSION_PICTURE_CODING => mpeg2_picture_coding_extension(tr, st),
        id => {
            tr.lines.push(format!("Extension ID {id} not supported."));
            Err(AVERROR_PATCHWELCOME)
        }
    }
}

fn mpeg2_slice_header(tr: &mut Tr, st: &mut Mpeg2State) -> Result<(), i32> {
    tr.header("Slice Header");

    let _ = mpeg2_ui(tr, 8, "slice_vertical_position")?;

    if st.vertical_size > 2800 {
        let _ = mpeg2_ui(tr, 3, "slice_vertical_position_extension")?;
    }
    if st.scalable != 0 && st.scalable_mode == 0 {
        let _ = mpeg2_ui(tr, 7, "priority_breakpoint")?;
    }

    let _ = mpeg2_uir(tr, 5, "quantiser_scale_code")?;

    // nextbits(1, 1, current->slice_extension_flag)
    let slice_extension_flag = if tr.bits_left() >= 1 {
        tr.show_bits(1)
    } else {
        0
    };
    if slice_extension_flag == 1 {
        let _ = mpeg2_ui(tr, 1, "slice_extension_flag")?;
        let _ = mpeg2_ui(tr, 1, "intra_slice")?;
        let _ = mpeg2_ui(tr, 1, "slice_picture_id_enable")?;
        let _ = mpeg2_ui(tr, 6, "slice_picture_id")?;
    }

    mpeg2_extra_information(tr, "extra_information_slice[k]", "extra_bit_slice")?;

    Ok(())
}

fn mpeg2_sequence_end(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Sequence End");
    let _ = mpeg2_ui(tr, 8, "sequence_end_code")?;
    Ok(())
}

impl Mpeg2State {
    /// `cbs_mpeg2_read_unit`.
    fn read_unit(&mut self, index: usize, unit: &Mpeg2UnitOurs) -> (Result<(), i32>, Vec<String>) {
        let mut tr = Tr::new(&unit.data);
        let result = if (0x01..=MPEG2_START_SLICE_MAX).contains(&unit.type_) {
            let r = mpeg2_slice_header(&mut tr, self);
            if r.is_ok() && tr.bits_left() == 0 {
                Err(AVERROR_INVALIDDATA)
            } else {
                r
            }
        } else {
            match unit.type_ {
                MPEG2_START_PICTURE => mpeg2_picture_header(&mut tr),
                MPEG2_START_USER_DATA => mpeg2_user_data(&mut tr),
                MPEG2_START_SEQUENCE_HEADER => mpeg2_sequence_header(&mut tr, self),
                MPEG2_START_EXTENSION => mpeg2_extension_data(&mut tr, self),
                MPEG2_START_GROUP => mpeg2_group_of_pictures_header(&mut tr),
                MPEG2_START_SEQUENCE_END => mpeg2_sequence_end(&mut tr),
                _ => {
                    tr.lines.push(format!(
                        "Decomposition unimplemented for unit {index} (type {}).",
                        unit.type_
                    ));
                    Ok(())
                }
            }
        };
        (result, tr.lines)
    }
}

/// One unit of the MPEG-2 fragment (start-code identifier + payload).
#[derive(Clone, Debug)]
struct Mpeg2UnitOurs {
    type_: u8,
    data: Vec<u8>,
}

/// `cbs_mpeg2_split_fragment`: splits a packet into start-code units.
fn mpeg2_split_fragment(data: &[u8]) -> Result<Vec<Mpeg2UnitOurs>, i32> {
    let end = data.len();
    let mut start_code: u32 = u32::MAX;
    let mut start = crate::extract_extradata::avpriv_find_start_code(data, 0, end, &mut start_code);
    if start_code >> 8 != 0x000001 {
        // No start code found.
        return Err(AVERROR_INVALIDDATA);
    }
    let mut units = Vec::new();
    loop {
        let unit_type = (start_code & 0xff) as u8;
        start_code = u32::MAX;
        let ident_pos = start.saturating_sub(1);
        let unit_end =
            crate::extract_extradata::avpriv_find_start_code(data, start, end, &mut start_code);
        let unit_size = if start_code >> 8 == 0x000001 {
            // Unit runs from the identifier to the beginning of the next
            // start code (including any padding zeroes).
            (unit_end - 4).saturating_sub(ident_pos)
        } else {
            unit_end.saturating_sub(ident_pos)
        };
        let unit_data = data[ident_pos.min(end)..(ident_pos + unit_size).min(end)].to_vec();
        units.push(Mpeg2UnitOurs {
            type_: unit_type,
            data: unit_data,
        });
        start = unit_end;
        if start_code >> 8 != 0x000001 {
            break;
        }
    }
    Ok(units)
}

#[cfg(test)]
mod tests {
    use rustmpeg_codec_core::codec_par::AVCodecParameters;

    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        let mut out = Vec::new();
        let mut hi: Option<u8> = None;
        for c in s.chars() {
            let v = match c {
                '0'..='9' => c as u8 - b'0',
                'a'..='f' => c as u8 - b'a' + 10,
                'A'..='F' => c as u8 - b'A' + 10,
                _ => continue,
            };
            match hi {
                None => hi = Some(v),
                Some(h) => {
                    out.push((h << 4) | v);
                    hi = None;
                }
            }
        }
        out
    }

    fn assert_lines(ours: &[String], expected: &[&str], what: &str) {
        assert_eq!(ours.len(), expected.len(), "{what}: line count");
        for (i, (a, b)) in expected.iter().zip(ours.iter()).enumerate() {
            assert_eq!(a, b, "{what}: line {i}");
        }
    }

    /// Oracle: `ffmpeg -loglevel trace -f h264 -i small.h264 -c copy
    /// -bsf:v trace_headers -f null -` for an H.264 (baseline) stream with
    /// AUD+SPS+PPS+SEI (user data unregistered)+filler+IDR.  The av_log
    /// prefix is removed and the packet timestamps/flags are the ones the
    /// CLI supplied to the bitstream filter.
    #[test]
    fn h264_trace_matches_oracle() {
        let extradata = hex(concat!(
            "000000016742c00ad91ec044000003000400000300c83c489920000000000168cb83cb2000"
        ));
        let packet_data = hex(concat!(
            "000000010910000000016742c00ad91ec044000003000400000300c83c4899200000000168cb83cb2000000001060512",
            "000102030405060708090a0b0c0d0e0f686980000000010cffff80000000016588840c7ec1d0241b3f0082a618af2342",
            "c8596bcec1bd1bbc7be0e256cc786af367573ac4527ede187cf9077ee0e0a2039a443d1d3a2e6d1cf447965378402209",
            "4400a2ae463285e291107de4a1deb40450cb8aeff9dcbc002f19e6a4a937d5a632c974122a6f55c8552d21e547f5b629",
            "e6a49ac15a"
        ));
        let expected: Vec<&str> = r#"Extradata
nal_unit_type: 7(SPS), nal_ref_idc: 3
nal_unit_type: 8(PPS), nal_ref_idc: 3
Sequence Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                11 = 3
3           nal_unit_type                                           00111 = 7
8           profile_idc                                          01000010 = 66
16          constraint_set0_flag                                        1 = 1
17          constraint_set1_flag                                        1 = 1
18          constraint_set2_flag                                        0 = 0
19          constraint_set3_flag                                        0 = 0
20          constraint_set4_flag                                        0 = 0
21          constraint_set5_flag                                        0 = 0
22          reserved_zero_2bits                                        00 = 0
24          level_idc                                            00001010 = 10
32          seq_parameter_set_id                                        1 = 0
33          log2_max_frame_num_minus4                                   1 = 0
34          pic_order_cnt_type                                        011 = 2
37          max_num_ref_frames                                      00100 = 3
42          gaps_in_frame_num_allowed_flag                              0 = 0
43          pic_width_in_mbs_minus1                                     1 = 0
44          pic_height_in_map_units_minus1                              1 = 0
45          frame_mbs_only_flag                                         1 = 1
46          direct_8x8_inference_flag                                   1 = 1
47          frame_cropping_flag                                         0 = 0
48          vui_parameters_present_flag                                 1 = 1
49          aspect_ratio_info_present_flag                              1 = 1
50          aspect_ratio_idc                                     00000001 = 1
58          overscan_info_present_flag                                  0 = 0
59          video_signal_type_present_flag                              0 = 0
60          chroma_loc_info_present_flag                                0 = 0
61          timing_info_present_flag                                    1 = 1
62          num_units_in_tick            00000000000000000000000000000001 = 1
94          time_scale                   00000000000000000000000000110010 = 50
126         fixed_frame_rate_flag                                       0 = 0
127         nal_hrd_parameters_present_flag                             0 = 0
128         vcl_hrd_parameters_present_flag                             0 = 0
129         pic_struct_present_flag                                     0 = 0
130         bitstream_restriction_flag                                  1 = 1
131         motion_vectors_over_pic_boundaries_flag                     1 = 1
132         max_bytes_per_pic_denom                                     1 = 0
133         max_bits_per_mb_denom                                       1 = 0
134         log2_max_mv_length_horizontal                         0001001 = 8
141         log2_max_mv_length_vertical                           0001001 = 8
148         max_num_reorder_frames                                      1 = 0
149         max_dec_frame_buffering                                 00100 = 3
154         rbsp_stop_one_bit                                           1 = 1
155         rbsp_alignment_zero_bit                                     0 = 0
156         rbsp_alignment_zero_bit                                     0 = 0
157         rbsp_alignment_zero_bit                                     0 = 0
158         rbsp_alignment_zero_bit                                     0 = 0
159         rbsp_alignment_zero_bit                                     0 = 0
Picture Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                11 = 3
3           nal_unit_type                                           01000 = 8
8           pic_parameter_set_id                                        1 = 0
9           seq_parameter_set_id                                        1 = 0
10          entropy_coding_mode_flag                                    0 = 0
11          bottom_field_pic_order_in_frame_present_flag                0 = 0
12          num_slice_groups_minus1                                     1 = 0
13          num_ref_idx_l0_default_active_minus1                      011 = 2
16          num_ref_idx_l1_default_active_minus1                        1 = 0
17          weighted_pred_flag                                          0 = 0
18          weighted_bipred_idc                                        00 = 0
20          pic_init_qp_minus26                                     00111 = -3
25          pic_init_qs_minus26                                         1 = 0
26          chroma_qp_index_offset                                  00101 = -2
31          deblocking_filter_control_present_flag                      1 = 1
32          constrained_intra_pred_flag                                 0 = 0
33          redundant_pic_cnt_present_flag                              0 = 0
34          rbsp_stop_one_bit                                           1 = 1
35          rbsp_alignment_zero_bit                                     0 = 0
36          rbsp_alignment_zero_bit                                     0 = 0
37          rbsp_alignment_zero_bit                                     0 = 0
38          rbsp_alignment_zero_bit                                     0 = 0
39          rbsp_alignment_zero_bit                                     0 = 0
Packet: 197 bytes, key frame, no pts, dts 0, duration 48000.
nal_unit_type: 9(AUD), nal_ref_idc: 0
nal_unit_type: 7(SPS), nal_ref_idc: 3
nal_unit_type: 8(PPS), nal_ref_idc: 3
nal_unit_type: 6(SEI), nal_ref_idc: 0
nal_unit_type: 12(Filler data), nal_ref_idc: 0
nal_unit_type: 5(IDR), nal_ref_idc: 3
Access Unit Delimiter
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                00 = 0
3           nal_unit_type                                           01001 = 9
8           primary_pic_type                                          000 = 0
11          rbsp_stop_one_bit                                           1 = 1
12          rbsp_alignment_zero_bit                                     0 = 0
13          rbsp_alignment_zero_bit                                     0 = 0
14          rbsp_alignment_zero_bit                                     0 = 0
15          rbsp_alignment_zero_bit                                     0 = 0
Sequence Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                11 = 3
3           nal_unit_type                                           00111 = 7
8           profile_idc                                          01000010 = 66
16          constraint_set0_flag                                        1 = 1
17          constraint_set1_flag                                        1 = 1
18          constraint_set2_flag                                        0 = 0
19          constraint_set3_flag                                        0 = 0
20          constraint_set4_flag                                        0 = 0
21          constraint_set5_flag                                        0 = 0
22          reserved_zero_2bits                                        00 = 0
24          level_idc                                            00001010 = 10
32          seq_parameter_set_id                                        1 = 0
33          log2_max_frame_num_minus4                                   1 = 0
34          pic_order_cnt_type                                        011 = 2
37          max_num_ref_frames                                      00100 = 3
42          gaps_in_frame_num_allowed_flag                              0 = 0
43          pic_width_in_mbs_minus1                                     1 = 0
44          pic_height_in_map_units_minus1                              1 = 0
45          frame_mbs_only_flag                                         1 = 1
46          direct_8x8_inference_flag                                   1 = 1
47          frame_cropping_flag                                         0 = 0
48          vui_parameters_present_flag                                 1 = 1
49          aspect_ratio_info_present_flag                              1 = 1
50          aspect_ratio_idc                                     00000001 = 1
58          overscan_info_present_flag                                  0 = 0
59          video_signal_type_present_flag                              0 = 0
60          chroma_loc_info_present_flag                                0 = 0
61          timing_info_present_flag                                    1 = 1
62          num_units_in_tick            00000000000000000000000000000001 = 1
94          time_scale                   00000000000000000000000000110010 = 50
126         fixed_frame_rate_flag                                       0 = 0
127         nal_hrd_parameters_present_flag                             0 = 0
128         vcl_hrd_parameters_present_flag                             0 = 0
129         pic_struct_present_flag                                     0 = 0
130         bitstream_restriction_flag                                  1 = 1
131         motion_vectors_over_pic_boundaries_flag                     1 = 1
132         max_bytes_per_pic_denom                                     1 = 0
133         max_bits_per_mb_denom                                       1 = 0
134         log2_max_mv_length_horizontal                         0001001 = 8
141         log2_max_mv_length_vertical                           0001001 = 8
148         max_num_reorder_frames                                      1 = 0
149         max_dec_frame_buffering                                 00100 = 3
154         rbsp_stop_one_bit                                           1 = 1
155         rbsp_alignment_zero_bit                                     0 = 0
156         rbsp_alignment_zero_bit                                     0 = 0
157         rbsp_alignment_zero_bit                                     0 = 0
158         rbsp_alignment_zero_bit                                     0 = 0
159         rbsp_alignment_zero_bit                                     0 = 0
Picture Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                11 = 3
3           nal_unit_type                                           01000 = 8
8           pic_parameter_set_id                                        1 = 0
9           seq_parameter_set_id                                        1 = 0
10          entropy_coding_mode_flag                                    0 = 0
11          bottom_field_pic_order_in_frame_present_flag                0 = 0
12          num_slice_groups_minus1                                     1 = 0
13          num_ref_idx_l0_default_active_minus1                      011 = 2
16          num_ref_idx_l1_default_active_minus1                        1 = 0
17          weighted_pred_flag                                          0 = 0
18          weighted_bipred_idc                                        00 = 0
20          pic_init_qp_minus26                                     00111 = -3
25          pic_init_qs_minus26                                         1 = 0
26          chroma_qp_index_offset                                  00101 = -2
31          deblocking_filter_control_present_flag                      1 = 1
32          constrained_intra_pred_flag                                 0 = 0
33          redundant_pic_cnt_present_flag                              0 = 0
34          rbsp_stop_one_bit                                           1 = 1
35          rbsp_alignment_zero_bit                                     0 = 0
36          rbsp_alignment_zero_bit                                     0 = 0
37          rbsp_alignment_zero_bit                                     0 = 0
38          rbsp_alignment_zero_bit                                     0 = 0
39          rbsp_alignment_zero_bit                                     0 = 0
Supplemental Enhancement Information
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                00 = 0
3           nal_unit_type                                           00110 = 6
8           last_payload_type_byte                               00000101 = 5
16          last_payload_size_byte                               00010010 = 18
User Data Unregistered
24          uuid_iso_iec_11578[0]                                00000000 = 0
32          uuid_iso_iec_11578[1]                                00000001 = 1
40          uuid_iso_iec_11578[2]                                00000010 = 2
48          uuid_iso_iec_11578[3]                                00000011 = 3
56          uuid_iso_iec_11578[4]                                00000100 = 4
64          uuid_iso_iec_11578[5]                                00000101 = 5
72          uuid_iso_iec_11578[6]                                00000110 = 6
80          uuid_iso_iec_11578[7]                                00000111 = 7
88          uuid_iso_iec_11578[8]                                00001000 = 8
96          uuid_iso_iec_11578[9]                                00001001 = 9
104         uuid_iso_iec_11578[10]                               00001010 = 10
112         uuid_iso_iec_11578[11]                               00001011 = 11
120         uuid_iso_iec_11578[12]                               00001100 = 12
128         uuid_iso_iec_11578[13]                               00001101 = 13
136         uuid_iso_iec_11578[14]                               00001110 = 14
144         uuid_iso_iec_11578[15]                               00001111 = 15
152         user_data_payload_byte[0]                            01101000 = 104
160         user_data_payload_byte[1]                            01101001 = 105
168         rbsp_stop_one_bit                                           1 = 1
169         rbsp_alignment_zero_bit                                     0 = 0
170         rbsp_alignment_zero_bit                                     0 = 0
171         rbsp_alignment_zero_bit                                     0 = 0
172         rbsp_alignment_zero_bit                                     0 = 0
173         rbsp_alignment_zero_bit                                     0 = 0
174         rbsp_alignment_zero_bit                                     0 = 0
175         rbsp_alignment_zero_bit                                     0 = 0
Filler Data
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                00 = 0
3           nal_unit_type                                           01100 = 12
8           ff_byte                                              11111111 = 255
16          ff_byte                                              11111111 = 255
24          rbsp_stop_one_bit                                           1 = 1
25          rbsp_alignment_zero_bit                                     0 = 0
26          rbsp_alignment_zero_bit                                     0 = 0
27          rbsp_alignment_zero_bit                                     0 = 0
28          rbsp_alignment_zero_bit                                     0 = 0
29          rbsp_alignment_zero_bit                                     0 = 0
30          rbsp_alignment_zero_bit                                     0 = 0
31          rbsp_alignment_zero_bit                                     0 = 0
Slice Header
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                11 = 3
3           nal_unit_type                                           00101 = 5
8           first_mb_in_slice                                           1 = 0
9           slice_type                                            0001000 = 7
16          pic_parameter_set_id                                        1 = 0
17          frame_num                                                0000 = 0
21          idr_pic_id                                                  1 = 0
22          no_output_of_prior_pics_flag                                0 = 0
23          long_term_reference_flag                                    0 = 0
24          slice_qp_delta                                      000011000 = 12
33          disable_deblocking_filter_idc                               1 = 0
34          slice_alpha_c0_offset_div2                                  1 = 0
35          slice_beta_offset_div2                                      1 = 0"#
            .lines()
            .collect();

        let par = AVCodecParameters {
            codec_id: AV_CODEC_ID_H264,
            extradata,
            ..Default::default()
        };

        let mut pkt = AVPacket::new(&packet_data);
        pkt.flags = 1; // AV_PKT_FLAG_KEY
        pkt.dts = 0;
        pkt.duration = 48000;

        let mut bsf = TraceHeadersBsf::new();
        bsf.init(&par).unwrap();
        let out = bsf.filter(&pkt).unwrap().unwrap();
        assert_eq!(out.data(), pkt.data(), "passthrough must be byte-identical");
        assert_eq!(out.dts, pkt.dts);

        assert_lines(bsf.log_lines(), &expected, "h264");
    }

    /// Oracle: `ffmpeg -loglevel trace -f hevc -i b_h265.h265 -c copy
    /// -bsf:v trace_headers -f null -`, split into the extradata trace
    /// (VPS+SPS) and the AUD+filler trace of the packet (the packet's PPS,
    /// SEI and IDR slice are outside the traced HEVC subset).
    #[test]
    fn h265_parameter_sets_and_aud_filler_match_oracle() {
        let extradata = hex(concat!(
            "0000000140010c01ffff01600000030090000003000003001e9598090000000142010101600000030090000003000003",
            "001ea04208596566b932bc05a02000000300200000030321"
        ));
        let packet_data = hex(concat!("00000001460110000000014c01ff80"));
        let expected_extra: Vec<&str> = r#"Extradata
nal_unit_type: 32(VPS), nuh_layer_id: 0, temporal_id: 0
nal_unit_type: 33(SPS), nuh_layer_id: 0, temporal_id: 0
Video Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100000 = 32
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          vps_video_parameter_set_id                               0000 = 0
20          vps_base_layer_internal_flag                                1 = 1
21          vps_base_layer_available_flag                               1 = 1
22          vps_max_layers_minus1                                  000000 = 0
28          vps_max_sub_layers_minus1                                 000 = 0
31          vps_temporal_id_nesting_flag                                1 = 1
32          vps_reserved_0xffff_16bits                   1111111111111111 = 65535
48          general_profile_space                                      00 = 0
50          general_tier_flag                                           0 = 0
51          general_profile_idc                                     00001 = 1
56          general_profile_compatibility_flag[0]                       0 = 0
57          general_profile_compatibility_flag[1]                       1 = 1
58          general_profile_compatibility_flag[2]                       1 = 1
59          general_profile_compatibility_flag[3]                       0 = 0
60          general_profile_compatibility_flag[4]                       0 = 0
61          general_profile_compatibility_flag[5]                       0 = 0
62          general_profile_compatibility_flag[6]                       0 = 0
63          general_profile_compatibility_flag[7]                       0 = 0
64          general_profile_compatibility_flag[8]                       0 = 0
65          general_profile_compatibility_flag[9]                       0 = 0
66          general_profile_compatibility_flag[10]                      0 = 0
67          general_profile_compatibility_flag[11]                      0 = 0
68          general_profile_compatibility_flag[12]                      0 = 0
69          general_profile_compatibility_flag[13]                      0 = 0
70          general_profile_compatibility_flag[14]                      0 = 0
71          general_profile_compatibility_flag[15]                      0 = 0
72          general_profile_compatibility_flag[16]                      0 = 0
73          general_profile_compatibility_flag[17]                      0 = 0
74          general_profile_compatibility_flag[18]                      0 = 0
75          general_profile_compatibility_flag[19]                      0 = 0
76          general_profile_compatibility_flag[20]                      0 = 0
77          general_profile_compatibility_flag[21]                      0 = 0
78          general_profile_compatibility_flag[22]                      0 = 0
79          general_profile_compatibility_flag[23]                      0 = 0
80          general_profile_compatibility_flag[24]                      0 = 0
81          general_profile_compatibility_flag[25]                      0 = 0
82          general_profile_compatibility_flag[26]                      0 = 0
83          general_profile_compatibility_flag[27]                      0 = 0
84          general_profile_compatibility_flag[28]                      0 = 0
85          general_profile_compatibility_flag[29]                      0 = 0
86          general_profile_compatibility_flag[30]                      0 = 0
87          general_profile_compatibility_flag[31]                      0 = 0
88          general_progressive_source_flag                             1 = 1
89          general_interlaced_source_flag                              0 = 0
90          general_non_packed_constraint_flag                          0 = 0
91          general_frame_only_constraint_flag                          1 = 1
92          general_reserved_zero_7bits                           0000000 = 0
99          general_one_picture_only_constraint_flag                    0 = 0
100         general_reserved_zero_35bits         000000000000000000000000 = 0
124         general_reserved_zero_35bits                      00000000000 = 0
135         general_inbld_flag                                          0 = 0
136         general_level_idc                                    00011110 = 30
144         vps_sub_layer_ordering_info_present_flag                    1 = 1
145         vps_max_dec_pic_buffering_minus1[0]                     00101 = 4
150         vps_max_num_reorder_pics[0]                               011 = 2
153         vps_max_latency_increase_plus1[0]                       00110 = 5
158         vps_max_layer_id                                       000000 = 0
164         vps_num_layer_sets_minus1                                   1 = 0
165         vps_timing_info_present_flag                                0 = 0
166         vps_extension_flag                                          0 = 0
167         rbsp_stop_one_bit                                           1 = 1
Sequence Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100001 = 33
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          sps_video_parameter_set_id                               0000 = 0
20          sps_max_sub_layers_minus1                                 000 = 0
23          sps_temporal_id_nesting_flag                                1 = 1
24          general_profile_space                                      00 = 0
26          general_tier_flag                                           0 = 0
27          general_profile_idc                                     00001 = 1
32          general_profile_compatibility_flag[0]                       0 = 0
33          general_profile_compatibility_flag[1]                       1 = 1
34          general_profile_compatibility_flag[2]                       1 = 1
35          general_profile_compatibility_flag[3]                       0 = 0
36          general_profile_compatibility_flag[4]                       0 = 0
37          general_profile_compatibility_flag[5]                       0 = 0
38          general_profile_compatibility_flag[6]                       0 = 0
39          general_profile_compatibility_flag[7]                       0 = 0
40          general_profile_compatibility_flag[8]                       0 = 0
41          general_profile_compatibility_flag[9]                       0 = 0
42          general_profile_compatibility_flag[10]                      0 = 0
43          general_profile_compatibility_flag[11]                      0 = 0
44          general_profile_compatibility_flag[12]                      0 = 0
45          general_profile_compatibility_flag[13]                      0 = 0
46          general_profile_compatibility_flag[14]                      0 = 0
47          general_profile_compatibility_flag[15]                      0 = 0
48          general_profile_compatibility_flag[16]                      0 = 0
49          general_profile_compatibility_flag[17]                      0 = 0
50          general_profile_compatibility_flag[18]                      0 = 0
51          general_profile_compatibility_flag[19]                      0 = 0
52          general_profile_compatibility_flag[20]                      0 = 0
53          general_profile_compatibility_flag[21]                      0 = 0
54          general_profile_compatibility_flag[22]                      0 = 0
55          general_profile_compatibility_flag[23]                      0 = 0
56          general_profile_compatibility_flag[24]                      0 = 0
57          general_profile_compatibility_flag[25]                      0 = 0
58          general_profile_compatibility_flag[26]                      0 = 0
59          general_profile_compatibility_flag[27]                      0 = 0
60          general_profile_compatibility_flag[28]                      0 = 0
61          general_profile_compatibility_flag[29]                      0 = 0
62          general_profile_compatibility_flag[30]                      0 = 0
63          general_profile_compatibility_flag[31]                      0 = 0
64          general_progressive_source_flag                             1 = 1
65          general_interlaced_source_flag                              0 = 0
66          general_non_packed_constraint_flag                          0 = 0
67          general_frame_only_constraint_flag                          1 = 1
68          general_reserved_zero_7bits                           0000000 = 0
75          general_one_picture_only_constraint_flag                    0 = 0
76          general_reserved_zero_35bits         000000000000000000000000 = 0
100         general_reserved_zero_35bits                      00000000000 = 0
111         general_inbld_flag                                          0 = 0
112         general_level_idc                                    00011110 = 30
120         sps_seq_parameter_set_id                                    1 = 0
121         chroma_format_idc                                         010 = 1
124         pic_width_in_luma_samples                         00000100001 = 32
135         pic_height_in_luma_samples                        00000100001 = 32
146         conformance_window_flag                                     0 = 0
147         bit_depth_luma_minus8                                       1 = 0
148         bit_depth_chroma_minus8                                     1 = 0
149         log2_max_pic_order_cnt_lsb_minus4                       00101 = 4
154         sps_sub_layer_ordering_info_present_flag                    1 = 1
155         sps_max_dec_pic_buffering_minus1[0]                     00101 = 4
160         sps_max_num_reorder_pics[0]                               011 = 2
163         sps_max_latency_increase_plus1[0]                       00110 = 5
168         log2_min_luma_coding_block_size_minus3                      1 = 0
169         log2_diff_max_min_luma_coding_block_size                  011 = 2
172         log2_min_luma_transform_block_size_minus2                   1 = 0
173         log2_diff_max_min_luma_transform_block_size             00100 = 3
178         max_transform_hierarchy_depth_inter                         1 = 0
179         max_transform_hierarchy_depth_intra                         1 = 0
180         scaling_list_enabled_flag                                   0 = 0
181         amp_enabled_flag                                            0 = 0
182         sample_adaptive_offset_enabled_flag                         1 = 1
183         pcm_enabled_flag                                            0 = 0
184         num_short_term_ref_pic_sets                                 1 = 0
185         long_term_ref_pics_present_flag                             0 = 0
186         sps_temporal_mvp_enabled_flag                               1 = 1
187         strong_intra_smoothing_enabled_flag                         1 = 1
188         vui_parameters_present_flag                                 1 = 1
189         aspect_ratio_info_present_flag                              1 = 1
190         aspect_ratio_idc                                     00000001 = 1
198         overscan_info_present_flag                                  0 = 0
199         video_signal_type_present_flag                              1 = 1
200         video_format                                              101 = 5
203         video_full_range_flag                                       0 = 0
204         colour_description_present_flag                             0 = 0
205         chroma_loc_info_present_flag                                0 = 0
206         neutral_chroma_indication_flag                              0 = 0
207         field_seq_flag                                              0 = 0
208         frame_field_info_present_flag                               0 = 0
209         default_display_window_flag                                 0 = 0
210         vui_timing_info_present_flag                                1 = 1
211         vui_num_units_in_tick        00000000000000000000000000000001 = 1
243         vui_time_scale               00000000000000000000000000011001 = 25
275         vui_poc_proportional_to_timing_flag                         0 = 0
276         vui_hrd_parameters_present_flag                             0 = 0
277         bitstream_restriction_flag                                  0 = 0
278         sps_extension_present_flag                                  0 = 0
279         rbsp_stop_one_bit                                           1 = 1"#
            .lines()
            .collect();
        let expected_pkt: Vec<&str> = r#"Access Unit Delimiter
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100011 = 35
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          pic_type                                                  000 = 0
19          rbsp_stop_one_bit                                           1 = 1
20          rbsp_alignment_zero_bit                                     0 = 0
21          rbsp_alignment_zero_bit                                     0 = 0
22          rbsp_alignment_zero_bit                                     0 = 0
23          rbsp_alignment_zero_bit                                     0 = 0
Filler Data
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100110 = 38
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          ff_byte                                              11111111 = 255
24          rbsp_stop_one_bit                                           1 = 1
25          rbsp_alignment_zero_bit                                     0 = 0
26          rbsp_alignment_zero_bit                                     0 = 0
27          rbsp_alignment_zero_bit                                     0 = 0
28          rbsp_alignment_zero_bit                                     0 = 0
29          rbsp_alignment_zero_bit                                     0 = 0
30          rbsp_alignment_zero_bit                                     0 = 0
31          rbsp_alignment_zero_bit                                     0 = 0"#
            .lines()
            .collect();

        let par = AVCodecParameters {
            codec_id: AV_CODEC_ID_HEVC,
            extradata,
            ..Default::default()
        };

        let mut bsf = TraceHeadersBsf::new();
        bsf.init(&par).unwrap();
        assert_lines(bsf.log_lines(), &expected_extra, "h265 extradata");

        let pkt = AVPacket::new(&packet_data);
        let out = bsf.filter(&pkt).unwrap().unwrap();
        assert_eq!(out.data(), pkt.data(), "passthrough must be byte-identical");

        // Skip the packet header line and the NAL split lines.
        let start = bsf
            .log_lines()
            .iter()
            .position(|l| l == "Access Unit Delimiter")
            .unwrap();
        let ours = &bsf.log_lines()[start..];
        assert_lines(ours, &expected_pkt, "h265 packet");
    }

    /// Oracle: `ffmpeg -loglevel trace -f mpegvideo -i small.m2v -c copy
    /// -bsf:v trace_headers -f null -` for a 32x32 two-frame MPEG-2 stream
    /// (sequence header/extension extradata; picture headers, picture
    /// coding extensions, slice headers and slice data in the packets).
    /// The av_log prefix is removed and the packet timestamps/flags are the
    /// ones the CLI supplied to the bitstream filter.
    #[test]
    fn mpeg2_trace_matches_oracle() {
        let extradata = hex(concat!("000001b302002013ffffe018000001b5148a00010000"));
        let packet0 = hex(concat!(
            "000001b302002013ffffe018000001b5148a00010000000001b80008004000000100000ffff8000001b58ffff3418000",
            "00010113f0c081f3e081fa601a00202803202882c984300bd218430d0c01312f7494181bd08280760551b92d042e90c2",
            "f14700dd2525057084f45d20400320400290044018940214006600d802e00bc06c016129201a80980a009d28e9c58de8",
            "e4328b250d1881b90dbb1d7d20103f4800c402f002d040fbe040fcd26806658d0034007bc01c00c031090de184201300",
            "3e2180c40744c40620343434944b2572193715d05240a93434bc840d6be50080076089fe2090010099ff77d48207d980",
            "16803100c801f16026010006203100d0985206b00c09a590b969728bc92d21894253f74f65b319500330060050017160",
            "8005e00f4040580ec300a8013803b006e1800d700dd203601890801b009901802021249998ae184cfcb0dd93bf0325a5",
            "2e76d7f5904002f0023004600f520274806600cc01e8067c840160180039013815018e289606468c40152cbd86b676cb",
            "6c3ab8103e8010010402f006402002800d4030260150108036018240c00c40a8424b00d0340764a413000fc959001413",
            "4b2ba0a21e462b17d0185b25250db482001d8227f88240040267fddf0b006400600170207ea802a004200b001e944b01",
            "3003f01d0600e89ac80c496512f10c610c980370c2686200a908b184d0285f2920609a520bd9f5f950207e0802400684",
            "c028020018930030010014219300740512826814210610921242263e4f0c42097bf2d3d92ebef4002d006201a802c007",
            "00800664c00c921842400188084011806000d7e260672c03501d006859403b018144d0de8e1bc00f8346f2171a05b165",
            "ecaf000000010213f50005e00f004e00d0103ef8103f140a00843006c1a5802d21809d081a516e0500332181501080e8",
            "b70c4a700a4074430c2c67e3503462764efaf9082001d8227f88240040267fddeac103ecc10015c01190c0624c018860",
            "1500785e2d21a1a80cc4302b83520636e330d01d62b2523764397903feb600200400410072008c0405a00400270079c0",
            "2a250de59340aece1bbfdb0c01d27ef99793b7cfaeb040fbe04003f004001980240d0076031040fd40280196495f1292",
            "0180686a3270c46470d4137237fd0a7d9cca0011003d00c8103f2b0013005c00dc0765001500c4009804201780ecb211",
            "372404e590d200dc84343030b25203300e98a42525253d3835becdf7bf62080076089fe2090010099ff77c10008001e8",
            "080017005c00a401e80661a016009803001d2004e031268c2cb0300500a060150d26964a0c4161a918523f1852129ecd",
            "b7f7d18100130103efc01b13004c054060007800f43434a0c423e0c261092fcbc9240217fc3f6257755700188207d400",
            "17002600cf24343001f80c4a218d250680e8844c19c9591fa80760540a179896cb41fb9978e081faa081f8a005a01980",
            "8406000e801f82001700c401a130343084184c0139340330c2c0c9480c0c00a5042c4c42467c539ecb67b5040fbe0070",
            "01786006800485802801313401080c000b006200cc033480c406189418054300334a00a725b8d00ab061340b21291a03",
            "748dc8c11e"
        ));
        let packet1 = hex(concat!(
            "000001000057fffb80000001b5811ff34180000001011298003f273af39ea0ff01a3c5be279ea65b0ea03a47388fd84b",
            "3adac007f00b7702076ca60bf01d222806ab3d4ba9801f8fc2f19829fac63403f00e4c51cee49b001fc01d0e671cc7f1",
            "47b6803de033e2dc0fbc01eb1982c14bff93a0000001021298780761d8791d80f5800fe28a2be4eea5390076c78f35d6",
            "cb86ac29b93c4999671aa1d3a8598204ac9c2cd6b6c3d6e47034ee2bb632a66003f8036023c8c7e445969747db0123ce",
            "577c2d996142da650b5ba839c9ec24c03c94cc03d0827be339ce71a454487e3b9ab0172879824950"
        ));
        let expected: Vec<&str> = r#"Extradata
Sequence Header
0           sequence_header_code                                 10110011 = 179
8           horizontal_size_value                            000000100000 = 32
20          vertical_size_value                              000000100000 = 32
32          aspect_ratio_information                                 0001 = 1
36          frame_rate_code                                          0011 = 3
40          bit_rate_value                             111111111111111111 = 262143
58          marker_bit                                                  1 = 1
59          vbv_buffer_size_value                              0000000011 = 3
69          constrained_parameters_flag                                 0 = 0
70          load_intra_quantiser_matrix                                 0 = 0
71          load_non_intra_quantiser_matrix                             0 = 0
Extension Data
0           extension_start_code                                 10110101 = 181
8           extension_start_code_identifier                          0001 = 1
Sequence Extension
12          profile_and_level_indication                         01001000 = 72
20          progressive_sequence                                        1 = 1
21          chroma_format                                              01 = 1
23          horizontal_size_extension                                  00 = 0
25          vertical_size_extension                                    00 = 0
27          bit_rate_extension                               000000000000 = 0
39          marker_bit                                                  1 = 1
40          vbv_buffer_size_extension                            00000000 = 0
48          low_delay                                                   0 = 0
49          frame_rate_extension_n                                     00 = 0
51          frame_rate_extension_d                                  00000 = 0
Packet: 1157 bytes, key frame, no pts, dts 0, duration 48000.
Sequence Header
0           sequence_header_code                                 10110011 = 179
8           horizontal_size_value                            000000100000 = 32
20          vertical_size_value                              000000100000 = 32
32          aspect_ratio_information                                 0001 = 1
36          frame_rate_code                                          0011 = 3
40          bit_rate_value                             111111111111111111 = 262143
58          marker_bit                                                  1 = 1
59          vbv_buffer_size_value                              0000000011 = 3
69          constrained_parameters_flag                                 0 = 0
70          load_intra_quantiser_matrix                                 0 = 0
71          load_non_intra_quantiser_matrix                             0 = 0
Extension Data
0           extension_start_code                                 10110101 = 181
8           extension_start_code_identifier                          0001 = 1
Sequence Extension
12          profile_and_level_indication                         01001000 = 72
20          progressive_sequence                                        1 = 1
21          chroma_format                                              01 = 1
23          horizontal_size_extension                                  00 = 0
25          vertical_size_extension                                    00 = 0
27          bit_rate_extension                               000000000000 = 0
39          marker_bit                                                  1 = 1
40          vbv_buffer_size_extension                            00000000 = 0
48          low_delay                                                   0 = 0
49          frame_rate_extension_n                                     00 = 0
51          frame_rate_extension_d                                  00000 = 0
Group of Pictures Header
0           group_start_code                                     10111000 = 184
8           time_code                           0000000000001000000000000 = 4096
33          closed_gop                                                  1 = 1
34          broken_link                                                 0 = 0
Picture Header
0           picture_start_code                                   00000000 = 0
8           temporal_reference                                 0000000000 = 0
18          picture_coding_type                                       001 = 1
21          vbv_delay                                    1111111111111111 = 65535
37          extra_bit_picture                                           0 = 0
Extension Data
0           extension_start_code                                 10110101 = 181
8           extension_start_code_identifier                          1000 = 8
Picture Coding Extension
12          f_code[0][0]                                             1111 = 15
16          f_code[0][1]                                             1111 = 15
20          f_code[1][0]                                             1111 = 15
24          f_code[1][1]                                             1111 = 15
28          intra_dc_precision                                         00 = 0
30          picture_structure                                          11 = 3
32          top_field_first                                             0 = 0
33          frame_pred_frame_dct                                        1 = 1
34          concealment_motion_vectors                                  0 = 0
35          q_scale_type                                                0 = 0
36          intra_vlc_format                                            0 = 0
37          alternate_scan                                              0 = 0
38          repeat_first_field                                          0 = 0
39          chroma_420_type                                             1 = 1
40          progressive_frame                                           1 = 1
41          composite_display_flag                                      0 = 0
Slice Header
0           slice_vertical_position                              00000001 = 1
8           quantiser_scale_code                                    00010 = 2
13          extra_bit_slice                                             0 = 0
Slice Header
0           slice_vertical_position                              00000010 = 2
8           quantiser_scale_code                                    00010 = 2
13          extra_bit_slice                                             0 = 0
Packet: 232 bytes, no pts, dts 48000, duration 48000.
Picture Header
0           picture_start_code                                   00000000 = 0
8           temporal_reference                                 0000000001 = 1
18          picture_coding_type                                       010 = 2
21          vbv_delay                                    1111111111111111 = 65535
37          full_pel_forward_vector                                     0 = 0
38          forward_f_code                                            111 = 7
41          extra_bit_picture                                           0 = 0
Extension Data
0           extension_start_code                                 10110101 = 181
8           extension_start_code_identifier                          1000 = 8
Picture Coding Extension
12          f_code[0][0]                                             0001 = 1
16          f_code[0][1]                                             0001 = 1
20          f_code[1][0]                                             1111 = 15
24          f_code[1][1]                                             1111 = 15
28          intra_dc_precision                                         00 = 0
30          picture_structure                                          11 = 3
32          top_field_first                                             0 = 0
33          frame_pred_frame_dct                                        1 = 1
34          concealment_motion_vectors                                  0 = 0
35          q_scale_type                                                0 = 0
36          intra_vlc_format                                            0 = 0
37          alternate_scan                                              0 = 0
38          repeat_first_field                                          0 = 0
39          chroma_420_type                                             1 = 1
40          progressive_frame                                           1 = 1
41          composite_display_flag                                      0 = 0
Slice Header
0           slice_vertical_position                              00000001 = 1
8           quantiser_scale_code                                    00010 = 2
13          extra_bit_slice                                             0 = 0
Slice Header
0           slice_vertical_position                              00000010 = 2
8           quantiser_scale_code                                    00010 = 2
13          extra_bit_slice                                             0 = 0"#
            .lines()
            .collect();

        let par = AVCodecParameters {
            codec_id: AV_CODEC_ID_MPEG2VIDEO,
            extradata,
            ..Default::default()
        };

        let mut pkt0 = AVPacket::new(&packet0);
        pkt0.flags = 1; // AV_PKT_FLAG_KEY
        pkt0.dts = 0;
        pkt0.duration = 48000;
        let mut pkt1 = AVPacket::new(&packet1);
        pkt1.dts = 48000;
        pkt1.duration = 48000;

        let mut bsf = TraceHeadersBsf::new();
        bsf.init(&par).unwrap();
        let out0 = bsf.filter(&pkt0).unwrap().unwrap();
        assert_eq!(
            out0.data(),
            pkt0.data(),
            "passthrough must be byte-identical"
        );
        let out1 = bsf.filter(&pkt1).unwrap().unwrap();
        assert_eq!(
            out1.data(),
            pkt1.data(),
            "passthrough must be byte-identical"
        );

        assert_lines(bsf.log_lines(), &expected, "mpeg2");
    }
}
