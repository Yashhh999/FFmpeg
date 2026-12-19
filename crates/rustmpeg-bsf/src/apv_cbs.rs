//! Local subset of the APV Coded Bitstream layer
//! (`libavcodec/cbs_apv.c`, `cbs_apv.h`, `cbs_apv_syntax_template.c`,
//! `libavcodec/apv.h`, release/9.1) used by the `apv_metadata` bitstream
//! filter.
//!
//! APV access units are a `aPv1` signature followed by length-prefixed PBUs
//! (Primary Unit): frame PBUs (primary / non-primary / preview / depth /
//! alpha), access-unit information, metadata and filler.  The C
//! `apv_metadata` filter runs every packet through
//! `ff_cbs_read_packet()` -> `update_fragment()` -> `ff_cbs_write_packet()`,
//! so the read *and* write side of every unit type is needed for a
//! byte-identical port.
//!
//! This module ports:
//! * `cbs_apv_split_fragment` / `cbs_apv_assemble_fragment`;
//! * the full frame syntax (frame info, quantization matrix, tile info,
//!   frame header, tile headers, tile component data and dummy bytes, filler);
//! * access-unit information, metadata (ITU-T T.35, MDCV, CLL, filler,
//!   user-defined, undefined payloads) including the two-pass metadata size
//!   computation;
//! * the PBU header and byte-alignment helpers.
//!
//! The bit-level primitives (`ff_cbs_read_unsigned`, `ff_cbs_read_ue_golomb`,
//! ...) come from [`crate::h264_cbs`] and are shared with the H.264 CBS.

use rustmpeg_bitstream::writer::ff_copy_bits;
use rustmpeg_util::error::{AVERROR_INVALIDDATA, averror};

use crate::h264_cbs::{CbsReader, CbsWriter};

// apv.h constants.
pub(crate) const APV_SIGNATURE: u32 = 0x6150_7631; // MKBETAG('a','P','v','1')
pub(crate) const APV_PBU_PRIMARY_FRAME: u32 = 1;
pub(crate) const APV_PBU_NON_PRIMARY_FRAME: u32 = 2;
pub(crate) const APV_PBU_PREVIEW_FRAME: u32 = 25;
pub(crate) const APV_PBU_DEPTH_FRAME: u32 = 26;
pub(crate) const APV_PBU_ALPHA_FRAME: u32 = 27;
pub(crate) const APV_PBU_ACCESS_UNIT_INFORMATION: u32 = 65;
pub(crate) const APV_PBU_METADATA: u32 = 66;
pub(crate) const APV_PBU_FILLER: u32 = 67;

pub(crate) const APV_MAX_NUM_COMP: usize = 4;
pub(crate) const APV_TR_SIZE: usize = 8;
pub(crate) const APV_MAX_TILE_COUNT: usize = 20 * 20;
pub(crate) const APV_MAX_TILE_COLS: i32 = 20;
pub(crate) const APV_MAX_TILE_ROWS: i32 = 20;

pub(crate) const APV_CHROMA_FORMAT_400: u8 = 0;
pub(crate) const APV_CHROMA_FORMAT_422: u8 = 2;
pub(crate) const APV_CHROMA_FORMAT_444: u8 = 3;
pub(crate) const APV_CHROMA_FORMAT_4444: u8 = 4;

pub(crate) const APV_METADATA_ITU_T_T35: u32 = 4;
pub(crate) const APV_METADATA_MDCV: u32 = 5;
pub(crate) const APV_METADATA_CLL: u32 = 6;
pub(crate) const APV_METADATA_FILLER: u32 = 10;
pub(crate) const APV_METADATA_USER_DEFINED: u32 = 170;

pub(crate) const CBS_APV_MAX_AU_FRAMES: usize = 8;
pub(crate) const CBS_APV_MAX_METADATA_PAYLOADS: usize = 8;

/// `MAX_UINT_BITS(width)` as a u32 (width up to 32).
fn max_uint_bits32(width: i32) -> u32 {
    if width >= 32 {
        u32::MAX
    } else if width <= 0 {
        0
    } else {
        (1u32 << width) - 1
    }
}

/// `MAX_INT_BITS(width)` as a u32 (width up to 32).
fn max_int_bits32(width: i32) -> u32 {
    if width >= 32 {
        i32::MAX as u32
    } else if width <= 0 {
        0
    } else {
        (1u32 << (width - 1)) - 1
    }
}

// ---------------------------------------------------------------------------
// Structures (cbs_apv.h)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ApvPbuHeader {
    pub pbu_type: u8,
    pub group_id: u16,
    pub reserved_zero_8bits: u8,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ApvFiller {
    pub filler_size: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ApvFrameInfo {
    pub profile_idc: u8,
    pub level_idc: u8,
    pub band_idc: u8,
    pub reserved_zero_5bits: u8,
    pub frame_width: u32,
    pub frame_height: u32,
    pub chroma_format_idc: u8,
    pub bit_depth_minus8: u8,
    pub capture_time_distance: u8,
    pub reserved_zero_8bits: u8,
}

#[derive(Clone, Debug)]
pub(crate) struct ApvQuantizationMatrix {
    /// `q_matrix[c][x][y]`
    pub q_matrix: [[[u8; APV_TR_SIZE]; APV_TR_SIZE]; APV_MAX_NUM_COMP],
}

impl Default for ApvQuantizationMatrix {
    fn default() -> Self {
        Self {
            q_matrix: [[[0; APV_TR_SIZE]; APV_TR_SIZE]; APV_MAX_NUM_COMP],
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ApvTileInfo {
    pub tile_width_in_mbs: u32,
    pub tile_height_in_mbs: u32,
    pub tile_size_present_in_fh_flag: u8,
    pub tile_size_in_fh: [u32; APV_MAX_TILE_COUNT],
}

impl Default for ApvTileInfo {
    fn default() -> Self {
        Self {
            tile_width_in_mbs: 0,
            tile_height_in_mbs: 0,
            tile_size_present_in_fh_flag: 0,
            tile_size_in_fh: [0; APV_MAX_TILE_COUNT],
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ApvFrameHeader {
    pub frame_info: ApvFrameInfo,
    pub reserved_zero_8bits: u8,

    pub color_description_present_flag: u8,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub full_range_flag: u8,

    pub use_q_matrix: u8,
    pub quantization_matrix: ApvQuantizationMatrix,

    pub tile_info: ApvTileInfo,

    pub reserved_zero_8bits_2: u8,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ApvTileHeader {
    pub tile_header_size: u16,
    pub tile_index: u16,
    pub tile_data_size: [u32; APV_MAX_NUM_COMP],
    pub tile_qp: [u8; APV_MAX_NUM_COMP],
    pub reserved_zero_8bits: u8,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ApvTile {
    pub tile_header: ApvTileHeader,
    pub tile_data: [Vec<u8>; APV_MAX_NUM_COMP],
    pub tile_dummy_byte: Vec<u8>,
}

#[derive(Clone, Debug)]
pub(crate) struct ApvFrame {
    pub pbu_header: ApvPbuHeader,
    pub frame_header: ApvFrameHeader,
    pub tile_size: [u32; APV_MAX_TILE_COUNT],
    pub tile: [ApvTile; APV_MAX_TILE_COUNT],
    pub filler: ApvFiller,
}

impl Default for ApvFrame {
    fn default() -> Self {
        Self {
            pbu_header: ApvPbuHeader::default(),
            frame_header: ApvFrameHeader::default(),
            tile_size: [0; APV_MAX_TILE_COUNT],
            tile: std::array::from_fn(|_| ApvTile::default()),
            filler: ApvFiller::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ApvAuInfo {
    pub num_frames: u16,
    pub pbu_type: [u8; CBS_APV_MAX_AU_FRAMES],
    pub group_id: [u8; CBS_APV_MAX_AU_FRAMES],
    pub reserved_zero_8bits: [u8; CBS_APV_MAX_AU_FRAMES],
    pub frame_info: [ApvFrameInfo; CBS_APV_MAX_AU_FRAMES],
    pub reserved_zero_8bits_2: u8,
    pub filler: ApvFiller,
}

impl Default for ApvAuInfo {
    fn default() -> Self {
        Self {
            num_frames: 0,
            pbu_type: [0; CBS_APV_MAX_AU_FRAMES],
            group_id: [0; CBS_APV_MAX_AU_FRAMES],
            reserved_zero_8bits: [0; CBS_APV_MAX_AU_FRAMES],
            frame_info: [ApvFrameInfo::default(); CBS_APV_MAX_AU_FRAMES],
            reserved_zero_8bits_2: 0,
            filler: ApvFiller::default(),
        }
    }
}

/// Union member of `APVRawMetadataPayload`.
#[derive(Clone, Debug)]
pub(crate) enum ApvMetadataPayloadData {
    ItuTT35 {
        itu_t_t35_country_code: u8,
        itu_t_t35_country_code_extension: u8,
        data: Vec<u8>,
    },
    Mdcv {
        primary_chromaticity_x: [u16; 3],
        primary_chromaticity_y: [u16; 3],
        white_point_chromaticity_x: u16,
        white_point_chromaticity_y: u16,
        max_mastering_luminance: u32,
        min_mastering_luminance: u32,
    },
    Cll {
        max_cll: u16,
        max_fall: u16,
    },
    Filler,
    UserDefined {
        uuid: [u8; 16],
        data: Vec<u8>,
    },
    Undefined {
        data: Vec<u8>,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct ApvMetadataPayload {
    pub payload_type: u32,
    pub payload_size: u32,
    pub data: ApvMetadataPayloadData,
}

impl Default for ApvMetadataPayload {
    fn default() -> Self {
        Self {
            payload_type: 0,
            payload_size: 0,
            data: ApvMetadataPayloadData::Undefined { data: Vec::new() },
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ApvMetadata {
    pub pbu_header: ApvPbuHeader,
    pub metadata_size: u32,
    pub metadata_count: u32,
    pub payloads: [ApvMetadataPayload; CBS_APV_MAX_METADATA_PAYLOADS],
    pub filler: ApvFiller,
}

impl Default for ApvMetadata {
    fn default() -> Self {
        Self {
            pbu_header: ApvPbuHeader::default(),
            metadata_size: 0,
            metadata_count: 0,
            payloads: std::array::from_fn(|_| ApvMetadataPayload::default()),
            filler: ApvFiller::default(),
        }
    }
}

/// `CodedBitstreamAPVContext`.
#[derive(Clone, Debug, Default)]
pub(crate) struct ApvCbsContext {
    pub bit_depth: i32,
    pub num_comp: i32,
    pub num_tiles: u16,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// `cbs_apv_get_num_comp`.
fn get_num_comp(fh: &ApvFrameHeader) -> i32 {
    match fh.frame_info.chroma_format_idc {
        APV_CHROMA_FORMAT_400 => 1,
        APV_CHROMA_FORMAT_422 | APV_CHROMA_FORMAT_444 => 3,
        APV_CHROMA_FORMAT_4444 => 4,
        _ => 0, // C: av_unreachable
    }
}

/// `cbs_apv_derive_tile_info`.
fn derive_tile_info(
    ctx: &mut ApvCbsContext,
    frame_width: u32,
    frame_height: u32,
    tile_width_in_mbs: u32,
    tile_height_in_mbs: u32,
) {
    let frame_width_in_mbs = (frame_width + 15) / 16;
    let frame_height_in_mbs = (frame_height + 15) / 16;
    let tile_cols =
        (frame_width_in_mbs as i32 + tile_width_in_mbs as i32 - 1) / tile_width_in_mbs as i32;
    let tile_rows =
        (frame_height_in_mbs as i32 + tile_height_in_mbs as i32 - 1) / tile_height_in_mbs as i32;
    // av_assert0(tile_cols <= APV_MAX_TILE_COLS && tile_rows <= APV_MAX_TILE_ROWS);
    ctx.num_tiles = (tile_cols * tile_rows) as u16;
}

/// `infer()` on the write side.
fn infer<T: PartialEq>(current: T, expected: T) -> Result<(), i32> {
    if current != expected {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// pbu_header / byte_alignment / filler
// ---------------------------------------------------------------------------

fn read_pbu_header(r: &mut CbsReader) -> Result<ApvPbuHeader, i32> {
    let mut c = ApvPbuHeader::default();
    c.pbu_type = r.ub(8)? as u8;
    c.group_id = r.ub(16)? as u16;
    c.reserved_zero_8bits = r.u(8, 0, 0)? as u8;
    Ok(c)
}

fn write_pbu_header(w: &mut CbsWriter, c: &ApvPbuHeader) -> Result<(), i32> {
    w.ub(8, u32::from(c.pbu_type))?;
    w.ub(16, u32::from(c.group_id))?;
    w.u(8, u32::from(c.reserved_zero_8bits), 0, 0)?;
    Ok(())
}

fn read_byte_alignment(r: &mut CbsReader) -> Result<(), i32> {
    while r.byte_alignment() != 0 {
        r.fixed(1, 0)?; // alignment_bit_equal_to_zero
    }
    Ok(())
}

fn write_byte_alignment(w: &mut CbsWriter) -> Result<(), i32> {
    while w.put_bits_count() % 8 != 0 {
        w.fixed(1, 0)?;
    }
    Ok(())
}

fn read_filler(r: &mut CbsReader) -> Result<ApvFiller, i32> {
    let mut c = ApvFiller::default();
    while r.show_byte() == 0xff {
        r.fixed(8, 0xff)?;
        c.filler_size += 1;
    }
    Ok(c)
}

fn write_filler(w: &mut CbsWriter, c: &ApvFiller) -> Result<(), i32> {
    for _ in 0..c.filler_size {
        w.fixed(8, 0xff)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// frame_info
// ---------------------------------------------------------------------------

fn read_frame_info(r: &mut CbsReader) -> Result<ApvFrameInfo, i32> {
    let mut c = ApvFrameInfo::default();
    c.profile_idc = r.ub(8)? as u8;
    c.level_idc = r.ub(8)? as u8;
    c.band_idc = r.ub(3)? as u8;
    c.reserved_zero_5bits = r.u(5, 0, 0)? as u8;
    c.frame_width = r.u(24, 1, max_uint_bits32(24))?;
    c.frame_height = r.u(24, 1, max_uint_bits32(24))?;
    c.chroma_format_idc = r.u(4, 0, 4)? as u8;
    if c.chroma_format_idc == 1 {
        // "chroma_format_idc 1 for 4:2:0 is not allowed in APV."
        return Err(AVERROR_INVALIDDATA);
    }
    c.bit_depth_minus8 = r.u(4, 2, 8)? as u8;
    c.capture_time_distance = r.ub(8)? as u8;
    c.reserved_zero_8bits = r.u(8, 0, 0)? as u8;
    Ok(c)
}

fn write_frame_info(w: &mut CbsWriter, c: &ApvFrameInfo) -> Result<(), i32> {
    w.ub(8, u32::from(c.profile_idc))?;
    w.ub(8, u32::from(c.level_idc))?;
    w.ub(3, u32::from(c.band_idc))?;
    w.u(5, u32::from(c.reserved_zero_5bits), 0, 0)?;
    w.u(24, c.frame_width, 1, max_uint_bits32(24))?;
    w.u(24, c.frame_height, 1, max_uint_bits32(24))?;
    w.u(4, u32::from(c.chroma_format_idc), 0, 4)?;
    if c.chroma_format_idc == 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    w.u(4, u32::from(c.bit_depth_minus8), 2, 8)?;
    w.ub(8, u32::from(c.capture_time_distance))?;
    w.u(8, u32::from(c.reserved_zero_8bits), 0, 0)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// quantization matrix / tile info / frame header
// ---------------------------------------------------------------------------

fn read_quantization_matrix(
    r: &mut CbsReader,
    priv_: &ApvCbsContext,
) -> Result<ApvQuantizationMatrix, i32> {
    let mut c = ApvQuantizationMatrix::default();
    for comp in 0..priv_.num_comp as usize {
        for y in 0..APV_TR_SIZE {
            for x in 0..APV_TR_SIZE {
                c.q_matrix[comp][x][y] = r.u(8, 1, 255)? as u8;
            }
        }
    }
    Ok(c)
}

fn write_quantization_matrix(
    w: &mut CbsWriter,
    c: &ApvQuantizationMatrix,
    priv_: &ApvCbsContext,
) -> Result<(), i32> {
    for comp in 0..priv_.num_comp as usize {
        for y in 0..APV_TR_SIZE {
            for x in 0..APV_TR_SIZE {
                w.u(8, u32::from(c.q_matrix[comp][x][y]), 1, 255)?;
            }
        }
    }
    Ok(())
}

fn read_tile_info(
    r: &mut CbsReader,
    c: &mut ApvTileInfo,
    fh: &ApvFrameInfo,
    priv_: &mut ApvCbsContext,
) -> Result<(), i32> {
    let frame_width_in_mbs = (fh.frame_width + 15) / 16;
    let frame_height_in_mbs = (fh.frame_height + 15) / 16;
    let min_tile_width =
        (frame_width_in_mbs + APV_MAX_TILE_COLS as u32 - 1) / APV_MAX_TILE_COLS as u32;
    let min_tile_height =
        (frame_height_in_mbs + APV_MAX_TILE_ROWS as u32 - 1) / APV_MAX_TILE_ROWS as u32;

    c.tile_width_in_mbs = r.u(20, min_tile_width, max_uint_bits32(20))?;
    c.tile_height_in_mbs = r.u(20, min_tile_height, max_uint_bits32(20))?;
    c.tile_size_present_in_fh_flag = r.ub(1)? as u8;

    derive_tile_info(
        priv_,
        fh.frame_width,
        fh.frame_height,
        c.tile_width_in_mbs,
        c.tile_height_in_mbs,
    );

    if c.tile_size_present_in_fh_flag != 0 {
        for t in 0..priv_.num_tiles as usize {
            c.tile_size_in_fh[t] = r.u(32, 10, max_uint_bits32(32))?;
        }
    }

    Ok(())
}

fn write_tile_info(
    w: &mut CbsWriter,
    c: &ApvTileInfo,
    fh: &ApvFrameInfo,
    priv_: &mut ApvCbsContext,
) -> Result<(), i32> {
    let frame_width_in_mbs = (fh.frame_width + 15) / 16;
    let frame_height_in_mbs = (fh.frame_height + 15) / 16;
    let min_tile_width =
        (frame_width_in_mbs + APV_MAX_TILE_COLS as u32 - 1) / APV_MAX_TILE_COLS as u32;
    let min_tile_height =
        (frame_height_in_mbs + APV_MAX_TILE_ROWS as u32 - 1) / APV_MAX_TILE_ROWS as u32;

    w.u(20, c.tile_width_in_mbs, min_tile_width, max_uint_bits32(20))?;
    w.u(
        20,
        c.tile_height_in_mbs,
        min_tile_height,
        max_uint_bits32(20),
    )?;
    w.ub(1, u32::from(c.tile_size_present_in_fh_flag))?;

    derive_tile_info(
        priv_,
        fh.frame_width,
        fh.frame_height,
        c.tile_width_in_mbs,
        c.tile_height_in_mbs,
    );

    if c.tile_size_present_in_fh_flag != 0 {
        for t in 0..priv_.num_tiles as usize {
            w.u(32, c.tile_size_in_fh[t], 10, max_uint_bits32(32))?;
        }
    }

    Ok(())
}

fn read_frame_header(
    r: &mut CbsReader,
    c: &mut ApvFrameHeader,
    priv_: &mut ApvCbsContext,
) -> Result<(), i32> {
    c.frame_info = read_frame_info(r)?;
    c.reserved_zero_8bits = r.u(8, 0, 0)? as u8;

    c.color_description_present_flag = r.ub(1)? as u8;
    if c.color_description_present_flag != 0 {
        c.color_primaries = r.ub(8)? as u8;
        c.transfer_characteristics = r.ub(8)? as u8;
        c.matrix_coefficients = r.ub(8)? as u8;
        c.full_range_flag = r.ub(1)? as u8;
    } else {
        c.color_primaries = 2;
        c.transfer_characteristics = 2;
        c.matrix_coefficients = 2;
        c.full_range_flag = 0;
    }

    priv_.bit_depth = i32::from(c.frame_info.bit_depth_minus8) + 8;
    priv_.num_comp = get_num_comp(c);

    c.use_q_matrix = r.ub(1)? as u8;
    if c.use_q_matrix != 0 {
        c.quantization_matrix = read_quantization_matrix(r, priv_)?;
    } else {
        for comp in 0..priv_.num_comp as usize {
            for y in 0..APV_TR_SIZE {
                for x in 0..APV_TR_SIZE {
                    // C's infer() on read just assigns the value; the index
                    // order here is the literal (swapped) one from upstream.
                    c.quantization_matrix.q_matrix[comp][y][x] = 16;
                }
            }
        }
    }

    let frame_info = c.frame_info;
    read_tile_info(r, &mut c.tile_info, &frame_info, priv_)?;

    c.reserved_zero_8bits_2 = r.u(8, 0, 0)? as u8;

    read_byte_alignment(r)?;
    Ok(())
}

fn write_frame_header(
    w: &mut CbsWriter,
    c: &ApvFrameHeader,
    priv_: &mut ApvCbsContext,
) -> Result<(), i32> {
    write_frame_info(w, &c.frame_info)?;
    w.u(8, u32::from(c.reserved_zero_8bits), 0, 0)?;

    w.ub(1, u32::from(c.color_description_present_flag))?;
    if c.color_description_present_flag != 0 {
        w.ub(8, u32::from(c.color_primaries))?;
        w.ub(8, u32::from(c.transfer_characteristics))?;
        w.ub(8, u32::from(c.matrix_coefficients))?;
        w.ub(1, u32::from(c.full_range_flag))?;
    } else {
        infer(c.color_primaries, 2)?;
        infer(c.transfer_characteristics, 2)?;
        infer(c.matrix_coefficients, 2)?;
        infer(c.full_range_flag, 0)?;
    }

    priv_.bit_depth = i32::from(c.frame_info.bit_depth_minus8) + 8;
    priv_.num_comp = get_num_comp(c);

    w.ub(1, u32::from(c.use_q_matrix))?;
    if c.use_q_matrix != 0 {
        write_quantization_matrix(w, &c.quantization_matrix, priv_)?;
    } else {
        for comp in 0..priv_.num_comp as usize {
            for y in 0..APV_TR_SIZE {
                for x in 0..APV_TR_SIZE {
                    infer(c.quantization_matrix.q_matrix[comp][y][x], 16)?;
                }
            }
        }
    }

    write_tile_info(w, &c.tile_info, &c.frame_info, priv_)?;

    w.u(8, u32::from(c.reserved_zero_8bits_2), 0, 0)?;

    write_byte_alignment(w)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// tiles
// ---------------------------------------------------------------------------

fn read_tile_header(
    r: &mut CbsReader,
    c: &mut ApvTileHeader,
    tile_idx: i32,
    tile_size: u32,
    priv_: &ApvCbsContext,
) -> Result<(), i32> {
    let expected_tile_header_size = 4 + priv_.num_comp as u16 * (4 + 1) + 1;

    c.tile_header_size = r.u(
        16,
        u32::from(expected_tile_header_size),
        u32::from(expected_tile_header_size),
    )? as u16;
    c.tile_index = r.u(16, tile_idx as u32, tile_idx as u32)? as u16;

    if tile_size < u32::from(c.tile_header_size) {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut tile_size_remaining = tile_size - u32::from(c.tile_header_size);
    for comp in 0..priv_.num_comp as usize {
        c.tile_data_size[comp] = r.u(32, 1, tile_size_remaining)?;
        tile_size_remaining -= c.tile_data_size[comp];
    }

    let max_qp = (3 + priv_.bit_depth * 6) as u8;
    for comp in 0..priv_.num_comp as usize {
        c.tile_qp[comp] = r.u(8, 0, u32::from(max_qp))? as u8;
    }

    c.reserved_zero_8bits = r.u(8, 0, 0)? as u8;
    Ok(())
}

fn write_tile_header(
    w: &mut CbsWriter,
    c: &ApvTileHeader,
    tile_idx: i32,
    tile_size: u32,
    priv_: &ApvCbsContext,
) -> Result<(), i32> {
    let expected_tile_header_size = 4 + priv_.num_comp as u16 * (4 + 1) + 1;

    w.u(
        16,
        u32::from(c.tile_header_size),
        u32::from(expected_tile_header_size),
        u32::from(expected_tile_header_size),
    )?;
    w.u(
        16,
        u32::from(c.tile_index),
        tile_idx as u32,
        tile_idx as u32,
    )?;

    if tile_size < u32::from(c.tile_header_size) {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut tile_size_remaining = tile_size - u32::from(c.tile_header_size);
    for comp in 0..priv_.num_comp as usize {
        w.u(32, c.tile_data_size[comp], 1, tile_size_remaining)?;
        tile_size_remaining -= c.tile_data_size[comp];
    }

    let max_qp = (3 + priv_.bit_depth * 6) as u8;
    for comp in 0..priv_.num_comp as usize {
        w.u(8, u32::from(c.tile_qp[comp]), 0, u32::from(max_qp))?;
    }

    w.u(8, u32::from(c.reserved_zero_8bits), 0, 0)?;
    Ok(())
}

fn read_tile(
    r: &mut CbsReader,
    c: &mut ApvTile,
    tile_idx: i32,
    tile_size: u32,
    priv_: &ApvCbsContext,
) -> Result<(), i32> {
    read_tile_header(r, &mut c.tile_header, tile_idx, tile_size, priv_)?;

    let mut data_size = 0u32;
    for comp in 0..priv_.num_comp as usize {
        let comp_size = c.tile_header.tile_data_size[comp];
        // int pos = get_bits_count(rw); av_assert0(pos % 8 == 0);
        if r.byte_alignment() != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if i64::from(r.bits_left()) < 8i64 * i64::from(comp_size) {
            return Err(AVERROR_INVALIDDATA);
        }
        let start = (r.position() / 8) as usize;
        let bytes = &r.buffer()[start..start + comp_size as usize];
        c.tile_data[comp] = bytes.to_vec();
        r.skip_bits_long((8 * comp_size) as i32);
        data_size += comp_size;
    }

    // av_assert0(tile_size >= tile_header_size + data_size);
    let padding_size =
        tile_size.saturating_sub(u32::from(c.tile_header.tile_header_size) + data_size);

    if padding_size > 0 {
        if i64::from(r.bits_left()) < 8i64 * i64::from(padding_size) {
            return Err(AVERROR_INVALIDDATA);
        }
        let start = (r.position() / 8) as usize;
        c.tile_dummy_byte = r.buffer()[start..start + padding_size as usize].to_vec();
        r.skip_bits_long((8 * padding_size) as i32);
    }

    Ok(())
}

fn write_tile(
    w: &mut CbsWriter,
    c: &ApvTile,
    tile_idx: i32,
    tile_size: u32,
    priv_: &ApvCbsContext,
) -> Result<(), i32> {
    write_tile_header(w, &c.tile_header, tile_idx, tile_size, priv_)?;

    let mut data_size = 0u32;
    for comp in 0..priv_.num_comp as usize {
        let comp_size = c.tile_header.tile_data_size[comp];
        ff_copy_bits(&mut w.pb, &c.tile_data[comp], (comp_size as i32) * 8);
        data_size += comp_size;
    }

    let padding_size =
        tile_size.saturating_sub(u32::from(c.tile_header.tile_header_size) + data_size);

    if padding_size > 0 {
        ff_copy_bits(&mut w.pb, &c.tile_dummy_byte, (padding_size as i32) * 8);
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// frame
// ---------------------------------------------------------------------------

fn read_frame(r: &mut CbsReader, c: &mut ApvFrame, priv_: &mut ApvCbsContext) -> Result<(), i32> {
    c.pbu_header = read_pbu_header(r)?;
    read_frame_header(r, &mut c.frame_header, priv_)?;

    for t in 0..priv_.num_tiles as usize {
        c.tile_size[t] = r.u(32, 10, max_int_bits32(32))?;
        let tile_size = c.tile_size[t];
        let mut tile = std::mem::take(&mut c.tile[t]);
        let res = read_tile(r, &mut tile, t as i32, tile_size, priv_);
        c.tile[t] = tile;
        res?;
    }

    c.filler = read_filler(r)?;
    Ok(())
}

fn write_frame(w: &mut CbsWriter, c: &mut ApvFrame, priv_: &mut ApvCbsContext) -> Result<(), i32> {
    // Calculate tile sizes from header, components and padding before
    // writing any of them.
    derive_tile_info(
        priv_,
        c.frame_header.frame_info.frame_width,
        c.frame_header.frame_info.frame_height,
        c.frame_header.tile_info.tile_width_in_mbs,
        c.frame_header.tile_info.tile_height_in_mbs,
    );
    priv_.num_comp = get_num_comp(&c.frame_header);

    for t in 0..priv_.num_tiles as usize {
        let tile = &c.tile[t];
        let mut size = u32::from(tile.tile_header.tile_header_size);
        for comp in 0..priv_.num_comp as usize {
            size += tile.tile_header.tile_data_size[comp];
        }
        size += tile.tile_dummy_byte.len() as u32;

        c.tile_size[t] = size;
        if c.frame_header.tile_info.tile_size_present_in_fh_flag != 0 {
            c.frame_header.tile_info.tile_size_in_fh[t] = size;
        }
    }

    write_pbu_header(w, &c.pbu_header)?;
    write_frame_header(w, &c.frame_header, priv_)?;

    for t in 0..priv_.num_tiles as usize {
        let tile_size = c.tile_size[t];
        w.u(32, tile_size, 10, max_int_bits32(32))?;
        let tile = c.tile[t].clone();
        write_tile(w, &tile, t as i32, tile_size, priv_)?;
    }

    write_filler(w, &c.filler)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// access unit information
// ---------------------------------------------------------------------------

fn read_au_info(r: &mut CbsReader, c: &mut ApvAuInfo) -> Result<(), i32> {
    c.num_frames = r.u(16, 1, CBS_APV_MAX_AU_FRAMES as u32)? as u16;

    for i in 0..c.num_frames as usize {
        c.pbu_type[i] = r.ub(8)? as u8;
        c.group_id[i] = r.ub(8)? as u8;
        c.reserved_zero_8bits[i] = r.u(8, 0, 0)? as u8;
        c.frame_info[i] = read_frame_info(r)?;
    }

    c.reserved_zero_8bits_2 = r.u(8, 0, 0)? as u8;
    Ok(())
}

fn write_au_info(w: &mut CbsWriter, c: &ApvAuInfo) -> Result<(), i32> {
    w.u(16, u32::from(c.num_frames), 1, CBS_APV_MAX_AU_FRAMES as u32)?;

    for i in 0..c.num_frames as usize {
        w.ub(8, u32::from(c.pbu_type[i]))?;
        w.ub(8, u32::from(c.group_id[i]))?;
        w.u(8, u32::from(c.reserved_zero_8bits[i]), 0, 0)?;
        write_frame_info(w, &c.frame_info[i])?;
    }

    w.u(8, u32::from(c.reserved_zero_8bits_2), 0, 0)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// metadata
// ---------------------------------------------------------------------------

fn read_metadata_itu_t_t35(
    r: &mut CbsReader,
    payload_size: usize,
) -> Result<ApvMetadataPayloadData, i32> {
    let mut read_size = payload_size.wrapping_sub(1);

    let itu_t_t35_country_code = r.ub(8)? as u8;

    if payload_size < 1 + usize::from(itu_t_t35_country_code == 0xff) {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut itu_t_t35_country_code_extension = 0u8;
    if itu_t_t35_country_code == 0xff {
        itu_t_t35_country_code_extension = r.ub(8)? as u8;
        read_size = read_size.wrapping_sub(1);
    }

    let mut data = Vec::with_capacity(read_size);
    for _ in 0..read_size {
        data.push(r.u(8, 0x00, 0xff)? as u8);
    }

    Ok(ApvMetadataPayloadData::ItuTT35 {
        itu_t_t35_country_code,
        itu_t_t35_country_code_extension,
        data,
    })
}

fn write_metadata_itu_t_t35(
    w: &mut CbsWriter,
    c: &ApvMetadataPayloadData,
    payload_size: usize,
) -> Result<(), i32> {
    let ApvMetadataPayloadData::ItuTT35 {
        itu_t_t35_country_code,
        itu_t_t35_country_code_extension,
        data,
    } = c
    else {
        return Err(AVERROR_INVALIDDATA);
    };
    let mut read_size = payload_size.wrapping_sub(1);

    w.ub(8, u32::from(*itu_t_t35_country_code))?;

    if payload_size < 1 + usize::from(*itu_t_t35_country_code == 0xff) {
        return Err(AVERROR_INVALIDDATA);
    }

    if *itu_t_t35_country_code == 0xff {
        w.ub(8, u32::from(*itu_t_t35_country_code_extension))?;
        read_size = read_size.wrapping_sub(1);
    }

    if data.len() != read_size {
        // "Write size mismatch"
        return Err(averror_einval());
    }

    for &b in data {
        w.u(8, u32::from(b), 0x00, 0xff)?;
    }

    Ok(())
}

fn averror_einval() -> i32 {
    rustmpeg_util::error::averror(22)
}

fn read_metadata_mdcv(r: &mut CbsReader) -> Result<ApvMetadataPayloadData, i32> {
    let mut primary_chromaticity_x = [0u16; 3];
    let mut primary_chromaticity_y = [0u16; 3];
    for i in 0..3 {
        primary_chromaticity_x[i] = r.ub(16)? as u16;
        primary_chromaticity_y[i] = r.ub(16)? as u16;
    }
    let white_point_chromaticity_x = r.ub(16)? as u16;
    let white_point_chromaticity_y = r.ub(16)? as u16;
    let max_mastering_luminance = r.ub(32)?;
    let min_mastering_luminance = r.ub(32)?;
    Ok(ApvMetadataPayloadData::Mdcv {
        primary_chromaticity_x,
        primary_chromaticity_y,
        white_point_chromaticity_x,
        white_point_chromaticity_y,
        max_mastering_luminance,
        min_mastering_luminance,
    })
}

fn write_metadata_mdcv(w: &mut CbsWriter, c: &ApvMetadataPayloadData) -> Result<(), i32> {
    let ApvMetadataPayloadData::Mdcv {
        primary_chromaticity_x,
        primary_chromaticity_y,
        white_point_chromaticity_x,
        white_point_chromaticity_y,
        max_mastering_luminance,
        min_mastering_luminance,
    } = c
    else {
        return Err(AVERROR_INVALIDDATA);
    };
    for i in 0..3 {
        w.ub(16, u32::from(primary_chromaticity_x[i]))?;
        w.ub(16, u32::from(primary_chromaticity_y[i]))?;
    }
    w.ub(16, u32::from(*white_point_chromaticity_x))?;
    w.ub(16, u32::from(*white_point_chromaticity_y))?;
    w.ub(32, *max_mastering_luminance)?;
    w.ub(32, *min_mastering_luminance)?;
    Ok(())
}

fn read_metadata_cll(r: &mut CbsReader) -> Result<ApvMetadataPayloadData, i32> {
    Ok(ApvMetadataPayloadData::Cll {
        max_cll: r.ub(16)? as u16,
        max_fall: r.ub(16)? as u16,
    })
}

fn write_metadata_cll(w: &mut CbsWriter, c: &ApvMetadataPayloadData) -> Result<(), i32> {
    let ApvMetadataPayloadData::Cll { max_cll, max_fall } = c else {
        return Err(AVERROR_INVALIDDATA);
    };
    w.ub(16, u32::from(*max_cll))?;
    w.ub(16, u32::from(*max_fall))?;
    Ok(())
}

fn read_metadata_filler(
    r: &mut CbsReader,
    payload_size: usize,
) -> Result<ApvMetadataPayloadData, i32> {
    for _ in 0..payload_size {
        r.fixed(8, 0xff)?;
    }
    Ok(ApvMetadataPayloadData::Filler)
}

fn write_metadata_filler(w: &mut CbsWriter, payload_size: usize) -> Result<(), i32> {
    for _ in 0..payload_size {
        w.fixed(8, 0xff)?;
    }
    Ok(())
}

fn read_metadata_user_defined(
    r: &mut CbsReader,
    payload_size: usize,
) -> Result<ApvMetadataPayloadData, i32> {
    if payload_size < 16 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut uuid = [0u8; 16];
    for b in &mut uuid {
        *b = r.ub(8)? as u8;
    }
    let mut data = Vec::with_capacity(payload_size - 16);
    for _ in 16..payload_size {
        data.push(r.u(8, 0x00, 0xff)? as u8);
    }
    Ok(ApvMetadataPayloadData::UserDefined { uuid, data })
}

fn write_metadata_user_defined(
    w: &mut CbsWriter,
    c: &ApvMetadataPayloadData,
    payload_size: usize,
) -> Result<(), i32> {
    let ApvMetadataPayloadData::UserDefined { uuid, data } = c else {
        return Err(AVERROR_INVALIDDATA);
    };
    if payload_size < 16 {
        return Err(AVERROR_INVALIDDATA);
    }
    for &b in uuid {
        w.ub(8, u32::from(b))?;
    }
    if data.len() != payload_size - 16 {
        return Err(averror_einval());
    }
    for &b in data {
        w.u(8, u32::from(b), 0x00, 0xff)?;
    }
    Ok(())
}

fn read_metadata_undefined(
    r: &mut CbsReader,
    payload_size: usize,
) -> Result<ApvMetadataPayloadData, i32> {
    let mut data = Vec::with_capacity(payload_size);
    for _ in 0..payload_size {
        data.push(r.u(8, 0x00, 0xff)? as u8);
    }
    Ok(ApvMetadataPayloadData::Undefined { data })
}

fn write_metadata_undefined(
    w: &mut CbsWriter,
    c: &ApvMetadataPayloadData,
    payload_size: usize,
) -> Result<(), i32> {
    let ApvMetadataPayloadData::Undefined { data } = c else {
        return Err(AVERROR_INVALIDDATA);
    };
    if data.len() != payload_size {
        return Err(averror_einval());
    }
    for &b in data {
        w.u(8, u32::from(b), 0x00, 0xff)?;
    }
    Ok(())
}

fn read_metadata_payload(r: &mut CbsReader, c: &mut ApvMetadataPayload) -> Result<(), i32> {
    let payload_size = c.payload_size as usize;
    c.data = match c.payload_type {
        APV_METADATA_ITU_T_T35 => read_metadata_itu_t_t35(r, payload_size)?,
        APV_METADATA_MDCV => read_metadata_mdcv(r)?,
        APV_METADATA_CLL => read_metadata_cll(r)?,
        APV_METADATA_FILLER => read_metadata_filler(r, payload_size)?,
        APV_METADATA_USER_DEFINED => read_metadata_user_defined(r, payload_size)?,
        _ => read_metadata_undefined(r, payload_size)?,
    };
    Ok(())
}

fn write_metadata_payload(w: &mut CbsWriter, c: &ApvMetadataPayload) -> Result<(), i32> {
    let payload_size = c.payload_size as usize;
    match c.payload_type {
        APV_METADATA_ITU_T_T35 => write_metadata_itu_t_t35(w, &c.data, payload_size),
        APV_METADATA_MDCV => write_metadata_mdcv(w, &c.data),
        APV_METADATA_CLL => write_metadata_cll(w, &c.data),
        APV_METADATA_FILLER => write_metadata_filler(w, payload_size),
        APV_METADATA_USER_DEFINED => write_metadata_user_defined(w, &c.data, payload_size),
        _ => write_metadata_undefined(w, &c.data, payload_size),
    }
}

fn read_metadata(r: &mut CbsReader, c: &mut ApvMetadata) -> Result<(), i32> {
    c.pbu_header = read_pbu_header(r)?;

    c.metadata_size = r.ub(32)?;

    let mut metadata_bytes_left = c.metadata_size;

    for p in 0..CBS_APV_MAX_METADATA_PAYLOADS {
        let pl = &mut c.payloads[p];
        let mut tmp;

        pl.payload_type = 0;
        while r.show_byte() == 0xff {
            r.fixed(8, 0xff)?;
            pl.payload_type += 255;
            metadata_bytes_left = metadata_bytes_left.wrapping_sub(1);
        }
        tmp = r.u(8, 0, 254)?;
        pl.payload_type += tmp;
        metadata_bytes_left = metadata_bytes_left.wrapping_sub(1);

        pl.payload_size = 0;
        while r.show_byte() == 0xff {
            r.fixed(8, 0xff)?;
            pl.payload_size += 255;
            metadata_bytes_left = metadata_bytes_left.wrapping_sub(1);
        }
        tmp = r.u(8, 0, 254)?;
        pl.payload_size += tmp;
        metadata_bytes_left = metadata_bytes_left.wrapping_sub(1);

        if pl.payload_size > metadata_bytes_left {
            return Err(AVERROR_INVALIDDATA);
        }

        c.metadata_count = p as u32 + 1;

        read_metadata_payload(r, pl)?;

        metadata_bytes_left = metadata_bytes_left.wrapping_sub(pl.payload_size);
        if metadata_bytes_left == 0 {
            break;
        }
    }

    c.filler = read_filler(r)?;
    Ok(())
}

/// Writes the metadata payload type/size bytes (the `while (tmp >= 255)`
/// loops of the template).
fn write_metadata_type_size(w: &mut CbsWriter, mut tmp: u32) -> Result<(), i32> {
    while tmp >= 255 {
        w.fixed(8, 0xff)?;
        tmp -= 255;
    }
    w.u(8, tmp, 0, 254)?;
    Ok(())
}

fn write_metadata(w: &mut CbsWriter, c: &ApvMetadata) -> Result<(), i32> {
    // The C template saves the writer state after the PBU header and runs the
    // metadata body twice: the first pass computes metadata_size and the
    // per-payload sizes, the second writes them.  A clone of the writer is
    // the exact equivalent of the `*rw = metadata_start_state` restore.
    let mut md = c.clone();

    write_pbu_header(w, &md.pbu_header)?;
    let body_start = w.put_bits_count();

    let mut probe = w.clone();
    probe.u(32, 0, 0, u32::MAX)?;
    for p in 0..md.metadata_count as usize {
        let pl = &md.payloads[p];
        write_metadata_type_size(&mut probe, pl.payload_type)?;
        write_metadata_type_size(&mut probe, pl.payload_size)?;
        let payload_start = probe.put_bits_count();
        write_metadata_payload(&mut probe, pl)?;
        md.payloads[p].payload_size = ((probe.put_bits_count() - payload_start) / 8) as u32;
    }
    md.metadata_size = ((probe.put_bits_count() - body_start) / 8 - 4) as u32;

    // Second pass: the real write.
    w.u(32, md.metadata_size, 0, u32::MAX)?;
    for p in 0..md.metadata_count as usize {
        let pl = &md.payloads[p];
        write_metadata_type_size(w, pl.payload_type)?;
        write_metadata_type_size(w, pl.payload_size)?;
        write_metadata_payload(w, pl)?;
    }

    write_filler(w, &md.filler)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Unit / fragment pipeline
// ---------------------------------------------------------------------------

/// Parsed content of one APV PBU.
#[derive(Clone, Debug)]
pub(crate) enum ApvUnitContent {
    Frame(Box<ApvFrame>),
    AuInfo(Box<ApvAuInfo>),
    Metadata(Box<ApvMetadata>),
    Filler(ApvFiller),
}

/// One `CodedBitstreamUnit`: the PBU payload and its parsed content.
#[derive(Clone, Debug)]
pub(crate) struct ApvUnit {
    pub type_: u32,
    pub data: Vec<u8>,
    pub content: ApvUnitContent,
}

fn is_frame_type(type_: u32) -> bool {
    (APV_PBU_PRIMARY_FRAME..=APV_PBU_ALPHA_FRAME).contains(&type_)
}

/// `cbs_apv_read_unit`.
pub(crate) fn read_unit(
    ctx: &mut ApvCbsContext,
    type_: u32,
    data: &[u8],
) -> Result<ApvUnitContent, i32> {
    let mut r = CbsReader::new(data);
    let content = if is_frame_type(type_) {
        let mut frame = ApvFrame::default();
        read_frame(&mut r, &mut frame, ctx)?;
        ApvUnitContent::Frame(Box::new(frame))
    } else {
        match type_ {
            APV_PBU_ACCESS_UNIT_INFORMATION => {
                let mut info = ApvAuInfo::default();
                read_au_info(&mut r, &mut info)?;
                ApvUnitContent::AuInfo(Box::new(info))
            }
            APV_PBU_METADATA => {
                let mut md = ApvMetadata::default();
                read_metadata(&mut r, &mut md)?;
                ApvUnitContent::Metadata(Box::new(md))
            }
            APV_PBU_FILLER => ApvUnitContent::Filler(read_filler(&mut r)?),
            _ => return Err(enosys()),
        }
    };
    Ok(content)
}

/// `cbs_apv_write_unit`.
pub(crate) fn write_unit(ctx: &mut ApvCbsContext, unit: &mut ApvUnit) -> Result<Vec<u8>, i32> {
    let mut w = CbsWriter::new();
    match &mut unit.content {
        ApvUnitContent::Frame(frame) => write_frame(&mut w, frame, ctx)?,
        ApvUnitContent::AuInfo(info) => write_au_info(&mut w, info)?,
        ApvUnitContent::Metadata(md) => write_metadata(&mut w, md)?,
        ApvUnitContent::Filler(filler) => write_filler(&mut w, filler)?,
    }
    Ok(w.into_bytes())
}

/// `cbs_apv_split_fragment`: splits an APV access unit into PBU units.
/// `header` (extradata) fragments are ignored, exactly like C.
pub(crate) fn split_fragment(data: &[u8], header: bool) -> Result<Vec<(u32, Vec<u8>)>, i32> {
    if header || data.is_empty() {
        return Ok(Vec::new());
    }
    if data.len() < 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    let signature = crate::rb32(data);
    if signature != APV_SIGNATURE {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut pos = 4usize;
    let mut size = data.len() - 4;
    let mut units = Vec::new();

    while size > 0 {
        if size < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let pbu_size = crate::rb32(&data[pos..]) as usize;
        if pbu_size < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        pos += 4;
        size -= 4;

        if pbu_size > size {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut r = CbsReader::new(&data[pos..pos + pbu_size]);
        let pbu_header = read_pbu_header(&mut r)?;

        units.push((
            u32::from(pbu_header.pbu_type),
            data[pos..pos + pbu_size].to_vec(),
        ));

        pos += pbu_size;
        size -= pbu_size;
    }

    Ok(units)
}

/// `cbs_apv_assemble_fragment`.
pub(crate) fn assemble_fragment(units: &[ApvUnit]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + units.iter().map(|u| u.data.len() + 4).sum::<usize>());
    out.extend_from_slice(&APV_SIGNATURE.to_be_bytes());
    for unit in units {
        out.extend_from_slice(&(unit.data.len() as u32).to_be_bytes());
        out.extend_from_slice(&unit.data);
    }
    out
}

fn enosys() -> i32 {
    averror(38)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signature_matches_tag() {
        // MKBETAG('a','P','v','1')
        assert_eq!(APV_SIGNATURE, u32::from_be_bytes([b'a', b'P', b'v', b'1']));
    }
}
