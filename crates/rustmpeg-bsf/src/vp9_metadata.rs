//! `vp9_metadata` bitstream filter (`libavcodec/bsf/vp9_metadata.c`,
//! release/9.1), with a local port of the VP9 parts of the Coded Bitstream
//! framework it relies on (`libavcodec/cbs_vp9.c` +
//! `libavcodec/cbs_vp9_syntax_template.c`).
//!
//! The C filter is a `CBSBSF` wrapper around a full parse/rewrite of every
//! VP9 frame in a packet (a superframe may contain up to 8 frames):
//!
//! 1. split the packet into frames (superframe index, section B.3),
//! 2. parse each frame's uncompressed header (section 7.2) into
//!    `VP9RawFrameHeader` and keep the remaining (compressed) bytes,
//! 3. patch `color_space` / `color_range` for key frames and intra-only
//!    frames with profile > 0 (`vp9_metadata_update_fragment`),
//! 4. re-serialize the header, byte-align it, append the compressed bytes,
//! 5. re-assemble the superframe (fresh index when there is more than one
//!    frame) or output the single frame.
//!
//! Options (`AVOption` in C) are constructor arguments here:
//! [`Vp9MetadataBsf::color_space`] (`-1..7`, default `-1` = leave alone) and
//! [`Vp9MetadataBsf::color_range`] (`-1..1`, default `-1`).
//!
//! `VP9_CS_*` values: unknown=0, bt601=1, bt709=2, smpte170=3, smpte240=4,
//! bt2020=5, reserved=6, rgb=7.
//!
//! As in C, the reference-frame state used to parse inter frames persists
//! across packets, and the filter keeps separate read and write contexts.
//! `NEW_EXTRADATA` packet side data is parsed/patched/re-appended like
//! `cbs_bsf_update_side_data`; input extradata is rewritten in `init` and
//! exposed via [`Vp9MetadataBsf::extradata_out`] (the shared trait has no
//! `par_out`).

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP9;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    AVPacket,
    error::{AVERROR_INVALIDDATA, averror},
};

use crate::AV_PKT_DATA_NEW_EXTRADATA;

// ---------------------------------------------------------------------------
// Constants (cbs_vp9.h)
// ---------------------------------------------------------------------------

const VP9_REFS_PER_FRAME: usize = 3;
const VP9_MIN_TILE_WIDTH_B64: i32 = 4;
const VP9_MAX_TILE_WIDTH_B64: i32 = 64;
const VP9_NUM_REF_FRAMES: usize = 8;
const VP9_MAX_REF_FRAMES: usize = 4;
const VP9_MAX_SEGMENTS: usize = 8;
const VP9_SEG_LVL_MAX: usize = 4;
const VP9_MAX_FRAMES_IN_SUPERFRAME: usize = 8;

const VP9_KEY_FRAME: u8 = 0;

const VP9_FRAME_SYNC_0: u32 = 0x49;
const VP9_FRAME_SYNC_1: u32 = 0x83;
const VP9_FRAME_SYNC_2: u32 = 0x42;

const VP9_CS_BT_601: u8 = 1;
const VP9_CS_RGB: u8 = 7;

const VP9_INTRA_FRAME: usize = 0;
const VP9_LAST_FRAME: usize = 1;
const VP9_GOLDEN_FRAME: usize = 2;
const VP9_ALTREF_FRAME: usize = 3;

const VP9_SUPERFRAME_MARKER: u8 = 6;

// ---------------------------------------------------------------------------
// Syntax structures (cbs_vp9.h)
// ---------------------------------------------------------------------------

/// `VP9RawFrameHeader`.
#[derive(Debug, Clone, Copy, Default)]
struct Vp9RawFrameHeader {
    frame_marker: u8,
    profile_low_bit: u8,
    profile_high_bit: u8,

    show_existing_frame: u8,
    frame_to_show_map_idx: u8,

    frame_type: u8,
    show_frame: u8,
    error_resilient_mode: u8,

    // Color config.
    ten_or_twelve_bit: u8,
    color_space: u8,
    color_range: u8,
    subsampling_x: u8,
    subsampling_y: u8,

    refresh_frame_flags: u8,

    intra_only: u8,
    reset_frame_context: u8,

    ref_frame_idx: [u8; VP9_REFS_PER_FRAME],
    ref_frame_sign_bias: [u8; VP9_MAX_REF_FRAMES],

    allow_high_precision_mv: u8,

    refresh_frame_context: u8,
    frame_parallel_decoding_mode: u8,

    frame_context_idx: u8,

    // Frame/render size.
    found_ref: [u8; VP9_REFS_PER_FRAME],
    frame_width_minus_1: u16,
    frame_height_minus_1: u16,
    render_and_frame_size_different: u8,
    render_width_minus_1: u16,
    render_height_minus_1: u16,

    // Interpolation filter.
    is_filter_switchable: u8,
    raw_interpolation_filter_type: u8,

    // Loop filter params.
    loop_filter_level: u8,
    loop_filter_sharpness: u8,
    loop_filter_delta_enabled: u8,
    loop_filter_delta_update: u8,
    update_ref_delta: [u8; VP9_MAX_REF_FRAMES],
    loop_filter_ref_deltas: [i8; VP9_MAX_REF_FRAMES],
    update_mode_delta: [u8; 2],
    loop_filter_mode_deltas: [i8; 2],

    // Quantization params.
    base_q_idx: u8,
    delta_q_y_dc: i8,
    delta_q_uv_dc: i8,
    delta_q_uv_ac: i8,

    // Segmentation params.
    segmentation_enabled: u8,
    segmentation_update_map: u8,
    segmentation_tree_probs: [u8; 7],
    segmentation_temporal_update: u8,
    segmentation_pred_prob: [u8; 3],
    segmentation_update_data: u8,
    segmentation_abs_or_delta_update: u8,
    feature_enabled: [[u8; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS],
    feature_value: [[u8; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS],
    feature_sign: [[u8; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS],

    // Tile info.
    tile_cols_log2: u8,
    tile_rows_log2: u8,

    header_size_in_bytes: u16,
}

/// `VP9RawSuperframeIndex`.
#[derive(Debug, Clone, Copy, Default)]
struct Vp9RawSuperframeIndex {
    superframe_marker: u8,
    bytes_per_framesize_minus_1: u8,
    frames_in_superframe_minus_1: u8,
    frame_sizes: [u32; VP9_MAX_FRAMES_IN_SUPERFRAME],
}

/// `VP9ReferenceFrameState`.
#[derive(Debug, Clone, Copy, Default)]
struct Vp9ReferenceFrameState {
    frame_width: i32,
    frame_height: i32,
    subsampling_x: i32,
    subsampling_y: i32,
    bit_depth: i32,
}

/// `CodedBitstreamVP9Context`: cross-frame state of the VP9 CBS parser.
#[derive(Debug, Clone, Default)]
struct Vp9CbsContext {
    profile: i32,

    mi_cols: i32,
    mi_rows: i32,
    sb64_cols: i32,
    sb64_rows: i32,

    frame_width: i32,
    frame_height: i32,

    subsampling_x: i32,
    subsampling_y: i32,
    bit_depth: i32,

    loop_filter_ref_deltas: [i8; VP9_MAX_REF_FRAMES],
    loop_filter_mode_deltas: [i8; 2],
    segmentation_tree_probs: [u8; 7],
    segmentation_pred_prob: [u8; 3],
    feature_enabled: [[u8; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS],
    feature_value: [[u8; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS],
    feature_sign: [[u8; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS],

    refs: [Vp9ReferenceFrameState; VP9_NUM_REF_FRAMES],
}

// ---------------------------------------------------------------------------
// Bit reader / writer with the CBS primitive semantics
// ---------------------------------------------------------------------------

/// Read-side `CodedBitstreamContext` primitives over `GetBitContext`.
struct CbsReader<'a> {
    gb: GetBitContext<'a>,
}

impl<'a> CbsReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            gb: GetBitContext::init_get_bits(data),
        }
    }

    fn bit_pos(&self) -> i32 {
        self.gb.get_bits_count()
    }

    /// `ff_cbs_read_unsigned`: range-checked fixed-width read.
    fn unsigned(&mut self, width: i32, range_min: u32, range_max: u32) -> Result<u32, i32> {
        if self.gb.bits_left() < width {
            return Err(AVERROR_INVALIDDATA);
        }
        let value = self.gb.get_bits_long(width);
        if value < range_min || value > range_max {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(value)
    }

    /// `ff_cbs_read_simple_unsigned`.
    fn simple(&mut self, width: i32) -> Result<u32, i32> {
        self.unsigned(width, 0, u32::MAX)
    }

    /// `fixed(width, name, value)`.
    fn fixed(&mut self, width: i32, value: u32) -> Result<(), i32> {
        self.unsigned(width, value, value)?;
        Ok(())
    }

    /// `cbs_vp9_read_s`.
    fn read_s(&mut self, width: i32) -> Result<i32, i32> {
        if self.gb.bits_left() < width + 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let magnitude = self.gb.get_bits(width);
        let sign = self.gb.get_bits1();
        Ok(if sign != 0 {
            (magnitude as i32).wrapping_neg()
        } else {
            magnitude as i32
        })
    }

    /// `cbs_vp9_read_increment`.
    fn increment(&mut self, range_min: u32, range_max: u32) -> Result<u32, i32> {
        let mut value = range_min;
        while value < range_max {
            if self.gb.bits_left() < 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            if self.gb.get_bits1() != 0 {
                value += 1;
            } else {
                break;
            }
        }
        Ok(value)
    }

    /// `cbs_vp9_read_le`: little-endian value of `width` bits (multiple of 8).
    fn le(&mut self, width: i32) -> Result<u32, i32> {
        if self.gb.bits_left() < width {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut value = 0u32;
        let mut b = 0;
        while b < width {
            value |= self.gb.get_bits(8) << b;
            b += 8;
        }
        Ok(value)
    }
}

/// Write-side `CodedBitstreamContext` primitives over `PutBitContext`.
struct CbsWriter {
    pb: PutBitContext,
}

impl CbsWriter {
    fn new() -> Self {
        Self {
            pb: PutBitContext::new(),
        }
    }

    fn bit_pos(&self) -> i32 {
        self.pb.put_bits_count()
    }

    /// `ff_cbs_write_unsigned`.
    fn unsigned(
        &mut self,
        width: i32,
        value: u32,
        range_min: u32,
        range_max: u32,
    ) -> Result<(), i32> {
        if value < range_min || value > range_max {
            return Err(AVERROR_INVALIDDATA);
        }
        self.pb.put_bits63(width, u64::from(value));
        Ok(())
    }

    /// `ff_cbs_write_simple_unsigned`.
    fn simple(&mut self, width: i32, value: u32) -> Result<(), i32> {
        self.unsigned(width, value, 0, u32::MAX)
    }

    /// `fixed(width, name, value)`.
    fn fixed(&mut self, width: i32, value: u32) -> Result<(), i32> {
        self.unsigned(width, value, value, value)
    }

    /// `cbs_vp9_write_s`.
    fn write_s(&mut self, width: i32, value: i32) -> Result<(), i32> {
        let sign = value < 0;
        let magnitude = value.unsigned_abs();
        self.pb.put_bits(width, u64::from(magnitude));
        self.pb.put_bits(1, u64::from(sign));
        Ok(())
    }

    /// `cbs_vp9_write_increment`.
    fn increment(&mut self, range_min: u32, range_max: u32, value: u32) -> Result<(), i32> {
        if value < range_min || value > range_max {
            return Err(AVERROR_INVALIDDATA);
        }
        let len = if value == range_max {
            range_max - range_min
        } else {
            value - range_min + 1
        };
        if len > 0 {
            let v = (1u32 << len) - 1 - u32::from(value != range_max);
            self.pb.put_bits(len as i32, u64::from(v));
        }
        Ok(())
    }

    /// `cbs_vp9_write_le`.
    fn le(&mut self, width: i32, value: u32) -> Result<(), i32> {
        let mut b = 0;
        while b < width {
            self.pb.put_bits(8, u64::from((value >> b) & 0xff));
            b += 8;
        }
        Ok(())
    }

    /// Finish the header: flush the partial byte with zero padding.
    fn finish(mut self) -> Vec<u8> {
        self.pb.flush_put_bits();
        self.pb.output().to_vec()
    }
}

// ---------------------------------------------------------------------------
// cbs_vp9_syntax_template.c: read side
// ---------------------------------------------------------------------------

fn read_frame_sync_code(r: &mut CbsReader<'_>) -> Result<(), i32> {
    r.fixed(8, VP9_FRAME_SYNC_0)?;
    r.fixed(8, VP9_FRAME_SYNC_1)?;
    r.fixed(8, VP9_FRAME_SYNC_2)
}

fn read_color_config(
    r: &mut CbsReader<'_>,
    ctx: &mut Vp9CbsContext,
    h: &mut Vp9RawFrameHeader,
    profile: i32,
) -> Result<(), i32> {
    if profile >= 2 {
        h.ten_or_twelve_bit = r.simple(1)? as u8;
        ctx.bit_depth = if h.ten_or_twelve_bit != 0 { 12 } else { 10 };
    } else {
        ctx.bit_depth = 8;
    }

    h.color_space = r.simple(3)? as u8;

    if h.color_space != VP9_CS_RGB {
        h.color_range = r.simple(1)? as u8;
        if profile == 1 || profile == 3 {
            h.subsampling_x = r.simple(1)? as u8;
            h.subsampling_y = r.simple(1)? as u8;
            r.fixed(1, 0)?;
        } else {
            h.subsampling_x = 1;
            h.subsampling_y = 1;
        }
    } else {
        h.color_range = 1;
        if profile == 1 || profile == 3 {
            h.subsampling_x = 0;
            h.subsampling_y = 0;
            r.fixed(1, 0)?;
        }
    }

    ctx.subsampling_x = i32::from(h.subsampling_x);
    ctx.subsampling_y = i32::from(h.subsampling_y);
    Ok(())
}

fn read_frame_size(
    r: &mut CbsReader<'_>,
    ctx: &mut Vp9CbsContext,
    h: &mut Vp9RawFrameHeader,
) -> Result<(), i32> {
    h.frame_width_minus_1 = r.simple(16)? as u16;
    h.frame_height_minus_1 = r.simple(16)? as u16;

    ctx.frame_width = i32::from(h.frame_width_minus_1) + 1;
    ctx.frame_height = i32::from(h.frame_height_minus_1) + 1;

    ctx.mi_cols = (ctx.frame_width + 7) >> 3;
    ctx.mi_rows = (ctx.frame_height + 7) >> 3;
    ctx.sb64_cols = (ctx.mi_cols + 7) >> 3;
    ctx.sb64_rows = (ctx.mi_rows + 7) >> 3;
    Ok(())
}

fn read_render_size(r: &mut CbsReader<'_>, h: &mut Vp9RawFrameHeader) -> Result<(), i32> {
    h.render_and_frame_size_different = r.simple(1)? as u8;
    if h.render_and_frame_size_different != 0 {
        h.render_width_minus_1 = r.simple(16)? as u16;
        h.render_height_minus_1 = r.simple(16)? as u16;
    }
    Ok(())
}

fn read_frame_size_with_refs(
    r: &mut CbsReader<'_>,
    ctx: &mut Vp9CbsContext,
    h: &mut Vp9RawFrameHeader,
) -> Result<(), i32> {
    let mut found = false;
    for i in 0..VP9_REFS_PER_FRAME {
        h.found_ref[i] = r.simple(1)? as u8;
        if h.found_ref[i] != 0 {
            let reference = ctx.refs[h.ref_frame_idx[i] as usize];
            ctx.frame_width = reference.frame_width;
            ctx.frame_height = reference.frame_height;
            ctx.subsampling_x = reference.subsampling_x;
            ctx.subsampling_y = reference.subsampling_y;
            ctx.bit_depth = reference.bit_depth;
            found = true;
            break;
        }
    }
    if !found {
        read_frame_size(r, ctx, h)?;
    } else {
        ctx.mi_cols = (ctx.frame_width + 7) >> 3;
        ctx.mi_rows = (ctx.frame_height + 7) >> 3;
        ctx.sb64_cols = (ctx.mi_cols + 7) >> 3;
        ctx.sb64_rows = (ctx.mi_rows + 7) >> 3;
    }
    read_render_size(r, h)
}

fn read_interpolation_filter(r: &mut CbsReader<'_>, h: &mut Vp9RawFrameHeader) -> Result<(), i32> {
    h.is_filter_switchable = r.simple(1)? as u8;
    if h.is_filter_switchable == 0 {
        h.raw_interpolation_filter_type = r.simple(2)? as u8;
    }
    Ok(())
}

fn read_loop_filter_params(r: &mut CbsReader<'_>, h: &mut Vp9RawFrameHeader) -> Result<(), i32> {
    h.loop_filter_level = r.simple(6)? as u8;
    h.loop_filter_sharpness = r.simple(3)? as u8;

    h.loop_filter_delta_enabled = r.simple(1)? as u8;
    if h.loop_filter_delta_enabled != 0 {
        h.loop_filter_delta_update = r.simple(1)? as u8;
        if h.loop_filter_delta_update != 0 {
            for i in 0..VP9_MAX_REF_FRAMES {
                h.update_ref_delta[i] = r.simple(1)? as u8;
                if h.update_ref_delta[i] != 0 {
                    h.loop_filter_ref_deltas[i] = r.read_s(6)? as i8;
                }
            }
            for i in 0..2 {
                h.update_mode_delta[i] = r.simple(1)? as u8;
                if h.update_mode_delta[i] != 0 {
                    h.loop_filter_mode_deltas[i] = r.read_s(6)? as i8;
                }
            }
        }
    } else {
        h.loop_filter_delta_update = 0;
    }
    Ok(())
}

fn read_delta_q(r: &mut CbsReader<'_>, out: &mut i8) -> Result<(), i32> {
    let delta_coded = r.simple(1)?;
    *out = if delta_coded != 0 {
        r.read_s(4)? as i8
    } else {
        0
    };
    Ok(())
}

fn read_quantization_params(r: &mut CbsReader<'_>, h: &mut Vp9RawFrameHeader) -> Result<(), i32> {
    h.base_q_idx = r.simple(8)? as u8;
    read_delta_q(r, &mut h.delta_q_y_dc)?;
    read_delta_q(r, &mut h.delta_q_uv_dc)?;
    read_delta_q(r, &mut h.delta_q_uv_ac)
}

fn read_prob(r: &mut CbsReader<'_>, out: &mut u8) -> Result<(), i32> {
    let prob_coded = r.simple(1)?;
    *out = if prob_coded != 0 {
        r.simple(8)? as u8
    } else {
        255
    };
    Ok(())
}

fn read_segmentation_params(r: &mut CbsReader<'_>, h: &mut Vp9RawFrameHeader) -> Result<(), i32> {
    const SEGMENTATION_FEATURE_BITS: [u8; VP9_SEG_LVL_MAX] = [8, 6, 2, 0];
    const SEGMENTATION_FEATURE_SIGNED: [u8; VP9_SEG_LVL_MAX] = [1, 1, 0, 0];

    h.segmentation_enabled = r.simple(1)? as u8;
    if h.segmentation_enabled != 0 {
        h.segmentation_update_map = r.simple(1)? as u8;
        if h.segmentation_update_map != 0 {
            for i in 0..7 {
                read_prob(r, &mut h.segmentation_tree_probs[i])?;
            }
            h.segmentation_temporal_update = r.simple(1)? as u8;
            for i in 0..3 {
                if h.segmentation_temporal_update != 0 {
                    read_prob(r, &mut h.segmentation_pred_prob[i])?;
                } else {
                    h.segmentation_pred_prob[i] = 255;
                }
            }
        }

        h.segmentation_update_data = r.simple(1)? as u8;
        if h.segmentation_update_data != 0 {
            h.segmentation_abs_or_delta_update = r.simple(1)? as u8;
            for i in 0..VP9_MAX_SEGMENTS {
                for j in 0..VP9_SEG_LVL_MAX {
                    h.feature_enabled[i][j] = r.simple(1)? as u8;
                    if h.feature_enabled[i][j] != 0 && SEGMENTATION_FEATURE_BITS[j] != 0 {
                        h.feature_value[i][j] =
                            r.simple(i32::from(SEGMENTATION_FEATURE_BITS[j]))? as u8;
                        if SEGMENTATION_FEATURE_SIGNED[j] != 0 {
                            h.feature_sign[i][j] = r.simple(1)? as u8;
                        } else {
                            h.feature_sign[i][j] = 0;
                        }
                    } else {
                        h.feature_value[i][j] = 0;
                        h.feature_sign[i][j] = 0;
                    }
                }
            }
        }
    } else {
        h.segmentation_update_data = 0;
    }
    Ok(())
}

fn read_tile_info(
    r: &mut CbsReader<'_>,
    ctx: &Vp9CbsContext,
    h: &mut Vp9RawFrameHeader,
) -> Result<(), i32> {
    let mut min_log2_tile_cols = 0i32;
    while (i64::from(VP9_MAX_TILE_WIDTH_B64) << min_log2_tile_cols) < i64::from(ctx.sb64_cols) {
        min_log2_tile_cols += 1;
    }
    let mut max_log2_tile_cols = 0i32;
    while max_log2_tile_cols + 1 < 32
        && (ctx.sb64_cols >> (max_log2_tile_cols + 1)) >= VP9_MIN_TILE_WIDTH_B64
    {
        max_log2_tile_cols += 1;
    }

    h.tile_cols_log2 = r.increment(min_log2_tile_cols as u32, max_log2_tile_cols as u32)? as u8;
    h.tile_rows_log2 = r.increment(0, 2)? as u8;
    Ok(())
}

fn read_uncompressed_header(
    r: &mut CbsReader<'_>,
    ctx: &mut Vp9CbsContext,
    h: &mut Vp9RawFrameHeader,
) -> Result<(), i32> {
    h.frame_marker = r.simple(2)? as u8;

    h.profile_low_bit = r.simple(1)? as u8;
    h.profile_high_bit = r.simple(1)? as u8;
    ctx.profile = (i32::from(h.profile_high_bit) << 1) + i32::from(h.profile_low_bit);
    if ctx.profile == 3 {
        r.fixed(1, 0)?;
    }

    h.show_existing_frame = r.simple(1)? as u8;
    if h.show_existing_frame != 0 {
        h.frame_to_show_map_idx = r.simple(3)? as u8;
        h.header_size_in_bytes = 0;
        h.refresh_frame_flags = 0x00;
        h.loop_filter_level = 0;
        return Ok(());
    }

    h.frame_type = r.simple(1)? as u8;
    h.show_frame = r.simple(1)? as u8;
    h.error_resilient_mode = r.simple(1)? as u8;

    if h.frame_type == VP9_KEY_FRAME {
        read_frame_sync_code(r)?;
        read_color_config(r, ctx, h, ctx.profile)?;
        read_frame_size(r, ctx, h)?;
        read_render_size(r, h)?;
        h.refresh_frame_flags = 0xff;
    } else {
        if h.show_frame == 0 {
            h.intra_only = r.simple(1)? as u8;
        } else {
            h.intra_only = 0;
        }

        if h.error_resilient_mode == 0 {
            h.reset_frame_context = r.simple(2)? as u8;
        } else {
            h.reset_frame_context = 0;
        }

        if h.intra_only == 1 {
            read_frame_sync_code(r)?;

            if ctx.profile > 0 {
                read_color_config(r, ctx, h, ctx.profile)?;
            } else {
                h.color_space = VP9_CS_BT_601;
                h.subsampling_x = 1;
                h.subsampling_y = 1;
                ctx.bit_depth = 8;
                ctx.subsampling_x = i32::from(h.subsampling_x);
                ctx.subsampling_y = i32::from(h.subsampling_y);
            }

            h.refresh_frame_flags = r.simple(8)? as u8;

            read_frame_size(r, ctx, h)?;
            read_render_size(r, h)?;
        } else {
            h.refresh_frame_flags = r.simple(8)? as u8;

            for i in 0..VP9_REFS_PER_FRAME {
                h.ref_frame_idx[i] = r.simple(3)? as u8;
                h.ref_frame_sign_bias[VP9_LAST_FRAME + i] = r.simple(1)? as u8;
            }

            read_frame_size_with_refs(r, ctx, h)?;
            h.allow_high_precision_mv = r.simple(1)? as u8;
            read_interpolation_filter(r, h)?;
        }
    }

    if h.error_resilient_mode == 0 {
        h.refresh_frame_context = r.simple(1)? as u8;
        h.frame_parallel_decoding_mode = r.simple(1)? as u8;
    } else {
        h.refresh_frame_context = 0;
        h.frame_parallel_decoding_mode = 1;
    }

    h.frame_context_idx = r.simple(2)? as u8;

    read_loop_filter_params(r, h)?;
    read_quantization_params(r, h)?;
    read_segmentation_params(r, h)?;
    read_tile_info(r, ctx, h)?;

    h.header_size_in_bytes = r.simple(16)? as u16;

    for i in 0..VP9_NUM_REF_FRAMES {
        if h.refresh_frame_flags & (1 << i) != 0 {
            ctx.refs[i] = Vp9ReferenceFrameState {
                frame_width: ctx.frame_width,
                frame_height: ctx.frame_height,
                subsampling_x: ctx.subsampling_x,
                subsampling_y: ctx.subsampling_y,
                bit_depth: ctx.bit_depth,
            };
        }
    }

    // Update top-level loop filter and segmentation state with changes from
    // this frame.
    if h.frame_type == VP9_KEY_FRAME || h.intra_only != 0 || h.error_resilient_mode != 0 {
        // setup_past_independence()
        ctx.loop_filter_ref_deltas[VP9_INTRA_FRAME] = 1;
        ctx.loop_filter_ref_deltas[VP9_LAST_FRAME] = 0;
        ctx.loop_filter_ref_deltas[VP9_GOLDEN_FRAME] = -1;
        ctx.loop_filter_ref_deltas[VP9_ALTREF_FRAME] = -1;

        ctx.loop_filter_mode_deltas[0] = 0;
        ctx.loop_filter_mode_deltas[1] = 0;

        ctx.feature_enabled = [[0; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS];
        ctx.feature_value = [[0; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS];
        ctx.feature_sign = [[0; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS];
    }

    if h.loop_filter_delta_update != 0 {
        for i in 0..VP9_MAX_REF_FRAMES {
            if h.update_ref_delta[i] != 0 {
                ctx.loop_filter_ref_deltas[i] = h.loop_filter_ref_deltas[i];
            }
        }
        for i in 0..2 {
            if h.update_mode_delta[i] != 0 {
                ctx.loop_filter_mode_deltas[i] = h.loop_filter_mode_deltas[i];
            }
        }
    }

    if h.segmentation_update_data != 0 {
        ctx.feature_enabled = h.feature_enabled;
        ctx.feature_value = h.feature_value;
        ctx.feature_sign = h.feature_sign;

        if h.segmentation_update_map != 0 {
            ctx.segmentation_tree_probs = h.segmentation_tree_probs;
            ctx.segmentation_pred_prob = h.segmentation_pred_prob;
        }
    }

    Ok(())
}

fn read_trailing_bits(r: &mut CbsReader<'_>) -> Result<(), i32> {
    while r.bit_pos() % 8 != 0 {
        r.fixed(1, 0)?;
    }
    Ok(())
}

fn read_frame(
    r: &mut CbsReader<'_>,
    ctx: &mut Vp9CbsContext,
    h: &mut Vp9RawFrameHeader,
) -> Result<(), i32> {
    read_uncompressed_header(r, ctx, h)?;
    read_trailing_bits(r)
}

// ---------------------------------------------------------------------------
// cbs_vp9_syntax_template.c: write side
// ---------------------------------------------------------------------------

fn write_frame_sync_code(w: &mut CbsWriter) -> Result<(), i32> {
    w.fixed(8, VP9_FRAME_SYNC_0)?;
    w.fixed(8, VP9_FRAME_SYNC_1)?;
    w.fixed(8, VP9_FRAME_SYNC_2)
}

fn write_color_config(
    w: &mut CbsWriter,
    ctx: &mut Vp9CbsContext,
    h: &Vp9RawFrameHeader,
    profile: i32,
) -> Result<(), i32> {
    if profile >= 2 {
        w.simple(1, u32::from(h.ten_or_twelve_bit))?;
        ctx.bit_depth = if h.ten_or_twelve_bit != 0 { 12 } else { 10 };
    } else {
        ctx.bit_depth = 8;
    }

    w.simple(3, u32::from(h.color_space))?;

    if h.color_space != VP9_CS_RGB {
        w.simple(1, u32::from(h.color_range))?;
        if profile == 1 || profile == 3 {
            w.simple(1, u32::from(h.subsampling_x))?;
            w.simple(1, u32::from(h.subsampling_y))?;
            w.fixed(1, 0)?;
        } else {
            // infer(subsampling_x, 1); infer(subsampling_y, 1);
        }
    } else {
        // infer(color_range, 1);
        if profile == 1 || profile == 3 {
            // infer(subsampling_x, 0); infer(subsampling_y, 0);
            w.fixed(1, 0)?;
        }
    }

    ctx.subsampling_x = i32::from(h.subsampling_x);
    ctx.subsampling_y = i32::from(h.subsampling_y);
    Ok(())
}

fn write_frame_size(
    w: &mut CbsWriter,
    ctx: &mut Vp9CbsContext,
    h: &Vp9RawFrameHeader,
) -> Result<(), i32> {
    w.simple(16, u32::from(h.frame_width_minus_1))?;
    w.simple(16, u32::from(h.frame_height_minus_1))?;

    ctx.frame_width = i32::from(h.frame_width_minus_1) + 1;
    ctx.frame_height = i32::from(h.frame_height_minus_1) + 1;

    ctx.mi_cols = (ctx.frame_width + 7) >> 3;
    ctx.mi_rows = (ctx.frame_height + 7) >> 3;
    ctx.sb64_cols = (ctx.mi_cols + 7) >> 3;
    ctx.sb64_rows = (ctx.mi_rows + 7) >> 3;
    Ok(())
}

fn write_render_size(w: &mut CbsWriter, h: &Vp9RawFrameHeader) -> Result<(), i32> {
    w.simple(1, u32::from(h.render_and_frame_size_different))?;
    if h.render_and_frame_size_different != 0 {
        w.simple(16, u32::from(h.render_width_minus_1))?;
        w.simple(16, u32::from(h.render_height_minus_1))?;
    }
    Ok(())
}

fn write_frame_size_with_refs(
    w: &mut CbsWriter,
    ctx: &mut Vp9CbsContext,
    h: &Vp9RawFrameHeader,
) -> Result<(), i32> {
    let mut found = false;
    for i in 0..VP9_REFS_PER_FRAME {
        w.simple(1, u32::from(h.found_ref[i]))?;
        if h.found_ref[i] != 0 {
            let reference = ctx.refs[h.ref_frame_idx[i] as usize];
            ctx.frame_width = reference.frame_width;
            ctx.frame_height = reference.frame_height;
            ctx.subsampling_x = reference.subsampling_x;
            ctx.subsampling_y = reference.subsampling_y;
            ctx.bit_depth = reference.bit_depth;
            found = true;
            break;
        }
    }
    if !found {
        write_frame_size(w, ctx, h)?;
    } else {
        ctx.mi_cols = (ctx.frame_width + 7) >> 3;
        ctx.mi_rows = (ctx.frame_height + 7) >> 3;
        ctx.sb64_cols = (ctx.mi_cols + 7) >> 3;
        ctx.sb64_rows = (ctx.mi_rows + 7) >> 3;
    }
    write_render_size(w, h)
}

fn write_interpolation_filter(w: &mut CbsWriter, h: &Vp9RawFrameHeader) -> Result<(), i32> {
    w.simple(1, u32::from(h.is_filter_switchable))?;
    if h.is_filter_switchable == 0 {
        w.simple(2, u32::from(h.raw_interpolation_filter_type))?;
    }
    Ok(())
}

fn write_loop_filter_params(w: &mut CbsWriter, h: &Vp9RawFrameHeader) -> Result<(), i32> {
    w.simple(6, u32::from(h.loop_filter_level))?;
    w.simple(3, u32::from(h.loop_filter_sharpness))?;

    w.simple(1, u32::from(h.loop_filter_delta_enabled))?;
    if h.loop_filter_delta_enabled != 0 {
        w.simple(1, u32::from(h.loop_filter_delta_update))?;
        if h.loop_filter_delta_update != 0 {
            for i in 0..VP9_MAX_REF_FRAMES {
                w.simple(1, u32::from(h.update_ref_delta[i]))?;
                if h.update_ref_delta[i] != 0 {
                    w.write_s(6, i32::from(h.loop_filter_ref_deltas[i]))?;
                }
            }
            for i in 0..2 {
                w.simple(1, u32::from(h.update_mode_delta[i]))?;
                if h.update_mode_delta[i] != 0 {
                    w.write_s(6, i32::from(h.loop_filter_mode_deltas[i]))?;
                }
            }
        }
    }
    Ok(())
}

fn write_delta_q(w: &mut CbsWriter, value: i8) -> Result<(), i32> {
    w.simple(1, u32::from(value != 0))?;
    if value != 0 {
        w.write_s(4, i32::from(value))?;
    }
    Ok(())
}

fn write_quantization_params(w: &mut CbsWriter, h: &Vp9RawFrameHeader) -> Result<(), i32> {
    w.simple(8, u32::from(h.base_q_idx))?;
    write_delta_q(w, h.delta_q_y_dc)?;
    write_delta_q(w, h.delta_q_uv_dc)?;
    write_delta_q(w, h.delta_q_uv_ac)
}

fn write_prob(w: &mut CbsWriter, value: u8) -> Result<(), i32> {
    w.simple(1, u32::from(value != 255))?;
    if value != 255 {
        w.simple(8, u32::from(value))?;
    }
    Ok(())
}

fn write_segmentation_params(w: &mut CbsWriter, h: &Vp9RawFrameHeader) -> Result<(), i32> {
    const SEGMENTATION_FEATURE_BITS: [u8; VP9_SEG_LVL_MAX] = [8, 6, 2, 0];
    const SEGMENTATION_FEATURE_SIGNED: [u8; VP9_SEG_LVL_MAX] = [1, 1, 0, 0];

    w.simple(1, u32::from(h.segmentation_enabled))?;
    if h.segmentation_enabled != 0 {
        w.simple(1, u32::from(h.segmentation_update_map))?;
        if h.segmentation_update_map != 0 {
            for i in 0..7 {
                write_prob(w, h.segmentation_tree_probs[i])?;
            }
            w.simple(1, u32::from(h.segmentation_temporal_update))?;
            for i in 0..3 {
                if h.segmentation_temporal_update != 0 {
                    write_prob(w, h.segmentation_pred_prob[i])?;
                }
            }
        }

        w.simple(1, u32::from(h.segmentation_update_data))?;
        if h.segmentation_update_data != 0 {
            w.simple(1, u32::from(h.segmentation_abs_or_delta_update))?;
            for i in 0..VP9_MAX_SEGMENTS {
                for j in 0..VP9_SEG_LVL_MAX {
                    w.simple(1, u32::from(h.feature_enabled[i][j]))?;
                    if h.feature_enabled[i][j] != 0 && SEGMENTATION_FEATURE_BITS[j] != 0 {
                        w.simple(
                            i32::from(SEGMENTATION_FEATURE_BITS[j]),
                            u32::from(h.feature_value[i][j]),
                        )?;
                        if SEGMENTATION_FEATURE_SIGNED[j] != 0 {
                            w.simple(1, u32::from(h.feature_sign[i][j]))?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn write_tile_info(
    w: &mut CbsWriter,
    ctx: &Vp9CbsContext,
    h: &Vp9RawFrameHeader,
) -> Result<(), i32> {
    let mut min_log2_tile_cols = 0i32;
    while (i64::from(VP9_MAX_TILE_WIDTH_B64) << min_log2_tile_cols) < i64::from(ctx.sb64_cols) {
        min_log2_tile_cols += 1;
    }
    let mut max_log2_tile_cols = 0i32;
    while max_log2_tile_cols + 1 < 32
        && (ctx.sb64_cols >> (max_log2_tile_cols + 1)) >= VP9_MIN_TILE_WIDTH_B64
    {
        max_log2_tile_cols += 1;
    }

    w.increment(
        min_log2_tile_cols as u32,
        max_log2_tile_cols as u32,
        u32::from(h.tile_cols_log2),
    )?;
    w.increment(0, 2, u32::from(h.tile_rows_log2))?;
    Ok(())
}

fn write_uncompressed_header(
    w: &mut CbsWriter,
    ctx: &mut Vp9CbsContext,
    h: &Vp9RawFrameHeader,
) -> Result<(), i32> {
    w.simple(2, u32::from(h.frame_marker))?;

    w.simple(1, u32::from(h.profile_low_bit))?;
    w.simple(1, u32::from(h.profile_high_bit))?;
    ctx.profile = (i32::from(h.profile_high_bit) << 1) + i32::from(h.profile_low_bit);
    if ctx.profile == 3 {
        w.fixed(1, 0)?;
    }

    w.simple(1, u32::from(h.show_existing_frame))?;
    if h.show_existing_frame != 0 {
        w.simple(3, u32::from(h.frame_to_show_map_idx))?;
        return Ok(());
    }

    w.simple(1, u32::from(h.frame_type))?;
    w.simple(1, u32::from(h.show_frame))?;
    w.simple(1, u32::from(h.error_resilient_mode))?;

    if h.frame_type == VP9_KEY_FRAME {
        write_frame_sync_code(w)?;
        write_color_config(w, ctx, h, ctx.profile)?;
        write_frame_size(w, ctx, h)?;
        write_render_size(w, h)?;
    } else {
        if h.show_frame == 0 {
            w.simple(1, u32::from(h.intra_only))?;
        }
        if h.error_resilient_mode == 0 {
            w.simple(2, u32::from(h.reset_frame_context))?;
        }
        if h.intra_only == 1 {
            write_frame_sync_code(w)?;
            if ctx.profile > 0 {
                write_color_config(w, ctx, h, ctx.profile)?;
            } else {
                // infer(color_space, 1); infer(subsampling_x, 1);
                // infer(subsampling_y, 1);
                ctx.bit_depth = 8;
                ctx.subsampling_x = i32::from(h.subsampling_x);
                ctx.subsampling_y = i32::from(h.subsampling_y);
            }
            w.simple(8, u32::from(h.refresh_frame_flags))?;
            write_frame_size(w, ctx, h)?;
            write_render_size(w, h)?;
        } else {
            w.simple(8, u32::from(h.refresh_frame_flags))?;

            for i in 0..VP9_REFS_PER_FRAME {
                w.simple(3, u32::from(h.ref_frame_idx[i]))?;
                w.simple(1, u32::from(h.ref_frame_sign_bias[VP9_LAST_FRAME + i]))?;
            }

            write_frame_size_with_refs(w, ctx, h)?;
            w.simple(1, u32::from(h.allow_high_precision_mv))?;
            write_interpolation_filter(w, h)?;
        }
    }

    if h.error_resilient_mode == 0 {
        w.simple(1, u32::from(h.refresh_frame_context))?;
        w.simple(1, u32::from(h.frame_parallel_decoding_mode))?;
    }

    w.simple(2, u32::from(h.frame_context_idx))?;

    write_loop_filter_params(w, h)?;
    write_quantization_params(w, h)?;
    write_segmentation_params(w, h)?;
    write_tile_info(w, ctx, h)?;

    w.simple(16, u32::from(h.header_size_in_bytes))?;

    for i in 0..VP9_NUM_REF_FRAMES {
        if h.refresh_frame_flags & (1 << i) != 0 {
            ctx.refs[i] = Vp9ReferenceFrameState {
                frame_width: ctx.frame_width,
                frame_height: ctx.frame_height,
                subsampling_x: ctx.subsampling_x,
                subsampling_y: ctx.subsampling_y,
                bit_depth: ctx.bit_depth,
            };
        }
    }

    if h.frame_type == VP9_KEY_FRAME || h.intra_only != 0 || h.error_resilient_mode != 0 {
        ctx.loop_filter_ref_deltas[VP9_INTRA_FRAME] = 1;
        ctx.loop_filter_ref_deltas[VP9_LAST_FRAME] = 0;
        ctx.loop_filter_ref_deltas[VP9_GOLDEN_FRAME] = -1;
        ctx.loop_filter_ref_deltas[VP9_ALTREF_FRAME] = -1;

        ctx.loop_filter_mode_deltas[0] = 0;
        ctx.loop_filter_mode_deltas[1] = 0;

        ctx.feature_enabled = [[0; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS];
        ctx.feature_value = [[0; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS];
        ctx.feature_sign = [[0; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS];
    }

    if h.loop_filter_delta_update != 0 {
        for i in 0..VP9_MAX_REF_FRAMES {
            if h.update_ref_delta[i] != 0 {
                ctx.loop_filter_ref_deltas[i] = h.loop_filter_ref_deltas[i];
            }
        }
        for i in 0..2 {
            if h.update_mode_delta[i] != 0 {
                ctx.loop_filter_mode_deltas[i] = h.loop_filter_mode_deltas[i];
            }
        }
    }

    if h.segmentation_update_data != 0 {
        ctx.feature_enabled = h.feature_enabled;
        ctx.feature_value = h.feature_value;
        ctx.feature_sign = h.feature_sign;

        if h.segmentation_update_map != 0 {
            ctx.segmentation_tree_probs = h.segmentation_tree_probs;
            ctx.segmentation_pred_prob = h.segmentation_pred_prob;
        }
    }

    Ok(())
}

fn write_trailing_bits(w: &mut CbsWriter) -> Result<(), i32> {
    while w.bit_pos() % 8 != 0 {
        w.fixed(1, 0)?;
    }
    Ok(())
}

fn write_frame(
    w: &mut CbsWriter,
    ctx: &mut Vp9CbsContext,
    h: &Vp9RawFrameHeader,
) -> Result<(), i32> {
    write_uncompressed_header(w, ctx, h)?;
    write_trailing_bits(w)
}

// ---------------------------------------------------------------------------
// cbs_vp9.c: split / assemble
// ---------------------------------------------------------------------------

fn read_superframe_index(
    r: &mut CbsReader<'_>,
    sfi: &mut Vp9RawSuperframeIndex,
) -> Result<(), i32> {
    sfi.superframe_marker = r.simple(3)? as u8;
    sfi.bytes_per_framesize_minus_1 = r.simple(2)? as u8;
    sfi.frames_in_superframe_minus_1 = r.simple(3)? as u8;

    for i in 0..=usize::from(sfi.frames_in_superframe_minus_1) {
        // Surprise little-endian!
        sfi.frame_sizes[i] = r.le(8 * (i32::from(sfi.bytes_per_framesize_minus_1) + 1))?;
    }

    sfi.superframe_marker = r.simple(3)? as u8;
    sfi.bytes_per_framesize_minus_1 = r.simple(2)? as u8;
    sfi.frames_in_superframe_minus_1 = r.simple(3)? as u8;
    Ok(())
}

fn write_superframe_index(w: &mut CbsWriter, sfi: &Vp9RawSuperframeIndex) -> Result<(), i32> {
    w.simple(3, u32::from(sfi.superframe_marker))?;
    w.simple(2, u32::from(sfi.bytes_per_framesize_minus_1))?;
    w.simple(3, u32::from(sfi.frames_in_superframe_minus_1))?;

    for i in 0..=usize::from(sfi.frames_in_superframe_minus_1) {
        w.le(
            8 * (i32::from(sfi.bytes_per_framesize_minus_1) + 1),
            sfi.frame_sizes[i],
        )?;
    }

    w.simple(3, u32::from(sfi.superframe_marker))?;
    w.simple(2, u32::from(sfi.bytes_per_framesize_minus_1))?;
    w.simple(3, u32::from(sfi.frames_in_superframe_minus_1))?;
    Ok(())
}

/// `cbs_vp9_split_fragment`: splits a superframe into its component frames
/// (or yields the packet as a single frame when there is no superframe
/// index). Returns borrowed slices into `data`.
fn split_fragment(data: &[u8]) -> Result<Vec<&[u8]>, i32> {
    if data.is_empty() {
        return Err(AVERROR_INVALIDDATA);
    }

    // Last byte in the packet.
    let superframe_header = data[data.len() - 1];

    let mut units = Vec::new();
    if (superframe_header & 0xe0) == 0xc0 {
        let index_size = 2
            + (usize::from((superframe_header & 0x18) >> 3) + 1)
                * (usize::from(superframe_header & 0x07) + 1);

        if index_size > data.len() {
            return Err(AVERROR_INVALIDDATA);
        }

        let index_data = &data[data.len() - index_size..];
        let mut r = CbsReader::new(index_data);
        let mut sfi = Vp9RawSuperframeIndex::default();
        read_superframe_index(&mut r, &mut sfi)?;

        let mut pos = 0usize;
        for i in 0..=usize::from(sfi.frames_in_superframe_minus_1) {
            let size = sfi.frame_sizes[i] as usize;
            if u64::from(sfi.frame_sizes[i]) > (data.len() - index_size - pos) as u64 {
                return Err(AVERROR_INVALIDDATA);
            }
            units.push(&data[pos..pos + size]);
            pos += size;
        }
        // Extra padding at the end of the superframe is ignored (C warns).
        Ok(units)
    } else {
        units.push(data);
        Ok(units)
    }
}

/// `av_log2` for a `usize` (floor(log2), 0 for values < 2).
fn av_log2_usize(v: usize) -> usize {
    if v == 0 {
        0
    } else {
        (usize::BITS - 1 - v.leading_zeros()) as usize
    }
}

/// `cbs_vp9_assemble_fragment`: outputs the single frame as-is, or rebuilds
/// a superframe with a fresh index for multiple frames.
fn assemble_fragment(frames: &[Vec<u8>]) -> Result<Vec<u8>, i32> {
    if frames.len() == 1 {
        return Ok(frames[0].clone());
    }

    if frames.len() > VP9_MAX_FRAMES_IN_SUPERFRAME {
        // "Too many frames to make superframe"
        return Err(averror(22)); // AVERROR(EINVAL)
    }

    let max = frames.iter().map(Vec::len).max().unwrap_or(0);
    let size_len = if max < 2 {
        1
    } else {
        av_log2_usize(max) / 8 + 1
    };
    if size_len > 4 {
        // C asserts size_len <= 4.
        return Err(AVERROR_INVALIDDATA);
    }

    let mut sfi = Vp9RawSuperframeIndex {
        superframe_marker: VP9_SUPERFRAME_MARKER,
        bytes_per_framesize_minus_1: (size_len - 1) as u8,
        frames_in_superframe_minus_1: (frames.len() - 1) as u8,
        ..Default::default()
    };

    let mut out = Vec::new();
    for (i, frame) in frames.iter().enumerate() {
        out.extend_from_slice(frame);
        sfi.frame_sizes[i] = frame.len() as u32;
    }

    let mut w = CbsWriter::new();
    write_superframe_index(&mut w, &sfi)?;
    out.extend_from_slice(&w.finish());
    Ok(out)
}

// ---------------------------------------------------------------------------
// The vp9_metadata bitstream filter
// ---------------------------------------------------------------------------

/// The `vp9_metadata` bitstream filter.
#[derive(Debug, Clone)]
pub struct Vp9MetadataBsf {
    color_space: i32,
    color_range: i32,
    color_warnings: u8,
    read_ctx: Vp9CbsContext,
    write_ctx: Vp9CbsContext,
    extradata_out: Vec<u8>,
}

impl Default for Vp9MetadataBsf {
    fn default() -> Self {
        Self {
            color_space: -1,
            color_range: -1,
            color_warnings: 0,
            read_ctx: Vp9CbsContext::default(),
            write_ctx: Vp9CbsContext::default(),
            extradata_out: Vec::new(),
        }
    }
}

impl Vp9MetadataBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `color_space` option (`-1..VP9_CS_RGB`, default -1).
    #[must_use]
    pub fn color_space(mut self, value: i32) -> Self {
        self.color_space = value;
        self
    }

    /// `color_range` option (`-1..1`, default -1).
    #[must_use]
    pub fn color_range(mut self, value: i32) -> Self {
        self.color_range = value;
        self
    }

    /// `AVBSFContext.par_out.extradata` after `init`.
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// `vp9_metadata_update_fragment`: patch the color fields of one frame.
    fn update_fragment_frame(&mut self, h: &mut Vp9RawFrameHeader) {
        let profile = (u32::from(h.profile_high_bit) << 1) + u32::from(h.profile_low_bit);

        if h.frame_type == VP9_KEY_FRAME || (h.intra_only != 0 && profile > 0) {
            if self.color_space >= 0 {
                if (profile & 1) == 0 && self.color_space == i32::from(VP9_CS_RGB) {
                    // Warning: RGB incompatible with profiles 0 and 2.
                    self.color_warnings |= 2;
                } else {
                    h.color_space = self.color_space as u8;
                }
            }

            if self.color_range >= 0 {
                h.color_range = self.color_range as u8;
            }
            if h.color_space == VP9_CS_RGB {
                // Warning: Color space RGB implicitly sets color range to PC.
                if self.color_warnings & 1 == 0 && h.color_range == 0 {
                    self.color_warnings |= 1;
                }
                h.color_range = 1;
            }
        } else if self.color_warnings & 4 == 0
            && h.intra_only != 0
            && profile == 0
            && self.color_space >= 0
            && self.color_space != i32::from(VP9_CS_BT_601)
        {
            // Warning: Intra-only frames in profile 0 are automatically
            // BT.601.
            self.color_warnings |= 4;
        }
    }

    /// Parses, patches and rewrites one packet payload (a superframe).
    fn process_data(&mut self, data: &[u8]) -> Result<Vec<u8>, i32> {
        let units = split_fragment(data)?;
        if units.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut written = Vec::with_capacity(units.len());
        for unit in units {
            let mut r = CbsReader::new(unit);
            let mut h = Vp9RawFrameHeader::default();
            read_frame(&mut r, &mut self.read_ctx, &mut h)?;

            let pos = r.bit_pos() / 8;
            if pos < 0 || pos as usize > unit.len() {
                // C asserts pos <= unit->data_size; return an error instead
                // of aborting on malformed input.
                return Err(AVERROR_INVALIDDATA);
            }
            // Everything after the uncompressed header is copied verbatim.
            let frame_data = unit[pos as usize..].to_vec();

            self.update_fragment_frame(&mut h);

            let mut w = CbsWriter::new();
            write_frame(&mut w, &mut self.write_ctx, &h)?;
            let mut out = w.finish();
            out.extend_from_slice(&frame_data);
            written.push(out);
        }

        assemble_fragment(&written)
    }
}

impl BitstreamFilter for Vp9MetadataBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_VP9 {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        // ff_cbs_init creates fresh input/output contexts.
        self.read_ctx = Vp9CbsContext::default();
        self.write_ctx = Vp9CbsContext::default();
        // par_out starts as a copy of par_in; with extradata the generic CBS
        // init rewrites it and stores the result in par_out.
        self.extradata_out.clone_from(&par.extradata);
        if !par.extradata.is_empty() {
            let rewritten = self.process_data(&par.extradata)?;
            self.extradata_out = rewritten;
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let mut pkt = packet.clone();

        // cbs_bsf_update_side_data: read, update and rewrite NEW_EXTRADATA
        // side data (the rewritten data is appended as a new side data entry,
        // exactly like av_packet_new_side_data in C).
        if let Some(side_data) = crate::get_side_data(&pkt, AV_PKT_DATA_NEW_EXTRADATA) {
            let side_data = side_data.to_vec();
            let rewritten = self.process_data(&side_data)?;
            pkt.side_data.push((AV_PKT_DATA_NEW_EXTRADATA, rewritten));
        }

        let data = pkt.data().to_vec();
        let out = self.process_data(&data)?;
        Ok(Some(crate::packet_with_data(&pkt, out)))
    }

    fn name(&self) -> &'static str {
        "vp9_metadata"
    }
}
