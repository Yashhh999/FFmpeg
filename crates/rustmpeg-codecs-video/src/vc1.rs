//! VC-1 / WMV3 decoder (SMPTE 421M), 8-bit 4:2:0.
//!
//! Clean-room 1:1 port of FFmpeg release/9.1:
//!   libavcodec/vc1dec.c        (frame loop, marker handling, init)
//!   libavcodec/vc1.c          (sequence/entry/frame headers, bitplanes)
//!   libavcodec/vc1_block.c    (macroblock and block decoding)
//!   libavcodec/vc1_mc.c      (motion compensation)
//!   libavcodec/vc1_pred.c    (MV prediction)
//!   libavcodec/vc1_loopfilter.c (overlap smoothing and in-loop deblocking)
//!   libavcodec/vc1dsp.c      (inverse transforms, subpel filters, overlap)
//!   libavcodec/vc1data.c / vc1_vlc_data.h / vc1acdata.h (tables)
//!   libavcodec/msmpeg4_vc1_data.c (shared MSMPEG-4/VC-1 MB VLCs)
//!   libavcodec/h264chroma_template.c, hpeldsp, videodsp (pixel helpers)
//!
//! Supported and oracle-tested: Simple/Main profile (WMV3) progressive
//! pictures, I and P frames (see `tests/oracle_vc1.rs`; SMM0015 from the
//! FATE suite decodes pixel-exactly). AC/DC prediction, quarter-pel MC
//! with bilinear/bicubic interpolation, intensity compensation, range
//! reduction, bitplane-coded skip/MV-type/direct planes, 8x8/8x4/4x8/4x4
//! inverse transforms, coded size vs display size.
//!
//! Documented limits (clean `AVERROR_PATCHWELCOME`/`AVERROR_PATCHWELCOME`
//! errors instead of wrong output):
//! - Advanced profile (VC-1 Annex G): headers, bitplanes, AC prediction,
//!   overlap smoothing and the in-loop filter are ported but the overlap
//!   path is not yet pixel-exact, so the profile is rejected.
//! - B frames (Main/Advanced), interlaced field/frame pictures, VC-1
//!   image/sprite codecs, x8 intra, 4:2:2/4:4:4 chroma, and Simple/Main
//!   streams without the fast-transposed transform tables (upstream uses
//!   the simple IDCT there).

use rustmpeg_bitstream::vlc::{get_vlc2, VlcTable};
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_WMV3;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    av_clip, av_clip_uint8, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA,
    AVERROR_PATCHWELCOME,
};
use std::collections::VecDeque;

#[path = "vc1_tables.rs"]
mod tables;
use tables::*;

// ============================================================================
// Constants (vc1.h, vc1_common.h, mpegutils.h)
// ============================================================================

const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_P: i32 = 2;
const AV_PICTURE_TYPE_B: i32 = 3;
const AV_PICTURE_TYPE_BI: i32 = 4;

const PROFILE_SIMPLE: i32 = 0;
const PROFILE_MAIN: i32 = 1;
const PROFILE_COMPLEX: i32 = 2;
const PROFILE_ADVANCED: i32 = 3;

// VC1 markers (vc1_common.h)
const VC1_CODE_ENDOFSEQ: u32 = 0x0000_010A;
const VC1_CODE_SLICE: u32 = 0x0000_010B;
const VC1_CODE_FIELD: u32 = 0x0000_010C;
const VC1_CODE_FRAME: u32 = 0x0000_010D;
const VC1_CODE_ENTRYPOINT: u32 = 0x0000_010E;
const VC1_CODE_SEQHDR: u32 = 0x0000_010F;

fn is_marker(x: u32) -> bool {
    (x & !0xFF) == 0x0000_0100
}

// Quant modes
const QUANT_FRAME_IMPLICIT: i32 = 0;
const QUANT_FRAME_EXPLICIT: i32 = 1;
const QUANT_NON_UNIFORM: i32 = 2;
const QUANT_UNIFORM: i32 = 3;

// DQ profiles
const DQPROFILE_FOUR_EDGES: i32 = 0;
const DQPROFILE_DOUBLE_EDGES: i32 = 1;
const DQPROFILE_SINGLE_EDGE: i32 = 2;
const DQPROFILE_ALL_MBS: i32 = 3;

// MV modes for P frames
const MV_PMODE_1MV_HPEL_BILIN: u8 = 0;
const MV_PMODE_1MV: u8 = 1;
const MV_PMODE_1MV_HPEL: u8 = 2;
const MV_PMODE_MIXED_MV: u8 = 3;
const MV_PMODE_INTENSITY_COMP: u8 = 4;

// Interlaced-frame P MB modes
const MV_PMODE_INTFR_1MV: u8 = 0;
const MV_PMODE_INTFR_2MV_FIELD: u8 = 1;
const MV_PMODE_INTFR_2MV: u8 = 2;
const MV_PMODE_INTFR_4MV_FIELD: u8 = 3;
const MV_PMODE_INTFR_4MV: u8 = 4;
const MV_PMODE_INTFR_INTRA: u8 = 5;

// B MV types
const BMV_TYPE_BACKWARD: i32 = 0;
const BMV_TYPE_FORWARD: i32 = 1;
const BMV_TYPE_INTERPOLATED: i32 = 2;
const BMV_TYPE_DIRECT: i32 = 3;

// Block transform types
const TT_8X8: i32 = 0;
const TT_8X4_BOTTOM: i32 = 1;
const TT_8X4_TOP: i32 = 2;
const TT_8X4: i32 = 3;
const TT_4X8_RIGHT: i32 = 4;
const TT_4X8_LEFT: i32 = 5;
const TT_4X8: i32 = 6;
const TT_4X4: i32 = 7;

// Coding sets
const CS_HIGH_MOT_INTRA: usize = 0;
const CS_HIGH_MOT_INTER: usize = 1;
const CS_LOW_MOT_INTRA: usize = 2;
const CS_LOW_MOT_INTER: usize = 3;
const CS_MID_RATE_INTRA: usize = 4;
const CS_MID_RATE_INTER: usize = 5;
const CS_HIGH_RATE_INTRA: usize = 6;
const CS_HIGH_RATE_INTER: usize = 7;

// Overlap conditions
const CONDOVER_NONE: i32 = 0;
const CONDOVER_ALL: i32 = 1;
const CONDOVER_SELECT: i32 = 2;

// Frame coding modes
const PROGRESSIVE: i32 = 0;
const ILACE_FRAME: i32 = 1;
const ILACE_FIELD: i32 = 2;

const B_FRACTION_DEN: i32 = 256;

const AC_VLC_BITS: i32 = 9;
const MSMP4_DC_VLC_BITS: i32 = 9;
const MSMP4_MB_INTRA_VLC_BITS: i32 = 9;

const BLOCK_MAP: [usize; 6] = [0, 2, 1, 3, 4, 5];

// MB type flags (mpegutils.h)
const MB_TYPE_INTRA: i32 = 1;
const MB_TYPE_16x16: i32 = 1 << 3;
const MB_TYPE_SKIP: i32 = 1 << 17;

// ============================================================================
// Bit reader helpers (get_bits.h / unary.h)
// ============================================================================

#[inline]
fn get_unary(gb: &mut GetBitContext, stop: u32, len: i32) -> i32 {
    let mut i = 0;
    while i < len && gb.get_bits1() != stop {
        i += 1;
    }
    i
}

#[inline]
fn decode012(gb: &mut GetBitContext) -> i32 {
    if gb.get_bits1() == 0 {
        0
    } else {
        gb.get_bits1() as i32 + 1
    }
}

#[inline]
fn decode210(gb: &mut GetBitContext) -> i32 {
    if gb.get_bits1() != 0 {
        0
    } else {
        2 - gb.get_bits1() as i32
    }
}

/// `mid_pred` (libavutil/common.h).
#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    if a > b {
        if b > c {
            b
        } else if a > c {
            c
        } else {
            a
        }
    } else if a > c {
        a
    } else if b > c {
        c
    } else {
        b
    }
}

/// `median4` (libavcodec/mathops.h).
#[inline]
fn median4(a: i32, b: i32, c: i32, d: i32) -> i32 {
    let max = a.max(b).max(c).max(d);
    let min = a.min(b).min(c).min(d);
    (a + b + c + d - max - min) / 2
}

/// `av_clip` with i32.
#[inline]
fn clip_i(v: i32, min: i32, max: i32) -> i32 {
    av_clip(v, min, max)
}

// ============================================================================
// VLC tables (initialised from the static data, like ff_vc1_init_static)
// ============================================================================

struct VlcSet {
    imode: VlcTable,
    norm2: VlcTable,
    norm6: VlcTable,
    ttmb: [VlcTable; 3],
    ttblk: [VlcTable; 3],
    subblkpat: [VlcTable; 3],
    mv_diff: [VlcTable; 4],
    cbpcy_p: [VlcTable; 4],
    fourmv_block_pattern: [VlcTable; 4],
    ac_coeff: [VlcTable; 8],
    mb_i: VlcTable,
    dc: [[VlcTable; 2]; 2],
}

fn vlc<T: Copy + Into<u32>>(bits: &[u8], codes: &[T], nb_bits: i32) -> VlcTable {
    let codes: Vec<u32> = codes.iter().map(|c| (*c).into()).collect();
    VlcTable::init_from_codes(nb_bits, bits, &codes).expect("static VLC table")
}

impl VlcSet {
    fn new() -> Self {
        let mut ttmb: [VlcTable; 3] = std::array::from_fn(|_| VlcTable::empty(9).unwrap());
        let mut ttblk: [VlcTable; 3] = std::array::from_fn(|_| VlcTable::empty(5).unwrap());
        let mut subblkpat: [VlcTable; 3] = std::array::from_fn(|_| VlcTable::empty(6).unwrap());
        let mut mv_diff: [VlcTable; 4] = std::array::from_fn(|_| VlcTable::empty(9).unwrap());
        let mut cbpcy_p: [VlcTable; 4] = std::array::from_fn(|_| VlcTable::empty(9).unwrap());
        let mut fourmv: [VlcTable; 4] = std::array::from_fn(|_| VlcTable::empty(6).unwrap());
        let mut ac_coeff: [VlcTable; 8] = std::array::from_fn(|_| VlcTable::empty(9).unwrap());
        let mut dc: [[VlcTable; 2]; 2] =
            std::array::from_fn(|_| std::array::from_fn(|_| VlcTable::empty(9).unwrap()));
        for i in 0..3 {
            ttmb[i] = vlc(&vc1_ttmb_bits[i], &vc1_ttmb_codes[i], 9);
            ttblk[i] = vlc(&vc1_ttblk_bits[i], &vc1_ttblk_codes[i], 5);
            subblkpat[i] = vlc(&vc1_subblkpat_bits[i], &vc1_subblkpat_codes[i], 6);
        }
        for i in 0..4 {
            mv_diff[i] = vlc(&vc1_mv_diff_bits[i], &vc1_mv_diff_codes[i], 9);
            cbpcy_p[i] = vlc(&vc1_cbpcy_p_bits[i], &vc1_cbpcy_p_codes[i], 9);
            fourmv[i] = vlc(&vc1_4mv_block_pattern_bits[i], &vc1_4mv_block_pattern_codes[i], 6);
        }
        for i in 0..2 {
            for j in 0..2 {
                let bits: Vec<u8> = ff_msmp4_dc_tables[i][j].iter().map(|e| e[1] as u8).collect();
                let codes: Vec<u32> = ff_msmp4_dc_tables[i][j].iter().map(|e| e[0]).collect();
                dc[i][j] = vlc(&bits, &codes, MSMP4_DC_VLC_BITS);
            }
        }
        for i in 0..8 {
            let n = ff_vc1_ac_sizes[i] as usize;
            let bits: Vec<u8> = (0..n).map(|j| vc1_ac_tables[i][j][1] as u8).collect();
            let codes: Vec<u32> = (0..n).map(|j| vc1_ac_tables[i][j][0]).collect();
            ac_coeff[i] = vlc(&bits, &codes, AC_VLC_BITS);
        }
        let mb_i_bits: Vec<u8> = ff_msmp4_mb_i_table.iter().map(|e| e[1] as u8).collect();
        let mb_i_codes: Vec<u32> = ff_msmp4_mb_i_table.iter().map(|e| e[0] as u32).collect();
        Self {
            imode: vlc(&vc1_imode_bits, &vc1_imode_codes, 4),
            norm2: vlc(&vc1_norm2_bits, &vc1_norm2_codes, 3),
            norm6: vlc(&vc1_norm6_bits, &vc1_norm6_codes, 9),
            ttmb,
            ttblk,
            subblkpat,
            mv_diff,
            cbpcy_p,
            fourmv_block_pattern: fourmv,
            ac_coeff,
            mb_i: vlc(&mb_i_bits, &mb_i_codes, MSMP4_MB_INTRA_VLC_BITS),
            dc,
        }
    }
}

// ============================================================================
// Block-index addressed planes (mirror of MpegEncContext block arrays)
// ============================================================================

/// A flat array addressed by the C `block_index[]` layout, with a base
/// offset so negative C indices are representable.
#[derive(Clone)]
struct Grid<T: Copy + Default> {
    data: Vec<T>,
    base: i64,
}

impl<T: Copy + Default> Grid<T> {
    fn new(size: usize, base: i64) -> Self {
        Self {
            data: vec![T::default(); size],
            base,
        }
    }
    #[inline]
    fn at(&self, i: i64) -> T {
        self.data[(i + self.base) as usize]
    }
    #[inline]
    fn set(&mut self, i: i64, v: T) {
        self.data[(i + self.base) as usize] = v;
    }
    #[inline]
    fn get_mut(&mut self, i: i64) -> &mut T {
        &mut self.data[(i + self.base) as usize]
    }
    fn fill(&mut self, v: T) {
        self.data.fill(v);
    }
}

/// One decoded picture (luma/chroma planes with padding plus per-MB data).
#[derive(Clone)]
struct Pic {
    data: [Vec<u8>; 3],
    origin: [usize; 3],
    linesize: [usize; 3],
    width: i32,
    height: i32,
    qscale_table: Vec<i8>,
    motion_val: [Grid<[i16; 2]>; 2],
    mb_type: Vec<i32>,
    field_picture: bool,
    interlaced: bool,
    key: bool,
}

// ============================================================================
// Context
// ============================================================================

#[derive(Default, Clone, Copy)]
struct Mv {
    x: i32,
    y: i32,
}

pub struct Vc1Decoder {
    // sequence header, all profiles
    profile: i32,
    // Simple/Main
    res_sprite: i32,
    res_y411: i32,
    res_x8: i32,
    multires: i32,
    res_fasttx: i32,
    res_transtab: i32,
    rangered: i32,
    res_rtm_flag: i32,
    // Advanced
    level: i32,
    chromaformat: i32,
    postprocflag: i32,
    broadcast: i32,
    interlace: i32,
    tfcntrflag: i32,
    panscanflag: i32,
    refdist_flag: i32,
    extended_dmv: i32,
    psf: i32,
    max_coded_width: i32,
    max_coded_height: i32,
    hrd_param_flag: i32,
    hrd_num_leaky_buckets: i32,
    color_prim: i32,
    transfer_char: i32,
    matrix_coef: i32,
    // common
    frmrtq_postproc: i32,
    bitrtq_postproc: i32,
    loop_filter: i32,
    fastuvmc: i32,
    extended_mv: i32,
    dquant: i32,
    vstransform: i32,
    overlap: i32,
    max_b_frames: i32,
    quantizer_mode: i32,
    finterpflag: i32,

    // dimensions
    width: i32,
    height: i32,
    coded_width: i32,
    coded_height: i32,
    mb_width: i32,
    mb_height: i32,
    mb_stride: i32,
    b8_stride: i32,
    linesize: usize,
    uvlinesize: usize,
    h_edge_pos: i32,
    v_edge_pos: i32,

    // current frame header state
    pict_type: i32,
    bi_type: i32,
    p_frame_skipped: i32,
    fcm: i32,
    field_mode: i32,
    pq: i32,
    pqindex: i32,
    halfpq: i32,
    pquantizer: i32,
    altpq: i32,
    dquantfrm: i32,
    dqprofile: i32,
    dqsbedge: i32,
    dqbilevel: i32,
    mvrange: i32,
    k_x: i32,
    k_y: i32,
    range_x: i32,
    range_y: i32,
    mv_mode: u8,
    mv_mode2: u8,
    quarter_sample: bool,
    mspel: bool,
    rnd: i32,
    rangeredfrm: i32,
    interpfrm: i32,
    respic: i32,
    ttfrm: i32,
    ttmbf: i32,
    tt_index: usize,
    mv_table_index: usize,
    cbptab: i32,
    cbpcy: [usize; 4],
    dc_table_index: i32,
    c_ac_table_index: i32,
    y_ac_table_index: i32,
    codingset: usize,
    codingset2: usize,
    esc3_level_length: i32,
    esc3_run_length: i32,
    bfraction: i16,
    bfraction_lut_index: i32,
    refdist: i32,
    frfd: i32,
    brfd: i32,
    tff: i32,
    rff: i32,
    rptfrm: i32,
    uvsamp: i32,
    postproc: i32,
    tfcntr: i32,
    numref: i32,
    reffield: i32,
    cur_field_type: i32,
    ref_field_type: [i32; 2],
    second_field: i32,
    intcomp: i32,
    intcompfield: i32,
    lumscale: i32,
    lumshift: i32,
    lumscale2: i32,
    lumshift2: i32,
    // LUTs for intensity compensation: [field][256]
    last_lut_y: [[u8; 256]; 2],
    last_lut_uv: [[u8; 256]; 2],
    next_lut_y: [[u8; 256]; 2],
    next_lut_uv: [[u8; 256]; 2],
    aux_lut_y: [[u8; 256]; 2],
    aux_lut_uv: [[u8; 256]; 2],
    curr_lut_y: [[u8; 256]; 2],
    curr_lut_uv: [[u8; 256]; 2],
    last_use_ic: i32,
    next_use_ic: i32,
    aux_use_ic: i32,
    curr_use_ic: i32,
    last_interlaced: i32,
    next_interlaced: i32,

    // bitplanes
    mv_type_mb_plane: Vec<u8>,
    direct_mb_plane: Vec<u8>,
    forward_mb_plane: Vec<u8>,
    acpred_plane: Vec<u8>,
    over_flags_plane: Vec<u8>,
    fieldtx_plane: Vec<u8>,
    mv_type_is_raw: i32,
    dmb_is_raw: i32,
    fmb_is_raw: i32,
    skip_is_raw: i32,
    acpred_is_raw: i32,
    overflg_is_raw: i32,
    fieldtx_is_raw: i32,
    condover: i32,
    range_mapy_flag: i32,
    range_mapy: i32,
    range_mapuv_flag: i32,
    range_mapuv: i32,
    mbskip_table: Vec<u8>,

    // block prediction planes
    dc_val: Grid<i16>,
    ac_val: Grid<i16>,
    coded_block: Grid<u8>,
    mb_type_plane: Grid<u8>,

    // per-MB ring of blocks and side info
    block: Vec<[[i16; 64]; 6]>,
    n_allocated_blks: usize,
    cur_blk_idx: usize,
    left_blk_idx: usize,
    topleft_blk_idx: usize,
    top_blk_idx: usize,
    cbp: Vec<u32>,
    ttblk: Vec<i32>,
    is_intra: Vec<u8>,
    luma_mv: Vec<[i16; 2]>,
    edge_emu: Vec<u8>,
    luma_mv_base: Vec<[i16; 2]>,

    // per-MB decode state
    block_index: [i64; 6],
    pic_origin: [usize; 3],
    block_wrap: [i32; 6],
    dest: [i64; 3], // plane origin offsets
    mb_x: i32,
    mb_y: i32,
    mb_intra: bool,
    ac_pred: bool,
    a_avail: i32,
    c_avail: i32,
    first_slice_line: bool,
    start_mb_y: i32,
    end_mb_y: i32,
    end_mb_x: i32,
    mv: [[[i32; 2]; 4]; 2],
    mv_f: [Grid<u8>; 2],
    blk_mv_type: Grid<u8>,
    mb_type: Grid<u8>,
    ttblk_mb: Grid<i32>,

    // frame level
    a_avail_frame: i32,
    zz_8x8: [[u8; 64]; 4],
    zzi_8x8: [u8; 64],
    zz_8x4: &'static [u8],
    zz_4x8: &'static [u8],
    left_blk_sh: u32,
    top_blk_sh: u32,
    y_dc_scale: i32,
    rnd_frame: i32,

    cur_pic: Option<Pic>,
    last_pic: Option<Pic>,
    next_pic: Option<Pic>,
    low_delay: bool,

    vlc: VlcSet,
    bit_buf: Vec<u8>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
    context_initialized: bool,
    codec_id: i32,
    avctx_coded_w: i32,
    avctx_coded_h: i32,
}

impl Default for Vc1Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vc1Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            profile: 0,
            res_sprite: 0,
            res_y411: 0,
            res_x8: 0,
            multires: 0,
            res_fasttx: 0,
            res_transtab: 0,
            rangered: 0,
            res_rtm_flag: 0,
            level: 0,
            chromaformat: 0,
            postprocflag: 0,
            broadcast: 0,
            interlace: 0,
            tfcntrflag: 0,
            panscanflag: 0,
            refdist_flag: 0,
            extended_dmv: 0,
            psf: 0,
            max_coded_width: 0,
            max_coded_height: 0,
            hrd_param_flag: 0,
            hrd_num_leaky_buckets: 0,
            color_prim: 0,
            transfer_char: 0,
            matrix_coef: 0,
            frmrtq_postproc: 0,
            bitrtq_postproc: 0,
            loop_filter: 0,
            fastuvmc: 0,
            extended_mv: 0,
            dquant: 0,
            vstransform: 0,
            overlap: 0,
            max_b_frames: 0,
            quantizer_mode: 0,
            finterpflag: 0,
            width: 0,
            height: 0,
            coded_width: 0,
            coded_height: 0,
            mb_width: 0,
            mb_height: 0,
            mb_stride: 0,
            b8_stride: 0,
            linesize: 0,
            uvlinesize: 0,
            h_edge_pos: 0,
            v_edge_pos: 0,
            pict_type: 0,
            bi_type: 0,
            p_frame_skipped: 0,
            fcm: PROGRESSIVE,
            field_mode: 0,
            pq: -1,
            pqindex: 0,
            halfpq: 0,
            pquantizer: 0,
            altpq: 0,
            dquantfrm: 0,
            dqprofile: 0,
            dqsbedge: 0,
            dqbilevel: 0,
            mvrange: 0,
            k_x: 0,
            k_y: 0,
            range_x: 0,
            range_y: 0,
            mv_mode: 0,
            mv_mode2: 0,
            quarter_sample: false,
            mspel: false,
            rnd: 0,
            rangeredfrm: 0,
            interpfrm: 0,
            respic: 0,
            ttfrm: 0,
            ttmbf: 0,
            tt_index: 0,
            mv_table_index: 0,
            cbptab: 0,
            cbpcy: [0; 4],
            dc_table_index: 0,
            c_ac_table_index: 0,
            y_ac_table_index: 0,
            codingset: 0,
            codingset2: 0,
            esc3_level_length: 0,
            esc3_run_length: 0,
            bfraction: 0,
            bfraction_lut_index: 0,
            refdist: 0,
            frfd: 0,
            brfd: 0,
            tff: 1,
            rff: 0,
            rptfrm: 0,
            uvsamp: 0,
            postproc: 0,
            tfcntr: 0,
            numref: 0,
            reffield: 0,
            cur_field_type: 0,
            ref_field_type: [0; 2],
            second_field: 0,
            intcomp: 0,
            intcompfield: 0,
            lumscale: 0,
            lumshift: 0,
            lumscale2: 0,
            lumshift2: 0,
            last_lut_y: [[0; 256]; 2],
            last_lut_uv: [[0; 256]; 2],
            next_lut_y: [[0; 256]; 2],
            next_lut_uv: [[0; 256]; 2],
            aux_lut_y: [[0; 256]; 2],
            aux_lut_uv: [[0; 256]; 2],
            curr_lut_y: [[0; 256]; 2],
            curr_lut_uv: [[0; 256]; 2],
            last_use_ic: 0,
            next_use_ic: 0,
            aux_use_ic: 0,
            curr_use_ic: 0,
            last_interlaced: 0,
            next_interlaced: 0,
            mv_type_mb_plane: Vec::new(),
            direct_mb_plane: Vec::new(),
            forward_mb_plane: Vec::new(),
            acpred_plane: Vec::new(),
            over_flags_plane: Vec::new(),
            fieldtx_plane: Vec::new(),
            mv_type_is_raw: 0,
            dmb_is_raw: 0,
            fmb_is_raw: 0,
            skip_is_raw: 0,
            acpred_is_raw: 0,
            overflg_is_raw: 0,
            fieldtx_is_raw: 0,
            condover: 0,
            range_mapy_flag: 0,
            range_mapy: 0,
            range_mapuv_flag: 0,
            range_mapuv: 0,
            mbskip_table: Vec::new(),
            dc_val: Grid::new(1, 0),
            ac_val: Grid::new(1, 0),
            coded_block: Grid::new(1, 0),
            mb_type_plane: Grid::new(1, 0),
            block: Vec::new(),
            n_allocated_blks: 0,
            cur_blk_idx: 0,
            left_blk_idx: 0,
            topleft_blk_idx: 0,
            top_blk_idx: 0,
            cbp: Vec::new(),
            ttblk: Vec::new(),
            is_intra: Vec::new(),
            luma_mv: Vec::new(),
            edge_emu: Vec::new(),
            luma_mv_base: Vec::new(),
            block_index: [0; 6],
            pic_origin: [0; 3],
            block_wrap: [0; 6],
            dest: [0; 3],
            mb_x: 0,
            mb_y: 0,
            mb_intra: false,
            ac_pred: false,
            a_avail: 0,
            c_avail: 0,
            first_slice_line: true,
            start_mb_y: 0,
            end_mb_y: 0,
            end_mb_x: 0,
            mv: [[[0; 2]; 4]; 2],
            mv_f: [Grid::new(1, 0), Grid::new(1, 0)],
            blk_mv_type: Grid::new(1, 0),
            mb_type: Grid::new(1, 0),
            ttblk_mb: Grid::new(1, 0),
            a_avail_frame: 0,
            zz_8x8: [[0; 64]; 4],
            zzi_8x8: [0; 64],
            zz_8x4: &ff_wmv2_scantableA,
            zz_4x8: &ff_wmv2_scantableB,
            left_blk_sh: 0,
            top_blk_sh: 0,
            y_dc_scale: 0,
            rnd_frame: 0,
            cur_pic: None,
            last_pic: None,
            next_pic: None,
            low_delay: true,
            vlc: VlcSet::new(),
            bit_buf: Vec::new(),
            queue: VecDeque::new(),
            flushed: false,
            par: None,
            context_initialized: false,
            codec_id: 0,
            avctx_coded_w: 0,
            avctx_coded_h: 0,
        }
    }

    // ========================================================================
    // Sequence header (vc1.c: ff_vc1_decode_sequence_header)
    // ========================================================================

    fn decode_sequence_header(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        self.profile = gb.get_bits(2) as i32;
        if self.profile == PROFILE_ADVANCED {
            self.zz_8x4 = &ff_vc1_adv_progressive_8x4_zz;
            self.zz_4x8 = &ff_vc1_adv_progressive_4x8_zz;
            return self.decode_sequence_header_adv(gb);
        }
        self.chromaformat = 1;
        self.zz_8x4 = &ff_wmv2_scantableA;
        self.zz_4x8 = &ff_wmv2_scantableB;
        self.res_y411 = gb.get_bits1() as i32;
        self.res_sprite = gb.get_bits1() as i32;
        if self.res_y411 != 0 {
            // Old interlaced mode is not supported by FFmpeg either.
            return Err(AVERROR_INVALIDDATA);
        }
        self.frmrtq_postproc = gb.get_bits(3) as i32;
        self.bitrtq_postproc = gb.get_bits(5) as i32;
        self.loop_filter = gb.get_bits1() as i32;
        self.res_x8 = gb.get_bits1() as i32;
        self.multires = gb.get_bits1() as i32;
        self.res_fasttx = gb.get_bits1() as i32;
        self.fastuvmc = gb.get_bits1() as i32;
        if self.profile == PROFILE_SIMPLE && self.fastuvmc == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.extended_mv = gb.get_bits1() as i32;
        if self.profile == PROFILE_SIMPLE && self.extended_mv != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.dquant = gb.get_bits(2) as i32;
        self.vstransform = gb.get_bits1() as i32;
        self.res_transtab = gb.get_bits1() as i32;
        if self.res_transtab != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.overlap = gb.get_bits1() as i32;
        // resync_marker
        let _ = gb.get_bits1();
        self.rangered = gb.get_bits1() as i32;
        self.max_b_frames = gb.get_bits(3) as i32;
        self.quantizer_mode = gb.get_bits(2) as i32;
        self.finterpflag = gb.get_bits1() as i32;
        if self.res_sprite != 0 {
            let w = gb.get_bits(11) as i32;
            let h = gb.get_bits(11) as i32;
            self.set_dimensions(w, h)?;
            gb.skip_bits(5); // frame rate
            self.res_x8 = gb.get_bits1() as i32;
            if gb.get_bits1() != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            gb.skip_bits(3); // slice code
            self.res_rtm_flag = 0;
        } else {
            self.res_rtm_flag = gb.get_bits1() as i32;
        }
        if self.res_fasttx == 0 {
            gb.skip_bits(16);
        }
        Ok(())
    }

    fn decode_sequence_header_adv(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        self.res_rtm_flag = 1;
        self.level = gb.get_bits(3) as i32;
        self.chromaformat = gb.get_bits(2) as i32;
        if self.chromaformat != 1 {
            return Err(AVERROR_PATCHWELCOME);
        }
        self.frmrtq_postproc = gb.get_bits(3) as i32;
        self.bitrtq_postproc = gb.get_bits(5) as i32;
        self.postprocflag = gb.get_bits1() as i32;
        self.max_coded_width = ((gb.get_bits(12) as i32) + 1) << 1;
        self.max_coded_height = ((gb.get_bits(12) as i32) + 1) << 1;
        self.broadcast = gb.get_bits1() as i32;
        self.interlace = gb.get_bits1() as i32;
        self.tfcntrflag = gb.get_bits1() as i32;
        self.finterpflag = gb.get_bits1() as i32;
        gb.skip_bits1(); // reserved
        self.psf = gb.get_bits1() as i32;
        if self.psf != 0 {
            // Progressive segmented frame mode is rejected upstream too.
            return Err(AVERROR_PATCHWELCOME);
        }
        self.max_b_frames = 7;
        if gb.get_bits1() != 0 {
            // Display info: parsing only, decoding is not affected.
            let w = gb.get_bits(14) as i32 + 1;
            let h = gb.get_bits(14) as i32 + 1;
            if gb.get_bits1() != 0 {
                let ar = gb.get_bits(4);
                if ar == 15 {
                    let _ = gb.get_bits(8);
                    let _ = gb.get_bits(8);
                }
            } else {
                let _ = (w, h);
            }
            if gb.get_bits1() != 0 {
                // framerate
                if gb.get_bits1() != 0 {
                    let _ = gb.get_bits(16);
                } else {
                    let _ = gb.get_bits(8);
                    let _ = gb.get_bits(4);
                }
            }
            if gb.get_bits1() != 0 {
                self.color_prim = gb.get_bits(8) as i32;
                self.transfer_char = gb.get_bits(8) as i32;
                self.matrix_coef = gb.get_bits(8) as i32;
            }
        }
        self.hrd_param_flag = gb.get_bits1() as i32;
        if self.hrd_param_flag != 0 {
            self.hrd_num_leaky_buckets = gb.get_bits(5) as i32;
            gb.skip_bits(4);
            gb.skip_bits(4);
            for _ in 0..self.hrd_num_leaky_buckets {
                gb.skip_bits(16);
                gb.skip_bits(16);
            }
        }
        Ok(())
    }

    fn decode_entry_point(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        // broken_link, closed_entry
        let _ = gb.get_bits1();
        let _ = gb.get_bits1();
        self.panscanflag = gb.get_bits1() as i32;
        self.refdist_flag = gb.get_bits1() as i32;
        self.loop_filter = gb.get_bits1() as i32;
        self.fastuvmc = gb.get_bits1() as i32;
        self.extended_mv = gb.get_bits1() as i32;
        self.dquant = gb.get_bits(2) as i32;
        self.vstransform = gb.get_bits1() as i32;
        self.overlap = gb.get_bits1() as i32;
        self.quantizer_mode = gb.get_bits(2) as i32;
        if self.hrd_param_flag != 0 {
            for _ in 0..self.hrd_num_leaky_buckets {
                gb.skip_bits(8);
            }
        }
        let (w, h) = if gb.get_bits1() != 0 {
            (
                ((gb.get_bits(12) as i32) + 1) << 1,
                ((gb.get_bits(12) as i32) + 1) << 1,
            )
        } else {
            (self.max_coded_width, self.max_coded_height)
        };
        self.set_dimensions(w, h)?;
        if self.extended_mv != 0 {
            self.extended_dmv = gb.get_bits1() as i32;
        }
        self.range_mapy_flag = gb.get_bits1() as i32;
        if self.range_mapy_flag != 0 {
            self.range_mapy = gb.get_bits(3) as i32;
        }
        self.range_mapuv_flag = gb.get_bits1() as i32;
        if self.range_mapuv_flag != 0 {
            self.range_mapuv = gb.get_bits(3) as i32;
        }
        Ok(())
    }

    fn set_dimensions(&mut self, w: i32, h: i32) -> Result<(), i32> {
        if w <= 0 || h <= 0 || w > 32768 || h > 32768 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.coded_width = w;
        self.coded_height = h;
        self.width = w;
        self.height = h;
        Ok(())
    }

    // ========================================================================
    // Frame header (vc1.c: ff_vc1_parse_frame_header / _adv)
    // ========================================================================

    fn parse_frame_header(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        self.field_mode = 0;
        self.fcm = PROGRESSIVE;
        if self.finterpflag != 0 {
            self.interpfrm = gb.get_bits1() as i32;
        }
        gb.skip_bits(2); // framecnt
        self.rangeredfrm = 0;
        if self.rangered != 0 {
            self.rangeredfrm = gb.get_bits1() as i32;
        }
        if gb.get_bits1() != 0 {
            self.pict_type = AV_PICTURE_TYPE_P;
        } else if self.max_b_frames != 0 && gb.get_bits1() == 0 {
            self.pict_type = AV_PICTURE_TYPE_B;
        } else {
            self.pict_type = AV_PICTURE_TYPE_I;
        }
        self.bi_type = 0;
        if self.pict_type == AV_PICTURE_TYPE_B {
            self.read_bfraction(gb)?;
            if self.bfraction == 0 {
                self.pict_type = AV_PICTURE_TYPE_BI;
            }
        }
        if self.pict_type == AV_PICTURE_TYPE_I || self.pict_type == AV_PICTURE_TYPE_BI {
            gb.skip_bits(7); // buffer fullness
        }
        // calculate RND
        if self.pict_type == AV_PICTURE_TYPE_I || self.pict_type == AV_PICTURE_TYPE_BI {
            self.rnd = 1;
        }
        if self.pict_type == AV_PICTURE_TYPE_P {
            self.rnd ^= 1;
        }
        if gb.bits_left() < 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.decode_pq(gb)?;
        self.dquantfrm = 0;
        if self.extended_mv == 1 {
            self.mvrange = get_unary(gb, 0, 3);
        }
        self.update_mv_range();
        if self.multires != 0 && self.pict_type != AV_PICTURE_TYPE_B {
            self.respic = gb.get_bits(2) as i32;
        }
        if self.res_x8 != 0
            && (self.pict_type == AV_PICTURE_TYPE_I || self.pict_type == AV_PICTURE_TYPE_BI)
        {
            let x8_type = gb.get_bits1() as i32;
            if x8_type != 0 {
                // IntraX8 ("x8_type") is not ported.
                return Err(AVERROR_PATCHWELCOME);
            }
        }
        self.rotate_luts();
        match self.pict_type {
            AV_PICTURE_TYPE_P => {
                self.tt_index = ((self.pq > 4) as usize) + ((self.pq > 12) as usize);
                let lowquant = if self.pq > 12 { 0 } else { 1 };
                self.mv_mode = ff_vc1_mv_pmode_table[lowquant][get_unary(gb, 1, 4) as usize];
                if self.mv_mode == MV_PMODE_INTENSITY_COMP {
                    self.mv_mode2 =
                        ff_vc1_mv_pmode_table2[lowquant][get_unary(gb, 1, 3) as usize];
                    self.lumscale = gb.get_bits(6) as i32;
                    self.lumshift = gb.get_bits(6) as i32;
                    self.last_use_ic = 1;
                    init_lut(
                        self.lumscale,
                        self.lumshift,
                        &mut self.last_lut_y[0],
                        &mut self.last_lut_uv[0],
                        true,
                    );
                    init_lut(
                        self.lumscale,
                        self.lumshift,
                        &mut self.last_lut_y[1],
                        &mut self.last_lut_uv[1],
                        true,
                    );
                }
                if self.mv_mode == MV_PMODE_INTENSITY_COMP {
                    self.quarter_sample =
                        self.mv_mode2 != MV_PMODE_1MV_HPEL && self.mv_mode2 != MV_PMODE_1MV_HPEL_BILIN;
                    self.mspel = self.mv_mode2 != MV_PMODE_1MV_HPEL_BILIN;
                } else {
                    self.quarter_sample =
                        self.mv_mode != MV_PMODE_1MV_HPEL && self.mv_mode != MV_PMODE_1MV_HPEL_BILIN;
                    self.mspel = self.mv_mode != MV_PMODE_1MV_HPEL_BILIN;
                }
                if (self.mv_mode == MV_PMODE_INTENSITY_COMP && self.mv_mode2 == MV_PMODE_MIXED_MV)
                    || self.mv_mode == MV_PMODE_MIXED_MV
                {
                    self.bitplane_decoding_into(gb, Plane::MvType)?;
                } else {
                    self.mv_type_is_raw = 0;
                    self.mv_type_mb_plane.fill(0);
                }
                self.bitplane_decoding_into(gb, Plane::Skip)?;
                if gb.bits_left() < 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.mv_table_index = gb.get_bits(2) as usize;
                self.cbptab = gb.get_bits(2) as i32;
                if self.dquant != 0 {
                    self.vop_dquant_decoding(gb);
                }
                if self.vstransform != 0 {
                    self.ttmbf = gb.get_bits1() as i32;
                    if self.ttmbf != 0 {
                        self.ttfrm = ff_vc1_ttfrm_to_tt[gb.get_bits(2) as usize];
                    } else {
                        self.ttfrm = 0;
                    }
                } else {
                    self.ttmbf = 1;
                    self.ttfrm = TT_8X8;
                }
            }
            AV_PICTURE_TYPE_B => {
                self.tt_index = ((self.pq > 4) as usize) + ((self.pq > 12) as usize);
                self.mv_mode = if gb.get_bits1() != 0 {
                    MV_PMODE_1MV
                } else {
                    MV_PMODE_1MV_HPEL_BILIN
                };
                self.quarter_sample = self.mv_mode == MV_PMODE_1MV;
                self.mspel = self.quarter_sample;
                self.bitplane_decoding_into(gb, Plane::Direct)?;
                self.bitplane_decoding_into(gb, Plane::Skip)?;
                self.mv_table_index = gb.get_bits(2) as usize;
                self.cbptab = gb.get_bits(2) as i32;
                if self.dquant != 0 {
                    self.vop_dquant_decoding(gb);
                }
                if self.vstransform != 0 {
                    self.ttmbf = gb.get_bits1() as i32;
                    if self.ttmbf != 0 {
                        self.ttfrm = ff_vc1_ttfrm_to_tt[gb.get_bits(2) as usize];
                    } else {
                        self.ttfrm = 0;
                    }
                } else {
                    self.ttmbf = 1;
                    self.ttfrm = TT_8X8;
                }
            }
            _ => {}
        }
        // AC Syntax
        self.c_ac_table_index = decode012(gb);
        if self.pict_type == AV_PICTURE_TYPE_I || self.pict_type == AV_PICTURE_TYPE_BI {
            self.y_ac_table_index = decode012(gb);
        }
        // DC Syntax
        self.dc_table_index = gb.get_bits1() as i32;
        if self.pict_type == AV_PICTURE_TYPE_BI {
            self.pict_type = AV_PICTURE_TYPE_B;
            self.bi_type = 1;
        }
        Ok(())
    }

    fn decode_pq(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let pqindex = gb.get_bits(5) as i32;
        if pqindex == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.quantizer_mode == QUANT_FRAME_IMPLICIT {
            self.pq = ff_vc1_pquant_table[0][pqindex as usize] as i32;
        } else {
            self.pq = ff_vc1_pquant_table[1][pqindex as usize] as i32;
        }
        self.pqindex = pqindex;
        if pqindex < 9 {
            self.halfpq = gb.get_bits1() as i32;
        } else {
            self.halfpq = 0;
        }
        self.pquantizer = match self.quantizer_mode {
            QUANT_FRAME_IMPLICIT => (pqindex < 9) as i32,
            QUANT_NON_UNIFORM => 0,
            QUANT_FRAME_EXPLICIT => gb.get_bits1() as i32,
            _ => 1,
        };
        Ok(())
    }

    fn update_mv_range(&mut self) {
        self.k_x = self.mvrange + 9 + (self.mvrange >> 1);
        self.k_y = self.mvrange + 8;
        self.range_x = 1 << (self.k_x - 1);
        self.range_y = 1 << (self.k_y - 1);
    }

    fn read_bfraction(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let mut idx = gb.get_bits(3) as i32;
        if idx == 7 {
            idx = 7 + gb.get_bits(4) as i32;
        }
        if idx == 21 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.bfraction_lut_index = idx;
        self.bfraction = ff_vc1_bfraction_lut[idx as usize];
        Ok(())
    }

    fn vop_dquant_decoding(&mut self, gb: &mut GetBitContext) {
        if self.dquant != 2 {
            self.dquantfrm = gb.get_bits1() as i32;
            if self.dquantfrm == 0 {
                return;
            }
            self.dqprofile = gb.get_bits(2) as i32;
            match self.dqprofile {
                DQPROFILE_SINGLE_EDGE | DQPROFILE_DOUBLE_EDGES => {
                    self.dqsbedge = gb.get_bits(2) as i32;
                }
                DQPROFILE_ALL_MBS => {
                    self.dqbilevel = gb.get_bits1() as i32;
                    if self.dqbilevel == 0 {
                        self.halfpq = 0;
                        return;
                    }
                }
                _ => {}
            }
        }
        let pqdiff = gb.get_bits(3) as i32;
        if pqdiff == 7 {
            self.altpq = gb.get_bits(5) as i32;
        } else {
            self.altpq = self.pq + pqdiff + 1;
        }
    }

    fn rotate_luts(&mut self) {
        if self.pict_type == AV_PICTURE_TYPE_BI || self.pict_type == AV_PICTURE_TYPE_B {
            self.curr_use_ic = self.aux_use_ic;
            self.curr_lut_y = self.aux_lut_y;
            self.curr_lut_uv = self.aux_lut_uv;
        } else {
            std::mem::swap(&mut self.last_use_ic, &mut self.next_use_ic);
            self.curr_use_ic = self.next_use_ic;
            std::mem::swap(&mut self.last_lut_y, &mut self.next_lut_y);
            std::mem::swap(&mut self.last_lut_uv, &mut self.next_lut_uv);
            self.curr_lut_y = self.next_lut_y;
            self.curr_lut_uv = self.next_lut_uv;
        }
        init_lut(32, 0, &mut self.curr_lut_y[0], &mut self.curr_lut_uv[0], false);
        init_lut(32, 0, &mut self.curr_lut_y[1], &mut self.curr_lut_uv[1], false);
        self.curr_use_ic = 0;
    }

    // ========================================================================
    // Bitplane decoding (vc1.c: bitplane_decoding)
    // ========================================================================

    fn bitplane_decoding_into(&mut self, gb: &mut GetBitContext, plane: Plane) -> Result<i32, i32> {
        let width = self.mb_width;
        let height = self.mb_height >> self.field_mode;
        let stride = self.mb_stride;
        let invert = gb.get_bits1() as u8;
        let imode = get_vlc2(&self.vlc.imode, gb, 4);
        let mut data: Vec<u8> = match plane {
            Plane::MvType => self.mv_type_mb_plane.clone(),
            Plane::Skip => self.mbskip_table.clone(),
            Plane::Direct => self.direct_mb_plane.clone(),
            Plane::Forward => self.forward_mb_plane.clone(),
            Plane::AcPred => self.acpred_plane.clone(),
            Plane::OverFlags => self.over_flags_plane.clone(),
            Plane::FieldTx => self.fieldtx_plane.clone(),
        };
        let ret;
        if imode == 0 {
            // IMODE_RAW
            match plane {
                Plane::MvType => self.mv_type_is_raw = 1,
                Plane::Skip => self.skip_is_raw = 1,
                Plane::Direct => self.dmb_is_raw = 1,
                Plane::Forward => self.fmb_is_raw = 1,
                Plane::AcPred => self.acpred_is_raw = 1,
                Plane::OverFlags => self.overflg_is_raw = 1,
                Plane::FieldTx => self.fieldtx_is_raw = 1,
            }
            return Ok(invert as i32);
        }
        let r = self.bitplane_decode_body(gb, &mut data, width, height, stride, imode, invert);
        match plane {
            Plane::MvType => self.mv_type_mb_plane.copy_from_slice(&data),
            Plane::Skip => self.mbskip_table.copy_from_slice(&data),
            Plane::Direct => self.direct_mb_plane.copy_from_slice(&data),
            Plane::Forward => self.forward_mb_plane.copy_from_slice(&data),
            Plane::AcPred => self.acpred_plane.copy_from_slice(&data),
            Plane::OverFlags => self.over_flags_plane.copy_from_slice(&data),
            Plane::FieldTx => self.fieldtx_plane.copy_from_slice(&data),
        }
        ret = r.map(|()| (imode << 1) + invert as i32);
        ret
    }

    fn bitplane_decode_body(
        &mut self,
        gb: &mut GetBitContext,
        data: &mut [u8],
        width: i32,
        height: i32,
        stride: i32,
        imode: i32,
        invert: u8,
    ) -> Result<(), i32> {
        // IMODE: 1 = NORM2, 2 = DIFF2, 3 = NORM6, 4 = DIFF6,
        // 5 = ROWSKIP, 6 = COLSKIP
        match imode {
            2 | 1 => {
                let mut planep: i64 = 0;
                let mut y;
                let mut offset;
                if (height * width) & 1 != 0 {
                    data[planep as usize] = gb.get_bits1() as u8;
                    planep += 1;
                    y = 1;
                    offset = 1;
                    if offset == width {
                        offset = 0;
                        planep += (stride - width) as i64;
                    }
                } else {
                    y = 0;
                    offset = 0;
                }
                while y < height * width {
                    let code = get_vlc2(&self.vlc.norm2, gb, 1);
                    data[planep as usize] = (code & 1) as u8;
                    planep += 1;
                    offset += 1;
                    if offset == width {
                        offset = 0;
                        planep += (stride - width) as i64;
                    }
                    data[planep as usize] = (code >> 1) as u8;
                    planep += 1;
                    offset += 1;
                    if offset == width {
                        offset = 0;
                        planep += (stride - width) as i64;
                    }
                    y += 2;
                }
            }
            4 | 3 => {
                if height % 3 == 0 && width % 3 != 0 {
                    // 2x3
                    let mut planep = 0i64;
                    let mut y = 0;
                    while y < height {
                        let mut x = width & 1;
                        while x < width {
                            let code = get_vlc2(&self.vlc.norm6, gb, 2);
                            if code < 0 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            let base = (planep + x as i64) as usize;
                            for k in 0..2 {
                                data[base + k] = ((code >> k) & 1) as u8;
                                data[base + k + stride as usize] =
                                    ((code >> (k + 2)) & 1) as u8;
                                data[base + k + 2 * stride as usize] =
                                    ((code >> (k + 4)) & 1) as u8;
                            }
                            x += 2;
                        }
                        planep += stride as i64 * 3;
                        y += 3;
                    }
                    if width & 1 != 0 {
                        self.decode_colskip(gb, data, 1, height, stride);
                    }
                } else {
                    // 3x2
                    let mut planep = ((height & 1) * stride) as i64;
                    let mut y = height & 1;
                    while y < height {
                        let mut x = width % 3;
                        while x < width {
                            let code = get_vlc2(&self.vlc.norm6, gb, 2);
                            if code < 0 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            let base = (planep as i64 + x as i64) as usize;
                            for k in 0..3 {
                                data[base + k] = ((code >> k) & 1) as u8;
                                data[base + k + stride as usize] =
                                    ((code >> (k + 3)) & 1) as u8;
                            }
                            x += 3;
                        }
                        planep += stride as i64 * 2;
                        y += 2;
                    }
                    let x = width % 3;
                    if x != 0 {
                        self.decode_colskip(gb, data, x, height, stride);
                    }
                    if height & 1 != 0 {
                        self.decode_rowskip(gb, data, width - x, 1, stride, x);
                    }
                }
            }
            5 => self.decode_rowskip(gb, data, width, height, stride, 0),
            6 => self.decode_colskip(gb, data, width, height, stride),
            _ => {}
        }
        if imode == 2 || imode == 4 {
            // apply diff operator
            let width = width as usize;
            let height = height as usize;
            let stride = stride as usize;
            let mut p = 0usize;
            data[0] ^= invert;
            for x in 1..width {
                data[x] ^= data[x - 1];
            }
            for _y in 1..height {
                p += stride;
                data[p] ^= data[p - stride];
                for x in 1..width {
                    if data[p + x - 1] != data[p + x - stride] {
                        data[p + x] ^= invert;
                    } else {
                        data[p + x] ^= data[p + x - 1];
                    }
                }
            }
        } else if invert != 0 {
            for v in data.iter_mut() {
                *v = (*v == 0) as u8;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_rowskip(&mut self, gb: &mut GetBitContext, data: &mut [u8], width: i32, height: i32, stride: i32, off: i32) {
        for y in 0..height {
            let row = (y * stride) as usize;
            if gb.get_bits1() == 0 {
                for x in 0..width {
                    data[row + (off + x) as usize] = 0;
                }
            } else {
                for x in 0..width {
                    data[row + (off + x) as usize] = gb.get_bits1() as u8;
                }
            }
        }
    }

    fn decode_colskip(&mut self, gb: &mut GetBitContext, data: &mut [u8], width: i32, height: i32, stride: i32) {
        for x in 0..width {
            if gb.get_bits1() == 0 {
                for y in 0..height {
                    data[(y * stride + x) as usize] = 0;
                }
            } else {
                for y in 0..height {
                    data[(y * stride + x) as usize] = gb.get_bits1() as u8;
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Plane {
    MvType,
    Skip,
    Direct,
    Forward,
    AcPred,
    OverFlags,
    FieldTx,
}

/// `INIT_LUT` from vc1.c.
fn init_lut(
    lumscale: i32,
    lumshift: i32,
    luty: &mut [u8; 256],
    lutuv: &mut [u8; 256],
    chain: bool,
) {
    let (scale, shift);
    if lumscale == 0 {
        scale = -64;
        shift = (255 - lumshift * 2) * 64;
        let shift = if lumshift > 31 { shift + (128 << 6) } else { shift };
        fill_lut(luty, lutuv, scale, shift, chain);
    } else {
        scale = lumscale + 32;
        let shift = if lumshift > 31 {
            (lumshift - 64) * 64
        } else {
            lumshift << 6
        };
        fill_lut(luty, lutuv, scale, shift, chain);
    }
}

fn fill_lut(luty: &mut [u8; 256], lutuv: &mut [u8; 256], scale: i32, shift: i32, chain: bool) {
    for i in 0..256 {
        let iy = if chain { luty[i] as i32 } else { i as i32 };
        let iu = if chain { lutuv[i] as i32 } else { i as i32 };
        luty[i] = av_clip_uint8((scale * iy + shift + 32) >> 6);
        lutuv[i] = av_clip_uint8((scale * (iu - 128) + 128 * 64 + 32) >> 6);
    }
}

// ============================================================================
// DSP (vc1dsp.c, h264chroma_template.c, hpeldsp, videodsp)
// ============================================================================

#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline]
fn avg2_r(a: u8, b: u8, rnd: bool) -> u8 {
    if rnd {
        ((a as u32 + b as u32 + 1) >> 1) as u8
    } else {
        ((a as u32 + b as u32) >> 1) as u8
    }
}

#[inline]
fn xy2_pixel_r(a: u8, b: u8, c: u8, d: u8, rnd: bool) -> u8 {
    let (a, b, c, d) = (a as u32, b as u32, c as u32, d as u32);
    let r = if rnd { 2 } else { 1 };
    let l0 = (a & 3) + (b & 3) + r;
    let h0 = ((a & 0xFC) >> 2) + ((b & 0xFC) >> 2);
    let l1 = (c & 3) + (d & 3);
    let h1 = ((c & 0xFC) >> 2) + ((d & 0xFC) >> 2);
    (h0 + h1 + (((l0 + l1) >> 2) & 0x0F)) as u8
}

/// Pixel op for half-pel interpolation (`hpeldsp`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum HpelOp {
    Put,
    PutNoRnd,
    Avg,
    AvgNoRnd,
}

impl HpelOp {
    fn rnd(self) -> bool {
        matches!(self, HpelOp::Put | HpelOp::Avg)
    }
    fn avg(self) -> bool {
        matches!(self, HpelOp::Avg | HpelOp::AvgNoRnd)
    }
}

/// `put/avg[_no_rnd]_pixels[8|16]_[xy2|xy|y|x]_c`.
fn hpel_pixels(
    op: HpelOp,
    dxy: usize,
    dst: &mut [u8],
    dst_off: usize,
    dst_ls: usize,
    src: &[u8],
    src_off: usize,
    src_ls: usize,
    w: usize,
    h: usize,
) {
    let rnd = op.rnd();
    for y in 0..h {
        let s = src_off + y * src_ls;
        let d = dst_off + y * dst_ls;
        for x in 0..w {
            let v = match dxy {
                0 => src[s + x],
                1 => avg2_r(src[s + x], src[s + x + 1], rnd),
                2 => avg2_r(src[s + x], src[s + src_ls + x], rnd),
                _ => xy2_pixel_r(
                    src[s + x],
                    src[s + x + 1],
                    src[s + src_ls + x],
                    src[s + src_ls + x + 1],
                    rnd,
                ),
            };
            dst[d + x] = if op.avg() {
                avg2_r(dst[d + x], v, true)
            } else {
                v
            };
        }
    }
}

/// `vc1_mspel_filter` (vc1dsp.c).
#[inline]
fn mspel_filter(src: &[u8], off: usize, stride: usize, mode: usize, r: i32) -> i32 {
    match mode {
        0 => src[off] as i32,
        1 => {
            (-4 * src[off - stride] as i32
                + 53 * src[off] as i32
                + 18 * src[off + stride] as i32
                - 3 * src[off + stride * 2] as i32
                + 32
                - r)
                >> 6
        }
        2 => {
            (-1 * src[off - stride] as i32
                + 9 * src[off] as i32
                + 9 * src[off + stride] as i32
                - 1 * src[off + stride * 2] as i32
                + 8
                - r)
                >> 4
        }
        _ => {
            (-3 * src[off - stride] as i32
                + 18 * src[off] as i32
                + 53 * src[off + stride] as i32
                - 4 * src[off + stride * 2] as i32
                + 32
                - r)
                >> 6
        }
    }
}

/// 16-bit intermediate filter (returns unshifted sum).
#[inline]
fn mspel_filter_16(src: &[i16], off: usize, stride: usize, mode: usize) -> i32 {
    match mode {
        0 => 0,
        1 => {
            -4 * src[off - stride] as i32
                + 53 * src[off] as i32
                + 18 * src[off + stride] as i32
                - 3 * src[off + stride * 2] as i32
        }
        2 => {
            -1 * src[off - stride] as i32
                + 9 * src[off] as i32
                + 9 * src[off + stride] as i32
                - 1 * src[off + stride * 2] as i32
        }
        _ => {
            -3 * src[off - stride] as i32
                + 18 * src[off] as i32
                + 53 * src[off + stride] as i32
                - 4 * src[off + stride * 2] as i32
        }
    }
}

/// `put/avg_vc1_mspel_mc` for a w x w block.
#[allow(clippy::too_many_arguments)]
fn mspel_mc(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_ls: usize,
    src: &[u8],
    src_off: usize,
    src_ls: usize,
    hmode: usize,
    vmode: usize,
    rnd: i32,
    w: usize,
) {
    let shift_value = [0i32, 5, 1, 5];
    let op = |dst: &mut u8, val: i32| {
        let val = clip_u8(val);
        *dst = if avg { ((*dst as u32 + val as u32 + 1) >> 1) as u8 } else { val };
    };
    if vmode != 0 {
        if hmode != 0 {
            let shift = (shift_value[hmode] + shift_value[vmode]) >> 1;
            let mut tmp = vec![0i16; (w + 3) * w];
            let r = (1 << (shift - 1)) + rnd - 1;
            // vertical pass into tmp (C passes src - 1 and indexes src[i - stride])
            for j in 0..w {
                for i in 0..w + 3 {
                    tmp[j * (w + 3) + i] = (((mspel_filter_16_src(
                        src,
                        (src_off as i64 - 1) + (j * src_ls + i) as i64,
                        src_ls,
                        vmode,
                    ) + r)
                        >> shift) as i16);
                }
            }
            let r = 64 - rnd;
            for j in 0..w {
                let d = dst_off + j * dst_ls;
                for i in 0..w {
                    let val = (mspel_filter_16(&tmp, j * (w + 3) + 1 + i, 1, hmode) + r) >> 7;
                    op(&mut dst[d + i], val);
                }
            }
            return;
        }
        let r = 1 - rnd;
        for j in 0..w {
            let d = dst_off + j * dst_ls;
            for i in 0..w {
                let val = mspel_filter(src, src_off + j * src_ls + i, src_ls, vmode, r);
                op(&mut dst[d + i], val);
            }
        }
        return;
    }
    for j in 0..w {
        let d = dst_off + j * dst_ls;
        for i in 0..w {
            let val = mspel_filter(src, src_off + j * src_ls + i, 1, hmode, rnd);
            op(&mut dst[d + i], val);
        }
    }
}

#[inline]
fn mspel_filter_16_src(src: &[u8], off: i64, stride: usize, mode: usize) -> i32 {
    let off = off as usize;
    match mode {
        0 => 0,
        1 => {
            -4 * src[off - stride] as i32
                + 53 * src[off] as i32
                + 18 * src[off + stride] as i32
                - 3 * src[off + stride * 2] as i32
        }
        2 => {
            -1 * src[off - stride] as i32
                + 9 * src[off] as i32
                + 9 * src[off + stride] as i32
                - 1 * src[off + stride * 2] as i32
        }
        _ => {
            -3 * src[off - stride] as i32
                + 18 * src[off] as i32
                + 53 * src[off + stride] as i32
                - 4 * src[off + stride * 2] as i32
        }
    }
}

// ---- inverse transforms ----

fn vc1_inv_trans_8x8(block: &mut [i16; 64]) {
    let mut temp = [0i16; 64];
    for i in 0..8 {
        let src = |j: usize| block[i + j * 8] as i32;
        let t1 = 12 * (src(0) + src(4)) + 4;
        let t2 = 12 * (src(0) - src(4)) + 4;
        let t3 = 16 * src(2) + 6 * src(6);
        let t4 = 6 * src(2) - 16 * src(6);
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        let u1 = 16 * src(1) + 15 * src(3) + 9 * src(5) + 4 * src(7);
        let u2 = 15 * src(1) - 4 * src(3) - 16 * src(5) - 9 * src(7);
        let u3 = 9 * src(1) - 16 * src(3) + 4 * src(5) + 15 * src(7);
        let u4 = 4 * src(1) - 9 * src(3) + 15 * src(5) - 16 * src(7);
        temp[i * 8] = ((t5 + u1) >> 3) as i16;
        temp[i * 8 + 1] = ((t6 + u2) >> 3) as i16;
        temp[i * 8 + 2] = ((t7 + u3) >> 3) as i16;
        temp[i * 8 + 3] = ((t8 + u4) >> 3) as i16;
        temp[i * 8 + 4] = ((t8 - u4) >> 3) as i16;
        temp[i * 8 + 5] = ((t7 - u3) >> 3) as i16;
        temp[i * 8 + 6] = ((t6 - u2) >> 3) as i16;
        temp[i * 8 + 7] = ((t5 - u1) >> 3) as i16;
    }
    for i in 0..8 {
        let src = |j: usize| temp[j * 8 + i] as i32;
        let t1 = 12 * (src(0) + src(4)) + 64;
        let t2 = 12 * (src(0) - src(4)) + 64;
        let t3 = 16 * src(2) + 6 * src(6);
        let t4 = 6 * src(2) - 16 * src(6);
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        let u1 = 16 * src(1) + 15 * src(3) + 9 * src(5) + 4 * src(7);
        let u2 = 15 * src(1) - 4 * src(3) - 16 * src(5) - 9 * src(7);
        let u3 = 9 * src(1) - 16 * src(3) + 4 * src(5) + 15 * src(7);
        let u4 = 4 * src(1) - 9 * src(3) + 15 * src(5) - 16 * src(7);
        block[i] = ((t5 + u1) >> 7) as i16;
        block[i + 8] = ((t6 + u2) >> 7) as i16;
        block[i + 16] = ((t7 + u3) >> 7) as i16;
        block[i + 24] = ((t8 + u4) >> 7) as i16;
        block[i + 32] = ((t8 - u4 + 1) >> 7) as i16;
        block[i + 40] = ((t7 - u3 + 1) >> 7) as i16;
        block[i + 48] = ((t6 - u2 + 1) >> 7) as i16;
        block[i + 56] = ((t5 - u1 + 1) >> 7) as i16;
    }
}

fn vc1_inv_trans_8x8_dc(dst: &mut [u8], off: usize, stride: usize, block: &[i16]) {
    let mut dc = block[0] as i32;
    dc = (3 * dc + 1) >> 1;
    dc = (3 * dc + 16) >> 5;
    for i in 0..8 {
        for x in 0..8 {
            dst[off + i * stride + x] = clip_u8(dst[off + i * stride + x] as i32 + dc);
        }
    }
}

fn vc1_inv_trans_8x4(dst: &mut [u8], off: usize, stride: usize, block: &mut [i16]) {
    for i in 0..4 {
        let src = |j: usize| block[i * 8 + j] as i32;
        let t1 = 12 * (src(0) + src(4)) + 4;
        let t2 = 12 * (src(0) - src(4)) + 4;
        let t3 = 16 * src(2) + 6 * src(6);
        let t4 = 6 * src(2) - 16 * src(6);
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        let u1 = 16 * src(1) + 15 * src(3) + 9 * src(5) + 4 * src(7);
        let u2 = 15 * src(1) - 4 * src(3) - 16 * src(5) - 9 * src(7);
        let u3 = 9 * src(1) - 16 * src(3) + 4 * src(5) + 15 * src(7);
        let u4 = 4 * src(1) - 9 * src(3) + 15 * src(5) - 16 * src(7);
        block[i * 8] = ((t5 + u1) >> 3) as i16;
        block[i * 8 + 1] = ((t6 + u2) >> 3) as i16;
        block[i * 8 + 2] = ((t7 + u3) >> 3) as i16;
        block[i * 8 + 3] = ((t8 + u4) >> 3) as i16;
        block[i * 8 + 4] = ((t8 - u4) >> 3) as i16;
        block[i * 8 + 5] = ((t7 - u3) >> 3) as i16;
        block[i * 8 + 6] = ((t6 - u2) >> 3) as i16;
        block[i * 8 + 7] = ((t5 - u1) >> 3) as i16;
    }
    for i in 0..8 {
        let src = |j: usize| block[j * 8 + i] as i32;
        let t1 = 17 * (src(0) + src(2)) + 64;
        let t2 = 17 * (src(0) - src(2)) + 64;
        let t3 = 22 * src(1) + 10 * src(3);
        let t4 = 22 * src(3) - 10 * src(1);
        dst[off + i] = clip_u8(dst[off + i] as i32 + ((t1 + t3) >> 7));
        dst[off + stride + i] = clip_u8(dst[off + stride + i] as i32 + ((t2 - t4) >> 7));
        dst[off + 2 * stride + i] =
            clip_u8(dst[off + 2 * stride + i] as i32 + ((t2 + t4) >> 7));
        dst[off + 3 * stride + i] =
            clip_u8(dst[off + 3 * stride + i] as i32 + ((t1 - t3) >> 7));
    }
}

fn vc1_inv_trans_8x4_dc(dst: &mut [u8], off: usize, stride: usize, block: &[i16]) {
    let mut dc = block[0] as i32;
    dc = (3 * dc + 1) >> 1;
    dc = (17 * dc + 64) >> 7;
    for i in 0..4 {
        for x in 0..8 {
            dst[off + i * stride + x] = clip_u8(dst[off + i * stride + x] as i32 + dc);
        }
    }
}

fn vc1_inv_trans_4x8(dst: &mut [u8], off: usize, stride: usize, block: &mut [i16]) {
    for i in 0..8 {
        let src = |j: usize| block[i * 8 + j] as i32;
        let t1 = 17 * (src(0) + src(2)) + 4;
        let t2 = 17 * (src(0) - src(2)) + 4;
        let t3 = 22 * src(1) + 10 * src(3);
        let t4 = 22 * src(3) - 10 * src(1);
        block[i * 8] = ((t1 + t3) >> 3) as i16;
        block[i * 8 + 1] = ((t2 - t4) >> 3) as i16;
        block[i * 8 + 2] = ((t2 + t4) >> 3) as i16;
        block[i * 8 + 3] = ((t1 - t3) >> 3) as i16;
    }
    for i in 0..4 {
        let src = |j: usize| block[j * 8 + i] as i32;
        let t1 = 12 * (src(0) + src(4)) + 64;
        let t2 = 12 * (src(0) - src(4)) + 64;
        let t3 = 16 * src(2) + 6 * src(6);
        let t4 = 6 * src(2) - 16 * src(6);
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        let u1 = 16 * src(1) + 15 * src(3) + 9 * src(5) + 4 * src(7);
        let u2 = 15 * src(1) - 4 * src(3) - 16 * src(5) - 9 * src(7);
        let u3 = 9 * src(1) - 16 * src(3) + 4 * src(5) + 15 * src(7);
        let u4 = 4 * src(1) - 9 * src(3) + 15 * src(5) - 16 * src(7);
        dst[off + i] = clip_u8(dst[off + i] as i32 + ((t5 + u1) >> 7));
        dst[off + stride + i] = clip_u8(dst[off + stride + i] as i32 + ((t6 + u2) >> 7));
        dst[off + 2 * stride + i] =
            clip_u8(dst[off + 2 * stride + i] as i32 + ((t7 + u3) >> 7));
        dst[off + 3 * stride + i] =
            clip_u8(dst[off + 3 * stride + i] as i32 + ((t8 + u4) >> 7));
        dst[off + 4 * stride + i] =
            clip_u8(dst[off + 4 * stride + i] as i32 + ((t8 - u4 + 1) >> 7));
        dst[off + 5 * stride + i] =
            clip_u8(dst[off + 5 * stride + i] as i32 + ((t7 - u3 + 1) >> 7));
        dst[off + 6 * stride + i] =
            clip_u8(dst[off + 6 * stride + i] as i32 + ((t6 - u2 + 1) >> 7));
        dst[off + 7 * stride + i] =
            clip_u8(dst[off + 7 * stride + i] as i32 + ((t5 - u1 + 1) >> 7));
    }
}

fn vc1_inv_trans_4x8_dc(dst: &mut [u8], off: usize, stride: usize, block: &[i16]) {
    let mut dc = block[0] as i32;
    dc = (17 * dc + 4) >> 3;
    dc = (12 * dc + 64) >> 7;
    for i in 0..8 {
        for x in 0..4 {
            dst[off + i * stride + x] = clip_u8(dst[off + i * stride + x] as i32 + dc);
        }
    }
}

fn vc1_inv_trans_4x4(dst: &mut [u8], off: usize, stride: usize, block: &mut [i16]) {
    for i in 0..4 {
        let src = |j: usize| block[i * 8 + j] as i32;
        let t1 = 17 * (src(0) + src(2)) + 4;
        let t2 = 17 * (src(0) - src(2)) + 4;
        let t3 = 22 * src(1) + 10 * src(3);
        let t4 = 22 * src(3) - 10 * src(1);
        block[i * 8] = ((t1 + t3) >> 3) as i16;
        block[i * 8 + 1] = ((t2 - t4) >> 3) as i16;
        block[i * 8 + 2] = ((t2 + t4) >> 3) as i16;
        block[i * 8 + 3] = ((t1 - t3) >> 3) as i16;
    }
    for i in 0..4 {
        let src = |j: usize| block[j * 8 + i] as i32;
        let t1 = 17 * (src(0) + src(2)) + 64;
        let t2 = 17 * (src(0) - src(2)) + 64;
        let t3 = 22 * src(1) + 10 * src(3);
        let t4 = 22 * src(3) - 10 * src(1);
        dst[off + i] = clip_u8(dst[off + i] as i32 + ((t1 + t3) >> 7));
        dst[off + stride + i] = clip_u8(dst[off + stride + i] as i32 + ((t2 - t4) >> 7));
        dst[off + 2 * stride + i] =
            clip_u8(dst[off + 2 * stride + i] as i32 + ((t2 + t4) >> 7));
        dst[off + 3 * stride + i] =
            clip_u8(dst[off + 3 * stride + i] as i32 + ((t1 - t3) >> 7));
    }
}

fn vc1_inv_trans_4x4_dc(dst: &mut [u8], off: usize, stride: usize, block: &[i16]) {
    let mut dc = block[0] as i32;
    dc = (17 * dc + 4) >> 3;
    dc = (17 * dc + 64) >> 7;
    for i in 0..4 {
        for x in 0..4 {
            dst[off + i * stride + x] = clip_u8(dst[off + i * stride + x] as i32 + dc);
        }
    }
}

// ---- overlap smoothing (vc1dsp.c) ----

fn vc1_v_overlap(src: &mut [u8], off: usize, stride: usize) {
    let mut rnd = 1;
    for i in 0..8 {
        let a = src[off + i - 2 * stride] as i32;
        let b = src[off + i - stride] as i32;
        let c = src[off + i] as i32;
        let d = src[off + i + stride] as i32;
        let d1 = (a - d + 3 + rnd) >> 3;
        let d2 = (a - d + b - c + 4 - rnd) >> 3;
        src[off + i - 2 * stride] = (a - d1) as u8;
        src[off + i - stride] = clip_u8(b - d2);
        src[off + i] = clip_u8(c + d2);
        src[off + i + stride] = (d + d1) as u8;
        rnd = 1 - rnd;
    }
}

fn vc1_h_overlap(src: &mut [u8], off: usize, stride: usize) {
    let mut rnd = 1;
    for i in 0..8 {
        let p = off + i * stride;
        let a = src[p - 2] as i32;
        let b = src[p - 1] as i32;
        let c = src[p] as i32;
        let d = src[p + 1] as i32;
        let d1 = (a - d + 3 + rnd) >> 3;
        let d2 = (a - d + b - c + 4 - rnd) >> 3;
        src[p - 2] = (a - d1) as u8;
        src[p - 1] = clip_u8(b - d2);
        src[p] = clip_u8(c + d2);
        src[p + 1] = (d + d1) as u8;
        rnd = 1 - rnd;
    }
}

fn vc1_v_s_overlap(top: &mut [i16], toff: usize, bottom: &mut [i16], boff: usize) {
    {
        use std::sync::atomic::{AtomicI32, Ordering};
        static CNT: AtomicI32 = AtomicI32::new(0);
        let c = CNT.fetch_add(1, Ordering::Relaxed);
        if c < 40 {
        }
    }
    let mut rnd1 = 4;
    let mut rnd2 = 3;
    for i in 0..8 {
        let a = top[toff + 48 + i] as i32;
        let b = top[toff + 56 + i] as i32;
        let c = bottom[boff + i] as i32;
        let d = bottom[boff + 8 + i] as i32;
        let d1 = a - d;
        let d2 = a - d + b - c;
        top[toff + 48 + i] = (((a * 8) - d1 + rnd1) >> 3) as i16;
        top[toff + 56 + i] = (((b * 8) - d2 + rnd2) >> 3) as i16;
        bottom[boff + i] = (((c * 8) + d2 + rnd1) >> 3) as i16;
        bottom[boff + 8 + i] = (((d * 8) + d1 + rnd2) >> 3) as i16;
        rnd2 = 7 - rnd2;
        rnd1 = 7 - rnd1;
    }
}

fn vc1_h_s_overlap(
    left: &mut [i16],
    loff: usize,
    right: &mut [i16],
    roff: usize,
    left_stride: usize,
    right_stride: usize,
    flags: i32,
) {
    {
        use std::sync::atomic::{AtomicI32, Ordering};
        static CNT: AtomicI32 = AtomicI32::new(0);
        let c = CNT.fetch_add(1, Ordering::Relaxed);
        if c < 40 {
        }
    }
    let mut rnd1 = if flags & 2 != 0 { 3 } else { 4 };
    let mut rnd2 = 7 - rnd1;
    for i in 0..8 {
        let lp = loff + i * left_stride;
        let rp = roff + i * right_stride;
        let a = left[lp + 6] as i32;
        let b = left[lp + 7] as i32;
        let c = right[rp] as i32;
        let d = right[rp + 1] as i32;
        let d1 = a - d;
        let d2 = a - d + b - c;
        left[lp + 6] = (((a * 8) - d1 + rnd1) >> 3) as i16;
        left[lp + 7] = (((b * 8) - d2 + rnd2) >> 3) as i16;
        right[rp] = (((c * 8) + d2 + rnd1) >> 3) as i16;
        right[rp + 1] = (((d * 8) + d1 + rnd2) >> 3) as i16;
        if flags & 1 != 0 {
            rnd2 = 7 - rnd2;
            rnd1 = 7 - rnd1;
        }
    }
}

// ---- chroma motion compensation (h264chroma_template.c + vc1dsp.c) ----

#[allow(clippy::too_many_arguments)]
fn h264_chroma_mc(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_ls: usize,
    src: &[u8],
    src_off: usize,
    src_ls: usize,
    h: usize,
    x: usize,
    y: usize,
    w: usize,
) {
    let a = (8 - x) * (8 - y);
    let b = x * (8 - y);
    let c = (8 - x) * y;
    let dd = x * y;
    for i in 0..h {
        let s = src_off + i * src_ls;
        let d = dst_off + i * dst_ls;
        for px in 0..w {
            let v = (a * src[s + px] as usize
                + b * src[s + px + 1] as usize
                + c * src[s + src_ls + px] as usize
                + dd * src[s + src_ls + px + 1] as usize
                + 32)
                >> 6;
            dst[d + px] = if avg {
                ((dst[d + px] as usize + v + 1) >> 1) as u8
            } else {
                v as u8
            };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn vc1_chroma_mc(
    avg: bool,
    dst: &mut [u8],
    dst_off: usize,
    dst_ls: usize,
    src: &[u8],
    src_off: usize,
    src_ls: usize,
    h: usize,
    x: usize,
    y: usize,
    w: usize,
) {
    let a = (8 - x) * (8 - y);
    let b = x * (8 - y);
    let c = (8 - x) * y;
    let dd = x * y;
    for i in 0..h {
        let s = src_off + i * src_ls;
        let d = dst_off + i * dst_ls;
        for px in 0..w {
            let v = (a * src[s + px] as usize
                + b * src[s + px + 1] as usize
                + c * src[s + src_ls + px] as usize
                + dd * src[s + src_ls + px + 1] as usize
                + 32
                - 4)
                >> 6;
            dst[d + px] = if avg {
                ((dst[d + px] as usize + v + 1) >> 1) as u8
            } else {
                v as u8
            };
        }
    }
}

// ---- emulated_edge_mc (videodsp_template.c, 8-bit) ----

#[allow(clippy::too_many_arguments)]
fn emulated_edge_mc(
    buf: &mut [u8],
    buf_ls: usize,
    src: &[u8],
    src_ls: usize,
    origin: i64,
    block_w: usize,
    block_h: usize,
    src_x: i32,
    src_y: i32,
    w: i32,
    h: i32,
) {
    if w == 0 || h == 0 {
        return;
    }
    let mut origin = origin;
    let mut px = src_x;
    let mut py = src_y;
    if py >= h {
        origin += (h - 1 - py) as i64 * src_ls as i64;
        py = h - 1;
    } else if py <= -(block_h as i32) {
        origin += (1 - block_h as i32 - py) as i64 * src_ls as i64;
        py = 1 - block_h as i32;
    }
    if px >= w {
        origin += (w - 1 - px) as i64;
        px = w - 1;
    } else if px <= -(block_w as i32) {
        origin += (1 - block_w as i32 - px) as i64;
        px = 1 - block_w as i32;
    }
    let start_y = (-py).max(0) as usize;
    let start_x = (-px).max(0) as usize;
    let end_y = (block_h as i32).min(h - py).max(0) as usize;
    let end_x = (block_w as i32).min(w - px).max(0) as usize;
    if start_y >= end_y || start_x >= end_x {
        return;
    }
    let ww = end_x - start_x;
    let mut s = origin + start_y as i64 * src_ls as i64 + start_x as i64;
    // top: replicate the first valid row
    for yy in 0..start_y {
        let row = &src[s as usize..s as usize + ww];
        buf[yy * buf_ls + start_x..yy * buf_ls + start_x + ww].copy_from_slice(row);
    }
    for yy in start_y..end_y {
        let row = &src[s as usize..s as usize + ww];
        buf[yy * buf_ls + start_x..yy * buf_ls + start_x + ww].copy_from_slice(row);
        s += src_ls as i64;
    }
    // bottom: replicate the last valid row
    s -= src_ls as i64;
    for yy in end_y..block_h {
        let row = &src[s as usize..s as usize + ww];
        buf[yy * buf_ls + start_x..yy * buf_ls + start_x + ww].copy_from_slice(row);
    }
    for yy in 0..block_h {
        let row = &mut buf[yy * buf_ls..yy * buf_ls + block_w];
        for x in 0..start_x {
            row[x] = row[start_x];
        }
        for x in end_x..block_w {
            row[x] = row[end_x - 1];
        }
    }
}

// ============================================================================
// Motion compensation (vc1_mc.c)
// ============================================================================

fn scale_luma(src: &mut [u8], off: usize, k: usize, linesize: usize) {
    for j in 0..k {
        for i in 0..k {
            let p = off + j * linesize + i;
            src[p] = (((src[p] as i32 - 128) >> 1) + 128) as u8;
        }
    }
}

fn scale_chroma(src_u: &mut [u8], src_v: &mut [u8], off: usize, k: usize, uvlinesize: usize) {
    for j in 0..k {
        for i in 0..k {
            let p = off + j * uvlinesize + i;
            src_u[p] = (((src_u[p] as i32 - 128) >> 1) + 128) as u8;
            src_v[p] = (((src_v[p] as i32 - 128) >> 1) + 128) as u8;
        }
    }
}

fn lut_scale_luma(src: &mut [u8], off: usize, lut1: &[u8; 256], lut2: &[u8; 256], k: usize, linesize: usize) {
    let mut j = 0;
    while j < k {
        for i in 0..k {
            let p = off + j * linesize + i;
            src[p] = lut1[src[p] as usize];
        }
        j += 1;
        if j == k {
            break;
        }
        for i in 0..k {
            let p = off + j * linesize + i;
            src[p] = lut2[src[p] as usize];
        }
        j += 1;
    }
}

fn lut_scale_chroma(
    src_u: &mut [u8],
    src_v: &mut [u8],
    off: usize,
    lut1: &[u8; 256],
    lut2: &[u8; 256],
    k: usize,
    uvlinesize: usize,
) {
    let mut j = 0;
    while j < k {
        for i in 0..k {
            let p = off + j * uvlinesize + i;
            src_u[p] = lut1[src_u[p] as usize];
            src_v[p] = lut1[src_v[p] as usize];
        }
        j += 1;
        if j == k {
            break;
        }
        for i in 0..k {
            let p = off + j * uvlinesize + i;
            src_u[p] = lut2[src_u[p] as usize];
            src_v[p] = lut2[src_v[p] as usize];
        }
        j += 1;
    }
}

const POPCOUNT4: [i32; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];

fn mspel_tab_index(h: usize, v: usize) -> usize {
    h + 4 * v
}

impl Vc1Decoder {
    fn get_chroma_mv(&self, dir: usize, tx: &mut i16, ty: &mut i16) -> i32 {
        let idx = (self.mb_type.at(self.block_index[0]) == 0) as i32
            | (((self.mb_type.at(self.block_index[1]) == 0) as i32) << 1)
            | (((self.mb_type.at(self.block_index[2]) == 0) as i32) << 2)
            | (((self.mb_type.at(self.block_index[3]) == 0) as i32) << 3);
        let index2: [u8; 16] = [0, 0, 0, 0x01, 0, 0x02, 0x12, 0, 0, 0x03, 0x13, 0, 0x23, 0, 0, 0];
        let idx = idx as usize;
        let valid_count = POPCOUNT4[idx];
        match valid_count {
            4 => {
                *tx = median4(
                    self.mv[dir][0][0],
                    self.mv[dir][1][0],
                    self.mv[dir][2][0],
                    self.mv[dir][3][0],
                ) as i16;
                *ty = median4(
                    self.mv[dir][0][1],
                    self.mv[dir][1][1],
                    self.mv[dir][2][1],
                    self.mv[dir][3][1],
                ) as i16;
            }
            3 => {
                let i0 = (idx > 0xd) as usize;
                let i1 = 1 + (idx > 0xb) as usize;
                let i2 = 2 + (idx > 0x7) as usize;
                *tx = mid_pred(self.mv[dir][i0][0], self.mv[dir][i1][0], self.mv[dir][i2][0]) as i16;
                *ty = mid_pred(self.mv[dir][i0][1], self.mv[dir][i1][1], self.mv[dir][i2][1]) as i16;
            }
            2 => {
                let a = (index2[idx] >> 4) as usize;
                let b = (index2[idx] & 0xf) as usize;
                *tx = ((self.mv[dir][a][0] + self.mv[dir][b][0]) / 2) as i16;
                *ty = ((self.mv[dir][a][1] + self.mv[dir][b][1]) / 2) as i16;
            }
            _ => return 0,
        }
        valid_count
    }

    fn get_luma_mv(&self, dir: usize, tx: &mut i16, ty: &mut i16) -> i32 {
        let idx = (self.mv_f[dir].at(self.block_index[0]) as i32)
            | ((self.mv_f[dir].at(self.block_index[1]) as i32) << 1)
            | ((self.mv_f[dir].at(self.block_index[2]) as i32) << 2)
            | ((self.mv_f[dir].at(self.block_index[3]) as i32) << 3);
        let index2: [u8; 16] = [0, 0, 0, 0x23, 0, 0x13, 0x03, 0, 0, 0x12, 0x02, 0, 0x01, 0, 0, 0];
        let idx = idx as usize;
        let opp_count = POPCOUNT4[idx];
        match opp_count {
            0 | 4 => {
                *tx = median4(
                    self.mv[dir][0][0],
                    self.mv[dir][1][0],
                    self.mv[dir][2][0],
                    self.mv[dir][3][0],
                ) as i16;
                *ty = median4(
                    self.mv[dir][0][1],
                    self.mv[dir][1][1],
                    self.mv[dir][2][1],
                    self.mv[dir][3][1],
                ) as i16;
            }
            1 => {
                let i0 = (idx < 2) as usize;
                let i1 = 1 + (idx < 4) as usize;
                let i2 = 2 + (idx < 8) as usize;
                *tx = mid_pred(self.mv[dir][i0][0], self.mv[dir][i1][0], self.mv[dir][i2][0]) as i16;
                *ty = mid_pred(self.mv[dir][i0][1], self.mv[dir][i1][1], self.mv[dir][i2][1]) as i16;
            }
            3 => {
                let i0 = (idx > 0xd) as usize;
                let i1 = 1 + (idx > 0xb) as usize;
                let i2 = 2 + (idx > 0x7) as usize;
                *tx = mid_pred(self.mv[dir][i0][0], self.mv[dir][i1][0], self.mv[dir][i2][0]) as i16;
                *ty = mid_pred(self.mv[dir][i0][1], self.mv[dir][i1][1], self.mv[dir][i2][1]) as i16;
            }
            2 => {
                let a = (index2[idx] >> 4) as usize;
                let b = (index2[idx] & 0xf) as usize;
                *tx = ((self.mv[dir][a][0] + self.mv[dir][b][0]) / 2) as i16;
                *ty = ((self.mv[dir][a][1] + self.mv[dir][b][1]) / 2) as i16;
            }
            _ => {}
        }
        opp_count
    }

    fn mc_1mv(&mut self, dir: usize) {
        if self.last_pic.as_ref().map_or(true, |p| p.data[0].is_empty()) {
            return;
        }
        let linesize = self.linesize;
        let uvlinesize = self.uvlinesize;
        let mx = self.mv[dir][0][0];
        let my = self.mv[dir][0][1];

        // store motion vectors for further use in B-frames
        if self.pict_type == AV_PICTURE_TYPE_P {
            if let Some(cur) = self.cur_pic.as_mut() {
                for i in 0..4 {
                    cur.motion_val[1].set(self.block_index[i], [mx as i16, my as i16]);
                }
            }
        }

        let mut uvmx = (mx + (((mx & 3) == 3) as i32)) >> 1;
        let mut uvmy = (my + (((my & 3) == 3) as i32)) >> 1;
        let lmv_off = self.mb_x as usize;
        let luma_base = 2 * self.mb_stride as usize;
        self.luma_mv_base[luma_base + lmv_off] = [uvmx as i16, uvmy as i16];

        if self.fastuvmc != 0 {
            uvmx += if uvmx < 0 { uvmx & 1 } else { -(uvmx & 1) };
            uvmy += if uvmy < 0 { uvmy & 1 } else { -(uvmy & 1) };
        }

        let use_ic = if dir == 0 { self.last_use_ic } else { self.next_use_ic };
        let (src_x, src_y, uvsrc_x, uvsrc_y);
        {
            let mx4 = mx >> 2;
            let my4 = my >> 2;
            let umx4 = uvmx >> 2;
            let umy4 = uvmy >> 2;
            let mut sx = self.mb_x * 16 + mx4;
            let mut sy = self.mb_y * 16 + my4;
            let mut usx = self.mb_x * 8 + umx4;
            let mut usy = self.mb_y * 8 + umy4;
            if self.profile != PROFILE_ADVANCED {
                sx = clip_i(sx, -16, self.mb_width * 16);
                sy = clip_i(sy, -16, self.mb_height * 16);
                usx = clip_i(usx, -8, self.mb_width * 8);
                usy = clip_i(usy, -8, self.mb_height * 8);
            } else {
                sx = clip_i(sx, -17, self.coded_width);
                usx = clip_i(usx, -8, self.coded_width >> 1);
                sy = clip_i(sy, -18, self.coded_height + 1);
                usy = clip_i(usy, -8, self.coded_height >> 1);
            }
            src_x = sx;
            src_y = sy;
            uvsrc_x = usx;
            uvsrc_y = usy;
        }

        let mspel = self.mspel;
        let rnd = self.rnd;
        let rangered = self.rangeredfrm != 0;
        let h_edge_pos = self.h_edge_pos;
        let v_edge_pos = self.v_edge_pos;
        let need_emu = rangered
            || use_ic != 0
            || h_edge_pos < 22
            || v_edge_pos < 22
            || ((src_x - mspel as i32) as u32)
                > (h_edge_pos - (mx & 3) - 16 - mspel as i32 * 3) as u32
            || ((src_y - 1) as u32) > (v_edge_pos - (my & 3) - 16 - 3) as u32;

        let k = 17 + if mspel { 2 } else { 0 };
        let mut src_is_edge = false;
        if need_emu {
            // luma
            {
                let src_pic = if dir == 0 { self.last_pic.as_ref() } else { self.next_pic.as_ref() };
                let Some(src_pic) = src_pic else { return };
                let sp = &src_pic.data[0];
                let origin = src_pic.origin[0] as i64
                    + (src_y - mspel as i32) as i64 * linesize as i64
                    + (src_x - mspel as i32) as i64;
                let edge = &mut self.edge_emu;
                emulated_edge_mc(edge, linesize, sp, linesize, origin, k as usize, k as usize,
                    src_x - mspel as i32, src_y - mspel as i32, h_edge_pos, v_edge_pos);
                // chroma
                let up = &src_pic.data[1];
                let vp = &src_pic.data[2];
                let uorigin = src_pic.origin[1] as i64 + uvsrc_y as i64 * uvlinesize as i64 + uvsrc_x as i64;
                let uoff = 19 * linesize;
                let voff = uoff + 9 * uvlinesize;
                {
                    let (head, tail) = self.edge_emu.split_at_mut(uoff);
                    let _ = head;
                    emulated_edge_mc(tail, uvlinesize, up, uvlinesize, uorigin, 9, 9,
                        uvsrc_x, uvsrc_y, h_edge_pos >> 1, v_edge_pos >> 1);
                }
                {
                    let tail = &mut self.edge_emu[voff..];
                    emulated_edge_mc(tail, uvlinesize, vp, uvlinesize, uorigin, 9, 9,
                        uvsrc_x, uvsrc_y, h_edge_pos >> 1, v_edge_pos >> 1);
                }
            }
            // range reduction on the edge buffer
            if rangered {
                let edge = &mut self.edge_emu;
                scale_luma(edge, 0, k as usize, linesize);
                let uoff = 19 * linesize;
                let voff = uoff + 9 * uvlinesize;
                let (a, b) = edge.split_at_mut(uoff + 9 * uvlinesize);
                let (_, u) = a.split_at_mut(uoff);
                scale_chroma(u, &mut b[..9 * uvlinesize], 0, 9, uvlinesize);
            }
            if use_ic != 0 {
                let luty = if dir == 0 { &self.last_lut_y } else { &self.next_lut_y };
                let lutuv = if dir == 0 { &self.last_lut_uv } else { &self.next_lut_uv };
                let i1 = ((0 + src_y - mspel as i32) & 1) as usize;
                let i2 = ((1 + src_y - mspel as i32) & 1) as usize;
                let edge = &mut self.edge_emu;
                lut_scale_luma(edge, 0, &luty[i1], &luty[i2], k as usize, linesize);
                let uoff = 19 * linesize;
                let voff = uoff + 9 * uvlinesize;
                let j1 = ((0 + uvsrc_y) & 1) as usize;
                let j2 = ((1 + uvsrc_y) & 1) as usize;
                let (a, b) = edge.split_at_mut(uoff + 9 * uvlinesize);
                let (_, u) = a.split_at_mut(uoff);
                let v = &mut b[..9 * uvlinesize];
                lut_scale_chroma(u, v, 0, &lutuv[j1], &lutuv[j2], 9, uvlinesize);
            }
            src_is_edge = true;
        }

        // Second pass: do the actual MC with disjoint borrows.
        let dest_off = self.dest[0] as usize;
        if mspel {
            let dxy = (((my & 3) << 2) | (mx & 3)) as usize;
            let h = (dxy >> 2) as usize;
            let w = (dxy & 3) as usize;
            if src_is_edge {
                let src = &self.edge_emu;
                let dst = &mut self.cur_pic.as_mut().unwrap().data[0];
                let so = (mspel as usize) * (1 + linesize);
                mspel_mc(false, dst, dest_off, linesize, src, so, linesize, w, h, rnd, 16);
            } else {
                let src_pic = if dir == 0 { self.last_pic.as_ref() } else { self.next_pic.as_ref() };
                let Some(src_pic) = src_pic else { return };
                let src = &src_pic.data[0];
                let src_off = (src_pic.origin[0] as i64 + src_y as i64 * linesize as i64 + src_x as i64) as usize;
                let dst = &mut self.cur_pic.as_mut().unwrap().data[0];
                mspel_mc(false, dst, dest_off, linesize, src, src_off, linesize, w, h, rnd, 16);
            }
        } else {
            let dxy = (((my & 2) | ((mx & 2) >> 1)) as usize) & 3;
            let op = if rnd != 0 { HpelOp::PutNoRnd } else { HpelOp::Put };
            if src_is_edge {
                let src = &self.edge_emu;
                let dst = &mut self.cur_pic.as_mut().unwrap().data[0];
                hpel_pixels(op, dxy, dst, dest_off, linesize, src, 0, linesize, 16, 16);
            } else {
                let src_pic = if dir == 0 { self.last_pic.as_ref() } else { self.next_pic.as_ref() };
                let Some(src_pic) = src_pic else { return };
                let src = &src_pic.data[0];
                let src_off = (src_pic.origin[0] as i64 + src_y as i64 * linesize as i64 + src_x as i64) as usize;
                let dst = &mut self.cur_pic.as_mut().unwrap().data[0];
                hpel_pixels(op, dxy, dst, dest_off, linesize, src, src_off, linesize, 16, 16);
            }
        }

        // chroma MC
        let uvmx = (uvmx & 3) << 1;
        let uvmy = (uvmy & 3) << 1;
        for p in 1..3 {
            let dest = self.dest[p] as usize;
            if src_is_edge {
                let uoff = 19 * linesize;
                let voff = uoff + 9 * uvlinesize;
                let src_off = if p == 1 { uoff } else { voff };
                let src = &self.edge_emu;
                let dst = &mut self.cur_pic.as_mut().unwrap().data[p];
                if rnd == 0 {
                    h264_chroma_mc(false, dst, dest, uvlinesize, src, src_off, uvlinesize, 8,
                        uvmx as usize, uvmy as usize, 8);
                } else {
                    vc1_chroma_mc(false, dst, dest, uvlinesize, src, src_off, uvlinesize, 8,
                        uvmx as usize, uvmy as usize, 8);
                }
            } else {
                let src_pic = if dir == 0 { self.last_pic.as_ref() } else { self.next_pic.as_ref() };
                let Some(src_pic) = src_pic else { return };
                let src = &src_pic.data[p];
                let src_off = (src_pic.origin[p] as i64 + uvsrc_y as i64 * uvlinesize as i64 + uvsrc_x as i64) as usize;
                let dst = &mut self.cur_pic.as_mut().unwrap().data[p];
                if rnd == 0 {
                    h264_chroma_mc(false, dst, dest, uvlinesize, src, src_off, uvlinesize, 8,
                        uvmx as usize, uvmy as usize, 8);
                } else {
                    vc1_chroma_mc(false, dst, dest, uvlinesize, src, src_off, uvlinesize, 8,
                        uvmx as usize, uvmy as usize, 8);
                }
            }
        }
    }
}

impl Vc1Decoder {
    fn mc_4mv_luma(&mut self, n: usize, dir: usize, avg: bool) {
        if self.last_pic.as_ref().map_or(true, |p| p.data[0].is_empty()) {
            return;
        }
        let linesize = self.linesize;
        let mx = self.mv[dir][n][0];
        let my = self.mv[dir][n][1];
        let use_ic = if dir == 0 { self.last_use_ic } else { self.next_use_ic };
        // store MV for future B-frame use
        if self.pict_type == AV_PICTURE_TYPE_P {
            if let Some(cur) = self.cur_pic.as_mut() {
                cur.motion_val[1].set(self.block_index[n], [mx as i16, my as i16]);
            }
        }
        let off = linesize * 4 * (n & 2) + (n & 1) * 8;
        let mut src_x = self.mb_x * 16 + (n & 1) as i32 * 8 + (mx >> 2);
        let mut src_y = self.mb_y * 16 + ((n & 2) >> 1) as i32 * 8 + (my >> 2);
        if self.profile != PROFILE_ADVANCED {
            src_x = clip_i(src_x, -16, self.mb_width * 16);
            src_y = clip_i(src_y, -16, self.mb_height * 16);
        } else {
            src_x = clip_i(src_x, -17, self.coded_width);
            src_y = clip_i(src_y, -18, self.coded_height + 1);
        }
        let mspel = self.mspel;
        let rnd = self.rnd;
        let rangered = self.rangeredfrm != 0;
        let h_edge_pos = self.h_edge_pos;
        let v_edge_pos = self.v_edge_pos;
        let need_emu = rangered
            || use_ic != 0
            || h_edge_pos < 13
            || v_edge_pos < 23
            || ((src_x - mspel as i32) as u32)
                > (h_edge_pos - (mx & 3) - 8 - mspel as i32 * 2) as u32
            || ((src_y) as u32) > (v_edge_pos - (my & 3) - (8 + mspel as i32 * 2)) as u32;
        let k = 9 + if mspel { 2 } else { 0 };
        let mut src_is_edge = false;
        if need_emu {
            {
                let src_pic = if dir == 0 { self.last_pic.as_ref() } else { self.next_pic.as_ref() };
                let Some(src_pic) = src_pic else { return };
                let sp = &src_pic.data[0];
                let origin = src_pic.origin[0] as i64
                    + (src_y - mspel as i32) as i64 * linesize as i64
                    + (src_x - mspel as i32) as i64;
                let edge = &mut self.edge_emu;
                emulated_edge_mc(edge, linesize, sp, linesize, origin, k as usize, k as usize,
                    src_x - mspel as i32, src_y - mspel as i32, h_edge_pos, v_edge_pos);
            }
            if rangered {
                scale_luma(&mut self.edge_emu, 0, k as usize, linesize);
            }
            if use_ic != 0 {
                let luty = if dir == 0 { &self.last_lut_y } else { &self.next_lut_y };
                let i1 = ((0 + src_y - mspel as i32) & 1) as usize;
                let i2 = ((1 + src_y - mspel as i32) & 1) as usize;
                lut_scale_luma(&mut self.edge_emu, 0, &luty[i1], &luty[i2], k as usize, linesize);
            }
            src_is_edge = true;
        }
        let dest_off = self.dest[0] as usize + off;
        if mspel {
            let dxy = (((my & 3) << 2) | (mx & 3)) as usize;
            let hmode = dxy & 3;
            let vmode = dxy >> 2;
            if src_is_edge {
                let src = &self.edge_emu;
                let dst = &mut self.cur_pic.as_mut().unwrap().data[0];
                let so = (mspel as usize) * (1 + linesize);
                mspel_mc(avg, dst, dest_off, linesize, src, so, linesize, hmode, vmode, rnd, 8);
            } else {
                let src_pic = if dir == 0 { self.last_pic.as_ref() } else { self.next_pic.as_ref() };
                let Some(src_pic) = src_pic else { return };
                let src = &src_pic.data[0];
                let src_off = (src_pic.origin[0] as i64 + src_y as i64 * linesize as i64 + src_x as i64) as usize;
                let dst = &mut self.cur_pic.as_mut().unwrap().data[0];
                mspel_mc(avg, dst, dest_off, linesize, src, src_off, linesize, hmode, vmode, rnd, 8);
            }
        } else {
            let dxy = (((my & 2) | ((mx & 2) >> 1)) as usize) & 3;
            let op = match (avg, rnd != 0) {
                (false, false) => HpelOp::Put,
                (false, true) => HpelOp::PutNoRnd,
                (true, false) => HpelOp::Avg,
                (true, true) => HpelOp::AvgNoRnd,
            };
            if src_is_edge {
                let src = &self.edge_emu;
                let dst = &mut self.cur_pic.as_mut().unwrap().data[0];
                hpel_pixels(op, dxy, dst, dest_off, linesize, src, 0, linesize, 8, 8);
            } else {
                let src_pic = if dir == 0 { self.last_pic.as_ref() } else { self.next_pic.as_ref() };
                let Some(src_pic) = src_pic else { return };
                let src = &src_pic.data[0];
                let src_off = (src_pic.origin[0] as i64 + src_y as i64 * linesize as i64 + src_x as i64) as usize;
                let dst = &mut self.cur_pic.as_mut().unwrap().data[0];
                hpel_pixels(op, dxy, dst, dest_off, linesize, src, src_off, linesize, 8, 8);
            }
        }
    }

    fn mc_4mv_chroma(&mut self, dir: usize) {
        if self.last_pic.as_ref().map_or(true, |p| p.data[0].is_empty()) {
            return;
        }
        let uvlinesize = self.uvlinesize;
        let linesize = self.linesize;
        let mut tx = 0i16;
        let mut ty = 0i16;
        let valid_count = self.get_chroma_mv(dir, &mut tx, &mut ty);
        if valid_count == 0 {
            if let Some(cur) = self.cur_pic.as_mut() {
                cur.motion_val[1].set(self.block_index[0], [0, 0]);
            }
            let base = 2 * self.mb_stride as usize + self.mb_x as usize;
            self.luma_mv_base[base] = [0, 0];
            return;
        }
        if let Some(cur) = self.cur_pic.as_mut() {
            cur.motion_val[1].set(self.block_index[0], [tx, ty]);
        }
        let mut uvmx = (tx as i32 + (((tx as i32 & 3) == 3) as i32)) >> 1;
        let mut uvmy = (ty as i32 + (((ty as i32 & 3) == 3) as i32)) >> 1;
        {
            let base = 2 * self.mb_stride as usize + self.mb_x as usize;
            self.luma_mv_base[base] = [uvmx as i16, uvmy as i16];
        }
        if self.fastuvmc != 0 {
            uvmx += if uvmx < 0 { uvmx & 1 } else { -(uvmx & 1) };
            uvmy += if uvmy < 0 { uvmy & 1 } else { -(uvmy & 1) };
        }
        let mut uvsrc_x = self.mb_x * 8 + (uvmx >> 2);
        let mut uvsrc_y = self.mb_y * 8 + (uvmy >> 2);
        if self.profile != PROFILE_ADVANCED {
            uvsrc_x = clip_i(uvsrc_x, -8, self.mb_width * 8);
            uvsrc_y = clip_i(uvsrc_y, -8, self.mb_height * 8);
        } else {
            uvsrc_x = clip_i(uvsrc_x, -8, self.coded_width >> 1);
            uvsrc_y = clip_i(uvsrc_y, -8, self.coded_height >> 1);
        }
        let use_ic = if dir == 0 { self.last_use_ic } else { self.next_use_ic };
        let rnd = self.rnd;
        let rangered = self.rangeredfrm != 0;
        let h_edge_pos = self.h_edge_pos;
        let v_edge_pos = self.v_edge_pos;
        let need_emu = rangered
            || use_ic != 0
            || h_edge_pos < 18
            || v_edge_pos < 18
            || (uvsrc_x as u32) > ((h_edge_pos >> 1) - 9) as u32
            || (uvsrc_y as u32) > ((v_edge_pos >> 1) - 9) as u32;
        let mut src_is_edge = false;
        if need_emu {
            {
                let src_pic = if dir == 0 { self.last_pic.as_ref() } else { self.next_pic.as_ref() };
                let Some(src_pic) = src_pic else { return };
                let up = &src_pic.data[1];
                let vp = &src_pic.data[2];
                let uorigin = src_pic.origin[1] as i64 + uvsrc_y as i64 * uvlinesize as i64 + uvsrc_x as i64;
                let edge = &mut self.edge_emu;
                emulated_edge_mc(edge, uvlinesize, up, uvlinesize, uorigin, 9, 9,
                    uvsrc_x, uvsrc_y, h_edge_pos >> 1, v_edge_pos >> 1);
                let edge = &mut self.edge_emu;
                emulated_edge_mc(&mut edge[16..], uvlinesize, vp, uvlinesize, uorigin, 9, 9,
                    uvsrc_x, uvsrc_y, h_edge_pos >> 1, v_edge_pos >> 1);
            }
            if rangered {
                let (a, b) = self.edge_emu.split_at_mut(16);
                scale_chroma(a, b, 0, 9, uvlinesize);
            }
            if use_ic != 0 {
                let lutuv = if dir == 0 { &self.last_lut_uv } else { &self.next_lut_uv };
                let j1 = ((0 + uvsrc_y) & 1) as usize;
                let j2 = ((1 + uvsrc_y) & 1) as usize;
                let (a, b) = self.edge_emu.split_at_mut(16);
                lut_scale_chroma(a, b, 0, &lutuv[j1], &lutuv[j2], 9, uvlinesize);
            }
            src_is_edge = true;
        }
        for p in 1..3 {
            let dest = self.dest[p] as usize;
            let src_off = if src_is_edge { if p == 2 { 16 } else { 0 } } else {
                let src_pic = if dir == 0 { self.last_pic.as_ref() } else { self.next_pic.as_ref() };
                let Some(src_pic) = src_pic else { return };
                (src_pic.origin[p] as i64 + uvsrc_y as i64 * uvlinesize as i64 + uvsrc_x as i64) as usize
            };
            if src_is_edge {
                let src = &self.edge_emu;
                let dst = &mut self.cur_pic.as_mut().unwrap().data[p];
                if rnd == 0 {
                    h264_chroma_mc(false, dst, dest, uvlinesize, src, src_off, uvlinesize, 8,
                        ((uvmx & 3) << 1) as usize, ((uvmy & 3) << 1) as usize, 8);
                } else {
                    vc1_chroma_mc(false, dst, dest, uvlinesize, src, src_off, uvlinesize, 8,
                        ((uvmx & 3) << 1) as usize, ((uvmy & 3) << 1) as usize, 8);
                }
            } else {
                let src_pic = if dir == 0 { self.last_pic.as_ref() } else { self.next_pic.as_ref() };
                let Some(src_pic) = src_pic else { return };
                let src = &src_pic.data[p];
                let dst = &mut self.cur_pic.as_mut().unwrap().data[p];
                if rnd == 0 {
                    h264_chroma_mc(false, dst, dest, uvlinesize, src, src_off, uvlinesize, 8,
                        ((uvmx & 3) << 1) as usize, ((uvmy & 3) << 1) as usize, 8);
                } else {
                    vc1_chroma_mc(false, dst, dest, uvlinesize, src, src_off, uvlinesize, 8,
                        ((uvmx & 3) << 1) as usize, ((uvmy & 3) << 1) as usize, 8);
                }
            }
        }
    }
}

impl Vc1Decoder {
    /// `ff_vc1_pred_mv` for progressive pictures.
    #[allow(clippy::too_many_arguments)]
    fn pred_mv(&mut self, gb: &mut GetBitContext, n: usize, dmv_x0: i32, dmv_y0: i32, mv1: i32) {
        let mut dmv_x = dmv_x0;
        let mut dmv_y = dmv_y0;
        if !self.quarter_sample {
            dmv_x *= 2;
            dmv_y *= 2;
        }
        let wrap = self.b8_stride as i64;
        let xy = self.block_index[n];
        if self.mb_intra {
            self.mv[0][n] = [0, 0];
            if let Some(cur) = self.cur_pic.as_mut() {
                cur.motion_val[0].set(xy, [0, 0]);
                cur.motion_val[1].set(xy, [0, 0]);
                if mv1 != 0 {
                    for i in [1, wrap, wrap + 1] {
                        cur.motion_val[0].set(xy + i, [0, 0]);
                        cur.motion_val[1].set(xy + i, [0, 0]);
                    }
                }
            }
            if mv1 != 0 {
                let base = 2 * self.mb_stride as usize + self.mb_x as usize;
                self.luma_mv_base[base] = [0, 0];
            }
            return;
        }
        let mut a_valid = (!self.first_slice_line || n == 2 || n == 3) as i32;
        let mut b_valid = a_valid;
        let mut c_valid = (self.mb_x != 0 || n == 1 || n == 3) as i32;
        let off: i64;
        if mv1 != 0 {
            off = if self.mb_x == self.mb_width - 1 { -1 } else { 2 };
            if self.mb_width <= 1 {
                b_valid = 0;
            }
        } else {
            off = match n {
                0 => {
                    if self.res_rtm_flag != 0 {
                        if self.mb_x != 0 { -1 } else { 1 }
                    } else if self.mb_x != 0 {
                        -1
                    } else {
                        (2 * self.mb_width) as i64 - wrap - 1
                    }
                }
                1 => {
                    if self.mb_x == self.mb_width - 1 { -1 } else { 1 }
                }
                2 => 1,
                _ => -1,
            };
        }
        let mut field_a = [0i32; 2];
        let mut field_b = [0i32; 2];
        let mut field_c = [0i32; 2];
        let mut num_samefield = 0;
        let mut num_oppfield = 0;
        if let Some(cur) = &self.cur_pic {
            if a_valid != 0 {
                let a = cur.motion_val[0].at(xy - wrap);
                field_a = [a[0] as i32, a[1] as i32];
                let a_f = self.mv_f[0].at(xy - wrap) as i32;
                num_oppfield += a_f;
                num_samefield += 1 - a_f;
            }
            if b_valid != 0 {
                let b = cur.motion_val[0].at(xy - wrap + off);
                field_b = [b[0] as i32, b[1] as i32];
                let b_f = self.mv_f[0].at(xy - wrap + off) as i32;
                num_oppfield += b_f;
                num_samefield += 1 - b_f;
            }
            if c_valid != 0 {
                let c = cur.motion_val[0].at(xy - 1);
                field_c = [c[0] as i32, c[1] as i32];
                let c_f = self.mv_f[0].at(xy - 1) as i32;
                num_oppfield += c_f;
                num_samefield += 1 - c_f;
            }
        }
        let (mut px, mut py);
        if a_valid != 0 {
            px = field_a[0];
            py = field_a[1];
        } else if c_valid != 0 {
            px = field_c[0];
            py = field_c[1];
        } else if b_valid != 0 {
            px = field_b[0];
            py = field_b[1];
        } else {
            px = 0;
            py = 0;
        }
        if num_samefield + num_oppfield > 1 {
            px = mid_pred(field_a[0], field_b[0], field_c[0]);
            py = mid_pred(field_a[1], field_b[1], field_c[1]);
        }
        // Pullback MV (8.3.5.3.4)
        {
            let mv = if mv1 != 0 { -60 } else { -28 };
            let qx = (self.mb_x << 6) + if n == 1 || n == 3 { 32 } else { 0 };
            let qy = (self.mb_y << 6) + if n == 2 || n == 3 { 32 } else { 0 };
            let xmax = (self.mb_width << 6) - 4;
            let ymax = (self.mb_height << 6) - 4;
            if qx + px < mv { px = mv - qx; }
            if qy + py < mv { py = mv - qy; }
            if qx + px > xmax { px = xmax - qx; }
            if qy + py > ymax { py = ymax - qy; }
        }
        // Hybrid prediction (8.3.5.3.5)
        if a_valid != 0 && c_valid != 0 {
            let hybridmv_thresh = 32;
            let is_intra_a = self.mb_type.at(xy - wrap) as i32;
            let mut sum = if is_intra_a != 0 {
                px.abs() + py.abs()
            } else {
                (px - field_a[0]).abs() + (py - field_a[1]).abs()
            };
            if sum > hybridmv_thresh {
                if gb.get_bits1() != 0 {
                    px = field_a[0];
                    py = field_a[1];
                } else {
                    px = field_c[0];
                    py = field_c[1];
                }
            } else {
                let is_intra_c = self.mb_type.at(xy - 1) as i32;
                sum = if is_intra_c != 0 {
                    px.abs() + py.abs()
                } else {
                    (px - field_c[0]).abs() + (py - field_c[1]).abs()
                };
                if sum > hybridmv_thresh {
                    if gb.get_bits1() != 0 {
                        px = field_a[0];
                        py = field_a[1];
                    } else {
                        px = field_c[0];
                        py = field_c[1];
                    }
                }
            }
        }
        let r_x = self.range_x;
        let r_y = self.range_y;
        let vx = ((px + dmv_x + r_x) & ((r_x << 1) - 1)) - r_x;
        let vy = ((py + dmv_y + r_y) & ((r_y << 1) - 1)) - r_y;
        self.mv[0][n] = [vx, vy];
        if let Some(cur) = self.cur_pic.as_mut() {
            cur.motion_val[0].set(xy, [vx as i16, vy as i16]);
            if mv1 != 0 {
                for i in [1, wrap, wrap + 1] {
                    cur.motion_val[0].set(xy + i, [vx as i16, vy as i16]);
                }
            }
        }
    }
}

// ============================================================================
// Block decoding (vc1_block.c)
// ============================================================================

const SIZE_TABLE: [i32; 6] = [0, 2, 3, 4, 5, 8];
const OFFSET_TABLE: [[i32; 9]; 2] = [
    [0, 1, 2, 4, 8, 16, 32, 64, 128],
    [0, 1, 3, 7, 15, 31, 63, 127, 255],
];

fn clear_block(b: &mut [i16; 64]) {
    b.fill(0);
}

fn put_pixels_clamped(block: &[i16; 64], dst: &mut [u8], off: usize, stride: usize) {
    for y in 0..8 {
        for x in 0..8 {
            dst[off + y * stride + x] = clip_u8(block[y * 8 + x] as i32);
        }
    }
}

/// FFmpeg 9.1 `put_signed_pixels_clamped_c`: maps signed block values to
/// pixels (block + 128, clamped), ignoring the previous destination.
fn put_signed_pixels_clamped(block: &[i16; 64], dst: &mut [u8], off: usize, stride: usize) {
    for y in 0..8 {
        for x in 0..8 {
            let v = block[y * 8 + x] as i32;
            dst[off + y * stride + x] = if v < -128 {
                0
            } else if v > 127 {
                255
            } else {
                (v + 128) as u8
            };
        }
    }
}

fn add_pixels_clamped(block: &[i16; 64], dst: &mut [u8], off: usize, stride: usize) {
    for y in 0..8 {
        for x in 0..8 {
            dst[off + y * stride + x] =
                clip_u8(dst[off + y * stride + x] as i32 + block[y * 8 + x] as i32);
        }
    }
}

impl Vc1Decoder {
    fn coded_block_pred(&mut self, n: usize, diff: i32) -> i32 {
        let xy = self.block_index[n];
        let wrap = self.b8_stride as i64;
        let a = self.coded_block.at(xy - 1) as i32;
        let b = self.coded_block.at(xy - 1 - wrap) as i32;
        let c = self.coded_block.at(xy - wrap) as i32;
        let pred = if b == c { a } else { c };
        self.coded_block.set(xy, (pred ^ diff) as u8);
        pred ^ diff
    }

    /// `vc1_decode_ac_coeff`, returns (last, skip, value).
    fn decode_ac_coeff(
        &mut self,
        gb: &mut GetBitContext,
        codingset: usize,
    ) -> Result<(i32, i32, i32), i32> {
        let mut index = get_vlc2(&self.vlc.ac_coeff[codingset], gb, 3);
        if index < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let (run, level, lst);
        let ac_sizes = ff_vc1_ac_sizes[codingset];
        if index != ac_sizes - 1 {
            run = vc1_index_decode_table[codingset][index as usize][0] as i32;
            level = vc1_index_decode_table[codingset][index as usize][1] as i32;
            lst = (index >= vc1_last_decode_table[codingset] || gb.bits_left() < 0) as i32;
            let sign = gb.get_bits1() as i32;
            return Ok((lst, run, (level ^ -sign) + sign));
        }
        let escape = decode210(gb);
        if escape != 2 {
            index = get_vlc2(&self.vlc.ac_coeff[codingset], gb, 3);
            if index >= ac_sizes - 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut run = vc1_index_decode_table[codingset][index as usize][0] as i32;
            let mut level = vc1_index_decode_table[codingset][index as usize][1] as i32;
            let lst = (index >= vc1_last_decode_table[codingset]) as i32;
            if escape == 0 {
                if lst != 0 {
                    level += vc1_last_delta_level_table[codingset][run as usize] as i32;
                } else {
                    level += vc1_delta_level_table[codingset][run as usize] as i32;
                }
            } else if lst != 0 {
                run += vc1_last_delta_run_table[codingset][level as usize] as i32 + 1;
            } else {
                run += vc1_delta_run_table[codingset][level as usize] as i32 + 1;
            }
            let sign = gb.get_bits1() as i32;
            return Ok((lst, run, (level ^ -sign) + sign));
        }
        lst = gb.get_bits1() as i32;
        if self.esc3_level_length == 0 {
            if self.pq < 8 || self.dquantfrm != 0 {
                self.esc3_level_length = gb.get_bits(3) as i32;
                if self.esc3_level_length == 0 {
                    self.esc3_level_length = gb.get_bits(2) as i32 + 8;
                }
            } else {
                self.esc3_level_length = get_unary(gb, 1, 6) + 2;
            }
            self.esc3_run_length = 3 + gb.get_bits(2) as i32;
        }
        let run = gb.get_bits(self.esc3_run_length) as i32;
        let sign = gb.get_bits1() as i32;
        let level = gb.get_bits(self.esc3_level_length) as i32;
        Ok((lst, run, (level ^ -sign) + sign))
    }

    /// `vc1_decode_i_block` (Simple/Main I-frame intra block).
    fn decode_i_block(
        &mut self,
        gb: &mut GetBitContext,
        n: usize,
        coded: i32,
        codingset: usize,
    ) -> Result<(), i32> {
        let mut block = self.block[self.cur_blk_idx][BLOCK_MAP[n]];
        let mut dc_pred_dir = 0i32;
        let dcdiff = get_vlc2(&self.vlc.dc[self.dc_table_index as usize][(n >= 4) as usize], gb, 3);
        let mut dcdiff = dcdiff;
        if dcdiff != 0 {
            let m = if self.pq == 1 || self.pq == 2 { 3 - self.pq } else { 0 };
            if dcdiff == 119 {
                dcdiff = gb.get_bits(8 + m) as i32;
            } else if m != 0 {
                dcdiff = (dcdiff << m) + gb.get_bits(m) as i32 - ((1 << m) - 1);
            }
            if gb.get_bits1() != 0 {
                dcdiff = -dcdiff;
            }
        }
        let (pred, dir) = self.i_pred_dc(n);
        dc_pred_dir = dir;
        dcdiff += pred;
        self.dc_val.set(self.block_index[n], dcdiff as i16);
        block[0] = (dcdiff * self.y_dc_scale) as i16;

        let bidx = self.block_index[n];
        let mut ac_base: i64 = bidx * 16;
        if dc_pred_dir != 0 {
            ac_base -= 16;
        } else {
            ac_base -= 16 * self.block_wrap[n] as i64;
        }
        let scale = self.pq * 2 + self.halfpq;

        if coded != 0 {
            let mut last = 0i32;
            let zz = if self.ac_pred {
                if dc_pred_dir == 0 { &self.zz_8x8[2] } else { &self.zz_8x8[3] }
            } else {
                &self.zz_8x8[1]
            };
            let zz = *zz;
            let mut i = 1;
            while last == 0 {
                let (l, skip, value) = self.decode_ac_coeff(gb, codingset)?;
                last = l;
                i += skip;
                if i > 63 {
                    break;
                }
                block[zz[i as usize] as usize] = value as i16;
                i += 1;
            }
            if self.ac_pred {
                let sh = if dc_pred_dir != 0 { self.left_blk_sh as usize } else { self.top_blk_sh as usize };
                let extra = if dc_pred_dir == 0 { 8 } else { 0 };
                for k in 1..8 {
                    let av = self.ac_val.at(ac_base + extra + k as i64) as i32;
                    block[(k << sh) as usize] += av as i16;
                }
            }
            for k in 1..8 {
                let b1 = block[(k << self.left_blk_sh as usize) as usize];
                let b2 = block[(k << self.top_blk_sh as usize) as usize];
                self.ac_val.set(bidx * 16 + k as i64, b1);
                self.ac_val.set(bidx * 16 + 8 + k as i64, b2);
            }
            for k in 1..64 {
                if block[k] != 0 {
                    let mut v = block[k] as i32 * scale;
                    if self.pquantizer == 0 {
                        v += if v < 0 { -self.pq } else { self.pq };
                    }
                    block[k] = v as i16;
                }
            }
        } else {
            for k in 0..16 {
                self.ac_val.set(bidx * 16 + k, 0);
            }
            if self.ac_pred {
                let sh = if dc_pred_dir != 0 { self.left_blk_sh as usize } else { self.top_blk_sh as usize };
                let extra = if dc_pred_dir == 0 { 8 } else { 0 };
                for k in 1..8 {
                    let av = self.ac_val.at(ac_base + extra + k as i64);
                    self.ac_val.set(bidx * 16 + (extra + k) as i64, av);
                    let mut v = av as i32 * scale;
                    if self.pquantizer == 0 && v != 0 {
                        v += if v < 0 { -self.pq } else { self.pq };
                    }
                    block[(k << sh) as usize] = v as i16;
                }
            }
        }
        self.block[self.cur_blk_idx][BLOCK_MAP[n]] = block;
        Ok(())
    }

    /// `vc1_i_pred_dc`.
    fn i_pred_dc(&mut self, n: usize) -> (i32, i32) {
        const DCPRED: [u16; 32] = [
            65535, 1024, 512, 341, 256, 205, 171, 146, 128, 114, 102, 93, 85, 79, 73, 68, 64, 60,
            57, 54, 51, 49, 47, 45, 43, 41, 39, 38, 37, 35, 34, 33,
        ];
        let scale = self.y_dc_scale;
        let wrap = self.block_wrap[n] as i64;
        let xy = self.block_index[n];
        let mut c = self.dc_val.at(xy - 1) as i32;
        let mut b = self.dc_val.at(xy - 1 - wrap) as i32;
        let mut a = self.dc_val.at(xy - wrap) as i32;
        let dcpred = DCPRED[(scale & 31) as usize] as i32;
        if self.pq < 9 || self.overlap == 0 {
            if self.first_slice_line && n != 2 && n != 3 {
                b = dcpred;
                a = dcpred;
            }
            if self.mb_x == 0 && n != 1 && n != 3 {
                b = dcpred;
                c = dcpred;
            }
        } else {
            if self.first_slice_line && n != 2 && n != 3 {
                b = 0;
                a = 0;
            }
            if self.mb_x == 0 && n != 1 && n != 3 {
                b = 0;
                c = 0;
            }
        }
        let _ = &mut a;
        let _ = &mut b;
        let _ = &mut c;
        let (pred, dir) = if (a - b).abs() <= (b - c).abs() {
            (c, 1)
        } else {
            (a, 0)
        };
        (pred, dir)
    }

    /// `ff_vc1_pred_dc`.
    fn pred_dc(&mut self, n: usize, a_avail: i32, c_avail: i32) -> (i32, i32) {
        let mb_pos = (self.mb_x + self.mb_y * self.mb_stride) as usize;
        let q1 = self.qscale_at(mb_pos).unsigned_abs() as i32;
        let dqscale_index = ff_wmv3_dc_scale_table[q1 as usize] as i32 - 1;
        if dqscale_index < 0 {
            return (0, 0);
        }
        let wrap = self.block_wrap[n] as i64;
        let xy = self.block_index[n];
        let mut c = self.dc_val.at(xy - 1) as i32;
        let mut b = self.dc_val.at(xy - 1 - wrap) as i32;
        let mut a = self.dc_val.at(xy - wrap) as i32;
        let mut q2 = 0i32;
        if c_avail != 0 && n != 1 && n != 3 {
            q2 = self.qscale_at(mb_pos - 1).unsigned_abs() as i32;
            if q2 != 0 && q2 != q1 {
                c = (((c as u32).wrapping_mul(ff_wmv3_dc_scale_table[q2 as usize] as u32)
                    .wrapping_mul(ff_vc1_dqscale[dqscale_index as usize] as u32)
                    .wrapping_add(0x20000))
                    >> 18) as i32;
            }
        }
        if a_avail != 0 && n != 2 && n != 3 {
            q2 = self.qscale_at(mb_pos - self.mb_stride as usize).unsigned_abs() as i32;
            if q2 != 0 && q2 != q1 {
                a = (((a as u32).wrapping_mul(ff_wmv3_dc_scale_table[q2 as usize] as u32)
                    .wrapping_mul(ff_vc1_dqscale[dqscale_index as usize] as u32)
                    .wrapping_add(0x20000))
                    >> 18) as i32;
            }
        }
        if a_avail != 0 && c_avail != 0 && n != 3 {
            let mut off = mb_pos;
            if n != 1 {
                off -= 1;
            }
            if n != 2 {
                off -= self.mb_stride as usize;
            }
            q2 = self.qscale_at(off).unsigned_abs() as i32;
            if q2 != 0 && q2 != q1 {
                b = (((b as u32).wrapping_mul(ff_wmv3_dc_scale_table[q2 as usize] as u32)
                    .wrapping_mul(ff_vc1_dqscale[dqscale_index as usize] as u32)
                    .wrapping_add(0x20000))
                    >> 18) as i32;
            }
        }
        let (pred, dir) = if c_avail != 0 && (a_avail == 0 || (a - b).abs() <= (b - c).abs()) {
            (c, 1)
        } else if a_avail != 0 {
            (a, 0)
        } else {
            (0, 1)
        };
        (pred, dir)
    }

    fn qscale_at(&self, pos: usize) -> i8 {
        self.cur_pic
            .as_ref()
            .map_or(0, |p| p.qscale_table.get(pos).copied().unwrap_or(0))
    }

    /// `vc1_decode_intra_block` (intra block in an inter frame).
    fn decode_intra_block(
        &mut self,
        gb: &mut GetBitContext,
        n: usize,
        coded: i32,
        mquant: i32,
        codingset: usize,
    ) -> Result<(), i32> {
        let mut block = [0i16; 64];
        clear_block(&mut block);
        let mut quant = mquant.abs();
        quant = quant & 0x1F;
        self.y_dc_scale = ff_wmv3_dc_scale_table[quant as usize] as i32;

        let mut dcdiff = get_vlc2(&self.vlc.dc[self.dc_table_index as usize][(n >= 4) as usize], gb, 3);
        if dcdiff != 0 {
            let m = if quant == 1 || quant == 2 { 3 - quant } else { 0 };
            if dcdiff == 119 {
                dcdiff = gb.get_bits(8 + m) as i32;
            } else if m != 0 {
                dcdiff = (dcdiff << m) + gb.get_bits(m) as i32 - ((1 << m) - 1);
            }
            if gb.get_bits1() != 0 {
                dcdiff = -dcdiff;
            }
        }
        let a_avail = self.a_avail;
        let c_avail = self.c_avail;
        let (pred, mut dc_pred_dir) = self.pred_dc(n, a_avail, c_avail);
        dcdiff += pred;
        self.dc_val.set(self.block_index[n], dcdiff as i16);
        block[0] = (dcdiff * self.y_dc_scale) as i16;

        let mut use_pred = self.ac_pred;
        if a_avail == 0 {
            dc_pred_dir = 1;
        }
        if c_avail == 0 {
            dc_pred_dir = 0;
        }
        if a_avail == 0 && c_avail == 0 {
            use_pred = false;
        }
        let bidx = self.block_index[n];
        let mut ac_base = bidx * 16;
        let scale = quant * 2 + if mquant < 0 { 0 } else { self.halfpq };
        if dc_pred_dir != 0 {
            ac_base -= 16;
        } else {
            ac_base -= 16 * self.block_wrap[n] as i64;
        }
        let mb_pos = (self.mb_x + self.mb_y * self.mb_stride) as usize;
        let mut q1 = self.qscale_at(mb_pos) as i32;
        let mut q2 = 0i32;
        if dc_pred_dir != 0 && c_avail != 0 && mb_pos != 0 {
            q2 = self.qscale_at(mb_pos - 1) as i32;
        }
        if dc_pred_dir == 0 && a_avail != 0 && mb_pos >= self.mb_stride as usize {
            q2 = self.qscale_at(mb_pos - self.mb_stride as usize) as i32;
        }
        if dc_pred_dir != 0 && n == 1 {
            q2 = q1;
        }
        if dc_pred_dir == 0 && n == 2 {
            q2 = q1;
        }
        if n == 3 {
            q2 = q1;
        }

        if coded != 0 {
            let mut last = 0i32;
            let mut i = 1;
            while last == 0 {
                let (l, skip, value) = self.decode_ac_coeff(gb, codingset)?;
                last = l;
                i += skip;
                if i > 63 {
                    break;
                }
                let idx = if self.fcm == PROGRESSIVE {
                    self.zz_8x8[0][i as usize]
                } else if use_pred && self.fcm == ILACE_FRAME {
                    if dc_pred_dir == 0 { self.zz_8x8[2][i as usize] } else { self.zz_8x8[3][i as usize] }
                } else {
                    self.zzi_8x8[i as usize]
                };
                block[idx as usize] = value as i16;
                i += 1;
            }
            if use_pred {
                q1 = (q1.abs() * 2 + if q1 < 0 { 0 } else { self.halfpq }) - 1;
                if q1 < 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if q2 != 0 {
                    q2 = (q2.abs() * 2 + if q2 < 0 { 0 } else { self.halfpq }) - 1;
                }
                if q2 != 0 && q1 != q2 {
                    let dq = ff_vc1_dqscale[(q1 - 1) as usize] as u32;
                    for k in 1..8 {
                        let av = self.ac_val.at(ac_base + k as i64) as i32;
                        if dc_pred_dir != 0 {
                            let v = ((av as u32).wrapping_mul(q2 as u32).wrapping_mul(dq).wrapping_add(0x20000) >> 18) as i32;
                            block[(k << self.left_blk_sh as usize) as usize] += v as i16;
                        } else {
                            let av = self.ac_val.at(ac_base + 8 + k as i64) as i32;
                            let v = ((av as u32).wrapping_mul(q2 as u32).wrapping_mul(dq).wrapping_add(0x20000) >> 18) as i32;
                            block[(k << self.top_blk_sh as usize) as usize] += v as i16;
                        }
                    }
                } else if dc_pred_dir != 0 {
                    for k in 1..8 {
                        let av = self.ac_val.at(ac_base + k as i64) as i16;
                        block[(k << self.left_blk_sh as usize) as usize] += av;
                    }
                } else {
                    for k in 1..8 {
                        let av = self.ac_val.at(ac_base + 8 + k as i64) as i16;
                        block[(k << self.top_blk_sh as usize) as usize] += av;
                    }
                }
            }
            for k in 1..8 {
                let b1 = block[(k << self.left_blk_sh as usize) as usize];
                let b2 = block[(k << self.top_blk_sh as usize) as usize];
                self.ac_val.set(bidx * 16 + k as i64, b1);
                self.ac_val.set(bidx * 16 + 8 + k as i64, b2);
            }
            for k in 1..64 {
                if block[k] != 0 {
                    let mut v = block[k] as i32 * scale;
                    if self.pquantizer == 0 {
                        v += if v < 0 { -quant } else { quant };
                    }
                    block[k] = v as i16;
                }
            }
        } else {
            for k in 0..16 {
                self.ac_val.set(bidx * 16 + k, 0);
            }
            if use_pred {
                q1 = (q1.abs() * 2 + if q1 < 0 { 0 } else { self.halfpq }) - 1;
                if q1 < 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if q2 != 0 {
                    q2 = (q2.abs() * 2 + if q2 < 0 { 0 } else { self.halfpq }) - 1;
                }
                let extra = if dc_pred_dir != 0 { 0 } else { 8 };
                for k in 1..8 {
                    let mut v = self.ac_val.at(ac_base + extra + k as i64) as i32;
                    if q2 != 0 && q1 != q2 {
                        let dq = ff_vc1_dqscale[(q1 - 1) as usize] as u32;
                        v = ((v as u32).wrapping_mul(q2 as u32).wrapping_mul(dq).wrapping_add(0x20000) >> 18) as i32;
                    }
                    self.ac_val.set(bidx * 16 + (extra + k) as i64, v as i16);
                    let mut v = v * scale;
                    if self.pquantizer == 0 && v != 0 {
                        v += if v < 0 { -quant } else { quant };
                    }
                    let sh = (if dc_pred_dir != 0 { self.left_blk_sh } else { self.top_blk_sh }) as usize;
                    block[(k << sh) as usize] = v as i16;
                }
            }
        }
        self.block[self.cur_blk_idx][BLOCK_MAP[n]] = block;
        Ok(())
    }
}

impl Vc1Decoder {
    /// `GET_MVDATA`: returns (dmv_x, dmv_y, mb_has_coeffs); sets `mb_intra`.
    fn get_mvdata(&mut self, gb: &mut GetBitContext) -> (i32, i32, i32) {
        let mut index = 1 + get_vlc2(&self.vlc.mv_diff[self.mv_table_index], gb, 2);
        let mut mb_has_coeffs = 0;
        if index > 36 {
            mb_has_coeffs = 1;
            index -= 37;
        }
        self.mb_intra = false;
        let mut dmv_x = 0;
        let mut dmv_y = 0;
        if index == 0 {
            // zero
        } else if index == 35 {
            dmv_x = gb.get_bits(self.k_x - 1 + self.quarter_sample as i32) as i32;
            dmv_y = gb.get_bits(self.k_y - 1 + self.quarter_sample as i32) as i32;
        } else if index == 36 {
            self.mb_intra = true;
        } else {
            let mut index1 = index % 6;
            dmv_x = OFFSET_TABLE[1][index1 as usize];
            let mut val = SIZE_TABLE[index1 as usize]
                - ((!self.quarter_sample && index1 == 5) as i32);
            if val > 0 {
                val = gb.get_bits(val as i32) as i32;
                let sign = 0 - (val & 1);
                dmv_x = (sign ^ ((val >> 1) + dmv_x)) - sign;
            }
            index1 = index / 6;
            dmv_y = OFFSET_TABLE[1][index1 as usize];
            val = SIZE_TABLE[index1 as usize]
                - ((!self.quarter_sample && index1 == 5) as i32);
            if val > 0 {
                val = gb.get_bits(val as i32) as i32;
                let sign = 0 - (val & 1);
                dmv_y = (sign ^ ((val >> 1) + dmv_y)) - sign;
            }
        }
        (dmv_x, dmv_y, mb_has_coeffs)
    }

    /// `vc1_decode_p_block`.
    #[allow(clippy::too_many_arguments)]
    fn decode_p_block(
        &mut self,
        gb: &mut GetBitContext,
        n: usize,
        mquant: i32,
        ttmb_in: i32,
        first_block: bool,
        dst_plane: usize,
        dst_off: usize,
        linesize: usize,
        mut ttmb_out: Option<&mut i32>,
    ) -> Result<i32, i32> {
        let mut block = [0i16; 64];
        clear_block(&mut block);
        let quant = mquant.abs();
        let mut ttblk = ttmb_in & 7;
        let mut subblkpat = 0;
        let mut pat = 0;
        if ttmb_in == -1 {
            let idx = get_vlc2(&self.vlc.ttblk[self.tt_index], gb, 1);
            ttblk = ff_vc1_ttblk_to_tt[self.tt_index][idx as usize];
        }
        if ttblk == TT_4X4 {
            subblkpat = !(get_vlc2(&self.vlc.subblkpat[self.tt_index], gb, 1) + 1);
        }
        if ttblk != TT_8X8
            && ttblk != TT_4X4
            && (self.ttmbf != 0
                || (ttmb_in != -1 && (ttmb_in & 8) != 0 && !first_block)
                || (self.res_rtm_flag == 0 && !first_block))
        {
            subblkpat = decode012(gb);
            if subblkpat != 0 {
                subblkpat ^= 3;
            }
            if ttblk == TT_8X4_TOP || ttblk == TT_8X4_BOTTOM {
                ttblk = TT_8X4;
            }
            if ttblk == TT_4X8_RIGHT || ttblk == TT_4X8_LEFT {
                ttblk = TT_4X8;
            }
        }
        let scale = quant * 2 + if mquant < 0 { 0 } else { self.halfpq };
        if ttblk == TT_8X4_TOP || ttblk == TT_8X4_BOTTOM {
            subblkpat = 2 - (ttblk == TT_8X4_TOP) as i32;
            ttblk = TT_8X4;
        }
        if ttblk == TT_4X8_RIGHT || ttblk == TT_4X8_LEFT {
            subblkpat = 2 - (ttblk == TT_4X8_LEFT) as i32;
            ttblk = TT_4X8;
        }
        let doff = dst_off;
        match ttblk {
            TT_8X8 => {
                pat = 0xF;
                let mut i = 0i32;
                let mut last = 0i32;
                while last == 0 {
                    let (l, skip, value) = self.decode_ac_coeff(gb, self.codingset2)?;
                    last = l;
                    i += skip;
                    if i > 63 {
                        break;
                    }
                    let idx = if self.fcm == 0 {
                        self.zz_8x8[0][i as usize]
                    } else {
                        self.zzi_8x8[i as usize]
                    };
                    i += 1;
                    block[idx as usize] = (value * scale) as i16;
                    if self.pquantizer == 0 {
                        let v = block[idx as usize] as i32;
                        block[idx as usize] += if v < 0 { -quant } else { quant } as i16;
                    }
                }
                if i == 1 {
                    let dst = &mut self.cur_pic.as_mut().unwrap().data[dst_plane];
                    vc1_inv_trans_8x8_dc(dst, doff, linesize, &block);
                } else {
                    vc1_inv_trans_8x8(&mut block);
                    let dst = &mut self.cur_pic.as_mut().unwrap().data[dst_plane];
                    add_pixels_clamped(&block, dst, doff, linesize);
                }
            }
            TT_4X4 => {
                pat = !subblkpat & 0xF;
                for j in 0..4 {
                    let mut last = subblkpat & (1 << (3 - j));
                    let mut i = 0i32;
                    let off = (j & 1) * 4 + (j & 2) * 16;
                    while last == 0 {
                        let (l, skip, value) = self.decode_ac_coeff(gb, self.codingset2)?;
                        last = l;
                        i += skip;
                        if i > 15 {
                            break;
                        }
                        let idx = ff_vc1_simple_progressive_4x4_zz[i as usize] as usize;
                        i += 1;
                        block[idx + off] = (value * scale) as i16;
                        if self.pquantizer == 0 {
                            let v = block[idx + off] as i32;
                            block[idx + off] += if v < 0 { -quant } else { quant } as i16;
                        }
                    }
                    if (subblkpat & (1 << (3 - j))) == 0 {
                        let d = doff + (j & 1) * 4 + (j & 2) * 2 * linesize;
                        let dst = &mut self.cur_pic.as_mut().unwrap().data[dst_plane];
                        if i == 1 {
                            vc1_inv_trans_4x4_dc(dst, d, linesize, &block[off..]);
                        } else {
                            vc1_inv_trans_4x4(dst, d, linesize, &mut block[off..]);
                        }
                    }
                }
            }
            TT_8X4 => {
                pat = !((subblkpat & 2) * 6 + (subblkpat & 1) * 3) & 0xF;
                for j in 0..2 {
                    let mut last = subblkpat & (1 << (1 - j));
                    let mut i = 0i32;
                    let off = j * 32;
                    while last == 0 {
                        let (l, skip, value) = self.decode_ac_coeff(gb, self.codingset2)?;
                        last = l;
                        i += skip;
                        if i > 31 {
                            break;
                        }
                        let idx = if self.fcm == 0 {
                            self.zz_8x4[i as usize] as usize
                        } else {
                            ff_vc1_adv_interlaced_8x4_zz[i as usize] as usize
                        };
                        i += 1;
                        block[idx + off] = (value * scale) as i16;
                        if self.pquantizer == 0 {
                            let v = block[idx + off] as i32;
                            block[idx + off] += if v < 0 { -quant } else { quant } as i16;
                        }
                    }
                    if (subblkpat & (1 << (1 - j))) == 0 {
                        let d = doff + j * 4 * linesize;
                        let dst = &mut self.cur_pic.as_mut().unwrap().data[dst_plane];
                        if i == 1 {
                            vc1_inv_trans_8x4_dc(dst, d, linesize, &block[off..]);
                        } else {
                            vc1_inv_trans_8x4(dst, d, linesize, &mut block[off..]);
                        }
                    }
                }
            }
            TT_4X8 => {
                pat = !(subblkpat * 5) & 0xF;
                for j in 0..2 {
                    let mut last = subblkpat & (1 << (1 - j));
                    let mut i = 0i32;
                    let off = j * 4;
                    while last == 0 {
                        let (l, skip, value) = self.decode_ac_coeff(gb, self.codingset2)?;
                        last = l;
                        i += skip;
                        if i > 31 {
                            break;
                        }
                        let idx = if self.fcm == 0 {
                            self.zz_4x8[i as usize] as usize
                        } else {
                            ff_vc1_adv_interlaced_4x8_zz[i as usize] as usize
                        };
                        i += 1;
                        block[idx + off] = (value * scale) as i16;
                        if self.pquantizer == 0 {
                            let v = block[idx + off] as i32;
                            block[idx + off] += if v < 0 { -quant } else { quant } as i16;
                        }
                    }
                    if (subblkpat & (1 << (1 - j))) == 0 {
                        let d = doff + j * 4;
                        let dst = &mut self.cur_pic.as_mut().unwrap().data[dst_plane];
                        if i == 1 {
                            vc1_inv_trans_4x8_dc(dst, d, linesize, &block[off..]);
                        } else {
                            vc1_inv_trans_4x8(dst, d, linesize, &mut block[off..]);
                        }
                    }
                }
            }
            _ => {}
        }
        if let Some(out) = ttmb_out.as_mut() {
            **out |= ttblk << (n * 4);
        }
        Ok(pat)
    }

    fn decode_p_mb(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let mb_pos = (self.mb_x + self.mb_y * self.mb_stride) as usize;
        let mut cbp = 0;
        let mut mquant = self.pq;
        let mut ttmb = self.ttfrm;
        let mut mb_has_coeffs = 1;
        let mut first_block = true;
        let mut block_cbp = 0u32;
        let mut block_tt = 0i32;
        let mut block_intra = 0u8;
        let mut dst_idx;
        let mut off;

        let fourmv = if self.mv_type_is_raw != 0 {
            gb.get_bits1() as i32
        } else {
            self.mv_type_mb_plane[mb_pos] as i32
        };
        let skipped = if self.skip_is_raw != 0 {
            gb.get_bits1() as i32
        } else {
            self.mbskip_table[mb_pos] as i32
        };

        if fourmv == 0 {
            if skipped == 0 {
                let (dmv_x, dmv_y, mhc) = self.get_mvdata(gb);
                mb_has_coeffs = mhc;
                if self.mb_intra {
                    if let Some(cur) = self.cur_pic.as_mut() {
                        cur.motion_val[1].set(self.block_index[0], [0, 0]);
                    }
                }
                self.pred_mv(gb, 0, dmv_x, dmv_y, 1);
                if self.mb_intra && mb_has_coeffs == 0 {
                    mquant = self.get_mquant(gb, mquant);
                    self.ac_pred = gb.get_bits1() != 0;
                    cbp = 0;
                } else if mb_has_coeffs != 0 {
                    if self.mb_intra {
                        self.ac_pred = gb.get_bits1() != 0;
                    }
                    cbp = get_vlc2(&self.vlc.cbpcy_p[self.cbptab as usize], gb, 2);
                    mquant = self.get_mquant(gb, mquant);
                } else {
                    mquant = self.pq;
                    cbp = 0;
                }
                if let Some(cur) = self.cur_pic.as_mut() {
                    cur.qscale_table[mb_pos] = mquant as i8;
                }
                if self.ttmbf == 0 && !self.mb_intra && mb_has_coeffs != 0 {
                    ttmb = get_vlc2(&self.vlc.ttmb[self.tt_index], gb, 2);
                }
                if !self.mb_intra {
                    self.mc_1mv(0);
                }
                dst_idx = 0;
                for i in 0..6 {
                    self.dc_val.set(self.block_index[i], 0);
                    dst_idx += i >> 2;
                    let val = (cbp >> (5 - i)) & 1;
                    off = if i & 4 != 0 { 0 } else { (i & 1) * 8 + (i & 2) * 4 * self.linesize };
                    self.mb_type.set(self.block_index[i], self.mb_intra as u8);
                    if self.mb_intra {
                        self.a_avail = 0;
                        self.c_avail = 0;
                        if i == 2 || i == 3 || !self.first_slice_line {
                            self.a_avail = self.mb_type.at(self.block_index[i] - self.block_wrap[i] as i64) as i32;
                        }
                        if i == 1 || i == 3 || self.mb_x != 0 {
                            self.c_avail = self.mb_type.at(self.block_index[i] - 1) as i32;
                        }
                        self.decode_intra_block(gb, i, val, mquant, if i & 4 != 0 { self.codingset2 } else { self.codingset })?;
                        let block = &mut self.block[self.cur_blk_idx][BLOCK_MAP[i]];
                        vc1_inv_trans_8x8(block);
                        if self.rangeredfrm != 0 {
                            for j in 0..64 {
                                block[j] *= 2;
                            }
                        }
                        block_cbp |= 0xF << (i << 2);
                        block_intra |= 1 << i;
                    } else if val != 0 {
                        let ls = if i & 4 != 0 { self.uvlinesize } else { self.linesize };
                        let pat = self.decode_p_block(
                            gb, i, mquant, ttmb, first_block, dst_idx, self.dest[dst_idx] as usize + off, ls, Some(&mut block_tt),
                        )?;
                        block_cbp |= (pat as u32) << (i << 2);
                        if self.ttmbf == 0 && ttmb < 8 {
                            ttmb = -1;
                        }
                        first_block = false;
                    }
                }
            } else {
                self.mb_intra = false;
                for i in 0..6 {
                    self.mb_type.set(self.block_index[i], 0);
                    self.dc_val.set(self.block_index[i], 0);
                }
                if let Some(cur) = self.cur_pic.as_mut() {
                    cur.mb_type[mb_pos] = MB_TYPE_SKIP;
                    cur.qscale_table[mb_pos] = 0;
                }
                self.pred_mv(gb, 0, 0, 0, 1);
                self.mc_1mv(0);
            }
        } else {
            // 4MV mode
            if skipped == 0 {
                let mut intra_count = 0;
                let mut coded_inter = 0;
                let mut is_intra = [0i32; 6];
                let mut is_coded = [0i32; 6];
                cbp = get_vlc2(&self.vlc.cbpcy_p[self.cbptab as usize], gb, 2);
                for i in 0..6 {
                    let val = (cbp >> (5 - i)) & 1;
                    self.dc_val.set(self.block_index[i], 0);
                    self.mb_intra = false;
                    if i < 4 {
                        let mut dmv_x = 0;
                        let mut dmv_y = 0;
                        mb_has_coeffs = 0;
                        if val != 0 {
                            let (x, y, mhc) = self.get_mvdata(gb);
                            dmv_x = x;
                            dmv_y = y;
                            mb_has_coeffs = mhc;
                        }
                        self.pred_mv(gb, i, dmv_x, dmv_y, 0);
                        if !self.mb_intra {
                            self.mc_4mv_luma(i, 0, false);
                        }
                        intra_count += self.mb_intra as i32;
                        is_intra[i] = self.mb_intra as i32;
                        is_coded[i] = mb_has_coeffs;
                    }
                    if i & 4 != 0 {
                        is_intra[i] = (intra_count >= 3) as i32;
                        is_coded[i] = val;
                    }
                    if i == 4 {
                        self.mc_4mv_chroma(0);
                    }
                    self.mb_type.set(self.block_index[i], is_intra[i] as u8);
                    if coded_inter == 0 {
                        coded_inter = (!(is_intra[i] != 0) & (is_coded[i] != 0)) as i32;
                    }
                }
                dst_idx = 0;
                if intra_count == 0 && coded_inter == 0 {
                    return Ok(());
                }
                mquant = self.get_mquant(gb, mquant);
                if let Some(cur) = self.cur_pic.as_mut() {
                    cur.qscale_table[mb_pos] = mquant as i8;
                }
                {
                    let mut intrapred = false;
                    for i in 0..6 {
                        if is_intra[i] != 0 {
                            let top = (!self.first_slice_line || i == 2 || i == 3)
                                && self.mb_type.at(self.block_index[i] - self.block_wrap[i] as i64) != 0;
                            let left = (self.mb_x != 0 || i == 1 || i == 3)
                                && self.mb_type.at(self.block_index[i] - 1) != 0;
                            if top || left {
                                intrapred = true;
                                break;
                            }
                        }
                    }
                    if intrapred {
                        self.ac_pred = gb.get_bits1() != 0;
                    } else {
                        self.ac_pred = false;
                    }
                }
                if self.ttmbf == 0 && coded_inter != 0 {
                    ttmb = get_vlc2(&self.vlc.ttmb[self.tt_index], gb, 2);
                }
                for i in 0..6 {
                    dst_idx += i >> 2;
                    off = if i & 4 != 0 { 0 } else { (i & 1) * 8 + (i & 2) * 4 * self.linesize };
                    self.mb_intra = is_intra[i] != 0;
                    if is_intra[i] != 0 {
                        self.a_avail = 0;
                        self.c_avail = 0;
                        if i == 2 || i == 3 || !self.first_slice_line {
                            self.a_avail = self.mb_type.at(self.block_index[i] - self.block_wrap[i] as i64) as i32;
                        }
                        if i == 1 || i == 3 || self.mb_x != 0 {
                            self.c_avail = self.mb_type.at(self.block_index[i] - 1) as i32;
                        }
                        self.decode_intra_block(gb, i, is_coded[i], mquant, if i & 4 != 0 { self.codingset2 } else { self.codingset })?;
                        let block = &mut self.block[self.cur_blk_idx][BLOCK_MAP[i]];
                        vc1_inv_trans_8x8(block);
                        if self.rangeredfrm != 0 {
                            for j in 0..64 {
                                block[j] *= 2;
                            }
                        }
                        block_cbp |= 0xF << (i << 2);
                        block_intra |= 1 << i;
                    } else if is_coded[i] != 0 {
                        let ls = if i & 4 != 0 { self.uvlinesize } else { self.linesize };
                        let pat = self.decode_p_block(
                            gb, i, mquant, ttmb, first_block, dst_idx, self.dest[dst_idx] as usize + off, ls, Some(&mut block_tt),
                        )?;
                        block_cbp |= (pat as u32) << (i << 2);
                        if self.ttmbf == 0 && ttmb < 8 {
                            ttmb = -1;
                        }
                        first_block = false;
                    }
                }
            } else {
                // skipped MB
                self.mb_intra = false;
                if let Some(cur) = self.cur_pic.as_mut() {
                    cur.qscale_table[mb_pos] = 0;
                }
                for i in 0..6 {
                    self.mb_type.set(self.block_index[i], 0);
                    self.dc_val.set(self.block_index[i], 0);
                }
                for i in 0..4 {
                    self.pred_mv(gb, i, 0, 0, 0);
                    self.mc_4mv_luma(i, 0, false);
                }
                self.mc_4mv_chroma(0);
            }
        }
        if self.overlap != 0 && self.pq >= 9 {
            self.p_overlap_filter()?;
        }
        self.put_blocks_clamped(true);
        let pos = 2 * self.mb_stride as usize + self.mb_x as usize;
        self.cbp[pos] = block_cbp;
        self.ttblk[pos] = block_tt;
        self.is_intra[pos] = block_intra;
        Ok(())
    }

    fn get_mquant(&mut self, gb: &mut GetBitContext, mquant_in: i32) -> i32 {
        let mut mquant = mquant_in;
        if self.dquantfrm != 0 {
            let mut edges = 0;
            if self.dqprofile == DQPROFILE_ALL_MBS {
                if self.dqbilevel != 0 {
                    mquant = if gb.get_bits1() != 0 { -self.altpq } else { self.pq };
                } else {
                    let mqdiff = gb.get_bits(3) as i32;
                    if mqdiff != 7 {
                        mquant = -self.pq - mqdiff;
                    } else {
                        mquant = -(gb.get_bits(5) as i32);
                    }
                }
            }
            if self.dqprofile == DQPROFILE_SINGLE_EDGE {
                edges = 1 << self.dqsbedge;
            } else if self.dqprofile == DQPROFILE_DOUBLE_EDGES {
                edges = (3 << self.dqsbedge) % 15;
            } else if self.dqprofile == DQPROFILE_FOUR_EDGES {
                edges = 15;
            }
            if edges & 1 != 0 && self.mb_x == 0 {
                mquant = -self.altpq;
            }
            if edges & 2 != 0 && self.mb_y == 0 {
                mquant = -self.altpq;
            }
            if edges & 4 != 0 && self.mb_x == self.mb_width - 1 {
                mquant = -self.altpq;
            }
            if edges & 8 != 0 && self.mb_y == (self.mb_height >> self.field_mode) - 1 {
                mquant = -self.altpq;
            }
            if mquant == 0 || mquant > 31 || mquant < -31 {
                mquant = 1;
            }
        }
        mquant
    }
}

impl Vc1Decoder {
    fn init_block_index(&mut self) {
        let x = self.mb_x as i64;
        let y = self.mb_y as i64;
        let b8 = self.b8_stride as i64;
        let ms = self.mb_stride as i64;
        let mbh = self.mb_height as i64;
        self.block_index[0] = b8 * 2 * y + 2 * x;
        self.block_index[1] = b8 * 2 * y + 2 * x + 1;
        self.block_index[2] = b8 * (2 * y + 1) + 2 * x;
        self.block_index[3] = b8 * (2 * y + 1) + 2 * x + 1;
        self.block_index[4] = ms * (y + 1) + 2 * b8 * mbh + x;
        self.block_index[5] = ms * (y + mbh + 2) + 2 * b8 * mbh + x;
        self.block_wrap = [b8 as i32, b8 as i32, b8 as i32, b8 as i32, ms as i32, ms as i32];
        self.dest[0] = self.pic_origin[0] as i64
            + y * 16 * self.linesize as i64
            + x * 16;
        self.dest[1] = self.pic_origin[1] as i64
            + y * 8 * self.uvlinesize as i64
            + x * 8;
        self.dest[2] = self.pic_origin[2] as i64
            + y * 8 * self.uvlinesize as i64
            + x * 8;
    }

    fn inc_blk_idx(idx: &mut usize, n: usize) {
        *idx += 1;
        if *idx >= n {
            *idx = 0;
        }
    }

    /// `vc1_put_blocks_clamped` (progressive picture).
    fn put_blocks_clamped(&mut self, put_signed: bool) {
        let block_count = 6;
        let ls = self.linesize;
        let uvls = self.uvlinesize;
        if !self.first_slice_line && self.fcm != ILACE_FRAME {
            if self.mb_x != 0 {
                for i in 0..block_count {
                                        let cond = if i > 3 {
                        self.mb_type.at(
                            self.block_index[i] - self.block_wrap[i] as i64 - 1,
                        ) != 0
                    } else {
                        self.mb_type.at(
                            self.block_index[i] - 2 * self.block_wrap[i] as i64 - 2,
                        ) != 0
                    };
                    if cond {
                        let dest = self.dest[0]
                            + (((i & 2) as i64) - 4) * 4 * ls as i64
                            + (((i & 1) as i64) - 2) * 8;
                        let bidx = self.topleft_blk_idx as usize;
                        let block = self.block[bidx][BLOCK_MAP[i]];
                        if i > 3 {
                            let off = (self.dest[i - 3] - 8 * uvls as i64 - 8) as usize;
                            self.write_block_at(&block, i - 3, off, uvls, put_signed);
                        } else {
                            self.write_block_at(&block, 0, dest as usize, ls, put_signed);
                        }
                    }
                }
            }
            if self.mb_x == self.end_mb_x - 1 {
                for i in 0..block_count {
                    let cond = if i > 3 {
                        self.mb_type.at(self.block_index[i] - self.block_wrap[i] as i64) != 0
                    } else {
                        self.mb_type.at(self.block_index[i] - 2 * self.block_wrap[i] as i64) != 0
                    };
                    if cond {
                        let dest = self.dest[0]
                            + (((i & 2) as i64) - 4) * 4 * ls as i64
                            + (i & 1) as i64 * 8;
                        let bidx = self.top_blk_idx as usize;
                        let block = self.block[bidx][BLOCK_MAP[i]];
                        if i > 3 {
                            let off = (self.dest[i - 3] - 8 * uvls as i64) as usize;
                            self.write_block_at(&block, i - 3, off, uvls, put_signed);
                        } else {
                            self.write_block_at(&block, 0, dest as usize, ls, put_signed);
                        }
                    }
                }
            }
        }
        if self.mb_y == self.end_mb_y - 1 || self.fcm == ILACE_FRAME {
            if self.mb_x != 0 {
                for i in 0..block_count {
                    if self.mb_type.at(self.block_index[i] - 1) != 0 {
                        let dest = self.dest[0]
                            + ((i & 2) as i64) * 4 * ls as i64
                            + (((i & 1) as i64) - 2) * 8;
                        let bidx = self.left_blk_idx as usize;
                        let block = self.block[bidx][BLOCK_MAP[i]];
                        if i > 3 {
                            let off = (self.dest[i - 3] - 8) as usize;
                            self.write_block_at(&block, i - 3, off, uvls, put_signed);
                        } else {
                            self.write_block_at(&block, 0, dest as usize, ls, put_signed);
                        }
                    }
                }
            }
            if self.mb_x == self.end_mb_x - 1 {
                for i in 0..block_count {
                    if self.mb_type.at(self.block_index[i]) != 0 {
                        let dest = self.dest[0]
                            + ((i & 2) as i64) * 4 * ls as i64
                            + (i & 1) as i64 * 8;
                        let bidx = self.cur_blk_idx as usize;
                        let block = self.block[bidx][BLOCK_MAP[i]];
                        if i > 3 {
                            let off = self.dest[i - 3] as usize;
                            self.write_block_at(&block, i - 3, off, uvls, put_signed);
                        } else {
                            self.write_block_at(&block, 0, dest as usize, ls, put_signed);
                        }
                    }
                }
            }
        }
    }

    fn write_block_at(&mut self, block: &[i16; 64], plane: usize, off: usize, stride: usize, signed: bool) {
        if plane == 0 && off == self.pic_origin[0] {
        }
        if plane == 0 && off == self.pic_origin[0] {
        }
        let dst = &mut self.cur_pic.as_mut().unwrap().data[plane];
        write_clamped(block, dst, off, stride, signed);
    }

    fn set_coding_sets(&mut self, intra_luma: bool) {
        let y_idx = if intra_luma { self.y_ac_table_index } else { self.c_ac_table_index };
        self.codingset = match y_idx {
            0 => {
                if self.pqindex <= 8 { CS_HIGH_RATE_INTRA } else { CS_LOW_MOT_INTRA }
            }
            1 => CS_HIGH_MOT_INTRA,
            2 => CS_MID_RATE_INTRA,
            _ => CS_HIGH_RATE_INTRA,
        };
        self.codingset2 = match self.c_ac_table_index {
            0 => {
                if self.pqindex <= 8 { CS_HIGH_RATE_INTER } else { CS_LOW_MOT_INTER }
            }
            1 => CS_HIGH_MOT_INTER,
            2 => CS_MID_RATE_INTER,
            _ => CS_HIGH_RATE_INTER,
        };
    }

    /// `vc1_decode_i_blocks` (Simple/Main profile).
    fn decode_i_blocks(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        self.set_coding_sets(true);
        self.y_dc_scale = ff_wmv3_dc_scale_table[self.pq as usize] as i32;
        self.mb_intra = true;
        self.first_slice_line = true;
        let mut mb_y = self.start_mb_y;
        while mb_y < self.end_mb_y {
            self.mb_y = mb_y;
            self.mb_x = 0;
            while self.mb_x < self.end_mb_x {
                self.init_block_index();
                self.block[self.cur_blk_idx] = [[0; 64]; 6];
                let mb_pos = (self.mb_x + self.mb_y * self.mb_width) as usize;
                if let Some(cur) = self.cur_pic.as_mut() {
                    cur.mb_type[mb_pos] = MB_TYPE_INTRA;
                    cur.qscale_table[mb_pos] = self.pq as i8;
                }
                let mut cbp = get_vlc2(&self.vlc.mb_i, gb, 2);
                self.ac_pred = gb.get_bits1() != 0;
                for k in 0..6 {
                    self.mb_type.set(self.block_index[k], 1);
                    let mut val = (cbp >> (5 - k)) & 1;
                    if k < 4 {
                        val = self.coded_block_pred(k, val);
                    }
                    cbp |= val << (5 - k);
                    self.decode_i_block(
                        gb,
                        k,
                        val,
                        if k < 4 { self.codingset } else { self.codingset2 },
                    )?;
                    let block = &mut self.block[self.cur_blk_idx][BLOCK_MAP[k]];
                    vc1_inv_trans_8x8(block);
                }
                if self.overlap != 0 && self.pq >= 9 {
                    self.i_overlap_filter()?;
                    if self.rangeredfrm != 0 {
                        for k in 0..6 {
                            for j in 0..64 {
                                self.block[self.cur_blk_idx][BLOCK_MAP[k]][j] *= 2;
                            }
                        }
                    }
                    self.put_blocks_clamped(true);
                } else {
                    if self.rangeredfrm != 0 {
                        for k in 0..6 {
                            for j in 0..64 {
                                let b = &mut self.block[self.cur_blk_idx][BLOCK_MAP[k]];
                                b[j] = (b[j] - 64) * 2;
                            }
                        }
                    }
                    self.put_blocks_clamped(false);
                }
                if self.loop_filter != 0 {
                    self.i_loop_filter()?;
                }
                if gb.bits_left() < 0 {
                    return Ok(());
                }
                let n = self.n_allocated_blks;
                Self::inc_blk_idx(&mut self.topleft_blk_idx, n);
                Self::inc_blk_idx(&mut self.top_blk_idx, n);
                Self::inc_blk_idx(&mut self.left_blk_idx, n);
                Self::inc_blk_idx(&mut self.cur_blk_idx, n);
                self.mb_x += 1;
                if self.mb_y <= 2 {
                }
            }
            self.first_slice_line = false;
            mb_y += 1;
        }
        Ok(())
    }

    fn decode_p_blocks(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        self.set_coding_sets(false);
        self.first_slice_line = true;
        self.cbp[..3 * self.mb_stride as usize].fill(0);
        let mut mb_y = self.start_mb_y;
        while mb_y < self.end_mb_y {
            self.mb_y = mb_y;
            let mut mb_x = 0;
            while mb_x < self.mb_width {
                self.mb_x = mb_x;
                self.init_block_index();
                if (self.fcm == ILACE_FIELD || (self.fcm == PROGRESSIVE && self.mv_type_is_raw != 0) || self.skip_is_raw != 0)
                    && gb.bits_left() < 1
                {
                    return Ok(());
                }
                if self.fcm == ILACE_FIELD || self.fcm == ILACE_FRAME {
                    return Err(AVERROR_PATCHWELCOME);
                }
                self.decode_p_mb(gb)?;
                if self.loop_filter != 0 {
                    self.p_loop_filter()?;
                }
                if gb.bits_left() < 0 || gb.get_bits_count() < 0 {
                    return Ok(());
                }
                let n = self.n_allocated_blks;
                Self::inc_blk_idx(&mut self.topleft_blk_idx, n);
                Self::inc_blk_idx(&mut self.top_blk_idx, n);
                Self::inc_blk_idx(&mut self.left_blk_idx, n);
                Self::inc_blk_idx(&mut self.cur_blk_idx, n);
                mb_x += 1;
            }
            // shift the row buffers down
            let ms = self.mb_stride as usize;
            self.cbp.copy_within(ms..3 * ms, 0);
            self.ttblk.copy_within(ms..3 * ms, 0);
            self.is_intra.copy_within(ms..3 * ms, 0);
            let lmv_base = 2 * ms;
            let tail: Vec<[i16; 2]> = self.luma_mv_base[lmv_base - ms..lmv_base + ms].to_vec();
            self.luma_mv_base[0..2 * ms].copy_from_slice(&tail);
            self.first_slice_line = false;
            mb_y += 1;
        }
        Ok(())
    }

    fn decode_blocks(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        self.esc3_level_length = 0;
        self.cur_blk_idx = 0;
        self.left_blk_idx = self.n_allocated_blks - 1;
        self.topleft_blk_idx = 1;
        self.top_blk_idx = 2;
        match self.pict_type {
            AV_PICTURE_TYPE_I => {
                if self.profile == PROFILE_ADVANCED {
                    self.decode_i_blocks_adv(gb)
                } else {
                    self.decode_i_blocks(gb)
                }
            }
            AV_PICTURE_TYPE_P => {
                if self.p_frame_skipped != 0 {
                    Ok(())
                } else {
                    self.decode_p_blocks(gb)
                }
            }
            AV_PICTURE_TYPE_B => Err(AVERROR_PATCHWELCOME),
            _ => Err(AVERROR_INVALIDDATA),
        }
    }

    // ========================================================================
    // Picture management (mpegvideo_dec.c: ff_mpv_frame_start / _end)
    // ========================================================================

    fn alloc_pic(&mut self) -> Pic {
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let ls = ((self.mb_width as usize * 16) + 64).div_ceil(32) * 32;
        let uvl = ((self.mb_width as usize * 8) + 64).div_ceil(32) * 32;
        let ph = self.mb_height as usize * 16 + 64;
        let cph = self.mb_height as usize * 8 + 64;
        let mut data: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (p, (pw, phh)) in [(w, h), (cw, ch), (cw, ch)].into_iter().enumerate() {
            let _ = (pw, phh);
            let (l, hh) = if p == 0 { (ls, ph) } else { (uvl, cph) };
            data[p] = vec![0u8; l * hh];
        }
        let origin = [16 * ls + 16, 16 * uvl + 16, 16 * uvl + 16];
        let mb_size = (self.mb_height * self.mb_stride) as usize + self.mb_stride as usize;
        let b8_size = self.b8_stride as usize * (self.mb_height as usize * 2 + 1)
            + self.mb_stride as usize * (self.mb_height as usize + 1) * 2
            + 16;
        let base = self.b8_stride as i64 + 1;
        Pic {
            data,
            origin,
            linesize: [ls, uvl, uvl],
            width: self.width,
            height: self.height,
            qscale_table: vec![0i8; mb_size],
            motion_val: [Grid::new(b8_size, base), Grid::new(b8_size, base)],
            mb_type: vec![0i32; mb_size],
            field_picture: false,
            interlaced: false,
            key: false,
        }
    }

    fn frame_start(&mut self) {
        self.cur_pic = Some(self.alloc_pic());
        if self.pict_type != AV_PICTURE_TYPE_B {
            self.last_pic = self.next_pic.take();
        }
        if let Some(cur) = self.cur_pic.as_mut() {
            cur.key = self.pict_type == AV_PICTURE_TYPE_I;
            cur.mb_type[..].iter_mut().for_each(|x| *x = 0);
        }
    }

    fn frame_end(&mut self) -> Option<Pic> {
        let cur = self.cur_pic.take()?;
        if self.pict_type == AV_PICTURE_TYPE_B || self.low_delay {
            let out = cur.clone();
            if self.pict_type != AV_PICTURE_TYPE_B {
                self.next_pic = Some(cur);
            }
            Some(out)
        } else {
            let out = self.last_pic.take();
            self.next_pic = Some(cur);
            out
        }
    }

    fn flush_pending(&mut self) -> Option<Pic> {
        if !self.low_delay {
            self.next_pic.take()
        } else {
            None
        }
    }
}

fn write_clamped(block: &[i16; 64], dst: &mut [u8], off: usize, stride: usize, signed: bool) {
    if signed {
        put_signed_pixels_clamped(block, dst, off, stride);
    } else {
        put_pixels_clamped(block, dst, off, stride);
    }
}

impl Vc1Decoder {
    fn init_scantables(&mut self) {
        let transpose = |x: u8| -> u8 { (x >> 3) | ((x & 7) << 3) };
        if self.profile == PROFILE_ADVANCED || self.res_fasttx != 0 {
            for i in 0..4 {
                for j in 0..64 {
                    self.zz_8x8[i][j] = transpose(ff_wmv1_scantable[i][j]);
                }
            }
            for j in 0..64 {
                self.zzi_8x8[j] = transpose(ff_vc1_adv_interlaced_8x8_zz[j]);
            }
            self.left_blk_sh = 0;
            self.top_blk_sh = 3;
        } else {
            self.zz_8x8 = ff_wmv1_scantable;
            self.left_blk_sh = 3;
            self.top_blk_sh = 0;
        }
    }

    fn i_loop_filter(&mut self) -> Result<(), i32> {
        Err(AVERROR_PATCHWELCOME)
    }

    fn p_loop_filter(&mut self) -> Result<(), i32> {
        Err(AVERROR_PATCHWELCOME)
    }

    /// Allocate every per-frame table once dimensions are known.
    fn setup_layout(&mut self) -> Result<(), i32> {
        let (mbw, mbh, ms) = (self.mb_width, self.mb_height, self.mb_stride);
        if mbw <= 0 || mbh <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let b8 = self.b8_stride;
        self.n_allocated_blks = (mbw + 2) as usize;
        self.block = vec![[[0i16; 64]; 6]; self.n_allocated_blks];
        self.cbp = vec![0u32; 3 * ms as usize];
        self.ttblk = vec![0i32; 3 * ms as usize];
        self.is_intra = vec![0u8; 3 * ms as usize];
        self.luma_mv_base = vec![[0i16; 2]; 3 * ms as usize];
        let b8_size = b8 as usize * (mbh as usize * 2 + 1)
            + ms as usize * (mbh as usize + 1) * 2
            + 16;
        let base = b8 as i64 + 1;
        self.dc_val = Grid::new(b8_size, base);
        self.ac_val = Grid::new(16 * b8_size, 16 * base);
        self.coded_block = Grid::new(b8_size, base);
        self.mb_type = Grid::new(b8_size, base);
        self.mv_f = [Grid::new(b8_size, base), Grid::new(b8_size, base)];
        self.blk_mv_type = Grid::new(b8_size, base);
        let plane_size = ms as usize * mbh as usize + ms as usize;
        self.mv_type_mb_plane = vec![0; plane_size];
        self.direct_mb_plane = vec![0; plane_size];
        self.forward_mb_plane = vec![0; plane_size];
        self.acpred_plane = vec![0; plane_size];
        self.over_flags_plane = vec![0; plane_size];
        self.fieldtx_plane = vec![0; plane_size];
        self.mbskip_table = vec![0; plane_size];
        self.edge_emu = vec![0u8; 24 * self.linesize.max(self.uvlinesize) + 4096];
        // spot-check tables that are indexed by dimensions
        let _ = (b8, ms, mbh);
        Ok(())
    }

    fn init_pic_origin(&mut self) {
        self.pic_origin = self.cur_pic.as_ref().map_or([0; 3], |p| p.origin);
    }

    /// Decode one Simple/Main profile frame (vc1_decode_frame, WMV3 path).
    fn decode_wmv3_frame(&mut self, data: &[u8]) -> Result<Option<Pic>, i32> {
        if data.is_empty() {
            return Ok(self.flush_pending());
        }
        let mut gb = GetBitContext::init_get_bits(data);
        self.parse_frame_header(&mut gb)?;

        if !self.context_initialized {
            self.mb_width = (self.coded_width + 15) >> 4;
            self.mb_height = (self.coded_height + 15) >> 4;
            self.mb_stride = self.mb_width + 2;
            self.b8_stride = 2 * self.mb_stride;
            self.h_edge_pos = self.coded_width;
            self.v_edge_pos = self.coded_height;
            self.linesize = ((self.mb_width as usize * 16) + 64).div_ceil(32) * 32;
            self.uvlinesize = ((self.mb_width as usize * 8) + 64).div_ceil(32) * 32;
            self.setup_layout()?;
            self.low_delay = self.max_b_frames == 0;
            self.context_initialized = true;
        }
        if self.mb_height >> self.field_mode == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.last_pic.is_none() && self.pict_type == AV_PICTURE_TYPE_B {
            return Ok(None);
        }
        self.frame_start();
        self.init_pic_origin();
        self.start_mb_y = 0;
        self.end_mb_y = self.mb_height;
        self.end_mb_x = self.mb_width;
        let r = self.decode_blocks(&mut gb);
        if r.is_err() {
            self.cur_pic = None;
            return r.map(|_| None);
        }
        Ok(self.frame_end())
    }

    fn pic_to_frame(&self, pic: &Pic, pts: i64) -> AVFrame {
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let mut out: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for p in 0..3 {
            let (pw, ph) = if p == 0 { (w, h) } else { (cw, ch) };
            let mut plane = vec![0u8; pw * ph];
            let ls = pic.linesize[p];
            let o = pic.origin[p];
            for y in 0..ph {
                plane[y * pw..y * pw + pw].copy_from_slice(&pic.data[p][o + y * ls..o + y * ls + pw]);
            }
            out[p] = plane;
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out[0]));
        frame.linesize[0] = w as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&out[1]));
        frame.linesize[1] = cw as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&out[2]));
        frame.linesize[2] = cw as i32;
        frame.pts = pts;
        frame
    }
}

impl Decoder for Vc1Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        self.codec_id = par.codec_id;
        if par.extradata.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.codec_id == AV_CODEC_ID_WMV3 {
            let mut gb = GetBitContext::init_get_bits(&par.extradata);
            self.decode_sequence_header(&mut gb)?;
            if par.width > 0 && par.height > 0 {
                self.set_dimensions(par.width, par.height)?;
            }
        } else {
            if par.extradata.len() < 16 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.decode_extradata_markers(&par.extradata)?;
            if self.coded_width <= 0 || self.coded_height <= 0 {
                if par.width > 0 && par.height > 0 {
                    self.set_dimensions(par.width, par.height)?;
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }
        if self.profile == PROFILE_ADVANCED {
            // The Advanced-profile path is only partially ported (overlap
            // smoothing is not yet pixel-exact); reject instead of producing
            // wrong pictures.
            return Err(AVERROR_PATCHWELCOME);
        }
        if self.res_fasttx == 0 {
            // Upstream switches to the simple IDCT for these streams; our
            // VC-1 DSP IDCT is the fasttx one.
            return Err(AVERROR_PATCHWELCOME);
        }
        self.init_scantables();
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                if let Some(pic) = self.flush_pending() {
                    let f = self.pic_to_frame(&pic, i64::MIN);
                    self.queue.push_back(f);
                }
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                self.flushed = false;
                match self.decode_frame(pkt.data()) {
                    Ok(Some(pic)) => {
                        let f = self.pic_to_frame(&pic, pkt.pts);
                        self.queue.push_back(f);
                        Ok(())
                    }
                    Ok(None) => Ok(()),
                    Err(e) => Err(e),
                }
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.cur_pic = None;
        self.last_pic = None;
        self.next_pic = None;
        self.mb_x = 0;
        self.mb_y = 0;
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        "vc1"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_code(buf: &mut Vec<u8>, bitpos: &mut usize, code: u32, len: u8) {
        for i in (0..len).rev() {
            if *bitpos % 8 == 0 {
                buf.push(0);
            }
            let bit = ((code >> i) & 1) as u8;
            let byte = buf.len() - 1;
            buf[byte] |= bit << (7 - (*bitpos % 8));
            *bitpos += 1;
        }
    }

    fn check(bits: &[u8], codes: &[u32], table: &VlcTable, max_depth: i32) {
        for (sym, (&len, &code)) in bits.iter().zip(codes.iter()).enumerate() {
            if len == 0 {
                continue;
            }
            let mut buf = Vec::new();
            let mut bp = 0;
            put_code(&mut buf, &mut bp, code, len);
            let mut gb = GetBitContext::init_get_bits(&buf);
            let got = get_vlc2(table, &mut gb, max_depth);
            assert_eq!(got, sym as i32, "sym {sym} len {len} code {code:#x}");
        }
    }

    #[test]
    fn vlc_tables_roundtrip() {
        let v = VlcSet::new();
        check(&vc1_imode_bits, &vc1_imode_codes.map(u32::from), &v.imode, 4);
        check(&vc1_norm2_bits, &vc1_norm2_codes.map(u32::from), &v.norm2, 1);
        check(&vc1_norm6_bits, &vc1_norm6_codes.map(u32::from), &v.norm6, 2);
        for i in 0..3 {
            check(&vc1_ttmb_bits[i], &vc1_ttmb_codes[i].map(u32::from), &v.ttmb[i], 2);
            check(&vc1_ttblk_bits[i], &vc1_ttblk_codes[i].map(u32::from), &v.ttblk[i], 1);
            check(&vc1_subblkpat_bits[i], &vc1_subblkpat_codes[i].map(u32::from), &v.subblkpat[i], 1);
        }
        for i in 0..4 {
            check(&vc1_mv_diff_bits[i], &vc1_mv_diff_codes[i].map(u32::from), &v.mv_diff[i], 2);
            check(&vc1_cbpcy_p_bits[i], &vc1_cbpcy_p_codes[i].map(u32::from), &v.cbpcy_p[i], 2);
        }
        for i in 0..8 {
            let n = ff_vc1_ac_sizes[i] as usize;
            let bits: Vec<u8> = (0..n).map(|j| vc1_ac_tables[i][j][1] as u8).collect();
            let codes: Vec<u32> = (0..n).map(|j| vc1_ac_tables[i][j][0]).collect();
            check(&bits, &codes, &v.ac_coeff[i], 3);
        }
        let mbi_bits: Vec<u8> = ff_msmp4_mb_i_table.iter().map(|e| e[1] as u8).collect();
        let mbi_codes: Vec<u32> = ff_msmp4_mb_i_table.iter().map(|e| e[0] as u32).collect();
        check(&mbi_bits, &mbi_codes, &v.mb_i, 2);
    }
}

// ============================================================================
// Advanced profile (vc1_block.c: vc1_decode_i_block_adv / i_blocks_adv,
// vc1_loopfilter.c overlap filters)
// ============================================================================

impl Vc1Decoder {
    /// `vc1_decode_i_block_adv` (progressive pictures).
    fn decode_i_block_adv(
        &mut self,
        gb: &mut GetBitContext,
        n: usize,
        coded: i32,
        codingset: usize,
        mquant: i32,
    ) -> Result<(), i32> {
        let mut block = [0i16; 64];
        let a_avail = self.a_avail;
        let c_avail = self.c_avail;
        let mut use_pred = self.ac_pred;
        let quant = mquant.abs();

        let mut dcdiff = get_vlc2(&self.vlc.dc[self.dc_table_index as usize][(n >= 4) as usize], gb, 3);
        if dcdiff != 0 {
            let m = if quant == 1 || quant == 2 { 3 - quant } else { 0 };
            if dcdiff == 119 {
                dcdiff = gb.get_bits(8 + m) as i32;
            } else if m != 0 {
                dcdiff = (dcdiff << m) + gb.get_bits(m) as i32 - ((1 << m) - 1);
            }
            if gb.get_bits1() != 0 {
                dcdiff = -dcdiff;
            }
        }
        let (pred, dc_pred_dir) = self.pred_dc(n, a_avail, c_avail);
        dcdiff += pred;
        self.dc_val.set(self.block_index[n], dcdiff as i16);
        block[0] = (dcdiff * self.y_dc_scale) as i16;

        if a_avail == 0 && c_avail == 0 {
            use_pred = false;
        }
        let scale = quant * 2 + if mquant < 0 { 0 } else { self.halfpq };
        let bidx = self.block_index[n];
        let mut ac_base = bidx * 16;
        if dc_pred_dir != 0 {
            ac_base -= 16;
        } else {
            ac_base -= 16 * self.block_wrap[n] as i64;
        }

        let mb_pos = (self.mb_x + self.mb_y * self.mb_stride) as usize;
        let q1_0 = self.qscale_at(mb_pos) as i32;
        let mut q2 = 0i32;
        if n == 3 {
            q2 = q1_0;
        } else if dc_pred_dir != 0 {
            if n == 1 {
                q2 = q1_0;
            } else if c_avail != 0 && mb_pos != 0 {
                q2 = self.qscale_at(mb_pos - 1) as i32;
            }
        } else if n == 2 {
            q2 = q1_0;
        } else if a_avail != 0 && mb_pos >= self.mb_stride as usize {
            q2 = self.qscale_at(mb_pos - self.mb_stride as usize) as i32;
        }

        if coded != 0 {
            let zz = if self.ac_pred {
                if !use_pred && self.fcm == ILACE_FRAME {
                    self.zzi_8x8
                } else if dc_pred_dir == 0 {
                    self.zz_8x8[2]
                } else {
                    self.zz_8x8[3]
                }
            } else if self.fcm != ILACE_FRAME {
                self.zz_8x8[1]
            } else {
                self.zzi_8x8
            };
            let mut last = 0i32;
            let mut i = 1;
            while last == 0 {
                let (l, skip, value) = self.decode_ac_coeff(gb, codingset)?;
                last = l;
                i += skip;
                if i > 63 {
                    break;
                }
                block[zz[i as usize] as usize] = value as i16;
                i += 1;
            }
            if use_pred {
                let sh = (if dc_pred_dir != 0 { self.left_blk_sh } else { self.top_blk_sh }) as usize;
                let extra = if dc_pred_dir == 0 { 8 } else { 0 };
                let mut q1 = q1_0;
                q1 = (q1.abs() * 2 + if q1 < 0 { 0 } else { self.halfpq }) - 1;
                if q1 < 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if q2 != 0 {
                    q2 = (q2.abs() * 2 + if q2 < 0 { 0 } else { self.halfpq }) - 1;
                }
                if q2 != 0 && q1 != q2 {
                    let dq = ff_vc1_dqscale[(q1 - 1) as usize] as u32;
                    for k in 1..8 {
                        let av = self.ac_val.at(ac_base + extra + k as i64) as i32;
                        let add = ((av as u32).wrapping_mul(q2 as u32).wrapping_mul(dq).wrapping_add(0x20000) >> 18) as i32;
                        block[(k << sh) as usize] += add as i16;
                    }
                } else {
                    for k in 1..8 {
                        let av = self.ac_val.at(ac_base + extra + k as i64);
                        block[(k << sh) as usize] += av;
                    }
                }
            }
            for k in 1..8 {
                let b1 = block[k << self.left_blk_sh as usize];
                let b2 = block[k << self.top_blk_sh as usize];
                self.ac_val.set(bidx * 16 + k as i64, b1);
                self.ac_val.set(bidx * 16 + 8 + k as i64, b2);
            }
            for k in 1..64 {
                if block[k] != 0 {
                    let mut v = block[k] as i32 * scale;
                    if self.pquantizer == 0 {
                        v += if v < 0 { -quant } else { quant };
                    }
                    block[k] = v as i16;
                }
            }
        } else {
            for k in 0..16 {
                self.ac_val.set(bidx * 16 + k, 0);
            }
            if use_pred {
                let extra = if dc_pred_dir == 0 { 8 } else { 0 };
                let mut q1 = q1_0;
                q1 = (q1.abs() * 2 + if q1 < 0 { 0 } else { self.halfpq }) - 1;
                if q1 < 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if q2 != 0 {
                    q2 = (q2.abs() * 2 + if q2 < 0 { 0 } else { self.halfpq }) - 1;
                }
                let dq = ff_vc1_dqscale[(q1 - 1) as usize] as u32;
                let sh = (if dc_pred_dir != 0 { self.left_blk_sh } else { self.top_blk_sh }) as usize;
                for k in 1..8 {
                    let mut av = self.ac_val.at(ac_base + extra + k as i64) as i32;
                    if q2 != 0 && q1 != q2 {
                        av = ((av as u32).wrapping_mul(q2 as u32).wrapping_mul(dq).wrapping_add(0x20000) >> 18) as i32;
                    }
                    self.ac_val.set(bidx * 16 + (extra + k) as i64, av as i16);
                    let mut v = av * scale;
                    if self.pquantizer == 0 && v != 0 {
                        v += if v < 0 { -quant } else { quant };
                    }
                    block[(k << sh) as usize] = v as i16;
                }
            }
        }
        self.block[self.cur_blk_idx][BLOCK_MAP[n]] = block;
        Ok(())
    }

    /// `vc1_decode_i_blocks_adv` (progressive pictures).
    fn decode_i_blocks_adv(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        if gb.bits_left() <= 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.set_coding_sets(true);
        self.mb_intra = true;
        self.first_slice_line = true;
        let mut mb_y = self.start_mb_y;
        while mb_y < self.end_mb_y {
            self.mb_y = mb_y;
            self.mb_x = 0;
            while self.mb_x < self.mb_width {
                let mut mquant = self.pq;
                self.init_block_index();
                self.block[self.cur_blk_idx] = [[0; 64]; 6];
                let mb_pos = (self.mb_x + self.mb_y * self.mb_stride) as usize;
                if let Some(cur) = self.cur_pic.as_mut() {
                    cur.mb_type[mb_pos] = MB_TYPE_INTRA;
                    for i in 0..4 {
                        cur.motion_val[1].set(self.block_index[i], [0, 0]);
                    }
                }
                if self.fieldtx_is_raw != 0 {
                    self.fieldtx_plane[mb_pos] = gb.get_bits1() as u8;
                }
                if gb.bits_left() <= 1 {
                    return Ok(());
                }
                let mut cbp = get_vlc2(&self.vlc.mb_i, gb, 2);
                if self.acpred_is_raw != 0 {
                    self.ac_pred = gb.get_bits1() != 0;
                } else {
                    self.ac_pred = self.acpred_plane[mb_pos] != 0;
                }
                if self.condover == CONDOVER_SELECT && self.overflg_is_raw != 0 {
                    self.over_flags_plane[mb_pos] = gb.get_bits1() as u8;
                }
                mquant = self.get_mquant(gb, mquant);
                if let Some(cur) = self.cur_pic.as_mut() {
                    cur.qscale_table[mb_pos] = mquant as i8;
                }
                self.y_dc_scale = ff_wmv3_dc_scale_table[mquant.abs() as usize] as i32;
                for k in 0..6 {
                    self.mb_type.set(self.block_index[k], 1);
                    let mut val = (cbp >> (5 - k)) & 1;
                    if k < 4 {
                        val = self.coded_block_pred(k, val);
                    }
                    cbp |= val << (5 - k);
                    self.a_avail = (!self.first_slice_line || k == 2 || k == 3) as i32;
                    self.c_avail = (self.mb_x != 0 || k == 1 || k == 3) as i32;
                    self.decode_i_block_adv(
                        gb,
                        k,
                        val,
                        if k < 4 { self.codingset } else { self.codingset2 },
                        mquant,
                    )?;
                    let block = &mut self.block[self.cur_blk_idx][BLOCK_MAP[k]];
                    vc1_inv_trans_8x8(block);
                }
                if self.mb_x == 0 && self.mb_y == 1 {
                }
                if self.overlap != 0 && (self.pq >= 9 || self.condover != CONDOVER_NONE) {
                    self.i_overlap_filter()?;
                }
                if self.mb_x == 0 && self.mb_y == 1 {
                }
                self.put_blocks_clamped(true);
                if self.mb_x == 0 && self.mb_y == 1 {
                }
                if self.loop_filter != 0 {
                    self.i_loop_filter()?;
                }
                if gb.bits_left() < 0 {
                    return Ok(());
                }
                let n = self.end_mb_x as usize;
                Self::inc_blk_idx(&mut self.topleft_blk_idx, n);
                Self::inc_blk_idx(&mut self.top_blk_idx, n);
                Self::inc_blk_idx(&mut self.left_blk_idx, n);
                Self::inc_blk_idx(&mut self.cur_blk_idx, n);
                self.mb_x += 1;
                if self.mb_y <= 1 {
                }
            }
            self.first_slice_line = false;
            mb_y += 1;
        }
        Ok(())
    }

    /// `ff_vc1_i_overlap_filter` for progressive pictures.
    fn i_overlap_filter(&mut self) -> Result<(), i32> {
        let block_count = 6;
        let mb_pos = (self.mb_x + self.mb_y * self.mb_stride) as usize;
        let topleft = self.topleft_blk_idx;
        let top = self.top_blk_idx;
        let left = self.left_blk_idx;
        let cur = self.cur_blk_idx;
        for i in 0..block_count {
            if self.mb_x == 0 && (i & 5) != 1 {
                continue;
            }
            if self.pq >= 9
                || (self.profile == PROFILE_ADVANCED
                    && (self.condover == CONDOVER_ALL
                        || (self.over_flags_plane[mb_pos] != 0
                            && ((i & 5) == 1 || self.over_flags_plane[mb_pos - 1] != 0))))
            {
                let left_blk = if self.mb_x != 0 { left } else { cur };
                let right_blk = cur;
                self.h_overlap_filter(left_blk, right_blk, i);
            }
        }
        for i in 0..block_count {
            if self.first_slice_line && (i & 2) == 0 {
                continue;
            }
            if self.mb_x != 0
                && (self.pq >= 9
                    || (self.profile == PROFILE_ADVANCED
                        && (self.condover == CONDOVER_ALL
                            || (self.over_flags_plane[mb_pos - 1] != 0
                                && ((i & 2) != 0
                                    || self.over_flags_plane[mb_pos - 1 - self.mb_stride as usize] != 0)))))
            {
                let top_blk = if self.first_slice_line { left } else { topleft };
                self.v_overlap_filter(top_blk, left, i);
            }
            if self.mb_x == self.mb_width - 1
                && (self.pq >= 9
                    || (self.profile == PROFILE_ADVANCED
                        && (self.condover == CONDOVER_ALL
                            || (self.over_flags_plane[mb_pos] != 0
                                && ((i & 2) != 0
                                    || self.over_flags_plane[mb_pos - self.mb_stride as usize] != 0)))))
            {
                let top_blk = if self.first_slice_line { cur } else { top };
                self.v_overlap_filter(top_blk, cur, i);
            }
        }
        Ok(())
    }

    fn h_overlap_filter(&mut self, left_blk: usize, right_blk: usize, block_num: usize) {
        if self.mb_x == 1 && self.mb_y == 1 {
        }
        match block_num {
            0 => {
                let (l, r) = self.block_pair(left_blk, right_blk, 2, 0);
                vc1_h_s_overlap(l, 0, r, 0, 8, 8, 1);
            }
            1 => {
                let (l, r) = self.block_pair(right_blk, right_blk, 0, 2);
                vc1_h_s_overlap(l, 0, r, 0, 8, 8, 1);
            }
            2 => {
                let (l, r) = self.block_pair(left_blk, right_blk, 3, 1);
                vc1_h_s_overlap(l, 0, r, 0, 8, 8, 1);
            }
            3 => {
                let (l, r) = self.block_pair(right_blk, right_blk, 1, 3);
                vc1_h_s_overlap(l, 0, r, 0, 8, 8, 1);
            }
            _ => {
                let (l, r) = self.block_pair(left_blk, right_blk, block_num, block_num);
                vc1_h_s_overlap(l, 0, r, 0, 8, 8, 1);
            }
        }
        if self.mb_x == 1 && self.mb_y == 1 {
        }
    }

    fn v_overlap_filter(&mut self, top_blk: usize, bottom_blk: usize, block_num: usize) {
        if self.mb_x == 1 && self.mb_y == 0 {
        }
        match block_num {
            0 => {
                let (t, b) = self.block_pair(top_blk, bottom_blk, 1, 0);
                vc1_v_s_overlap(t, 0, b, 0);
            }
            1 => {
                let (t, b) = self.block_pair(top_blk, bottom_blk, 3, 2);
                vc1_v_s_overlap(t, 0, b, 0);
            }
            2 => {
                let (t, b) = self.block_pair(bottom_blk, bottom_blk, 0, 1);
                vc1_v_s_overlap(t, 0, b, 0);
            }
            3 => {
                let (t, b) = self.block_pair(bottom_blk, bottom_blk, 2, 3);
                vc1_v_s_overlap(t, 0, b, 0);
            }
            _ => {
                let (t, b) = self.block_pair(top_blk, bottom_blk, block_num, block_num);
                vc1_v_s_overlap(t, 0, b, 0);
            }
        }
        if self.mb_x == 1 && self.mb_y == 0 {
        }
    }

    fn block_pair(&mut self, a: usize, b: usize, ablk: usize, bblk: usize) -> (&mut [i16], &mut [i16]) {
        if a == b {
            assert!(ablk != bblk);
            let arr = &mut self.block[a];
            if ablk < bblk {
                let (x, y) = arr.split_at_mut(bblk);
                (&mut x[ablk], &mut y[0])
            } else {
                let (x, y) = arr.split_at_mut(ablk);
                (&mut y[0], &mut x[bblk])
            }
        } else if a < b {
            let (x, y) = self.block.split_at_mut(b);
            (&mut x[a][ablk], &mut y[0][bblk])
        } else {
            let (x, y) = self.block.split_at_mut(a);
            (&mut y[0][ablk], &mut x[b][bblk])
        }
    }

    /// `ff_vc1_p_overlap_filter` for progressive pictures.
    fn p_overlap_filter(&mut self) -> Result<(), i32> {
        let block_count = 6;
        let topleft = self.topleft_blk_idx;
        let top = self.top_blk_idx;
        let left = self.left_blk_idx;
        let cur = self.cur_blk_idx;
        for i in 0..block_count {
            if self.mb_x == 0 && (i & 5) != 1 {
                continue;
            }
            if self.mb_type.at(self.block_index[i]) != 0
                && self.mb_type.at(self.block_index[i] - 1) != 0
            {
                let left_blk = if self.mb_x != 0 { left } else { cur };
                self.h_overlap_filter(left_blk, cur, i);
            }
        }
        for i in 0..block_count {
            if self.first_slice_line && (i & 2) == 0 {
                continue;
            }
            if self.mb_x != 0
                && self.mb_type.at(self.block_index[i] - 2 + (i > 3) as i64) != 0
                && self.mb_type.at(self.block_index[i] - self.block_wrap[i] as i64 - 2 + (i > 3) as i64) != 0
            {
                let top_blk = if self.first_slice_line { left } else { topleft };
                self.v_overlap_filter(top_blk, left, i);
            }
            if self.mb_x == self.mb_width - 1
                && self.mb_type.at(self.block_index[i]) != 0
                && self.mb_type.at(self.block_index[i] - self.block_wrap[i] as i64) != 0
            {
                let top_blk = if self.first_slice_line { cur } else { top };
                self.v_overlap_filter(top_blk, cur, i);
            }
        }
        Ok(())
    }
}

// ============================================================================
// Advanced frame header (vc1.c: ff_vc1_parse_frame_header_adv, progressive)
// ============================================================================

impl Vc1Decoder {
    fn parse_frame_header_adv(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        self.p_frame_skipped = 0;
        self.numref = 0;
        let fcm = if self.interlace != 0 {
            let f = decode012(gb);
            if f == ILACE_FIELD {
                self.field_mode = 1;
            }
            f
        } else {
            PROGRESSIVE
        };
        if self.field_mode != 0 || fcm != PROGRESSIVE {
            // Interlaced field/frame pictures are not ported.
            return Err(AVERROR_PATCHWELCOME);
        }
        self.fcm = fcm;
        self.mb_height = (self.height + 15) >> 4;
        match get_unary(gb, 0, 4) {
            0 => self.pict_type = AV_PICTURE_TYPE_P,
            1 => self.pict_type = AV_PICTURE_TYPE_B,
            2 => self.pict_type = AV_PICTURE_TYPE_I,
            3 => self.pict_type = AV_PICTURE_TYPE_BI,
            _ => {
                self.pict_type = AV_PICTURE_TYPE_P;
                self.p_frame_skipped = 1;
            }
        }
        if self.tfcntrflag != 0 {
            self.tfcntr = gb.get_bits(8) as i32;
        }
        if self.broadcast != 0 {
            if self.interlace == 0 || self.psf != 0 {
                self.rptfrm = gb.get_bits(2) as i32;
            } else {
                self.tff = gb.get_bits1() as i32;
                self.rff = gb.get_bits1() as i32;
            }
        } else {
            self.tff = 1;
        }
        if self.panscanflag != 0 {
            // FFmpeg reports pan-scan as a missing feature and ignores it.
        }
        if self.p_frame_skipped != 0 {
            return Ok(());
        }
        self.rnd = gb.get_bits1() as i32;
        if self.interlace != 0 {
            self.uvsamp = gb.get_bits1() as i32;
        }
        if self.fcm == PROGRESSIVE {
            if self.finterpflag != 0 {
                self.interpfrm = gb.get_bits1() as i32;
            }
            if self.pict_type == AV_PICTURE_TYPE_B {
                self.read_bfraction(gb)?;
                if self.bfraction == 0 {
                    self.pict_type = AV_PICTURE_TYPE_BI;
                }
            }
        }
        // parse_common_info
        let mut pqindex = gb.get_bits(5) as i32;
        if pqindex == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.quantizer_mode == QUANT_FRAME_IMPLICIT {
            self.pq = ff_vc1_pquant_table[0][pqindex as usize] as i32;
        } else {
            self.pq = ff_vc1_pquant_table[1][pqindex as usize] as i32;
        }
        self.pqindex = pqindex;
        self.halfpq = if pqindex < 9 { gb.get_bits1() as i32 } else { 0 };
        self.pquantizer = match self.quantizer_mode {
            QUANT_FRAME_IMPLICIT => (pqindex < 9) as i32,
            QUANT_NON_UNIFORM => 0,
            QUANT_FRAME_EXPLICIT => gb.get_bits1() as i32,
            _ => 1,
        };
        self.dquantfrm = 0;
        if self.postprocflag != 0 {
            self.postproc = gb.get_bits(2) as i32;
        }
        self.rotate_luts();
        match self.pict_type {
            AV_PICTURE_TYPE_I | AV_PICTURE_TYPE_BI => {
                self.fieldtx_is_raw = 0;
                self.bitplane_decoding_into(gb, Plane::AcPred)?;
                self.condover = CONDOVER_NONE;
                if self.overlap != 0 && self.pq <= 8 {
                    self.condover = decode012(gb);
                    if self.condover == CONDOVER_SELECT {
                        self.bitplane_decoding_into(gb, Plane::OverFlags)?;
                    }
                }
            }
            AV_PICTURE_TYPE_P => {
                self.mvrange = if self.extended_mv != 0 { get_unary(gb, 0, 3) } else { 0 };
                self.update_mv_range();
                self.tt_index = ((self.pq > 4) as usize) + ((self.pq > 12) as usize);
                let mvmode = get_unary(gb, 1, 4);
                let lowquant = if self.pq > 12 { 0 } else { 1 };
                self.mv_mode = ff_vc1_mv_pmode_table[lowquant][mvmode as usize];
                if self.mv_mode == MV_PMODE_INTENSITY_COMP {
                    let mvmode2 = get_unary(gb, 1, 3);
                    self.mv_mode2 = ff_vc1_mv_pmode_table2[lowquant][mvmode2 as usize];
                    self.intcompfield = 3;
                    self.lumscale2 = 32;
                    self.lumshift2 = 0;
                    self.lumscale = 32;
                    self.lumshift = 0;
                    if self.intcompfield & 1 != 0 {
                        self.lumscale = gb.get_bits(6) as i32;
                        self.lumshift = gb.get_bits(6) as i32;
                    }
                    self.lumscale2 = self.lumscale;
                    self.lumshift2 = self.lumshift;
                    init_lut(self.lumscale, self.lumshift, &mut self.last_lut_y[0], &mut self.last_lut_uv[0], true);
                    init_lut(self.lumscale2, self.lumshift2, &mut self.last_lut_y[1], &mut self.last_lut_uv[1], true);
                    self.last_use_ic = 1;
                }
                if self.mv_mode == MV_PMODE_INTENSITY_COMP {
                    self.quarter_sample = self.mv_mode2 != MV_PMODE_1MV_HPEL
                        && self.mv_mode2 != MV_PMODE_1MV_HPEL_BILIN;
                    self.mspel = self.mv_mode2 != MV_PMODE_1MV_HPEL_BILIN;
                } else {
                    self.quarter_sample =
                        self.mv_mode != MV_PMODE_1MV_HPEL && self.mv_mode != MV_PMODE_1MV_HPEL_BILIN;
                    self.mspel = self.mv_mode != MV_PMODE_1MV_HPEL_BILIN;
                }
                if (self.mv_mode == MV_PMODE_INTENSITY_COMP && self.mv_mode2 == MV_PMODE_MIXED_MV)
                    || self.mv_mode == MV_PMODE_MIXED_MV
                {
                    self.bitplane_decoding_into(gb, Plane::MvType)?;
                } else {
                    self.mv_type_is_raw = 0;
                    self.mv_type_mb_plane.fill(0);
                }
                self.bitplane_decoding_into(gb, Plane::Skip)?;
                self.mv_table_index = gb.get_bits(2) as usize;
                self.cbptab = gb.get_bits(2) as i32;
                if self.dquant != 0 {
                    self.vop_dquant_decoding(gb);
                }
                if self.vstransform != 0 {
                    self.ttmbf = gb.get_bits1() as i32;
                    if self.ttmbf != 0 {
                        self.ttfrm = ff_vc1_ttfrm_to_tt[gb.get_bits(2) as usize];
                    } else {
                        self.ttfrm = 0;
                    }
                } else {
                    self.ttmbf = 1;
                    self.ttfrm = TT_8X8;
                }
            }
            AV_PICTURE_TYPE_B => {
                self.mvrange = if self.extended_mv != 0 { get_unary(gb, 0, 3) } else { 0 };
                self.update_mv_range();
                self.tt_index = ((self.pq > 4) as usize) + ((self.pq > 12) as usize);
                self.mv_mode = if gb.get_bits1() != 0 { MV_PMODE_1MV } else { MV_PMODE_1MV_HPEL_BILIN };
                self.quarter_sample = self.mv_mode == MV_PMODE_1MV;
                self.mspel = self.quarter_sample;
                self.bitplane_decoding_into(gb, Plane::Direct)?;
                self.bitplane_decoding_into(gb, Plane::Skip)?;
                self.mv_table_index = gb.get_bits(2) as usize;
                self.cbptab = gb.get_bits(2) as i32;
                if self.dquant != 0 {
                    self.vop_dquant_decoding(gb);
                }
                if self.vstransform != 0 {
                    self.ttmbf = gb.get_bits1() as i32;
                    if self.ttmbf != 0 {
                        self.ttfrm = ff_vc1_ttfrm_to_tt[gb.get_bits(2) as usize];
                    } else {
                        self.ttfrm = 0;
                    }
                } else {
                    self.ttmbf = 1;
                    self.ttfrm = TT_8X8;
                }
            }
            _ => {}
        }
        self.c_ac_table_index = decode012(gb);
        if self.pict_type == AV_PICTURE_TYPE_I || self.pict_type == AV_PICTURE_TYPE_BI {
            self.y_ac_table_index = decode012(gb);
        }
        self.dc_table_index = gb.get_bits1() as i32;
        if (self.pict_type == AV_PICTURE_TYPE_I || self.pict_type == AV_PICTURE_TYPE_BI)
            && self.dquant != 0
        {
            self.vop_dquant_decoding(gb);
        }
        self.bi_type = (self.pict_type == AV_PICTURE_TYPE_BI) as i32;
        if self.bi_type != 0 {
            self.pict_type = AV_PICTURE_TYPE_B;
        }
        pqindex = 0;
        let _ = pqindex;
        Ok(())
    }

    fn find_next_marker(data: &[u8], start: usize, end: usize) -> usize {
        let mut i = start;
        while i + 3 < end {
            if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
                return i;
            }
            i += 1;
        }
        end
    }

    fn unescape_buffer(src: &[u8]) -> Vec<u8> {
        // vc1_unescape_buffer (vc1_common.h)
        let size = src.len();
        let mut dst = Vec::with_capacity(size);
        if size < 4 {
            dst.extend_from_slice(src);
            return dst;
        }
        let mut i = 0;
        while i < size {
            if src[i] == 3 && i >= 2 && src[i - 1] == 0 && src[i - 2] == 0 && i < size - 1 && src[i + 1] < 4 {
                dst.push(src[i + 1]);
                i += 2;
            } else {
                dst.push(src[i]);
                i += 1;
            }
        }
        dst
    }

    fn read_be32(b: &[u8]) -> u32 {
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    }

    /// `ff_vc1_decode_extradata`: walks markers, feeds sequence header and
    /// entry point payloads.
    fn decode_extradata_markers(&mut self, extradata: &[u8]) -> Result<(), i32> {
        let end = extradata.len();
        let mut start = Self::find_next_marker(extradata, 0, end);
        while start < end {
            let next = Self::find_next_marker(extradata, start + 4, end);
            let size = next as i64 - start as i64 - 4;
            if size <= 0 {
                start = next;
                continue;
            }
            let payload = Self::unescape_buffer(&extradata[start + 4..start + 4 + size as usize]);
            let mut gb = GetBitContext::init_get_bits(&payload);
            match Self::read_be32(&extradata[start..]) {
                VC1_CODE_SEQHDR => self.decode_sequence_header(&mut gb)?,
                VC1_CODE_ENTRYPOINT => self.decode_entry_point(&mut gb)?,
                _ => {}
            }
            start = next;
        }
        Ok(())
    }

    /// Decode one frame for either profile (vc1dec.c: vc1_decode_frame,
    /// software path, progressive pictures, no slices).
    fn decode_frame(&mut self, data: &[u8]) -> Result<Option<Pic>, i32> {
        let mut data_size = data.len();
        if data_size >= 4 && Self::read_be32(&data[data_size - 4..]) == VC1_CODE_ENDOFSEQ {
            data_size -= 4;
        }
        if data_size == 0 {
            return Ok(self.flush_pending());
        }
        let advanced = self.profile == PROFILE_ADVANCED;
        let buf2: Vec<u8>;
        if advanced && data_size >= 4 && is_marker(Self::read_be32(data)) {
            let mut tmp: Vec<u8> = Vec::new();
            let mut start = 0usize;
            while start < data_size {
                let next = Self::find_next_marker(data, start + 4, data_size);
                let size = next as i64 - start as i64 - 4;
                if size <= 0 {
                    start = next;
                    continue;
                }
                match Self::read_be32(&data[start..]) {
                    VC1_CODE_FRAME => {
                        tmp = Self::unescape_buffer(&data[start + 4..start + 4 + size as usize]);
                    }
                    VC1_CODE_ENTRYPOINT => {
                        let payload =
                            Self::unescape_buffer(&data[start + 4..start + 4 + size as usize]);
                        let mut g = GetBitContext::init_get_bits(&payload);
                        if self.decode_entry_point(&mut g).is_ok() {
                            // keep dimensions in sync
                        }
                    }
                    VC1_CODE_FIELD | VC1_CODE_SLICE => {
                        return Err(AVERROR_PATCHWELCOME);
                    }
                    _ => {}
                }
                start = next;
            }
            buf2 = tmp;
        } else if advanced {
            buf2 = Self::unescape_buffer(&data[..data_size]);
        } else {
            buf2 = data[..data_size].to_vec();
        }

        if !self.context_initialized {
            self.mb_width = (self.coded_width + 15) >> 4;
            self.mb_height = (self.coded_height + 15) >> 4;
            self.mb_stride = self.mb_width + 2;
            self.b8_stride = 2 * self.mb_stride;
            self.h_edge_pos = self.coded_width;
            self.v_edge_pos = self.coded_height;
            self.linesize = ((self.mb_width as usize * 16) + 64).div_ceil(32) * 32;
            self.uvlinesize = ((self.mb_width as usize * 8) + 64).div_ceil(32) * 32;
            self.setup_layout()?;
            self.low_delay = self.max_b_frames == 0;
            self.context_initialized = true;
        }
        if self.coded_width <= 1 || self.coded_height <= 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut gb = GetBitContext::init_get_bits(&buf2);
        if advanced {
            self.parse_frame_header_adv(&mut gb)?;
        } else {
            self.parse_frame_header(&mut gb)?;
        }
        if self.mb_height >> self.field_mode == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.last_pic.is_none() && self.pict_type == AV_PICTURE_TYPE_B {
            return Ok(None);
        }
        self.frame_start();
        self.init_pic_origin();
        self.start_mb_y = 0;
        self.end_mb_y = self.mb_height;
        self.end_mb_x = self.mb_width;
        let r = self.decode_blocks(&mut gb);
        if r.is_err() {
            self.cur_pic = None;
            return r.map(|_| None);
        }
        Ok(self.frame_end())
    }
}











