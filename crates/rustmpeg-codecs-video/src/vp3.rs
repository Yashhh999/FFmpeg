//! Theora / On2 VP3 / VP4 decoder.
//!
//! Port of FFmpeg release/9.1:
//!   libavcodec/vp3.c     (frame decoding, superblocks/macroblocks/fragments,
//!                         motion vectors, DCT token unpacking, reverse DC
//!                         prediction, dequantization, slice rendering,
//!                         Theora headers/tables and Xiph extradata parsing,
//!                         VP4 extensions)
//!   libavcodec/vp3dsp.c  (8x8 IDCT put/add/dc-add, VP3 loop filters, 12-tap
//!                         loop filters, put_no_rnd_pixels_l2, bounding value
//!                         setup)
//!   libavcodec/vp3data.h / vp4data.h (static tables, see `vp3_tables.rs`)
//!   libavcodec/hpeldsp.c (put / put_no_rnd half-pel pixel ops, 8x8)
//!   libavcodec/videodsp_template.c (emulated_edge_mc)
//!   libavcodec/xiph.c    (avpriv_split_xiph_headers)
//!
//! Supported:
//! - Theora: identification / comment / setup headers from Xiph-laced
//!   extradata (`AVCodecParameters::extradata`) or as header packets fed to
//!   the frame decoder; 4:2:0 / 4:2:2 / 4:4:4; visible-area cropping; old
//!   (< 3.2.1) flipped-image bitstreams; `s->theora >= 0x030200` behaviour
//!   exactly as upstream.
//! - VP3 (versions 0 and 1) and VP4 (versions 2 and 3; raw VP4 packets use
//!   the `VP40` codec tag or `AV_CODEC_ID_VP4`; Theora streams whose version
//!   field is 2 use the VP4 coding path, as in FFmpeg).
//! - Single-threaded decode. The output matches FFmpeg's C reference code
//!   (frame threads only reorder work, never results).
//!
//! Oracle coverage (`tests/oracle_vp3.rs`, system FFmpeg 9.1): Theora
//! 4:2:0 / 4:2:2 / 4:4:4, cropped visible area smaller than the coded frame,
//! keyframes plus inter frames with motion, noise-heavy keyframes and multi
//! QP frames - every frame of every clip is pixel-exact (maxdiff 0), plus
//! header-packets-as-input and never-panic tests for malformed extradata and
//! packets.  FFmpeg's SIMD and C paths agree on these clips (`-cpuflags 0`
//! gives the same reference), so the fixtures are valid for the C-faithful
//! port.
//!
//! Deliberate limitations (all matching upstream defaults for clean
//! streams): no `draw_horiz_band` callback, no progress reporting, no
//! `AV_CODEC_FLAG_GRAY`, no `skip_loop_filter` / `skip_frame` options, no
//! mid-stream reconfiguration with multithreading (there is no threading).
//! The VP4 extension path is implemented but not covered by an oracle
//! fixture here.
//!
//! Data layout: the C code decodes into an FFmpeg-allocated frame whose
//! linesizes are allocator-defined (>= the pixel width).  This port decodes
//! into tightly packed planes (linesize == plane pixel width).  Every pixel
//! that the C decoder writes or filters depends only on pixels inside the
//! frame, so the reference output is identical; the per-fragment
//! `idct_permutation` becomes the plain transpose scan the C code uses when
//! the allocator returns a transparent IDCT (and any other permutation just
//! relabels the coefficient positions, which the same transpose scan
//! reproduces since the IDCT here is written in the transposed domain like
//! the VP3 reference IDCT).

use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_THEORA, AV_CODEC_ID_VP3, AV_CODEC_ID_VP4};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P};
use rustmpeg_util::{av_reduce, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::Arc;

#[path = "vp3_tables.rs"]
mod tables;
use tables::*;

// ============================================================================
// Constants
// ============================================================================

const FRAGMENT_PIXELS: i32 = 8;

const SB_NOT_CODED: u8 = 0;
const SB_PARTIALLY_CODED: u8 = 1;
const SB_FULLY_CODED: u8 = 2;

/// Maximum length of a single long bit run (superblock coding / block qps).
const MAXIMUM_LONG_BIT_RUN: i32 = 4129;

const MODE_INTER_NO_MV: u8 = 0;
const MODE_INTRA: u8 = 1;
const MODE_INTER_PLUS_MV: u8 = 2;
const MODE_INTER_LAST_MV: u8 = 3;
const MODE_INTER_PRIOR_LAST: u8 = 4;
const MODE_USING_GOLDEN: u8 = 5;
const MODE_GOLDEN_MV: u8 = 6;
const MODE_INTER_FOURMV: u8 = 7;
const CODING_MODE_COUNT: usize = 8;
/* special internal mode */
const MODE_COPY: u8 = 8;

const MODE_ALPHABET: [[u8; CODING_MODE_COUNT]; 6] = [
    /* scheme 1: Last motion vector dominates */
    [
        MODE_INTER_LAST_MV,
        MODE_INTER_PRIOR_LAST,
        MODE_INTER_PLUS_MV,
        MODE_INTER_NO_MV,
        MODE_INTRA,
        MODE_USING_GOLDEN,
        MODE_GOLDEN_MV,
        MODE_INTER_FOURMV,
    ],
    /* scheme 2 */
    [
        MODE_INTER_LAST_MV,
        MODE_INTER_PRIOR_LAST,
        MODE_INTER_NO_MV,
        MODE_INTER_PLUS_MV,
        MODE_INTRA,
        MODE_USING_GOLDEN,
        MODE_GOLDEN_MV,
        MODE_INTER_FOURMV,
    ],
    /* scheme 3 */
    [
        MODE_INTER_LAST_MV,
        MODE_INTER_PLUS_MV,
        MODE_INTER_PRIOR_LAST,
        MODE_INTER_NO_MV,
        MODE_INTRA,
        MODE_USING_GOLDEN,
        MODE_GOLDEN_MV,
        MODE_INTER_FOURMV,
    ],
    /* scheme 4 */
    [
        MODE_INTER_LAST_MV,
        MODE_INTER_PLUS_MV,
        MODE_INTER_NO_MV,
        MODE_INTER_PRIOR_LAST,
        MODE_INTRA,
        MODE_USING_GOLDEN,
        MODE_GOLDEN_MV,
        MODE_INTER_FOURMV,
    ],
    /* scheme 5: No motion vector dominates */
    [
        MODE_INTER_NO_MV,
        MODE_INTER_LAST_MV,
        MODE_INTER_PRIOR_LAST,
        MODE_INTER_PLUS_MV,
        MODE_INTRA,
        MODE_USING_GOLDEN,
        MODE_GOLDEN_MV,
        MODE_INTER_FOURMV,
    ],
    /* scheme 6 */
    [
        MODE_INTER_NO_MV,
        MODE_USING_GOLDEN,
        MODE_INTER_LAST_MV,
        MODE_INTER_PRIOR_LAST,
        MODE_INTER_PLUS_MV,
        MODE_INTRA,
        MODE_GOLDEN_MV,
        MODE_INTER_FOURMV,
    ],
];

const HILBERT_OFFSET: [[usize; 2]; 16] = [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
    [0, 2],
    [0, 3],
    [1, 3],
    [1, 2],
    [2, 2],
    [2, 3],
    [3, 3],
    [3, 2],
    [3, 1],
    [2, 1],
    [2, 0],
    [3, 0],
];

const VP4_DC_INTRA: u8 = 0;
const VP4_DC_INTER: u8 = 1;
const VP4_DC_GOLDEN: u8 = 2;
const NB_VP4_DC_TYPES: usize = 3;
const VP4_DC_UNDEFINED: u8 = 3;

const VP4_PRED_BLOCK_TYPE_MAP: [u8; 8] = [
    VP4_DC_INTER,  /* MODE_INTER_NO_MV */
    VP4_DC_INTRA,  /* MODE_INTRA */
    VP4_DC_INTER,  /* MODE_INTER_PLUS_MV */
    VP4_DC_INTER,  /* MODE_INTER_LAST_MV */
    VP4_DC_INTER,  /* MODE_INTER_PRIOR_LAST */
    VP4_DC_GOLDEN, /* MODE_USING_GOLDEN */
    VP4_DC_GOLDEN, /* MODE_GOLDEN_MV */
    VP4_DC_INTER,  /* MODE_INTER_FOURMV */
];

// ============================================================================
// Static (once-initialised) VLC tables
// ============================================================================

struct StaticVlcs {
    superblock_run_length_vlc: VlcTable,
    fragment_run_length_vlc: VlcTable,
    motion_vector_vlc: VlcTable,
    mode_code_vlc: VlcTable,
    vp4_mv_vlc_table: [[VlcTable; 7]; 2],
    block_pattern_vlc: [VlcTable; 2],
}

/// `ff_vlc_init_from_lengths` on a list of `(symbol, length)` pairs, where
/// symbols may be negative (e.g. the motion vector tables use `-31` offset).
fn vlc_from_sym_pairs(nb_bits: i32, pairs: &[(i32, u8)]) -> Result<VlcTable, i32> {
    let lens: Vec<i8> = pairs.iter().map(|&(_, l)| l as i8).collect();
    let syms: Vec<i32> = pairs.iter().map(|&(s, _)| s).collect();
    VlcTable::init_from_lengths(nb_bits, &lens, Some(&syms), 0)
}

/// `ff_vlc_init_from_lengths` on a list of `(symbol, length)` pairs.
fn vlc_from_pairs(nb_bits: i32, pairs: &[(u8, u8)]) -> Result<VlcTable, i32> {
    let lens: Vec<i8> = pairs.iter().map(|&(_, l)| l as i8).collect();
    let syms: Vec<i32> = pairs.iter().map(|&(s, _)| i32::from(s)).collect();
    VlcTable::init_from_lengths(nb_bits, &lens, Some(&syms), 0)
}

/// `VLC_INIT_STATIC_TABLE_FROM_LENGTHS(..., lens, 1, NULL, 0, 0, offset, 0)`:
/// symbols are the entry indices plus `offset`.
fn vlc_from_lens(nb_bits: i32, lens: &[u8], offset: i32) -> Result<VlcTable, i32> {
    let l: Vec<i8> = lens.iter().map(|&v| v as i8).collect();
    VlcTable::init_from_lengths(nb_bits, &l, None, offset)
}

/// `ff_vlc_init_tables`: explicit `codes[][2]` pairs `(code, length)` as in
/// `vp4_block_pattern_vlc` / `vp4_mv_vlc`.
fn vlc_from_codes(nb_bits: i32, pairs: &[(u8, u8)]) -> Result<VlcTable, i32> {
    let bits: Vec<u8> = pairs.iter().map(|&(_, l)| l).collect();
    let codes: Vec<u32> = pairs.iter().map(|&(c, _)| c as u32).collect();
    VlcTable::init_sparse(nb_bits, &bits, &codes, None)
}

fn init_static_vlcs() -> StaticVlcs {
    let superblock_run_length_vlc = vlc_from_lens(6, &SUPERBLOCK_RUN_LENGTH_VLC_LENS, 1)
        .expect("upstream static superblock_run_length_vlc must build");
    let fragment_run_length_vlc = vlc_from_lens(5, &FRAGMENT_RUN_LENGTH_VLC_LEN, 0)
        .expect("upstream static fragment_run_length_vlc must build");
    let mv_pairs: Vec<(i32, u8)> = MOTION_VECTOR_VLC_TABLE
        .iter()
        .map(|p| (p[0] as i32 - 31, p[1]))
        .collect();
    let motion_vector_vlc = vlc_from_sym_pairs(6, &mv_pairs).expect("static motion_vector_vlc");
    let mode_code_vlc =
        vlc_from_lens(4, &MODE_CODE_VLC_LEN, 0).expect("static mode_code_vlc must build");
    let empty_vlc = || VlcTable::empty(6).expect("empty vlc table");
    let mut vp4_mv_vlc_table = [
        [
            empty_vlc(),
            empty_vlc(),
            empty_vlc(),
            empty_vlc(),
            empty_vlc(),
            empty_vlc(),
            empty_vlc(),
        ],
        [
            empty_vlc(),
            empty_vlc(),
            empty_vlc(),
            empty_vlc(),
            empty_vlc(),
            empty_vlc(),
            empty_vlc(),
        ],
    ];
    for j in 0..2 {
        for i in 0..7 {
            let pairs: Vec<(i32, u8)> = VP4_MV_VLC[j][i]
                .iter()
                .map(|p| (p[0] as i32 - 31, p[1]))
                .collect();
            vp4_mv_vlc_table[j][i] = vlc_from_sym_pairs(6, &pairs).expect("static vp4 mv vlc");
        }
    }
    let mut block_pattern_vlc = [empty_vlc(), empty_vlc()];
    for j in 0..2 {
        let pairs: Vec<(u8, u8)> = VP4_BLOCK_PATTERN_VLC[j].iter().map(|p| (p[0], p[1])).collect();
        block_pattern_vlc[j] = vlc_from_codes(5, &pairs).expect("static block pattern vlc");
    }
    StaticVlcs {
        superblock_run_length_vlc,
        fragment_run_length_vlc,
        motion_vector_vlc,
        mode_code_vlc,
        vp4_mv_vlc_table,
        block_pattern_vlc,
    }
}

fn static_vlcs() -> &'static StaticVlcs {
    static ONCE: std::sync::OnceLock<StaticVlcs> = std::sync::OnceLock::new();
    ONCE.get_or_init(init_static_vlcs)
}

// ============================================================================
// Context state
// ============================================================================

#[derive(Clone, Copy, Default)]
struct Vp3Fragment {
    dc: i16,
    coding_method: u8,
    qpi: u8,
}

#[derive(Clone, Copy, Default)]
struct HuffEntry {
    len: u8,
    sym: u8,
}

#[derive(Default)]
struct HuffTable {
    entries: [HuffEntry; 32],
    nb_entries: usize,
}

#[derive(Clone, Copy)]
struct VP4Predictor {
    dc: i32,
    r#type: u8,
}

impl VP4Predictor {
    const fn reset() -> Self {
        Self {
            dc: 0,
            r#type: VP4_DC_UNDEFINED,
        }
    }
}

/// Decoded (or reference) frame: three tightly packed planes (linesize ==
/// plane pixel width).  `key` carries `AV_FRAME_FLAG_KEY` legality for the
/// frames used as references.
#[derive(Clone)]
struct RefFrame {
    data: [Vec<u8>; 4],
    width: usize,
    height: usize,
    /// Which output plane uses which internal slot: slot = PLANE_SLOT[plane].
    key: bool,
}

impl RefFrame {
    fn new(width: usize, height: usize, chroma_x: usize, chroma_y: usize) -> Self {
        let cw = width >> chroma_x;
        let ch = height >> chroma_y;
        Self {
            data: [
                vec![0u8; width * height],
                vec![0u8; cw * ch],
                vec![0u8; cw * ch],
                vec![0u8; cw * ch],
            ],
            width,
            height,
            key: false,
        }
    }
}

/// Maps (frame slot, plane) -> index in `RefFrame::data`.
///
/// Internally the decoded frame is stored exactly like FFmpeg's frame pool:
/// `data[plane]` with a line stride.  Our stride equals the plane width and
/// the negative (bottom-up) orientation is emulated by addressing rows in
/// reverse: row `r` of the bottom-up image lives at plane byte offset
/// `data_offset + r * stride` with `stride = -line_width`.  To keep all
/// index arithmetic in `usize` with signed strides, every plane lives in its
/// own `Vec<u8>` plus a logical base offset `base`: a signed byte offset `p`
/// relative to the frame pointer base is mapped through `signed_index`.
#[inline]
fn signed_index(base: usize, off: isize) -> usize {
    (base as isize + off) as usize
}

struct Vp3State {
    codec_id: i32,
    theora: i32,
    theora_tables: bool,
    theora_header: bool,
    version: i32,
    width: i32,
    height: i32,
    chroma_x_shift: i32,
    chroma_y_shift: i32,
    /// Pixel format (AV_PIX_FMT_*).
    pix_fmt: i32,
    /// Coded dimensions (frame size, multiple of 16) and visible dimensions
    /// (FFmpeg `avctx->coded_width/height` after ff_set_dimensions and
    /// `avctx->width/height` after cropping).
    coded_width: i32,
    coded_height: i32,
    /// `AVCodecContext.width/height` (visible size, or frame size when the
    /// decoder was opened without Theora identification header).
    visible_width: i32,
    visible_height: i32,
    /// Frame crop values as computed by FFmpeg (upper-left origin).
    keyframe: bool,
    golden_frame: Option<Arc<RefFrame>>,
    last_frame: Option<Arc<RefFrame>>,
    /// The frame currently being decoded (working buffers).
    current: RefFrame,
    /// `data_offset[i]`: byte offset of row 0 of the working image in the
    /// C code; when `!flipped_image` row 0 is the *bottom* row.
    data_offset: [usize; 3],
    /// Row stride used by the C decoder for the working frame: positive
    /// when `flipped_image` (top-down), negative otherwise.
    stride: [isize; 3],
    /// Base offset of each working plane's data pointer inside its buffer.
    plane_base: [usize; 3],
    idct_permutation: [usize; 64],
    idct_scantable: [usize; 64],
    block: [i16; 64],
    flipped_image: bool,
    last_slice_end: i32,
    skip_loop_filter: bool,
    qps: [i32; 3],
    nqps: i32,
    superblock_count: i32,
    y_superblock_width: i32,
    y_superblock_height: i32,
    y_superblock_count: i32,
    c_superblock_width: i32,
    c_superblock_height: i32,
    c_superblock_count: i32,
    u_superblock_start: i32,
    v_superblock_start: i32,
    superblock_coding: Vec<u8>,
    macroblock_count: i32,
    macroblock_width: i32,
    macroblock_height: i32,
    c_macroblock_count: i32,
    c_macroblock_width: i32,
    c_macroblock_height: i32,
    yuv_macroblock_count: i32,
    fragment_count: i32,
    fragment_width: [i32; 2],
    fragment_height: [i32; 2],
    all_fragments: Vec<Vp3Fragment>,
    fragment_start: [i32; 3],
    offset_x: usize,
    offset_y: usize,
    motion_val: [Vec<[i8; 2]>; 2],
    coded_dc_scale_factor: [[u16; 64]; 2],
    coded_ac_scale_factor: [u32; 64],
    base_matrix: [[u8; 64]; 384],
    qr_count: [[u8; 3]; 2],
    qr_size: [[[u8; 64]; 3]; 2],
    qr_base: [[[u16; 64]; 3]; 2],
    /// Token storage for one frame: 64 levels * fragment_count tokens.
    dct_tokens_base: Vec<i16>,
    dct_tokens: [[usize; 64]; 3],
    num_coded_frags: [[i32; 64]; 3],
    total_num_coded_frags: i32,
    /// `kf_coded_fragment_list` / `nkf_coded_fragment_list`: each entry is
    /// the full Y++U++V fragment index list; `coded_fragment_offsets` holds
    /// the C `coded_fragment_list[plane]` base pointers as offsets.
    coded_fragment_list: [Vec<i32>; 2],
    coded_fragment_offsets: [usize; 3],
    num_kf_coded_fragment: [i32; 3],
    coeff_vlc: Vec<Option<VlcTable>>,
    /// qmat[qpi][is_inter][plane][i]
    qmat: [[[[i16; 64]; 3]; 2]; 3],
    superblock_fragments: Vec<i32>,
    macroblock_coding: Vec<u8>,
    /// Scratch rows for edge-emulated motion compensation (9 rows of
    /// `stride + 32` bytes are addressed through `edge_emu_base`).
    edge_emu_buffer: Vec<u8>,
    edge_emu_base: usize,
    huffman_table: Vec<HuffTable>,
    filter_limit_values: [u8; 64],
    bounding_values_array: [i32; BOUNDING_VALUES_LEN],
    dc_pred_row: Vec<VP4Predictor>,
    /// Theora header fields exposed through `info()`.
    framerate: rustmpeg_util::AVRational,
    sample_aspect_ratio: rustmpeg_util::AVRational,
    color_primaries: i32,
    color_space: i32,
    color_trc: i32,
}

#[inline]
fn clip_uint8(v: i32) -> u8 {
    if (v as u32) < 256 {
        v as u8
    } else if v < 0 {
        0
    } else {
        255
    }
}

#[inline]
fn clip_i32(v: i32, min: i32, max: i32) -> i32 {
    v.clamp(min, max)
}

/// `RSHIFT(a, n)` rounded division/shift (avutil/common.h):
/// `a > 0 ? (a + (1<<n>>1)) >> n : (a + (1<<n>>1) - 1) >> n`.
#[inline]
fn rshift(a: i32, n: u32) -> i32 {
    let half = (1i32 << n) >> 1;
    if a > 0 {
        a.wrapping_add(half) >> n
    } else {
        a.wrapping_add(half).wrapping_sub(1) >> n
    }
}

/// `av_log2` of a positive u32 (`0` for 0).
fn log2_u32(v: u32) -> i32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros() as i32
    }
}

/// Base offset of the frame working buffers: the C decoder dereferences
/// pointers `data[plane] + data_offset[plane]` where `data[plane]` is the
/// start of the allocation.
const PLANE_BASE: usize = 0;

impl Vp3State {
    fn new(codec_id: i32) -> Self {
        Self {
            codec_id,
            theora: 0,
            theora_tables: false,
            theora_header: false,
            version: 1,
            width: 0,
            height: 0,
            chroma_x_shift: 1,
            chroma_y_shift: 1,
            pix_fmt: AV_PIX_FMT_YUV420P,
            coded_width: 0,
            coded_height: 0,
            visible_width: 0,
            visible_height: 0,
            keyframe: false,
            golden_frame: None,
            last_frame: None,
            current: RefFrame {
                data: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
                width: 0,
                height: 0,
                key: false,
            },
            data_offset: [0; 3],
            stride: [0; 3],
            plane_base: [PLANE_BASE; 3],
            idct_permutation: [0; 64],
            idct_scantable: [0; 64],
            block: [0; 64],
            flipped_image: false,
            last_slice_end: 0,
            skip_loop_filter: false,
            qps: [-1; 3],
            nqps: 0,
            superblock_count: 0,
            y_superblock_width: 0,
            y_superblock_height: 0,
            y_superblock_count: 0,
            c_superblock_width: 0,
            c_superblock_height: 0,
            c_superblock_count: 0,
            u_superblock_start: 0,
            v_superblock_start: 0,
            superblock_coding: Vec::new(),
            macroblock_count: 0,
            macroblock_width: 0,
            macroblock_height: 0,
            c_macroblock_count: 0,
            c_macroblock_width: 0,
            c_macroblock_height: 0,
            yuv_macroblock_count: 0,
            fragment_count: 0,
            fragment_width: [0; 2],
            fragment_height: [0; 2],
            all_fragments: Vec::new(),
            fragment_start: [0; 3],
            offset_x: 0,
            offset_y: 0,
            motion_val: [Vec::new(), Vec::new()],
            coded_dc_scale_factor: [[0; 64]; 2],
            coded_ac_scale_factor: [0; 64],
            base_matrix: [[0; 64]; 384],
            qr_count: [[0; 3]; 2],
            qr_size: [[[0; 64]; 3]; 2],
            qr_base: [[[0; 64]; 3]; 2],
            dct_tokens_base: Vec::new(),
            dct_tokens: [[0; 64]; 3],
            num_coded_frags: [[0; 64]; 3],
            total_num_coded_frags: 0,
            coded_fragment_list: Default::default(),
            coded_fragment_offsets: [0; 3],
            num_kf_coded_fragment: [-1; 3],
            coeff_vlc: Vec::new(),
            qmat: [[[[0; 64]; 3]; 2]; 3],
            superblock_fragments: Vec::new(),
            macroblock_coding: Vec::new(),
            edge_emu_buffer: Vec::new(),
            edge_emu_base: 0,
            huffman_table: (0..80).map(|_| HuffTable::default()).collect(),
            filter_limit_values: [0; 64],
            bounding_values_array: [0; BOUNDING_VALUES_LEN],
            dc_pred_row: Vec::new(),
            framerate: rustmpeg_util::AVRational::new(0, 1),
            sample_aspect_ratio: rustmpeg_util::AVRational::new(0, 1),
            color_primaries: 0,
            color_space: 0,
            color_trc: 0,
        }
    }

    fn has_tables(&self) -> bool {
        self.fragment_count > 0
            && self.all_fragments.len() == self.fragment_count as usize
            && self.superblock_fragments.len() == self.superblock_count as usize * 16
    }

    /// `free_tables`.
    fn free_tables(&mut self) {
        self.superblock_coding = Vec::new();
        self.all_fragments = Vec::new();
        self.coded_fragment_list = Default::default();
        self.coded_fragment_offsets = [0; 3];
        self.num_kf_coded_fragment = [-1; 3];
        self.dct_tokens_base = Vec::new();
        self.superblock_fragments = Vec::new();
        self.macroblock_coding = Vec::new();
        self.dc_pred_row = Vec::new();
        self.motion_val = [Vec::new(), Vec::new()];
    }

    /// `vp3_decode_flush`.
    fn decode_flush(&mut self) {
        self.golden_frame = None;
        self.last_frame = None;
    }

    /// `vp3_decode_end`: release per-frame tables and reference frames.
    fn decode_end(&mut self) {
        self.free_tables();
        self.edge_emu_buffer = Vec::new();
        self.theora_tables = false;
        self.decode_flush();
        self.coeff_vlc = Vec::new();
    }
}

// ============================================================================
// Block mapping / dequantizer / loop filter setup
// ============================================================================

impl Vp3State {
    /// `init_block_mapping`: superblocks <-> fragments mapping.
    fn init_block_mapping(&mut self) -> i32 {
        let mut j = 0usize;
        for plane in 0..3usize {
            let sb_width = if plane != 0 {
                self.c_superblock_width
            } else {
                self.y_superblock_width
            };
            let sb_height = if plane != 0 {
                self.c_superblock_height
            } else {
                self.y_superblock_height
            };
            let ci = usize::from(plane != 0);
            let frag_width = self.fragment_width[ci];
            let frag_height = self.fragment_height[ci];
            for sb_y in 0..sb_height {
                for sb_x in 0..sb_width {
                    for i in 0..16usize {
                        let x = 4 * sb_x + HILBERT_OFFSET[i][0] as i32;
                        let y = 4 * sb_y + HILBERT_OFFSET[i][1] as i32;
                        self.superblock_fragments[j] = if x < frag_width && y < frag_height {
                            self.fragment_start[plane] + y * frag_width + x
                        } else {
                            -1
                        };
                        j += 1;
                    }
                }
            }
        }
        0
    }

    fn init_dequantizer(&mut self, qpi: usize) {
        let qi = self.qps[qpi];
        let ac_scale_factor = self.coded_ac_scale_factor[qi.clamp(0, 63) as usize];
        for inter in 0..2usize {
            for plane in 0..3usize {
                let dc_scale_factor = self.coded_dc_scale_factor[usize::from(plane != 0)]
                    [qi.clamp(0, 63) as usize];
                let mut sum: i32 = 0;
                let mut qri: usize = 0;
                while qri < self.qr_count[inter][plane] as usize {
                    sum += self.qr_size[inter][plane][qri] as i32;
                    if qi <= sum {
                        break;
                    }
                    qri += 1;
                }
                // Well-formed streams end the loop at qri < qr_count.
                // Malformed ones (qri == qr_count, or beyond) are clamped
                // to the last entry so every array read stays in bounds.
                let qri_c = qri.min(63);
                let last = self.qr_count[inter][plane].saturating_sub(1) as usize;
                let qri_c = if qri_c > last { last } else { qri_c };
                let qr_size_qri = self.qr_size[inter][plane][qri_c] as i32;
                let qistart = sum - qr_size_qri;
                let bmi = (self.qr_base[inter][plane][qri_c] as usize).min(383);
                let bmj = (self.qr_base[inter][plane][(qri_c + 1).min(63)] as usize).min(383);
                let qr_size_qri = qr_size_qri.max(1);
                for i in 0..64usize {
                    let bm_i = self.base_matrix[bmi][i] as i32;
                    let bm_j = self.base_matrix[bmj][i] as i32;
                    let coeff = (2i32
                        .wrapping_mul(sum - qi)
                        .wrapping_mul(bm_i)
                        .wrapping_sub(2i32.wrapping_mul(qistart - qi).wrapping_mul(bm_j))
                        .wrapping_add(qr_size_qri))
                    .wrapping_div(2 * qr_size_qri);
                    let qmin = 8i32 << (inter + usize::from(i == 0));
                    let qscale = if i != 0 {
                        ac_scale_factor as i32
                    } else {
                        dc_scale_factor as i32
                    };
                    let qbias = (1 + inter as i32) * 3;
                    let v = if i == 0 || self.version < 2 {
                        clip_i32(qscale.wrapping_mul(coeff).wrapping_div(100).wrapping_mul(4), qmin, 4096)
                    } else {
                        qscale
                            .wrapping_mul(coeff - qbias)
                            .wrapping_div(100)
                            .wrapping_add(qbias)
                            .wrapping_mul(4)
                    };
                    // C stores into int16_t qmat: wrapping truncation.
                    self.qmat[qpi][inter][plane][self.idct_permutation[i]] = v as i16;
                }
                /* all DC coefficients use the same quant so as not to interfere
                 * with DC prediction */
                self.qmat[qpi][inter][plane][0] = self.qmat[0][inter][plane][0];
            }
        }
    }

    /// `init_loop_filter`.
    fn init_loop_filter(&mut self) {
        let limit = self.filter_limit_values[(self.qps[0] & 63) as usize];
        set_bounding_values(&mut self.bounding_values_array, limit);
    }
}

/// `ff_vp3dsp_set_bounding_values`.
fn set_bounding_values(bounding_values_array: &mut [i32; BOUNDING_VALUES_LEN], filter_limit: u8) {
    bounding_values_array.fill(0);
    let lim = i32::from(filter_limit & 0x7f);
    // bounding_values = bounding_values_array + 127 in C; the array here is
    // widened and based at BOUNDING_VALUES_OFFSET (see `bounding_value`).
    let base = BOUNDING_VALUES_OFFSET;
    let bv = |idx: i32, v: i32, arr: &mut [i32; BOUNDING_VALUES_LEN]| {
        let i = base as i32 + idx;
        if i >= 0 && (i as usize) < BOUNDING_VALUES_LEN {
            arr[i as usize] = v;
        }
    };
    for x in 0..lim {
        bv(-x, -x, bounding_values_array);
        bv(x, x, bounding_values_array);
    }
    let mut value = lim;
    let mut x = lim;
    while x < 128 && value != 0 {
        bv(x, value, bounding_values_array);
        bv(-x, -value, bounding_values_array);
        x += 1;
        value -= 1;
    }
    if value != 0 {
        bv(128, value, bounding_values_array);
    }
    // Scalar C path: filter_limit * 0x02020202 (the x86 asm variant differs
    // and is never selected by this port).
    let v = (lim as u32).wrapping_mul(0x0202_0202) as i32;
    bv(129, v, bounding_values_array);
    bv(130, v, bounding_values_array);
    bv(131, v, bounding_values_array);
    bv(132, v, bounding_values_array);
}

// ============================================================================
// 8x8 IDCT (vp3dsp.c idct(), type 1 = put, 2 = add)
// ============================================================================

const IDCT_ADJUST_BEFORE_SHIFT: i32 = 8;
const XC1S7: i32 = 64277;
const XC2S6: i32 = 60547;
const XC3S5: i32 = 54491;
const XC4S4: i32 = 46341;
const XC5S3: i32 = 36410;
const XC6S2: i32 = 25080;
const XC7S1: i32 = 12785;

/// `#define M(a, b) ((int)((SUINT)(a) * (b)) >> 16)`.
#[inline]
fn idct_mul(a: i32, b: i32) -> i32 {
    a.wrapping_mul(b) >> 16
}

/// Destination rectangle of the IDCT / pixel ops: `dst[base + row * stride + col]`
/// with a possibly negative stride.
#[inline]
fn at(base: usize, stride: isize, row: usize, col: usize) -> usize {
    signed_index(base, row as isize * stride + col as isize)
}

/// `idct(dst, stride, input, type)`: type == 1 put, else add.
fn vp3_idct(dst: &mut [u8], base: usize, stride: isize, ip: &mut [i16; 64], r#type: i32) {
    /* Inverse DCT on the rows now.  ip is addressed as ip[row * 8 + i]. */
    for i in 0..8usize {
        let g = |k: usize| ip[k * 8 + i] as i32;
        /* Check for non-zero values */
        if g(0) | g(1) | g(2) | g(3) | g(4) | g(5) | g(6) | g(7) != 0 {
            let a = idct_mul(XC1S7, g(1)) + idct_mul(XC7S1, g(7));
            let b = idct_mul(XC7S1, g(1)) - idct_mul(XC1S7, g(7));
            let c = idct_mul(XC3S5, g(3)) + idct_mul(XC5S3, g(5));
            let d = idct_mul(XC3S5, g(5)) - idct_mul(XC5S3, g(3));

            let ad = idct_mul(XC4S4, a - c);
            let bd = idct_mul(XC4S4, b - d);

            let cd = a + c;
            let dd = b + d;

            let e = idct_mul(XC4S4, g(0) + g(4));
            let f = idct_mul(XC4S4, g(0) - g(4));

            let gv = idct_mul(XC2S6, g(2)) + idct_mul(XC6S2, g(6));
            let h = idct_mul(XC6S2, g(2)) - idct_mul(XC2S6, g(6));

            let ed = e - gv;
            let gd = e + gv;

            let add = f + ad;
            let bdd = bd - h;

            let fd = f - ad;
            let hd = bd + h;

            /*  Final sequence of operations over-write original inputs. */
            // C stores into int16_t ip[]: implicit wrapping truncation.
            ip[i] = (gd + cd) as i16;
            ip[7 * 8 + i] = (gd - cd) as i16;

            ip[8 + i] = (add + hd) as i16;
            ip[2 * 8 + i] = (add - hd) as i16;

            ip[3 * 8 + i] = (ed + dd) as i16;
            ip[4 * 8 + i] = (ed - dd) as i16;

            ip[5 * 8 + i] = (fd + bdd) as i16;
            ip[6 * 8 + i] = (fd - bdd) as i16;
        }
    }

    for i in 0..8usize {
        let o = i * 8;
        let p = |k: usize| ip[o + k] as i32;
        /* Check for non-zero values (bitwise or faster than ||) */
        if p(1) | p(2) | p(3) | p(4) | p(5) | p(6) | p(7) != 0 {
            let a = idct_mul(XC1S7, p(1)) + idct_mul(XC7S1, p(7));
            let b = idct_mul(XC7S1, p(1)) - idct_mul(XC1S7, p(7));
            let c = idct_mul(XC3S5, p(3)) + idct_mul(XC5S3, p(5));
            let d = idct_mul(XC3S5, p(5)) - idct_mul(XC5S3, p(3));

            let ad = idct_mul(XC4S4, a - c);
            let bd = idct_mul(XC4S4, b - d);

            let cd = a + c;
            let dd = b + d;

            let mut e = idct_mul(XC4S4, p(0) + p(4)) + 8;
            let mut f = idct_mul(XC4S4, p(0) - p(4)) + 8;

            if r#type == 1 {
                e += 16 * 128;
                f += 16 * 128;
            }

            let gv = idct_mul(XC2S6, p(2)) + idct_mul(XC6S2, p(6));
            let h = idct_mul(XC6S2, p(2)) - idct_mul(XC2S6, p(6));

            let ed = e - gv;
            let gd = e + gv;

            let add = f + ad;
            let bdd = bd - h;

            let fd = f - ad;
            let hd = bd + h;

            /* Final sequence of operations over-write original inputs. */
            let vals = [
                (gd + cd) >> 4,
                (gd - cd) >> 4,
                (add + hd) >> 4,
                (add - hd) >> 4,
                (ed + dd) >> 4,
                (ed - dd) >> 4,
                (fd + bdd) >> 4,
                (fd - bdd) >> 4,
            ];
            let rows = [0usize, 7, 1, 2, 3, 4, 5, 6];
            for (r, &row) in rows.iter().enumerate() {
                let idx = at(base, stride, row, i);
                if r#type == 1 {
                    dst[idx] = clip_uint8(vals[r]);
                } else {
                    dst[idx] = clip_uint8(dst[idx] as i32 + vals[r]);
                }
            }
        } else if r#type == 1 {
            let v = clip_uint8(128 + ((XC4S4 * p(0) + (IDCT_ADJUST_BEFORE_SHIFT << 16)) >> 20));
            for row in 0..8 {
                let idx = at(base, stride, row, i);
                dst[idx] = v;
            }
        } else if p(0) != 0 {
            let v = (XC4S4 * p(0) + (IDCT_ADJUST_BEFORE_SHIFT << 16)) >> 20;
            for row in 0..8 {
                let idx = at(base, stride, row, i);
                dst[idx] = clip_uint8(dst[idx] as i32 + v);
            }
        }
    }
}

#[inline]
fn vp3_idct_put(dst: &mut [u8], base: usize, stride: isize, block: &mut [i16; 64]) {
    vp3_idct(dst, base, stride, block, 1);
    block.fill(0);
}

#[inline]
fn vp3_idct_add(dst: &mut [u8], base: usize, stride: isize, block: &mut [i16; 64]) {
    vp3_idct(dst, base, stride, block, 2);
    block.fill(0);
}

/// `vp3_idct_dc_add_c`.
fn vp3_idct_dc_add(dst: &mut [u8], base: usize, stride: isize, block: &mut [i16; 64]) {
    let dc = (block[0] as i32 + 15) >> 5;
    for row in 0..8usize {
        for col in 0..8usize {
            let idx = at(base, stride, row, col);
            dst[idx] = clip_uint8(dst[idx] as i32 + dc);
        }
    }
    block[0] = 0;
}


// ============================================================================
// Loop filters and half-pel pixel ops
// ============================================================================

/// The C `bounding_values` pointer is `bounding_values_array + 127`.  The
/// filter value `(filter_value + 4) >> 3` ranges over [-1024, 1024], so
/// `bounding_values` is indexed in [-1024, 1024] and the implementing array
/// must hold at least 1152 entries around the base pointer.  The array is
/// laid out with the base pointer at index `BOUNDING_VALUES_OFFSET`, i.e.
/// element `i` of the C pointer corresponds to `bounding_values_array[i + BOUNDING_VALUES_OFFSET]`.
const BOUNDING_VALUES_OFFSET: usize = 1024;
const BOUNDING_VALUES_LEN: usize = 1024 + 256 + 4;

/// `filter_value = bounding_values[(filter_value + 4) >> 3]` with the
/// index clamped into the zero-initialised prefix for out-of-range values
/// (untouched by `set_bounding_values`).  The array is zero-initialised so
/// values outside the populated range [offset-256, offset+132) read 0.
#[inline]
fn bounding_value(bv: &[i32; BOUNDING_VALUES_LEN], filter_value: i32) -> i32 {
    let idx = ((filter_value + 4) >> 3) + BOUNDING_VALUES_OFFSET as i32;
    if idx < 0 {
        0
    } else {
        bv.get(idx as usize).copied().unwrap_or(0)
    }
}

/// `vp3_v_loop_filter_c(first_pixel, stride, bounding_values, count)`:
/// `first_pixel` points at the first filtered pixel on the top row.
fn v_loop_filter(dst: &mut [u8], first_pixel: usize, stride: isize, bv: &[i32; BOUNDING_VALUES_LEN], count: usize) {
    let nstride = -stride;
    for c in 0..count {
        let p = signed_index(first_pixel, c as isize);
        let i_m2 = signed_index(p, 2 * nstride);
        let i_m1 = signed_index(p, nstride);
        let i_0 = p;
        let i_1 = signed_index(p, stride);
        let filter_value = (dst[i_m2] as i32 - dst[i_1] as i32)
            + (dst[i_0] as i32 - dst[i_m1] as i32) * 3;
        let fv = bounding_value(bv, filter_value);
        dst[i_m1] = clip_uint8(dst[i_m1] as i32 + fv);
        dst[i_0] = clip_uint8(dst[i_0] as i32 - fv);
    }
}

/// `vp3_h_loop_filter_c(first_pixel, stride, bounding_values, count)`.
fn h_loop_filter(dst: &mut [u8], first_pixel: usize, stride: isize, bv: &[i32; BOUNDING_VALUES_LEN], count: usize) {
    for c in 0..count {
        let p = signed_index(first_pixel, c as isize * stride);
        let filter_value = (dst[p - 2] as i32 - dst[p + 1] as i32)
            + (dst[p] as i32 - dst[p - 1] as i32) * 3;
        let fv = bounding_value(bv, filter_value);
        dst[p - 1] = clip_uint8(dst[p - 1] as i32 + fv);
        dst[p] = clip_uint8(dst[p] as i32 - fv);
    }
}

#[inline]
fn no_rnd_avg32(a: u32, b: u32) -> u32 {
    (a & b).wrapping_add(((a ^ b) & !0x0101_0101u32) >> 1)
}

#[inline]
fn load_u32(src: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]])
}

#[inline]
fn store_u32(dst: &mut [u8], pos: usize, v: u32) {
    dst[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
}

/// `put_pixels8_8_c`: copy an 8x8 block.
fn put_pixels8_8(
    dst: &mut [u8],
    dst_base: usize,
    dst_stride: isize,
    src: &[u8],
    src_base: usize,
    src_stride: isize,
) {
    for y in 0..8usize {
        let d = at(dst_base, dst_stride, y, 0);
        let s = at(src_base, src_stride, y, 0);
        dst[d..d + 8].copy_from_slice(&src[s..s + 8]);
    }
}

/// `put_no_rnd_pixels8_l2_8(block, src1, src2, dst_stride, src_stride1, src_stride2, h)`.
#[allow(clippy::too_many_arguments)]
fn put_no_rnd_pixels8_l2(
    dst: &mut [u8],
    dst_base: usize,
    dst_stride: isize,
    src1: &[u8],
    src1_base: usize,
    src_stride1: isize,
    src2: &[u8],
    src2_base: usize,
    src_stride2: isize,
    h: usize,
) {
    for i in 0..h {
        let d = at(dst_base, dst_stride, i, 0);
        for k in [0usize, 4usize] {
            let s1 = at(src1_base, src_stride1, i, k);
            let s2 = at(src2_base, src_stride2, i, k);
            let a = load_u32(src1, s1);
            let b = load_u32(src2, s2);
            store_u32(dst, d + k, no_rnd_avg32(a, b));
        }
    }
}

/// `put_no_rnd_pixels_l2` (vp3dsp.c): *dst = (*a + *b) >> 1 for 8xh.
/// `a`/`b` may point into different buffers.
#[allow(clippy::too_many_arguments)]
fn put_no_rnd_pixels_l2(
    dst: &mut [u8],
    dst_base: usize,
    dst_stride: isize,
    a: &[u8],
    a_base: usize,
    b: &[u8],
    b_base: usize,
    stride: isize,
    h: usize,
) {
    for i in 0..h {
        let d = at(dst_base, dst_stride, i, 0);
        for k in [0usize, 4usize] {
            let va = load_u32(a, at(a_base, stride, i, k));
            let vb = load_u32(b, at(b_base, stride, i, k));
            store_u32(dst, d + k, no_rnd_avg32(va, vb));
        }
    }
}

/// `hdsp.put_no_rnd_pixels_tab[1][idx]` for 8x8 blocks.
fn put_no_rnd_pixels8(
    idx: usize,
    dst: &mut [u8],
    dst_base: usize,
    stride: isize,
    src: &[u8],
    src_base: usize,
) {
    match idx {
        0 => put_pixels8_8(dst, dst_base, stride, src, src_base, stride),
        1 => put_no_rnd_pixels8_l2(
            dst, dst_base, stride, src, src_base, stride, src, src_base + 1, stride, 8,
        ),
        2 => {
            let s2 = signed_index(src_base, stride);
            put_no_rnd_pixels8_l2(dst, dst_base, stride, src, src_base, stride, src, s2, stride, 8)
        }
        _ => unreachable!(),
    }
}

/// `emulated_edge_mc(buf[..], src + src_ptr, stride, stride, 9, 9, src_x,
/// src_y, plane_width, plane_height)` where `src` is one plane of a
/// reference frame addressed through the fake 1-D layout.
///
/// The C function takes a pointer into the reference frame, a signed
/// `src_linesize` and clamps the source rectangle into the image.  Here the
/// source is passed as a slice plus a signed start offset `src_ptr`
/// relative to the plane origin; edge rows are replicated.
#[allow(clippy::too_many_arguments)]
fn emulated_edge_mc_9x9(
    buf: &mut [u8],
    buf_base: usize,
    buf_linesize: isize,
    src: &[u8],
    src_linesize: isize,
    mut src_ptr: isize,
    mut src_x: i32,
    mut src_y: i32,
    w: i32,
    h: i32,
) {
    const BLOCK_W: i32 = 9;
    const BLOCK_H: i32 = 9;
    if w <= 0 || h <= 0 {
        for y in 0..9usize {
            let b = signed_index(buf_base, y as isize * buf_linesize);
            for x in 0..9 {
                buf[b + x] = 0;
            }
        }
        return;
    }

    if src_y >= h {
        src_ptr -= src_y as isize * src_linesize;
        src_ptr += (h - 1) as isize * src_linesize;
        src_y = h - 1;
    } else if src_y <= -BLOCK_H {
        src_ptr -= src_y as isize * src_linesize;
        src_ptr += (1 - BLOCK_H) as isize * src_linesize;
        src_y = 1 - BLOCK_H;
    }
    if src_x >= w {
        let delta = (1 + src_x - w) as isize;
        src_ptr -= delta;
        src_x = w - 1;
    } else if src_x <= -BLOCK_W {
        src_ptr += (1 - BLOCK_W - src_x) as isize;
        src_x = 1 - BLOCK_W;
    }

    let start_y = 0.max(-src_y) as usize;
    let start_x = 0.max(-src_x) as usize;
    let end_y = BLOCK_H.min(h - src_y) as usize;
    let end_x = BLOCK_W.min(w - src_x) as usize;

    let row_w = end_x - start_x;
    let mut src_pos = src_ptr + start_y as isize * src_linesize + start_x as isize;
    let mut buf_off = start_x as isize;
    let copy_row = |src: &[u8], src_pos: isize, buf: &mut [u8], buf_pos: usize, w: usize| {
        for x in 0..w {
            buf[buf_pos + x] = src[(src_pos + x as isize) as usize];
        }
    };

    let mut y = 0usize;
    // top
    while y < start_y {
        let bp = signed_index(buf_base, buf_off);
        copy_row(src, src_pos, buf, bp, row_w);
        buf_off += buf_linesize;
        y += 1;
    }
    // copy existing part
    while y < end_y {
        let bp = signed_index(buf_base, buf_off);
        copy_row(src, src_pos, buf, bp, row_w);
        src_pos += src_linesize;
        buf_off += buf_linesize;
        y += 1;
    }
    // bottom
    src_pos -= src_linesize;
    while y < BLOCK_H as usize {
        let bp = signed_index(buf_base, buf_off);
        copy_row(src, src_pos, buf, bp, row_w);
        buf_off += buf_linesize;
        y += 1;
    }

    buf_off -= BLOCK_H as isize * buf_linesize + start_x as isize;
    for _ in 0..BLOCK_H {
        let row = signed_index(buf_base, buf_off);
        // left
        for x in 0..start_x {
            buf[row + x] = buf[row + start_x];
        }
        // right
        for x in end_x..BLOCK_W as usize {
            buf[row + x] = buf[row + end_x - 1];
        }
        buf_off += buf_linesize;
    }
}

// ============================================================================
// Bitstream-level unpackers
// ============================================================================

impl Vp3State {
    fn unpack_superblocks(&mut self, gb: &mut GetBitContext, vlcs: &StaticVlcs) -> i32 {
        let superblock_starts = [0i32, self.u_superblock_start, self.v_superblock_start];
        let mut bit: u8 = 0;
        let mut current_superblock: i32;
        let mut current_run: i32 = 0;
        let mut num_partial_superblocks: i32 = 0;

        if self.keyframe {
            self.superblock_coding[..self.superblock_count as usize].fill(SB_FULLY_CODED);
        } else {
            /* unpack the list of partially-coded superblocks */
            bit = (gb.get_bits1() as u8) ^ 1;
            current_run = 0;

            current_superblock = 0;
            while current_superblock < self.superblock_count && gb.bits_left() > 0 {
                if self.theora != 0 && current_run == MAXIMUM_LONG_BIT_RUN {
                    bit = gb.get_bits1() as u8;
                } else {
                    bit ^= 1;
                }

                current_run = vlcs.superblock_run_length_vlc.get_vlc2(gb, 2);
                if current_run == 34 {
                    current_run += gb.get_bits(12) as i32;
                }

                if current_run < 0 || current_run > self.superblock_count - current_superblock {
                    return -1;
                }

                for k in 0..current_run as usize {
                    self.superblock_coding[current_superblock as usize + k] = bit;
                }

                current_superblock += current_run;
                if bit != 0 {
                    num_partial_superblocks += current_run;
                }
            }

            /* unpack the list of fully coded superblocks if any of the blocks were
             * not marked as partially coded in the previous step */
            if num_partial_superblocks < self.superblock_count {
                let mut superblocks_decoded = 0i32;

                current_superblock = 0;
                bit = (gb.get_bits1() as u8) ^ 1;
                current_run = 0;

                while superblocks_decoded
                    < self.superblock_count - num_partial_superblocks
                    && gb.bits_left() > 0
                {
                    if self.theora != 0 && current_run == MAXIMUM_LONG_BIT_RUN {
                        bit = gb.get_bits1() as u8;
                    } else {
                        bit ^= 1;
                    }

                    current_run = vlcs.superblock_run_length_vlc.get_vlc2(gb, 2);
                    if current_run == 34 {
                        current_run += gb.get_bits(12) as i32;
                    }
                    if current_run < 0 {
                        return -1;
                    }

                    let mut j = 0;
                    while j < current_run {
                        if current_superblock >= self.superblock_count {
                            return -1;
                        }

                        /* skip any superblocks already marked as partially coded */
                        if self.superblock_coding[current_superblock as usize] == SB_NOT_CODED {
                            self.superblock_coding[current_superblock as usize] = 2 * bit;
                            j += 1;
                        }
                        current_superblock += 1;
                    }
                    superblocks_decoded += current_run;
                }
            }

            /* if there were partial blocks, initialize bitstream for
             * unpacking fragment codings */
            if num_partial_superblocks != 0 {
                current_run = 0;
                bit = gb.get_bits1() as u8;
                /* toggle the bit because as soon as the first run length is
                 * fetched the bit will be toggled again */
                bit ^= 1;
            }
        }

        /* figure out which fragments are coded; iterate through each
         * superblock (all planes) */
        self.total_num_coded_frags = 0;
        self.macroblock_coding[..self.macroblock_count as usize].fill(MODE_COPY);

        // C: coded_fragment_list[0] = keyframe ? kf_... : nkf_...
        let list_sel = usize::from(!self.keyframe);
        let mut plane_offset = 0usize;

        for plane in 0..3usize {
            let sb_start = superblock_starts[plane] as usize;
            let sb_end = sb_start
                + if plane != 0 {
                    self.c_superblock_count
                } else {
                    self.y_superblock_count
                } as usize;
            let mut num_coded_frags = 0i32;

            if self.keyframe {
                if self.num_kf_coded_fragment[plane] == -1 {
                    for i in sb_start..sb_end {
                        /* iterate through all 16 fragments in a superblock */
                        for j in 0..16usize {
                            /* if the fragment is in bounds, check its coding status */
                            let current_fragment = self.superblock_fragments[i * 16 + j];
                            if current_fragment != -1 {
                                self.coded_fragment_list[list_sel].push(current_fragment);
                                num_coded_frags += 1;
                            }
                        }
                    }
                    self.num_kf_coded_fragment[plane] = num_coded_frags;
                } else {
                    num_coded_frags = self.num_kf_coded_fragment[plane];
                }
            } else {
                let mut i = sb_start;
                while i < sb_end && gb.bits_left() > 0 {
                    if gb.bits_left() < (self.num_coded_frags[0][0] >> 2) {
                        return AVERROR_INVALIDDATA;
                    }
                    /* iterate through all 16 fragments in a superblock */
                    for j in 0..16usize {
                        /* if the fragment is in bounds, check its coding status */
                        let current_fragment = self.superblock_fragments[i * 16 + j];
                        if current_fragment != -1 {
                            let mut coded = self.superblock_coding[i];

                            if coded == SB_PARTIALLY_CODED {
                                /* fragment may or may not be coded; this is the case
                                 * that cares about the fragment coding runs */
                                // C: `if (current_run-- == 0) { bit ^= 1;
                                // current_run = get_vlc2(...); } coded = bit;`
                                if current_run <= 0 {
                                    bit ^= 1;
                                    current_run = vlcs.fragment_run_length_vlc.get_vlc2(gb, 2);
                                } else {
                                    current_run -= 1;
                                }
                                coded = bit;
                            }

                            if coded != 0 {
                                /* default mode; actual mode will be decoded in
                                 * the next phase */
                                self.all_fragments[current_fragment as usize].coding_method =
                                    MODE_INTER_NO_MV;
                                self.coded_fragment_list[list_sel].push(current_fragment);
                                num_coded_frags += 1;
                            } else {
                                /* not coded; copy this fragment from the prior frame */
                                self.all_fragments[current_fragment as usize].coding_method =
                                    MODE_COPY;
                            }
                        }
                    }
                    i += 1;
                }
            }
            if plane == 0 {
                self.num_coded_frags[0][0] = num_coded_frags;
            }
            self.total_num_coded_frags += num_coded_frags;
            for i in 0..64 {
                self.num_coded_frags[plane][i] = num_coded_frags;
            }
            // C: coded_fragment_list[plane + 1] = coded_fragment_list[plane]
            //    + num_coded_frags
            self.coded_fragment_offsets[plane] = plane_offset;
            plane_offset += num_coded_frags.max(0) as usize;
        }
        0
    }
}

fn vp4_get_mb_count(s: &Vp3State, gb: &mut GetBitContext) -> i32 {
    let mut v = 1i32;
    let bits;
    loop {
        let b = gb.show_bits(9) as i32;
        if b == 0x1ff {
            gb.skip_bits(9);
            v += 256;
            if v > s.yuv_macroblock_count {
                return v;
            }
        } else {
            bits = b;
            break;
        }
    }
    let thresh = |n: i32| 0x200 - (0x80 >> n);
    let body = |gb: &mut GetBitContext, n: i32| -> i32 {
        gb.skip_bits(2 + n);
        (1 << n) + gb.get_bits(n) as i32
    };
    if bits < 0x100 {
        gb.skip_bits(1);
    } else if bits < thresh(0) {
        gb.skip_bits(2);
        v += 1;
    } else if bits < thresh(1) {
        v += body(gb, 1);
    } else if bits < thresh(2) {
        v += body(gb, 2);
    } else if bits < thresh(3) {
        v += body(gb, 3);
    } else if bits < thresh(4) {
        v += body(gb, 4);
    } else if bits < thresh(5) {
        v += body(gb, 5);
    } else if bits < thresh(6) {
        v += body(gb, 6);
    } else {
        v += body(gb, 7);
    }
    v
}

fn vp4_get_block_pattern(gb: &mut GetBitContext, next_table: &mut usize, vlcs: &StaticVlcs) -> i32 {
    let v = vlcs.block_pattern_vlc[*next_table].get_vlc2(gb, 1);
    *next_table = if (0..VP4_BLOCK_PATTERN_TABLE_SELECTOR.len() as i32).contains(&v) {
        VP4_BLOCK_PATTERN_TABLE_SELECTOR[v as usize] as usize
    } else {
        0
    };
    v + 1
}

impl Vp3State {
    fn vp4_unpack_macroblocks(&mut self, gb: &mut GetBitContext, vlcs: &StaticVlcs) -> i32 {
        self.macroblock_coding[..self.macroblock_count as usize].fill(MODE_COPY);

        if self.keyframe {
            return 0;
        }

        let mut has_partial: i32 = 0;
        let mut bit = gb.get_bits1() as i32;
        let mut i = 0i32;
        while i < self.yuv_macroblock_count {
            if gb.bits_left() <= 0 {
                return AVERROR_INVALIDDATA;
            }
            let current_run = vp4_get_mb_count(self, gb);
            if current_run <= 0 || current_run > self.yuv_macroblock_count - i {
                return -1;
            }
            for k in 0..current_run as usize {
                self.superblock_coding[i as usize + k] = (2 * bit) as u8;
            }
            i += current_run;
            bit ^= 1;
            has_partial |= bit;
        }

        if has_partial != 0 {
            if gb.bits_left() <= 0 {
                return AVERROR_INVALIDDATA;
            }
            bit = gb.get_bits1() as i32;
            let mut current_run = vp4_get_mb_count(self, gb);
            for i in 0..self.yuv_macroblock_count as usize {
                if self.superblock_coding[i] == 0 {
                    if current_run == 0 {
                        bit ^= 1;
                        current_run = vp4_get_mb_count(self, gb);
                    }
                    self.superblock_coding[i] = bit as u8;
                    current_run -= 1;
                }
            }
            if current_run != 0 {
                return -1;
            }
        }

        let mut next_block_pattern_table = 0usize;
        let mut i_sb = 0usize;
        for plane in 0..3usize {
            let sb_width = if plane != 0 {
                self.c_superblock_width
            } else {
                self.y_superblock_width
            };
            let sb_height = if plane != 0 {
                self.c_superblock_height
            } else {
                self.y_superblock_height
            };
            let mb_width = if plane != 0 {
                self.c_macroblock_width
            } else {
                self.macroblock_width
            };
            let mb_height = if plane != 0 {
                self.c_macroblock_height
            } else {
                self.macroblock_height
            };
            let ci = usize::from(plane != 0);
            let fragment_width = self.fragment_width[ci];
            let fragment_height = self.fragment_height[ci];

            for sb_y in 0..sb_height {
                for sb_x in 0..sb_width {
                    for j in 0..4i32 {
                        let mb_x = 2 * sb_x + (j >> 1);
                        let mb_y = (2 * sb_y + (j >> 1)) ^ (j & 1);

                        if mb_x >= mb_width || mb_y >= mb_height {
                            continue;
                        }

                        let mb_coded = self.superblock_coding[i_sb];
                        i_sb += 1;

                        let pattern = if mb_coded == SB_FULLY_CODED {
                            0xF
                        } else if mb_coded == SB_PARTIALLY_CODED {
                            vp4_get_block_pattern(gb, &mut next_block_pattern_table, vlcs)
                        } else {
                            0
                        };

                        for k in 0..4i32 {
                            let bx = 2 * mb_x + (k & 1);
                            let by = 2 * mb_y + (k >> 1);
                            if bx >= fragment_width || by >= fragment_height {
                                continue;
                            }
                            let fragment = self.fragment_start[plane] + by * fragment_width + bx;
                            let coded = pattern & (8 >> k);
                            /* MODE_INTER_NO_MV is the default for coded fragments.
                               the actual method is decoded in the next phase. */
                            self.all_fragments[fragment as usize].coding_method =
                                if coded != 0 { MODE_INTER_NO_MV } else { MODE_COPY };
                        }
                    }
                }
            }
        }
        0
    }
}

impl Vp3State {
    fn unpack_modes(&mut self, gb: &mut GetBitContext, vlcs: &StaticVlcs) -> i32 {
        if self.keyframe {
            for i in 0..self.fragment_count as usize {
                self.all_fragments[i].coding_method = MODE_INTRA;
            }
        } else {
            /* fetch the mode coding scheme for this frame */
            let scheme = gb.get_bits(3) as i32;

            /* is it a custom coding scheme? */
            let mut custom_mode_alphabet = [MODE_INTER_NO_MV; CODING_MODE_COUNT];
            let alphabet: &[u8; CODING_MODE_COUNT] = if scheme == 0 {
                for i in 0..8usize {
                    custom_mode_alphabet[(gb.get_bits(3) & 7) as usize] = i as u8;
                }
                &custom_mode_alphabet
            } else {
                &MODE_ALPHABET[(scheme - 1).min(5) as usize]
            };

            let fw0 = self.fragment_width[0];
            let fw1i = self.fragment_width[1];
            let fs1 = self.fragment_start[1];
            let fs2 = self.fragment_start[2];
            /* iterate through all of the macroblocks that contain 1 or more
             * coded fragments */
            for sb_y in 0..self.y_superblock_height {
                for sb_x in 0..self.y_superblock_width {
                    if gb.bits_left() <= 0 {
                        return -1;
                    }

                    for j in 0..4i32 {
                        let mb_x = 2 * sb_x + (j >> 1);
                        let mb_y = 2 * sb_y + (((j >> 1) + j) & 1);
                        let current_macroblock = (mb_y * self.macroblock_width + mb_x) as usize;

                        if mb_x >= self.macroblock_width || mb_y >= self.macroblock_height {
                            continue;
                        }

                        /* coding modes are only stored if the macroblock has
                         * at least one luma block coded, otherwise it must be
                         * INTER_NO_MV */
                        let mut k = 0;
                        while k < 4 {
                            let bx = 2 * mb_x + (k & 1);
                            let by = 2 * mb_y + (k >> 1);
                            let current_fragment = (by * fw0 + bx) as usize;
                            if self.all_fragments[current_fragment].coding_method != MODE_COPY {
                                break;
                            }
                            k += 1;
                        }
                        if k == 4 {
                            self.macroblock_coding[current_macroblock] = MODE_INTER_NO_MV;
                            continue;
                        }

                        /* mode 7 means get 3 bits for each coding mode */
                        let coding_mode = if scheme == 7 {
                            (gb.get_bits(3) & 7) as u8
                        } else {
                            let sym = vlcs.mode_code_vlc.get_vlc2(gb, 2);
                            if !(0..CODING_MODE_COUNT as i32).contains(&sym) {
                                return -1;
                            }
                            alphabet[sym as usize]
                        };

                        self.macroblock_coding[current_macroblock] = coding_mode;
                        for k in 0..4i32 {
                            let bx = 2 * mb_x + (k & 1);
                            let by = 2 * mb_y + (k >> 1);
                            let fidx = (by * fw0 + bx) as usize;
                            if self.all_fragments[fidx].coding_method != MODE_COPY {
                                self.all_fragments[fidx].coding_method = coding_mode;
                            }
                        }

                        /* SET_CHROMA_MODES: frag points into the luma array;
                         * the C offsets frag by fragment_start[1|2]. */
                        if self.chroma_y_shift != 0 {
                            let frag = (mb_y * fw1i + mb_x) as usize;
                            let f1 = frag + fs1 as usize;
                            if self.all_fragments[f1].coding_method != MODE_COPY {
                                self.all_fragments[f1].coding_method = coding_mode;
                            }
                            let f2 = frag + fs2 as usize;
                            if self.all_fragments[f2].coding_method != MODE_COPY {
                                self.all_fragments[f2].coding_method = coding_mode;
                            }
                        } else if self.chroma_x_shift != 0 {
                            let mut frag = (2 * mb_y * fw1i + mb_x) as usize;
                            for _ in 0..2usize {
                                let f1 = frag + fs1 as usize;
                                if self.all_fragments[f1].coding_method != MODE_COPY {
                                    self.all_fragments[f1].coding_method = coding_mode;
                                }
                                let f2 = frag + fs2 as usize;
                                if self.all_fragments[f2].coding_method != MODE_COPY {
                                    self.all_fragments[f2].coding_method = coding_mode;
                                }
                                frag += fw1i as usize;
                            }
                        } else {
                            for k in 0..4i32 {
                                let bx = 2 * mb_x + (k & 1);
                                let by = 2 * mb_y + (k >> 1);
                                let frag = (by * fw1i + bx) as usize;
                                let f1 = frag + fs1 as usize;
                                if self.all_fragments[f1].coding_method != MODE_COPY {
                                    self.all_fragments[f1].coding_method = coding_mode;
                                }
                                let f2 = frag + fs2 as usize;
                                if self.all_fragments[f2].coding_method != MODE_COPY {
                                    self.all_fragments[f2].coding_method = coding_mode;
                                }
                            }
                        }
                    }
                }
            }
        }
        0
    }
}

fn vp4_get_mv(gb: &mut GetBitContext, axis: usize, last_motion: i32, vlcs: &StaticVlcs) -> i32 {
    let abs = last_motion.unsigned_abs().min(31) as usize;
    let sel = VP4_MV_TABLE_SELECTOR[abs] as usize;
    let v = vlcs.vp4_mv_vlc_table[axis][sel].get_vlc2(gb, 2);
    if last_motion < 0 {
        -v
    } else {
        v
    }
}

impl Vp3State {
    fn unpack_vectors(&mut self, gb: &mut GetBitContext, vlcs: &StaticVlcs) -> i32 {
        if self.keyframe {
            return 0;
        }
        let mut motion_x = [0i32; 4];
        let mut motion_y = [0i32; 4];
        let mut last_motion_x = 0i32;
        let mut last_motion_y = 0i32;
        let mut prior_last_motion_x = 0i32;
        let mut prior_last_motion_y = 0i32;
        let mut last_gold_motion_x = 0i32;
        let mut last_gold_motion_y = 0i32;

        /* coding mode 0 is the VLC scheme; 1 is the fixed code scheme; 2 is VP4 code scheme */
        let coding_mode = if self.version < 2 {
            gb.get_bits1() as i32
        } else {
            2
        };

        let fw0 = self.fragment_width[0];
        let fw1 = self.fragment_width[1];
        let y_count = self.fragment_width[0] as usize * self.fragment_height[0] as usize;
        let c_count = self.fragment_width[1] as usize * self.fragment_height[1] as usize;
        let mut motion_val0 = std::mem::take(&mut self.motion_val[0]);
        let mut motion_val1 = std::mem::take(&mut self.motion_val[1]);

        let mut failed = false;
        'outer: for sb_y in 0..self.y_superblock_height {
            for sb_x in 0..self.y_superblock_width {
                if gb.bits_left() <= 0 {
                    failed = true;
                    break 'outer;
                }

                for j in 0..4i32 {
                    let mb_x = 2 * sb_x + (j >> 1);
                    let mb_y = 2 * sb_y + (((j >> 1) + j) & 1);
                    let current_macroblock = (mb_y * self.macroblock_width + mb_x) as usize;

                    if mb_x >= self.macroblock_width
                        || mb_y >= self.macroblock_height
                        || self.macroblock_coding[current_macroblock] == MODE_COPY
                    {
                        continue;
                    }

                    let mc = self.macroblock_coding[current_macroblock];
                    match mc {
                        MODE_GOLDEN_MV | MODE_INTER_PLUS_MV => {
                            if mc == MODE_GOLDEN_MV && coding_mode == 2 {
                                /* VP4 */
                                last_gold_motion_x =
                                    vp4_get_mv(gb, 0, last_gold_motion_x, vlcs);
                                last_gold_motion_y =
                                    vp4_get_mv(gb, 1, last_gold_motion_y, vlcs);
                                motion_x[0] = last_gold_motion_x;
                                motion_y[0] = last_gold_motion_y;
                            } else {
                                /* all 6 fragments use the same motion vector */
                                if coding_mode == 0 {
                                    motion_x[0] = vlcs.motion_vector_vlc.get_vlc2(gb, 2);
                                    motion_y[0] = vlcs.motion_vector_vlc.get_vlc2(gb, 2);
                                } else if coding_mode == 1 {
                                    motion_x[0] =
                                        FIXED_MOTION_VECTOR_TABLE[(gb.get_bits(6) & 63) as usize]
                                            as i32;
                                    motion_y[0] =
                                        FIXED_MOTION_VECTOR_TABLE[(gb.get_bits(6) & 63) as usize]
                                            as i32;
                                } else {
                                    /* VP4 */
                                    motion_x[0] = vp4_get_mv(gb, 0, last_motion_x, vlcs);
                                    motion_y[0] = vp4_get_mv(gb, 1, last_motion_y, vlcs);
                                }

                                /* vector maintenance, only on MODE_INTER_PLUS_MV */
                                if mc == MODE_INTER_PLUS_MV {
                                    prior_last_motion_x = last_motion_x;
                                    prior_last_motion_y = last_motion_y;
                                    last_motion_x = motion_x[0];
                                    last_motion_y = motion_y[0];
                                }
                            }
                        }
                        MODE_INTER_FOURMV => {
                            /* vector maintenance */
                            prior_last_motion_x = last_motion_x;
                            prior_last_motion_y = last_motion_y;

                            /* fetch 4 vectors from the bitstream, one for each
                             * Y fragment, then average for the C fragment vectors */
                            for k in 0..4usize {
                                let bx = 2 * mb_x + ((k as i32) & 1);
                                let by = 2 * mb_y + ((k as i32) >> 1);
                                let current_fragment = (by * fw0 + bx) as usize;
                                if current_fragment < y_count
                                    && self.all_fragments[current_fragment].coding_method
                                        != MODE_COPY
                                {
                                    if coding_mode == 0 {
                                        motion_x[k] = vlcs.motion_vector_vlc.get_vlc2(gb, 2);
                                        motion_y[k] = vlcs.motion_vector_vlc.get_vlc2(gb, 2);
                                    } else if coding_mode == 1 {
                                        motion_x[k] = FIXED_MOTION_VECTOR_TABLE
                                            [(gb.get_bits(6) & 63) as usize]
                                            as i32;
                                        motion_y[k] = FIXED_MOTION_VECTOR_TABLE
                                            [(gb.get_bits(6) & 63) as usize]
                                            as i32;
                                    } else {
                                        /* VP4 */
                                        motion_x[k] =
                                            vp4_get_mv(gb, 0, prior_last_motion_x, vlcs);
                                        motion_y[k] =
                                            vp4_get_mv(gb, 1, prior_last_motion_y, vlcs);
                                    }
                                    last_motion_x = motion_x[k];
                                    last_motion_y = motion_y[k];
                                } else {
                                    motion_x[k] = 0;
                                    motion_y[k] = 0;
                                }
                            }
                        }
                        MODE_INTER_LAST_MV => {
                            /* all 6 fragments use the last motion vector */
                            motion_x[0] = last_motion_x;
                            motion_y[0] = last_motion_y;
                            /* no vector maintenance */
                        }
                        MODE_INTER_PRIOR_LAST => {
                            /* all 6 fragments use the motion vector prior to the
                             * last motion vector */
                            motion_x[0] = prior_last_motion_x;
                            motion_y[0] = prior_last_motion_y;

                            /* vector maintenance */
                            prior_last_motion_x = last_motion_x;
                            prior_last_motion_y = last_motion_y;
                            last_motion_x = motion_x[0];
                            last_motion_y = motion_y[0];
                        }
                        _ => {
                            /* covers intra, inter without MV, golden without MV */
                            motion_x[0] = 0;
                            motion_y[0] = 0;
                            /* no vector maintenance */
                        }
                    }

                    /* assign the motion vectors to the correct fragments */
                    for k in 0..4usize {
                        let bx = 2 * mb_x + ((k as i32) & 1);
                        let by = 2 * mb_y + ((k as i32) >> 1);
                        let current_fragment = (by * fw0 + bx) as usize;
                        if current_fragment >= y_count {
                            failed = true;
                            break 'outer;
                        }
                        if mc == MODE_INTER_FOURMV {
                            motion_val0[current_fragment] = [motion_x[k] as i8, motion_y[k] as i8];
                        } else {
                            motion_val0[current_fragment] = [motion_x[0] as i8, motion_y[0] as i8];
                        }
                    }

                    if self.chroma_y_shift != 0 {
                        if mc == MODE_INTER_FOURMV {
                            motion_x[0] = rshift(
                                motion_x[0] + motion_x[1] + motion_x[2] + motion_x[3],
                                2,
                            );
                            motion_y[0] = rshift(
                                motion_y[0] + motion_y[1] + motion_y[2] + motion_y[3],
                                2,
                            );
                        }
                        if self.version <= 2 {
                            motion_x[0] = (motion_x[0] >> 1) | (motion_x[0] & 1);
                            motion_y[0] = (motion_y[0] >> 1) | (motion_y[0] & 1);
                        }
                        let frag = (mb_y * self.fragment_width[1] + mb_x) as usize;
                        if frag < c_count {
                            motion_val1[frag] = [motion_x[0] as i8, motion_y[0] as i8];
                        }
                    } else if self.chroma_x_shift != 0 {
                        if mc == MODE_INTER_FOURMV {
                            motion_x[0] = rshift(motion_x[0] + motion_x[1], 1);
                            motion_y[0] = rshift(motion_y[0] + motion_y[1], 1);
                            motion_x[1] = rshift(motion_x[2] + motion_x[3], 1);
                            motion_y[1] = rshift(motion_y[2] + motion_y[3], 1);
                        } else {
                            motion_x[1] = motion_x[0];
                            motion_y[1] = motion_y[0];
                        }
                        if self.version <= 2 {
                            motion_x[0] = (motion_x[0] >> 1) | (motion_x[0] & 1);
                            motion_x[1] = (motion_x[1] >> 1) | (motion_x[1] & 1);
                        }
                        let mut frag = (2 * mb_y * self.fragment_width[1] + mb_x) as usize;
                        for k in 0..2usize {
                            if frag < c_count {
                                motion_val1[frag] = [motion_x[k] as i8, motion_y[k] as i8];
                            }
                            frag += fw1 as usize;
                        }
                    } else {
                        for k in 0..4usize {
                            let bx = 2 * mb_x + ((k as i32) & 1);
                            let by = 2 * mb_y + ((k as i32) >> 1);
                            let frag = (by * fw1 + bx) as usize;
                            if frag >= c_count {
                                continue;
                            }
                            if mc == MODE_INTER_FOURMV {
                                motion_val1[frag] = [motion_x[k] as i8, motion_y[k] as i8];
                            } else {
                                motion_val1[frag] = [motion_x[0] as i8, motion_y[0] as i8];
                            }
                        }
                    }
                }
            }
        }
        self.motion_val[0] = motion_val0;
        self.motion_val[1] = motion_val1;
        if failed {
            -1
        } else {
            0
        }
    }

    fn unpack_block_qpis(&mut self, gb: &mut GetBitContext, vlcs: &StaticVlcs) -> i32 {
        let mut num_blocks = self.total_num_coded_frags;

        for qpi in 0..(self.nqps - 1).max(0) {
            if num_blocks <= 0 {
                break;
            }
            let mut i = 0usize;
            let mut blocks_decoded = 0i32;
            let mut num_blocks_at_qpi = 0i32;
            let mut bit = (gb.get_bits1() as i32) ^ 1;
            let mut run_length: i32 = 0;

            loop {
                if run_length == MAXIMUM_LONG_BIT_RUN {
                    bit = gb.get_bits1() as i32;
                } else {
                    bit ^= 1;
                }

                run_length = vlcs.superblock_run_length_vlc.get_vlc2(gb, 2);
                if run_length == 34 {
                    run_length += gb.get_bits(12) as i32;
                }
                if run_length < 0 {
                    return -1;
                }
                blocks_decoded += run_length;

                if bit == 0 {
                    num_blocks_at_qpi += run_length;
                }

                let mut j = 0;
                // C: coded_fragment_list[0][i] - the selected (keyframe or
                // not) list, indexed across all three planes.
                let list_sel = usize::from(!self.keyframe);
                while j < run_length {
                    if i as i32 >= self.total_num_coded_frags {
                        return -1;
                    }
                    let frag = match self.coded_fragment_list[list_sel].get(i) {
                        Some(&f) => f as usize,
                        None => return -1,
                    };
                    if self.all_fragments[frag].qpi as i32 == qpi {
                        self.all_fragments[frag].qpi += bit as u8;
                        j += 1;
                    }
                    i += 1;
                }

                if !(blocks_decoded < num_blocks && gb.bits_left() > 0) {
                    break;
                }
            }

            num_blocks -= num_blocks_at_qpi;
        }
        0
    }
}

const EOB_RUN_TABLE: [(u8, u8); 7] = [(1, 0), (2, 0), (3, 0), (4, 2), (8, 3), (16, 4), (0, 12)];

#[inline]
fn get_eob_run(gb: &mut GetBitContext, token: i32) -> i32 {
    let (base, bits) = EOB_RUN_TABLE[token.clamp(0, 6) as usize];
    let mut v = base as i32;
    if bits != 0 {
        v += gb.get_bits(bits as i32) as i32;
    }
    v
}

fn coeff_table(token: usize) -> &'static [i16] {
    match token {
        7 | 8 => &COEFF_TABLE_TOKEN_7_8,
        9 => &COEFF_TABLE_TOKEN_9,
        10 => &COEFF_TABLE_TOKEN_10,
        11 => &COEFF_TABLE_TOKEN_11,
        12 => &COEFF_TABLE_TOKEN_12,
        13 => &COEFF_TABLE_TOKEN_13,
        14 => &COEFF_TABLE_TOKEN_14,
        15 => &COEFF_TABLE_TOKEN_15,
        16 => &COEFF_TABLE_TOKEN_16,
        17 => &COEFF_TABLE_TOKEN_17,
        18 => &COEFF_TABLE_TOKEN_18,
        19 => &COEFF_TABLE_TOKEN_19,
        20 => &COEFF_TABLE_TOKEN_20,
        21 => &COEFF_TABLE_TOKEN_21,
        22 => &COEFF_TABLE_TOKEN_22,
        23..=29 => &COEFF_TABLE_TOKEN_23_24_25_26_27_28_29,
        30 | 31 => &COEFF_TABLE_TOKEN_30_31,
        _ => &COEFF_TABLE_TOKEN_7_8,
    }
}

#[inline]
fn get_coeff(gb: &mut GetBitContext, token: i32, coeff: &mut i16) -> i32 {
    let t = token as usize;
    let mut bits_to_get = COEFF_GET_BITS[t] as i32;
    if bits_to_get != 0 {
        bits_to_get = gb.get_bits(bits_to_get) as i32;
    }
    let tab = coeff_table(t);
    *coeff = tab
        .get(bits_to_get as usize)
        .copied()
        .unwrap_or_else(|| tab[tab.len() - 1]);

    let mut zero_run = ZERO_RUN_BASE[t] as i32;
    if ZERO_RUN_GET_BITS[t] != 0 {
        zero_run += gb.get_bits(ZERO_RUN_GET_BITS[t] as i32) as i32;
    }

    zero_run
}

impl Vp3State {
    fn unpack_vlcs(
        &mut self,
        gb: &mut GetBitContext,
        vlc_table: &VlcTable,
        coeff_index: usize,
        plane: usize,
        mut eob_run: i32,
    ) -> i32 {
        let mut j = 0usize;
        let mut zero_run;
        let mut coeff: i16 = 0;
        let mut blocks_ended: i32;
        let mut coeff_i: i32;
        let num_coeffs = self.num_coded_frags[plane][coeff_index];
        let start = self.dct_tokens[plane][coeff_index];
        let tokens_len = self.dct_tokens_base.len();

        if num_coeffs < 0 {
            return AVERROR_INVALIDDATA;
        }

        // The C token buffer holds 64 * fragment_count entries; every token
        // written here is bounded by the number of coded fragments at this
        // level (<= fragment_count), so `start + j` always stays in range for
        // valid tables.  The `get` guard shields malformed state.
        macro_rules! put_token {
            ($v:expr) => {{
                if start + j < tokens_len {
                    self.dct_tokens_base[start + j] = $v;
                }
                j += 1;
            }};
        }

        if eob_run > num_coeffs {
            coeff_i = num_coeffs;
            blocks_ended = num_coeffs;
            eob_run -= num_coeffs;
        } else {
            coeff_i = eob_run;
            blocks_ended = eob_run;
            eob_run = 0;
        }

        // insert fake EOB token to cover the split between planes or zzi
        if blocks_ended != 0 {
            put_token!(((blocks_ended << 2) as u16) as i16);
        }

        while coeff_i < num_coeffs && gb.bits_left() > 0 {
            /* decode a VLC into a token */
            let token = vlc_table.get_vlc2(gb, 3);
            /* use the token to get a zero run, a coefficient, and an eob run */
            if (token as u32) <= 6u32 {
                eob_run = get_eob_run(gb, token);
                if eob_run == 0 {
                    eob_run = i32::MAX;
                }

                // record only the number of blocks ended in this plane,
                // any spill will be recorded in the next plane.
                if eob_run > num_coeffs - coeff_i {
                    put_token!((((num_coeffs - coeff_i) << 2) as u16) as i16);
                    blocks_ended += num_coeffs - coeff_i;
                    eob_run -= num_coeffs - coeff_i;
                    coeff_i = num_coeffs;
                } else {
                    put_token!(((eob_run << 2) as u16) as i16);
                    blocks_ended += eob_run;
                    coeff_i += eob_run;
                    eob_run = 0;
                }
            } else if token >= 0 {
                zero_run = get_coeff(gb, token, &mut coeff);

                if zero_run != 0 {
                    put_token!((((coeff as i32) * 512 + (zero_run << 2) + 1) as u16) as i16);
                } else {
                    // Save DC into the fragment structure. DC prediction is
                    // done in raster order, so the actual DC can't be in with
                    // other tokens. We still need the token in dct_tokens[]
                    // however, or else the structure collapses on itself.
                    if coeff_index == 0 {
                        // C: coded_fragment_list[plane][coeff_i], where
                        // coded_fragment_list[plane] is the plane's base
                        // pointer into the full fragment list.
                        let sel = usize::from(!self.keyframe);
                        let idx = self.coded_fragment_offsets[plane] + coeff_i.max(0) as usize;
                        if let Some(&frag) = self.coded_fragment_list[sel].get(idx) {
                            self.all_fragments[frag as usize].dc = coeff;
                        }
                    }

                    put_token!((((coeff as i32) * 4 + 2) as u16) as i16);
                }

                if coeff_index as i32 + zero_run > 64 {
                    zero_run = 64 - coeff_index as i32;
                }

                // zero runs code multiple coefficients,
                // so don't try to decode coeffs for those higher levels
                let mut i = coeff_index + 1;
                while i <= coeff_index + zero_run as usize {
                    if i < 64 {
                        self.num_coded_frags[plane][i] -= 1;
                    }
                    i += 1;
                }
                coeff_i += 1;
            } else {
                return -1;
            }
        }

        // decrement the number of blocks that have higher coefficients for each
        // EOB run at this level
        if blocks_ended != 0 {
            for i in coeff_index + 1..64 {
                self.num_coded_frags[plane][i] -= blocks_ended;
            }
        }

        // setup the next buffer
        let next = start + j;
        if plane < 2 {
            self.dct_tokens[plane + 1][coeff_index] = next;
        } else if coeff_index < 63 {
            self.dct_tokens[0][coeff_index + 1] = next;
        }

        eob_run
    }

    fn unpack_dct_coeffs(&mut self, gb: &mut GetBitContext) -> i32 {
        self.dct_tokens[0][0] = 0;

        if gb.bits_left() < 16 {
            return AVERROR_INVALIDDATA;
        }

        /* fetch the DC table indexes */
        let dc_y_table = gb.get_bits(4) as usize;
        let dc_c_table = gb.get_bits(4) as usize;

        /* unpack the Y plane DC coefficients */
        let mut residual_eob_run;
        {
            let table = match self.coeff_vlc.get(dc_y_table).and_then(|t| t.as_ref()) {
                Some(t) => t.clone(),
                None => return AVERROR_INVALIDDATA,
            };
            residual_eob_run = self.unpack_vlcs(gb, &table, 0, 0, 0);
        }
        if residual_eob_run < 0 {
            return residual_eob_run;
        }
        if gb.bits_left() < 8 {
            return AVERROR_INVALIDDATA;
        }

        /* reverse prediction of the Y-plane DC coefficients */
        self.reverse_dc_prediction(0, self.fragment_width[0], self.fragment_height[0]);

        /* unpack the C plane DC coefficients */
        let dc_c = match self.coeff_vlc.get(dc_c_table).and_then(|t| t.as_ref()) {
            Some(t) => t.clone(),
            None => return AVERROR_INVALIDDATA,
        };
        residual_eob_run = self.unpack_vlcs(gb, &dc_c, 0, 1, residual_eob_run);
        if residual_eob_run < 0 {
            return residual_eob_run;
        }
        residual_eob_run = self.unpack_vlcs(gb, &dc_c, 0, 2, residual_eob_run);
        if residual_eob_run < 0 {
            return residual_eob_run;
        }

        /* reverse prediction of the C-plane DC coefficients */
        self.reverse_dc_prediction(
            self.fragment_start[1],
            self.fragment_width[1],
            self.fragment_height[1],
        );
        self.reverse_dc_prediction(
            self.fragment_start[2],
            self.fragment_width[1],
            self.fragment_height[1],
        );

        if gb.bits_left() < 8 {
            return AVERROR_INVALIDDATA;
        }
        /* fetch the AC table indexes */
        let ac_y_table = gb.get_bits(4) as usize;
        let ac_c_table = gb.get_bits(4) as usize;

        /* build tables of AC VLC tables */
        let y_tables = resolve_ac_tables(&self.coeff_vlc, ac_y_table);
        let c_tables = resolve_ac_tables(&self.coeff_vlc, ac_c_table);

        /* decode all AC coefficients */
        for i in 1..64usize {
            residual_eob_run = self.unpack_vlcs(gb, &y_tables[i], i, 0, residual_eob_run);
            if residual_eob_run < 0 {
                return residual_eob_run;
            }
            residual_eob_run = self.unpack_vlcs(gb, &c_tables[i], i, 1, residual_eob_run);
            if residual_eob_run < 0 {
                return residual_eob_run;
            }
            residual_eob_run = self.unpack_vlcs(gb, &c_tables[i], i, 2, residual_eob_run);
            if residual_eob_run < 0 {
                return residual_eob_run;
            }
        }

        0
    }

    fn reverse_dc_prediction(
        &mut self,
        first_fragment: i32,
        fragment_width: i32,
        fragment_height: i32,
    ) {
        const PUL: i32 = 8;
        const PU: i32 = 4;
        const PUR: i32 = 2;
        const PL: i32 = 1;

        /* 0: up-left, 1: up, 2: up-right, 3: left multiplier */
        const PREDICTOR_TRANSFORM: [[i32; 4]; 16] = [
            [0, 0, 0, 0],
            [0, 0, 0, 128],      // PL
            [0, 0, 128, 0],      // PUR
            [0, 0, 53, 75],      // PUR|PL
            [0, 128, 0, 0],      // PU
            [0, 64, 0, 64],      // PU |PL
            [0, 128, 0, 0],      // PU |PUR
            [0, 0, 53, 75],      // PU |PUR|PL
            [128, 0, 0, 0],      // PUL
            [0, 0, 0, 128],      // PUL|PL
            [64, 0, 64, 0],      // PUL|PUR
            [0, 0, 53, 75],      // PUL|PUR|PL
            [0, 128, 0, 0],      // PUL|PU
            [-104, 116, 0, 116], // PUL|PU |PL
            [24, 80, 24, 0],     // PUL|PU |PUR
            [-104, 116, 0, 116], // PUL|PU |PUR|PL
        ];

        const COMPATIBLE_FRAME: [u8; 9] = [
            1, // MODE_INTER_NO_MV
            0, // MODE_INTRA
            1, // MODE_INTER_PLUS_MV
            1, // MODE_INTER_LAST_MV
            1, // MODE_INTER_PRIOR_MV
            2, // MODE_USING_GOLDEN
            2, // MODE_GOLDEN_MV
            1, // MODE_INTER_FOUR_MV
            3, // MODE_COPY
        ];

        let mut i = first_fragment as usize;
        let mut last_dc = [0i16; 3];
        let mut vul = 0i32;
        let mut vu = 0i32;
        let mut vur = 0i32;
        let mut vl = 0i32;
        let fw = fragment_width as usize;

        /* for each fragment row... */
        for y in 0..fragment_height {
            /* for each fragment in a row... */
            for x in 0..fragment_width {
                let cm = self.all_fragments[i].coding_method;
                /* reverse prediction if this block was coded */
                if cm != MODE_COPY {
                    let current_frame_type = COMPATIBLE_FRAME[cm.min(8) as usize] as usize;
                    let compatible = |s: &Vp3State, idx: usize, t: usize| -> bool {
                        COMPATIBLE_FRAME[s.all_fragments[idx].coding_method.min(8) as usize]
                            as usize
                            == t
                    };

                    let mut transform = 0i32;
                    if x != 0 {
                        let l = i - 1;
                        vl = self.all_fragments[l].dc as i32;
                        if compatible(self, l, current_frame_type) {
                            transform |= PL;
                        }
                    }
                    if y != 0 {
                        let u = i - fw;
                        vu = self.all_fragments[u].dc as i32;
                        if compatible(self, u, current_frame_type) {
                            transform |= PU;
                        }
                        if x != 0 {
                            let ul = i - fw - 1;
                            vul = self.all_fragments[ul].dc as i32;
                            if compatible(self, ul, current_frame_type) {
                                transform |= PUL;
                            }
                        }
                        if x + 1 < fragment_width {
                            let ur = i - fw + 1;
                            vur = self.all_fragments[ur].dc as i32;
                            if compatible(self, ur, current_frame_type) {
                                transform |= PUR;
                            }
                        }
                    }

                    let predicted_dc;
                    if transform == 0 {
                        /* if there were no fragments to predict from, use last
                         * DC saved */
                        predicted_dc = last_dc[current_frame_type] as i32;
                    } else {
                        /* apply the appropriate predictor transform */
                        let t = &PREDICTOR_TRANSFORM[transform as usize];
                        let mut p = (t[0] * vul) + (t[1] * vu) + (t[2] * vur) + (t[3] * vl);
                        p /= 128;

                        /* check for outranging on the [ul u l] and
                         * [ul u ur l] predictors */
                        if transform == 15 || transform == 13 {
                            if (p - vu).abs() > 128 {
                                p = vu;
                            } else if (p - vl).abs() > 128 {
                                p = vl;
                            } else if (p - vul).abs() > 128 {
                                p = vul;
                            }
                        }
                        predicted_dc = p;
                    }

                    /* at long last, apply the predictor */
                    // C: DC_COEFF(i) += predicted_dc on an int16_t (2's complement wrap)
                    let dc = (self.all_fragments[i].dc as i32).wrapping_add(predicted_dc);
                    self.all_fragments[i].dc = dc as i16;
                    /* save the DC */
                    last_dc[current_frame_type] = dc as i16;
                }
                i += 1;
            }
        }
    }
}

/// Build the 64 AC VLC table references selected by one AC table index.
fn resolve_ac_tables(coeff_vlc: &[Option<VlcTable>], ac_table: usize) -> [VlcTable; 64] {
    let get = |idx: usize| -> VlcTable {
        coeff_vlc
            .get(idx)
            .and_then(|o| o.clone())
            .unwrap_or_else(|| VlcTable::empty(11).unwrap())
    };
    let g1 = get(ac_table + 16);
    let g2 = get(ac_table + 32);
    let g3 = get(ac_table + 48);
    let g4 = get(ac_table + 64);
    std::array::from_fn(|i| match i {
        1..=5 => g1.clone(),
        6..=14 => g2.clone(),
        15..=27 => g3.clone(),
        28..=63 => g4.clone(),
        _ => get(0),
    })
}

// ============================================================================
// VP4 DCT unpacking
// ============================================================================

impl Vp3State {
    fn vp4_unpack_vlcs(
        &mut self,
        gb: &mut GetBitContext,
        vlc_tables: &[VlcTable; 64],
        plane: usize,
        eob_tracker: &mut [i32; 64],
        fragment: usize,
    ) -> i32 {
        let mut coeff_i = 0usize;
        let len = self.dct_tokens_base.len();
        while eob_tracker[coeff_i] == 0 {
            if gb.bits_left() < 1 {
                return AVERROR_INVALIDDATA;
            }
            let token = vlc_tables[coeff_i].get_vlc2(gb, 3);
            let mut zero_run;
            let mut coeff: i16 = 0;
            /* use the token to get a zero run, a coefficient, and an eob run */
            if (token as u32) <= 6u32 {
                let eob_run = get_eob_run(gb, token);
                let p = self.dct_tokens[plane][coeff_i];
                if p < len {
                    self.dct_tokens_base[p] = 0; // TOKEN_EOB(0)
                }
                self.dct_tokens[plane][coeff_i] = p + 1;
                eob_tracker[coeff_i] = eob_run - 1;
                return 0;
            } else if token >= 0 {
                zero_run = get_coeff(gb, token, &mut coeff);
                if zero_run != 0 {
                    if coeff_i as i32 + zero_run > 64 {
                        zero_run = 64 - coeff_i as i32;
                    }
                    let p = self.dct_tokens[plane][coeff_i];
                    if p < len {
                        self.dct_tokens_base[p] =
                            (((coeff as i32) * 512 + (zero_run << 2) + 1) as u16) as i16;
                    }
                    self.dct_tokens[plane][coeff_i] = p + 1;
                    coeff_i += zero_run as usize;
                } else {
                    if coeff_i == 0 {
                        self.all_fragments[fragment].dc = coeff;
                    }
                    let p = self.dct_tokens[plane][coeff_i];
                    if p < len {
                        self.dct_tokens_base[p] = (((coeff as i32) * 4 + 2) as u16) as i16;
                    }
                    self.dct_tokens[plane][coeff_i] = p + 1;
                }
                coeff_i += 1;
                if coeff_i >= 64 {
                    /* > 64 occurs when there is a zero_run overflow */
                    return 0;
                }
            } else {
                return -1;
            }
        }
        let p = self.dct_tokens[plane][coeff_i];
        if p < len {
            self.dct_tokens_base[p] = 0;
        }
        self.dct_tokens[plane][coeff_i] = p + 1;
        eob_tracker[coeff_i] -= 1;
        0
    }

    fn vp4_set_tokens_base(&mut self) {
        let mut base = 0usize;
        for plane in 0..3usize {
            for i in 0..64usize {
                self.dct_tokens[plane][i] = base;
            }
            let ci = usize::from(plane != 0);
            base += (self.fragment_width[ci] * self.fragment_height[ci]) as usize;
        }
    }

    fn vp4_unpack_dct_coeffs(&mut self, gb: &mut GetBitContext) -> i32 {
        if gb.bits_left() < 16 {
            return AVERROR_INVALIDDATA;
        }

        /* fetch the DC table indexes */
        let dc_y_table = gb.get_bits(4) as usize;
        let dc_c_table = gb.get_bits(4) as usize;
        let ac_y_table = gb.get_bits(4) as usize;
        let ac_c_table = gb.get_bits(4) as usize;

        /* build tables of DC/AC VLC tables */
        let mut y_tables = resolve_ac_tables(&self.coeff_vlc, ac_y_table);
        let mut c_tables = resolve_ac_tables(&self.coeff_vlc, ac_c_table);
        y_tables[0] = match self.coeff_vlc.get(dc_y_table).and_then(|t| t.as_ref()) {
            Some(t) => t.clone(),
            None => return AVERROR_INVALIDDATA,
        };
        c_tables[0] = match self.coeff_vlc.get(dc_c_table).and_then(|t| t.as_ref()) {
            Some(t) => t.clone(),
            None => return AVERROR_INVALIDDATA,
        };

        self.vp4_set_tokens_base();

        let mut last_dc = [0i32; NB_VP4_DC_TYPES];
        let mut dc_pred = [[VP4Predictor::reset(); 6]; 6];

        let fw = [self.fragment_width[0] as usize, self.fragment_width[1] as usize];
        let fh = [self.fragment_height[0] as usize, self.fragment_height[1] as usize];
        for plane in 0..3usize {
            let mut eob_tracker = [0i32; 64];
            let ci = usize::from(plane != 0);
            if self.dc_pred_row.len() < fw[ci] {
                self.dc_pred_row.resize(fw[ci], VP4Predictor::reset());
            }
            /* initialise dc prediction */
            for slot in self.dc_pred_row.iter_mut() {
                *slot = VP4Predictor::reset();
            }
            for row in dc_pred.iter_mut() {
                for slot in row.iter_mut() {
                    *slot = VP4Predictor::reset();
                }
            }
            let tables = if ci != 0 { &c_tables } else { &y_tables };
            let mut sb_y = 0usize;
            while sb_y * 4 < fh[ci] {
                let mut sb_x = 0usize;
                while sb_x * 4 < fw[ci] {
                    // vp4_dc_pred_before
                    for i in 0..4 {
                        dc_pred[0][i + 1] = self.dc_pred_row[sb_x * 4 + i];
                    }
                    for row in dc_pred.iter_mut().skip(1) {
                        for slot in row.iter_mut().skip(1).take(4) {
                            *slot = VP4Predictor::reset();
                        }
                    }
                    for j in 0..16usize {
                        let hx = HILBERT_OFFSET[j][0];
                        let hy = HILBERT_OFFSET[j][1];
                        let x = 4 * sb_x + hx;
                        let y = 4 * sb_y + hy;
                        if x >= fw[ci] || y >= fh[ci] {
                            continue;
                        }
                        let fragment = (self.fragment_start[plane] as usize) + y * fw[ci] + x;
                        let cm = self.all_fragments[fragment].coding_method;
                        if cm == MODE_COPY {
                            continue;
                        }
                        if self.vp4_unpack_vlcs(gb, tables, plane, &mut eob_tracker, fragment) < 0
                        {
                            return -1;
                        }
                        let dc_block_type = VP4_PRED_BLOCK_TYPE_MAP[cm.min(7) as usize];
                        let pred =
                            vp4_dc_pred(&dc_pred, hy + 1, hx + 1, dc_block_type, &last_dc);
                        let dc = self.all_fragments[fragment].dc.wrapping_add(pred as i16);
                        self.all_fragments[fragment].dc = dc;
                        dc_pred[hy + 1][hx + 1].r#type = dc_block_type;
                        dc_pred[hy + 1][hx + 1].dc = dc as i32;
                        last_dc[dc_block_type as usize] = dc as i32;
                    }
                    // vp4_dc_pred_after
                    for i in 0..4 {
                        self.dc_pred_row[sb_x * 4 + i] = dc_pred[4][i + 1];
                    }
                    for row in dc_pred.iter_mut().take(5).skip(1) {
                        row[0] = row[4];
                    }
                    sb_x += 1;
                }
                sb_y += 1;
            }
        }

        self.vp4_set_tokens_base();

        0
    }
}

/// `vp4_dc_pred` around the current block at `dc_pred[cy][cx]`: the 6x6
/// window covers the 4x4 fragment block plus a 1-fragment border, so the C
/// offsets -6/+6 (one row of 6), -1/+1 are `[cy-1][cx]`, `[cy+1][cx]`,
/// `[cy][cx-1]`, `[cy][cx+1]`.
fn vp4_dc_pred(
    dc_pred: &[[VP4Predictor; 6]; 6],
    cy: usize,
    cx: usize,
    r#type: u8,
    last_dc: &[i32; NB_VP4_DC_TYPES],
) -> i32 {
    let mut count = 0;
    let mut dc = 0;
    let up = dc_pred[cy - 1][cx];
    if up.r#type == r#type {
        dc += up.dc;
        count += 1;
    }
    let down = dc_pred[cy + 1][cx];
    if down.r#type == r#type {
        dc += down.dc;
        count += 1;
    }
    if count != 2 {
        let left = dc_pred[cy][cx - 1];
        if left.r#type == r#type {
            dc += left.dc;
            count += 1;
        }
    }
    if count != 2 {
        let right = dc_pred[cy][cx + 1];
        if right.r#type == r#type {
            dc += right.dc;
            count += 1;
        }
    }
    /* using division instead of shift to correctly handle negative values */
    if count == 2 {
        dc / 2
    } else {
        last_dc[r#type as usize]
    }
}

// ============================================================================
// Dequantization + reconstruction
// ============================================================================

impl Vp3State {
    /// Pull DCT tokens from the 64 levels to decode and dequant the
    /// coefficients for the next block in coding order.
    ///
    /// Returns the C function's return value: the last coefficient level
    /// processed (`0` means only the DC term is non-zero).  Block
    /// coefficients are stored in `int16_t` like the C `block[64]` array
    /// (the C assignment relies on implicit narrowing).
    fn vp3_dequant(
        &mut self,
        frag_idx: usize,
        plane: usize,
        inter: usize,
        block: &mut [i16; 64],
    ) -> i32 {
        let frag = self.all_fragments[frag_idx];
        let dequantizer = self.qmat[frag.qpi as usize][inter][plane];
        let perm = self.idct_scantable;
        let len = self.dct_tokens_base.len();
        let mut i = 0usize;
        'eob: loop {
            loop {
                let p = self.dct_tokens[plane][i];
                let token = if p < len {
                    self.dct_tokens_base[p] as i32
                } else {
                    0
                };
                match token & 3 {
                    0 => {
                        // EOB: `if (--token < 4) ptr++; else *ptr = token & ~3;`
                        // then `goto end`.
                        let t = token - 1;
                        if t < 4 {
                            self.dct_tokens[plane][i] = p + 1;
                        } else if p < len {
                            self.dct_tokens_base[p] = (t & !3) as i16;
                        }
                        break 'eob;
                    }
                    1 => {
                        // zero run
                        self.dct_tokens[plane][i] = p + 1;
                        i += ((token >> 2) & 0x7f) as usize;
                        if i > 63 {
                            return i as i32;
                        }
                        let idx = perm[i];
                        block[idx] = ((token >> 9).wrapping_mul(dequantizer[idx] as i32)) as i16;
                        i += 1;
                        if i >= 64 {
                            break;
                        }
                    }
                    2 => {
                        // coeff
                        let idx = perm[i];
                        block[idx] = ((token >> 2).wrapping_mul(dequantizer[idx] as i32)) as i16;
                        self.dct_tokens[plane][i] = p + 1;
                        i += 1;
                        if i >= 64 {
                            break;
                        }
                    }
                    _ => {
                        // shouldn't happen
                        return i as i32;
                    }
                }
            }
            // do-while terminated because i == 64 with a valid level: the
            // C code does `i--` ("return value is expected to be a valid
            // level") and falls into `end:`.
            i = 63;
            break 'eob;
        }
        // the actual DC+prediction is in the fragment structure
        block[0] = (frag.dc as i32).wrapping_mul(self.qmat[0][inter][plane][0] as i32) as i16;
        i as i32
    }
}

/// Source of a motion-compensated 8x8 block.
#[derive(Clone, Copy, PartialEq, Eq)]
enum McSource {
    /// Straight from the reference frame plane.
    Ref,
    /// From the edge-emulated copy in `edge_emu_buffer`.
    Edge,
}

impl Vp3State {
    /// `vp4_mc_loop_filter`: returns true when the 9x9 `temp` buffer was
    /// populated with the filtered source block (then `motion_source = temp`).
    #[allow(clippy::too_many_arguments)]
    fn vp4_mc_loop_filter(
        &mut self,
        plane: usize,
        motion_x: i32,
        motion_y: i32,
        bx: usize,
        by: usize,
        ref_plane: &[u8],
        motion_source: isize,
        stride: isize,
        src_x: i32,
        src_y: i32,
    ) -> bool {
        let motion_shift = if plane != 0 { 4 } else { 2 };
        let subpel_mask = if plane != 0 { 3 } else { 1 };
        let bv = self.bounding_values_array;
        let block_width: i32 = if plane != 0 { 8 } else { 16 };
        let plane_width = self.width >> (usize::from(plane != 0) * self.chroma_x_shift as usize);
        let plane_height = self.height >> (usize::from(plane != 0) * self.chroma_y_shift as usize);

        const LOOP_STRIDE: isize = 12;
        let mut lp = [0u8; 12 * 12];

        let mut x = 8 * bx as i32 + motion_x / motion_shift;
        let mut y = 8 * by as i32 + motion_y / motion_shift;

        let x_subpel = motion_x & subpel_mask;
        let y_subpel = motion_y & subpel_mask;

        let x_offset: usize;
        let y_offset: usize;

        if x_subpel != 0 || y_subpel != 0 {
            x -= 1;
            y -= 1;

            if x_subpel != 0 {
                x = x.min(x + if motion_x < 0 { -1 } else { 1 });
            }
            if y_subpel != 0 {
                y = y.min(y + if motion_y < 0 { -1 } else { 1 });
            }

            let x2 = x + block_width;
            let y2 = y + block_width;

            if x2 < 0 || x2 >= plane_width || y2 < 0 || y2 >= plane_height {
                return false;
            }

            let xo = (-(x + 2) & 7) + 2;
            let yo = (-(y + 2) & 7) + 2;
            x_offset = xo as usize;
            y_offset = yo as usize;
            debug_assert!(!(xo > 8 + x_subpel && yo > 8 + y_subpel));

            emulated_edge_mc_9x9(
                &mut lp,
                0,
                LOOP_STRIDE,
                ref_plane,
                stride,
                motion_source - stride - 1,
                src_x - 1,
                src_y - 1,
                plane_width,
                plane_height,
            );

            if xo <= 8 + x_subpel {
                h_loop_filter(&mut lp, x_offset, LOOP_STRIDE, &bv, 12);
            }
            if yo <= 8 + y_subpel {
                v_loop_filter(
                    &mut lp,
                    y_offset * LOOP_STRIDE as usize,
                    LOOP_STRIDE,
                    &bv,
                    12,
                );
            }
        } else {
            let xo = (-x & 7) as usize;
            let yo = (-y & 7) as usize;
            if xo == 0 && yo == 0 {
                return false;
            }
            x_offset = xo;
            y_offset = yo;

            emulated_edge_mc_9x9(
                &mut lp,
                0,
                LOOP_STRIDE,
                ref_plane,
                stride,
                motion_source - stride - 1,
                src_x - 1,
                src_y - 1,
                plane_width,
                plane_height,
            );

            if x_offset != 0 {
                h_loop_filter(
                    &mut lp,
                    LOOP_STRIDE as usize + x_offset + 1,
                    LOOP_STRIDE,
                    &bv,
                    12,
                );
            }
            if y_offset != 0 {
                v_loop_filter(
                    &mut lp,
                    (y_offset + 1) * LOOP_STRIDE as usize + 1,
                    LOOP_STRIDE,
                    &bv,
                    12,
                );
            }
        }

        // for (i = 0; i < 9; i++) memcpy(temp + i*stride, loop + (i+1)*12 + 1, 9);
        let base = self.edge_emu_buffer_base(stride);
        for i in 0..9usize {
            let src = (i + 1) * 12 + 1;
            let dst = at(base, stride, i, 0);
            self.edge_emu_buffer[dst..dst + 9].copy_from_slice(&lp[src..src + 9]);
        }
        true
    }

    /// `temp` in the C code is `edge_emu_buffer` with `temp -= 8 * stride`
    /// when `stride < 0`, so the 9 rows written through `temp` cover the
    /// first 9 rows of the bottom-up working image; the scratch buffer is
    /// sized so that every touched byte is in bounds even for the stack
    /// frame this emulates.
    fn edge_emu_buffer_base(&self, stride: isize) -> usize {
        const EDGE_EMU_BASE: usize = 8 * 4096;
        if stride < 0 {
            signed_index(EDGE_EMU_BASE, -8 * stride)
        } else {
            EDGE_EMU_BASE
        }
    }

    /// `render_slice`: perform the final rendering for one slice.
    fn render_slice(&mut self, slice: i32, last_frame: &Arc<RefFrame>, golden_frame: &Arc<RefFrame>) {
        if slice >= self.c_superblock_height {
            return;
        }
        let width = self.width as usize;
        let height = self.height as usize;
        let mut motion_x: i32 = 0;
        let mut motion_y: i32 = 0;
        let mut block = self.block;

        for plane in 0..3usize {
            let plane_width = width >> (usize::from(plane != 0) * self.chroma_x_shift as usize);
            let plane_height = height >> (usize::from(plane != 0) * self.chroma_y_shift as usize);
            let stride = self.stride[plane];
            let pbase = self.plane_base[plane];
            let sb_y_start = slice << usize::from(plane == 0 && self.chroma_y_shift != 0);
            let slice_height = sb_y_start + 1 + i32::from(plane == 0 && self.chroma_y_shift != 0);
            let slice_width = if plane != 0 {
                self.c_superblock_width
            } else {
                self.y_superblock_width
            };

            let ci = usize::from(plane != 0);
            let fragment_width = self.fragment_width[ci];
            let fragment_height = self.fragment_height[ci];
            let fragment_start = self.fragment_start[plane];

            /* for each superblock row in the slice (both of them)... */
            let mut sb_y = sb_y_start;
            while sb_y < slice_height {
                /* for each superblock in a row... */
                for sb_x in 0..slice_width {
                    /* for each block in a superblock... */
                    for j in 0..16usize {
                        let x = 4 * sb_x as usize + HILBERT_OFFSET[j][0];
                        let y = 4 * sb_y as usize + HILBERT_OFFSET[j][1];
                        let fragment = y * fragment_width as usize + x;
                        let i = fragment_start as usize + fragment;

                        // bounds check
                        if x >= fragment_width as usize || y >= fragment_height as usize {
                            continue;
                        }

                        let first_pixel: isize =
                            self.data_offset[plane] as isize + 8 * y as isize * stride + 8 * x as isize;

                        /* transform if this block was coded */
                        let cm = self.all_fragments[i].coding_method;
                        if cm != MODE_COPY {
                            let use_golden = cm == MODE_USING_GOLDEN || cm == MODE_GOLDEN_MV;
                            let ref_plane: &[u8] = if use_golden {
                                &golden_frame.data[plane]
                            } else {
                                &last_frame.data[plane]
                            };

                            let mut motion_source: isize = first_pixel;
                            let mut motion_halfpel_index: usize = 0;
                            let mc_buf: McSource;

                            /* sort out the motion vector if this fragment is coded
                             * using a motion vector method */
                            if cm > MODE_INTRA && cm != MODE_USING_GOLDEN {
                                let motion_val = &self.motion_val[ci];
                                motion_x = motion_val[fragment][0] as i32;
                                motion_y = motion_val[fragment][1] as i32;
                                let mut mvx = motion_x;
                                let mut mvy = motion_y;
                                if plane != 0 && self.version >= 2 {
                                    mvx = (mvx >> 1) | (mvx & 1);
                                    mvy = (mvy >> 1) | (mvy & 1);
                                }

                                let src_x = (mvx >> 1) + 8 * x as i32;
                                let src_y = (mvy >> 1) + 8 * y as i32;

                                motion_halfpel_index = (mvx & 0x01) as usize;
                                motion_source += (mvx >> 1) as isize;

                                motion_halfpel_index |= ((mvy & 0x01) << 1) as usize;
                                motion_source += (mvy >> 1) as isize * stride;

                                let mut standard_mc = true;
                                let mut used_edge = false;
                                if self.version >= 2 {
                                    if self.vp4_mc_loop_filter(
                                        plane,
                                        motion_val[fragment][0] as i32,
                                        motion_val[fragment][1] as i32,
                                        x,
                                        y,
                                        ref_plane,
                                        motion_source,
                                        stride,
                                        src_x,
                                        src_y,
                                    ) {
                                        motion_source = self.edge_emu_buffer_base(stride) as isize;
                                        standard_mc = false;
                                        used_edge = true;
                                    }
                                }

                                let need_emu = standard_mc
                                    && (src_x < 0
                                        || src_y < 0
                                        || src_x + 9 >= plane_width as i32
                                        || src_y + 9 >= plane_height as i32);
                                if need_emu {
                                    let base = self.edge_emu_buffer_base(stride);
                                    emulated_edge_mc_9x9(
                                        &mut self.edge_emu_buffer,
                                        base,
                                        stride,
                                        ref_plane,
                                        stride,
                                        motion_source,
                                        src_x,
                                        src_y,
                                        plane_width as i32,
                                        plane_height as i32,
                                    );
                                    motion_source = base as isize;
                                    used_edge = true;
                                }
                                mc_buf = if used_edge {
                                    McSource::Edge
                                } else {
                                    McSource::Ref
                                };
                            } else {
                                mc_buf = McSource::Ref;
                            }

                            let dst_base = signed_index(pbase, first_pixel);

                            /* first, take care of copying a block from either the
                             * previous or the golden frame */
                            if cm != MODE_INTRA {
                                match mc_buf {
                                    McSource::Ref => {
                                        let dst = &mut self.current.data[plane];
                                        if motion_halfpel_index != 3 {
                                            put_no_rnd_pixels8(
                                                motion_halfpel_index,
                                                dst,
                                                dst_base,
                                                stride,
                                                ref_plane,
                                                motion_source as usize,
                                            );
                                        } else {
                                            /* d is 0 if motion_x and _y have the same sign,
                                             * else -1 */
                                            let d = (motion_x ^ motion_y) >> 31;
                                            let mv = motion_source as usize;
                                            put_no_rnd_pixels_l2(
                                                dst,
                                                dst_base,
                                                stride,
                                                ref_plane,
                                                signed_index(mv, -d as isize),
                                                ref_plane,
                                                signed_index(mv, (stride + 1) as isize + d as isize),
                                                stride,
                                                8,
                                            );
                                        }
                                    }
                                    McSource::Edge => {
                                        let src_copy = std::mem::take(&mut self.edge_emu_buffer);
                                        let dst = &mut self.current.data[plane];
                                        if motion_halfpel_index != 3 {
                                            put_no_rnd_pixels8(
                                                motion_halfpel_index,
                                                dst,
                                                dst_base,
                                                stride,
                                                &src_copy,
                                                motion_source as usize,
                                            );
                                        } else {
                                            let d = (motion_x ^ motion_y) >> 31;
                                            let mv = motion_source as usize;
                                            put_no_rnd_pixels_l2(
                                                dst,
                                                dst_base,
                                                stride,
                                                &src_copy,
                                                signed_index(mv, -d as isize),
                                                &src_copy,
                                                signed_index(mv, (stride + 1) as isize + d as isize),
                                                stride,
                                                8,
                                            );
                                        }
                                        self.edge_emu_buffer = src_copy;
                                    }
                                }
                            }

                            /* invert DCT and place (or add) in final output */
                            if cm == MODE_INTRA {
                                self.vp3_dequant(i, plane, 0, &mut block);
                                vp3_idct_put(&mut self.current.data[plane], dst_base, stride, &mut block);
                            } else {
                                let lvl = self.vp3_dequant(i, plane, 1, &mut block);
                                if lvl != 0 {
                                    vp3_idct_add(&mut self.current.data[plane], dst_base, stride, &mut block);
                                } else {
                                    vp3_idct_dc_add(&mut self.current.data[plane], dst_base, stride, &mut block);
                                }
                            }
                        } else {
                            /* copy directly from the previous frame */
                            let dst_base = signed_index(pbase, first_pixel);
                            // C: last_plane = last_frame->data[plane] +
                            // data_offset; last_plane + first_pixel. Here
                            // first_pixel already includes data_offset.
                            let src_base = first_pixel;
                            put_pixels8_8(
                                &mut self.current.data[plane],
                                dst_base,
                                stride,
                                &last_frame.data[plane],
                                src_base as usize,
                                stride,
                            );
                        }
                    }
                }

                // Filter up to the last row in the superblock row
                if self.version < 2 && !self.skip_loop_filter {
                    let ystart = 4 * sb_y - i32::from(sb_y != 0);
                    let yend = (4 * sb_y + 3).min(fragment_height - 1);
                    self.apply_loop_filter(plane, ystart, yend);
                }
                sb_y += 1;
            }
        }

        // vp3_draw_horiz_band: progress reporting / draw_horiz_band only.
        self.last_slice_end = ((32 << self.chroma_y_shift) * (slice + 1) - 16).min(height as i32 - 16);
    }

    fn apply_loop_filter(&mut self, plane: usize, ystart: i32, yend: i32) {
        let bv = self.bounding_values_array;
        let ci = usize::from(plane != 0);
        let width = self.fragment_width[ci] as usize;
        let height = self.fragment_height[ci];
        let stride = self.stride[plane];
        let mut fragment = self.fragment_start[plane] as usize + ystart as usize * width;
        let mut plane_data: isize =
            self.data_offset[plane] as isize + 8 * ystart as isize * stride;
        for y in ystart..yend {
            for x in 0..width {
                /* This code basically just deblocks on the edges of coded blocks.
                 * However, it has to be much more complicated because of the
                 * brain damaged deblock ordering used in VP3/Theora. Order matters
                 * because some pixels get filtered twice. */
                if self.all_fragments[fragment].coding_method != MODE_COPY {
                    /* do not perform left edge filter for left columns frags */
                    if x > 0 {
                        let p = (plane_data + 8 * x as isize) as usize;
                        h_loop_filter(&mut self.current.data[plane], p, stride, &bv, 8);
                    }

                    /* do not perform top edge filter for top row fragments */
                    if y > 0 {
                        let p = (plane_data + 8 * x as isize) as usize;
                        v_loop_filter(&mut self.current.data[plane], p, stride, &bv, 8);
                    }

                    /* do not perform right edge filter for right column
                     * fragments or if right fragment neighbor is also coded
                     * in this frame (it will be filtered in next iteration) */
                    if (x < width - 1)
                        && (self.all_fragments[fragment + 1].coding_method == MODE_COPY)
                    {
                        let p = (plane_data + 8 * x as isize + 8) as usize;
                        h_loop_filter(&mut self.current.data[plane], p, stride, &bv, 8);
                    }

                    /* do not perform bottom edge filter for bottom row
                     * fragments or if bottom fragment neighbor is also coded
                     * in this frame (it will be filtered in the next row) */
                    if (y < height - 1)
                        && (self.all_fragments[fragment + width].coding_method == MODE_COPY)
                    {
                        let p = (plane_data + 8 * x as isize + 8 * stride) as usize;
                        v_loop_filter(&mut self.current.data[plane], p, stride, &bv, 8);
                    }
                }

                fragment += 1;
            }
            plane_data += 8 * stride;
        }
    }
}

// ============================================================================
// Huffman tree parsing (Theora setup header)
// ============================================================================

fn read_huffman_tree(huff: &mut HuffTable, gb: &mut GetBitContext, mut length: u8) -> i32 {
    if gb.get_bits1() != 0 {
        if huff.nb_entries >= 32 {
            /* overflow */
            return -1;
        }
        let token = gb.get_bits(5) as u8;
        huff.entries[huff.nb_entries] = HuffEntry { len: length, sym: token };
        huff.nb_entries += 1;
    } else {
        /* The following bound follows from the fact that nb_entries <= 32. */
        if length >= 31 {
            /* overflow */
            return -1;
        }
        length += 1;
        if read_huffman_tree(huff, gb, length) != 0 {
            return -1;
        }
        if read_huffman_tree(huff, gb, length) != 0 {
            return -1;
        }
    }
    0
}

// ============================================================================
// Theora header parsing
// ============================================================================

const AV_PIX_FMT_NONE: i32 = -1;

const THEORA_PIX_FMTS: [i32; 4] = [
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_NONE,
    AV_PIX_FMT_YUV422P,
    AV_PIX_FMT_YUV444P,
];

fn chroma_shifts(pix_fmt: i32) -> Option<(i32, i32)> {
    match pix_fmt {
        AV_PIX_FMT_YUV420P => Some((1, 1)),
        AV_PIX_FMT_YUV422P => Some((1, 0)),
        AV_PIX_FMT_YUV444P => Some((0, 0)),
        _ => None,
    }
}

/// `av_image_check_size(w, h, log_offset, log_ctx)`: rejects non-positive
/// or absurd sizes using the libavutil `av_image_check_size2` heuristic.
fn image_check_size(w: i64, h: i64) -> bool {
    if w <= 0 || h <= 0 || w > i32::MAX as i64 || h > i32::MAX as i64 {
        return false;
    }
    let stride = h * 8 + 1024;
    w * stride < i64::MAX / 8 && w < (i64::MAX as u64 / 8) as i64
}

impl Vp3State {
    /// `theora_decode_header`.
    fn theora_decode_header(&mut self, gb: &mut GetBitContext) -> i32 {
        if gb.bits_left() < 206 {
            return AVERROR_INVALIDDATA;
        }

        self.theora_header = false;
        self.theora = gb.get_bits(24) as i32;
        // FFmpeg 9.1: `if (!s->theora) { s->theora = 1; ... }`
        if self.theora == 0 {
            self.theora = 1;
        }

        /* 3.2.0 aka alpha3 has the same frame orientation as original vp3
         * but previous versions have the image flipped relative to vp3 */
        if self.theora < 0x030200 {
            self.flipped_image = true;
        }

        let mut visible_width = (gb.get_bits(16) << 4) as i32;
        self.width = visible_width;
        let mut visible_height = (gb.get_bits(16) << 4) as i32;
        self.height = visible_height;

        let mut offset_x: i32 = 0;
        let mut offset_y: i32 = 0;
        if self.theora >= 0x030200 {
            visible_width = gb.get_bits(24) as i32;
            visible_height = gb.get_bits(24) as i32;

            offset_x = gb.get_bits(8) as i32; /* offset x */
            offset_y = gb.get_bits(8) as i32; /* offset y, from bottom */
        }

        /* sanity check */
        if !image_check_size(visible_width as i64, visible_height as i64)
            || visible_width + offset_x > self.width
            || visible_height + offset_y > self.height
            || visible_width + 512 < self.width
            || visible_height + 512 < self.height
            || visible_width < 18
        {
            return AVERROR_INVALIDDATA;
        }

        let fps_num = gb.get_bits_long(32) as i32;
        let fps_den = gb.get_bits_long(32) as i32;
        if fps_num != 0 && fps_den != 0 {
            if fps_num < 0 || fps_den < 0 {
                return AVERROR_INVALIDDATA;
            }
            // av_reduce(&den, &num, fps.den, fps.num, 1 << 30)
            let (_, num, den) = av_reduce(fps_den as i64, fps_num as i64, 1 << 30);
            self.framerate = rustmpeg_util::AVRational::new(num, den);
        }

        let aspect_num = gb.get_bits(24) as i32;
        let aspect_den = gb.get_bits(24) as i32;
        if aspect_num != 0 && aspect_den != 0 {
            let (_, num, den) = av_reduce(aspect_num as i64, aspect_den as i64, 1 << 30);
            self.sample_aspect_ratio = rustmpeg_util::AVRational::new(num, den);
        }

        if self.theora < 0x030200 {
            gb.skip_bits(5); /* keyframe frequency force */
        }
        let colorspace = gb.get_bits(8) as i32;
        gb.skip_bits(24); /* bitrate */

        gb.skip_bits(6); /* quality hint */

        if self.theora >= 0x030200 {
            gb.skip_bits(5); /* keyframe frequency force */
            self.pix_fmt = THEORA_PIX_FMTS[(gb.get_bits(2) & 3) as usize];
            if self.pix_fmt == AV_PIX_FMT_NONE {
                return AVERROR_INVALIDDATA;
            }
            gb.skip_bits(3); /* reserved */
        } else {
            self.pix_fmt = AV_PIX_FMT_YUV420P;
        }

        if self.width < 18 {
            return rustmpeg_util::AVERROR_PATCHWELCOME;
        }
        // ff_set_dimensions(avctx, s->width, s->height)
        self.coded_width = self.width;
        self.coded_height = self.height;
        // !(avctx->flags2 & AV_CODEC_FLAG2_IGNORE_CROP):
        self.visible_width = visible_width;
        self.visible_height = visible_height;
        // translate offsets from theora axis ([0,0] lower left)
        // to normal axis ([0,0] upper left)
        self.offset_x = offset_x as usize;
        self.offset_y = (self.height - visible_height - offset_y) as usize;

        if colorspace == 1 {
            self.color_primaries = 4; // AVCOL_PRI_BT470M
        } else if colorspace == 2 {
            self.color_primaries = 5; // AVCOL_PRI_BT470BG
        }
        if colorspace == 1 || colorspace == 2 {
            self.color_space = 5; // AVCOL_SPC_BT470BG
            self.color_trc = 1; // AVCOL_TRC_BT709
        }

        self.theora_header = true;
        0
    }

    /// `theora_decode_tables`.
    fn theora_decode_tables(&mut self, gb: &mut GetBitContext) -> i32 {
        if !self.theora_header {
            return AVERROR_INVALIDDATA;
        }

        if self.theora >= 0x030200 {
            let n = gb.get_bits(3) as i32;
            /* loop filter limit values table */
            if n != 0 {
                for i in 0..64 {
                    self.filter_limit_values[i] = gb.get_bits(n) as u8;
                }
            }
        }

        let n = if self.theora >= 0x030200 {
            gb.get_bits(4) as i32 + 1
        } else {
            16
        };
        /* quality threshold table */
        for i in 0..64 {
            self.coded_ac_scale_factor[i] = gb.get_bits(n);
        }

        let n = if self.theora >= 0x030200 {
            gb.get_bits(4) as i32 + 1
        } else {
            16
        };
        /* dc scale factor table */
        for i in 0..64 {
            let v = gb.get_bits(n) as u16;
            self.coded_dc_scale_factor[0][i] = v;
            self.coded_dc_scale_factor[1][i] = v;
        }

        let matrices = if self.theora >= 0x030200 {
            gb.get_bits(9) as i32 + 1
        } else {
            3
        };

        if matrices > 384 {
            return -1;
        }

        for j in 0..matrices as usize {
            for i in 0..64 {
                self.base_matrix[j][i] = gb.get_bits(8) as u8;
            }
        }

        for inter in 0..=1usize {
            for plane in 0..=2usize {
                let mut newqr = true;
                if inter != 0 || plane > 0 {
                    newqr = gb.get_bits1() != 0;
                }
                if !newqr {
                    let (qtj, plj): (usize, usize);
                    if inter != 0 && gb.get_bits1() != 0 {
                        qtj = 0;
                        plj = plane;
                    } else {
                        qtj = ((3 * inter + plane - 1) / 3) as usize;
                        plj = (plane + 2) % 3;
                    }
                    self.qr_count[inter][plane] = self.qr_count[qtj][plj];
                    self.qr_size[inter][plane] = self.qr_size[qtj][plj];
                    self.qr_base[inter][plane] = self.qr_base[qtj][plj];
                } else {
                    let mut qri = 0usize;
                    let mut qi = 0i32;

                    loop {
                        let i = gb.get_bits(log2_u32((matrices - 1) as u32) + 1) as i32;
                        if i >= matrices {
                            return -1;
                        }
                        self.qr_base[inter][plane][qri] = i as u16;
                        if qi >= 63 {
                            break;
                        }
                        let i = gb.get_bits(log2_u32((63 - qi) as u32) + 1) as i32 + 1;
                        self.qr_size[inter][plane][qri] = i as u8;
                        qri += 1;
                        qi += i;
                    }

                    if qi > 63 {
                        return -1;
                    }
                    self.qr_count[inter][plane] = qri as u8;
                }
            }
        }

        /* Huffman tables */
        for i in 0..self.huffman_table.len() {
            self.huffman_table[i].nb_entries = 0;
            if read_huffman_tree(&mut self.huffman_table[i], gb, 0) < 0 {
                return -1;
            }
        }

        self.theora_tables = true;

        0
    }

    /// `theora_decode_init` header loop.
    fn theora_decode_init_headers(&mut self, headers: &[&[u8]; 3]) -> i32 {
        self.pix_fmt = AV_PIX_FMT_YUV420P;
        self.theora = 1;

        for h in headers {
            if h.is_empty() {
                continue;
            }
            let mut gb = GetBitContext::init_get_bits(h);
            let ptype = gb.get_bits(8) as u8;
            gb.skip_bits_long(6 * 8); /* "theora" */

            match ptype {
                0x80 => {
                    if self.theora_decode_header(&mut gb) < 0 {
                        return -1;
                    }
                }
                0x81 => { /* comment header: ignored, as upstream */ }
                0x82 => {
                    if self.theora_decode_tables(&mut gb) != 0 {
                        return -1;
                    }
                }
                _ => {}
            }
            if self.theora < 0x030200 {
                break;
            }
        }
        0
    }

    /// `vp3_decode_init`.
    fn decode_init(&mut self, codec_tag: u32) -> i32 {
        if codec_tag == u32::from_le_bytes(*b"VP40") || self.codec_id == AV_CODEC_ID_VP4 {
            self.version = 3;
        } else if codec_tag == u32::from_le_bytes(*b"VP30") {
            self.version = 0;
        } else {
            self.version = 1;
        }

        if self.codec_id == AV_CODEC_ID_THEORA {
            // theora_decode_header already ran ff_set_dimensions on the
            // 16-aligned frame size.
        } else {
            // avctx->coded_width/height mirror width/height for raw VP3.
            self.coded_width = self.width;
            self.coded_height = self.height;
            if self.visible_width == 0 && self.visible_height == 0 {
                self.visible_width = self.width;
                self.visible_height = self.height;
            }
        }
        self.width = (self.coded_width + 15) & !15;
        self.height = (self.coded_height + 15) & !15;
        if self.width < 18 {
            return rustmpeg_util::AVERROR_PATCHWELCOME;
        }
        if self.codec_id != AV_CODEC_ID_THEORA {
            self.pix_fmt = AV_PIX_FMT_YUV420P;
        }
        let (cx, cy) = match chroma_shifts(self.pix_fmt) {
            Some(v) => v,
            None => return AVERROR_INVALIDDATA,
        };
        self.chroma_x_shift = cx;
        self.chroma_y_shift = cy;

        for i in 0..64usize {
            let transpose = |x: usize| ((x >> 3) | ((x & 7) << 3)) & 63;
            self.idct_permutation[i] = transpose(i);
            self.idct_scantable[i] = transpose(ZIGZAG_DIRECT[i] as usize);
        }

        /* initialize to an impossible value which will force a recalculation
         * in the first frame decode */
        for i in 0..3 {
            self.qps[i] = -1;
        }

        self.y_superblock_width = (self.width + 31) / 32;
        self.y_superblock_height = (self.height + 31) / 32;
        self.y_superblock_count = self.y_superblock_width * self.y_superblock_height;

        /* work out the dimensions for the C planes */
        let c_width = self.width >> self.chroma_x_shift;
        let c_height = self.height >> self.chroma_y_shift;
        self.c_superblock_width = (c_width + 31) / 32;
        self.c_superblock_height = (c_height + 31) / 32;
        self.c_superblock_count = self.c_superblock_width * self.c_superblock_height;

        self.superblock_count = self.y_superblock_count + (self.c_superblock_count * 2);
        self.u_superblock_start = self.y_superblock_count;
        self.v_superblock_start = self.u_superblock_start + self.c_superblock_count;

        self.macroblock_width = (self.width + 15) / 16;
        self.macroblock_height = (self.height + 15) / 16;
        self.macroblock_count = self.macroblock_width * self.macroblock_height;
        self.c_macroblock_width = (c_width + 15) / 16;
        self.c_macroblock_height = (c_height + 15) / 16;
        self.c_macroblock_count = self.c_macroblock_width * self.c_macroblock_height;
        self.yuv_macroblock_count = self.macroblock_count + 2 * self.c_macroblock_count;

        self.fragment_width[0] = self.width / FRAGMENT_PIXELS;
        self.fragment_height[0] = self.height / FRAGMENT_PIXELS;
        self.fragment_width[1] = self.fragment_width[0] >> self.chroma_x_shift;
        self.fragment_height[1] = self.fragment_height[0] >> self.chroma_y_shift;

        /* fragment count covers all 8x8 blocks for all 3 planes */
        let y_fragment_count = self.fragment_width[0] * self.fragment_height[0];
        let c_fragment_count = self.fragment_width[1] * self.fragment_height[1];
        self.fragment_count = y_fragment_count + 2 * c_fragment_count;
        self.fragment_start[1] = y_fragment_count;
        self.fragment_start[2] = y_fragment_count + c_fragment_count;

        if !self.theora_tables {
            for i in 0..64usize {
                self.coded_dc_scale_factor[0][i] = if self.version < 2 {
                    VP31_DC_SCALE_FACTOR[i] as u16
                } else {
                    VP4_Y_DC_SCALE_FACTOR[i] as u16
                };
                self.coded_dc_scale_factor[1][i] = if self.version < 2 {
                    VP31_DC_SCALE_FACTOR[i] as u16
                } else {
                    VP4_UV_DC_SCALE_FACTOR[i] as u16
                };
                self.coded_ac_scale_factor[i] = if self.version < 2 {
                    VP31_AC_SCALE_FACTOR[i] as u32
                } else {
                    VP4_AC_SCALE_FACTOR[i] as u32
                };
                self.base_matrix[0][i] = if self.version < 2 {
                    VP31_INTRA_Y_DEQUANT[i]
                } else {
                    VP4_GENERIC_DEQUANT[i]
                };
                self.base_matrix[1][i] = if self.version < 2 {
                    MJPEG_STD_CHROMINANCE_QUANT_TBL[i]
                } else {
                    VP4_GENERIC_DEQUANT[i]
                };
                self.base_matrix[2][i] = if self.version < 2 {
                    VP31_INTER_DEQUANT[i]
                } else {
                    VP4_GENERIC_DEQUANT[i]
                };
                self.filter_limit_values[i] = if self.version < 2 {
                    VP31_FILTER_LIMIT_VALUES[i]
                } else {
                    VP4_FILTER_LIMIT_VALUES[i]
                };
            }

            for inter in 0..2usize {
                for plane in 0..3usize {
                    self.qr_count[inter][plane] = 1;
                    self.qr_size[inter][plane][0] = 63;
                    self.qr_base[inter][plane][0] =
                        2 * inter as u16 + u16::from(plane != 0) * u16::from(inter == 0);
                    self.qr_base[inter][plane][1] = self.qr_base[inter][plane][0];
                }
            }
        }

        /* init VLC tables */
        let mut coeff_vlc: Vec<Option<VlcTable>> = Vec::with_capacity(80);
        if !self.theora_tables {
            let bias: &[[(u8, u8); 32]; 80] = if self.version >= 2 { &VP4_BIAS } else { &VP3_BIAS };
            for tab in bias.iter() {
                match vlc_from_pairs(11, tab) {
                    Ok(v) => coeff_vlc.push(Some(v)),
                    Err(e) => return e,
                }
            }
        } else {
            for i in 0..self.huffman_table.len() {
                let tab = &self.huffman_table[i];
                let nb = tab.nb_entries.min(32);
                let lens: Vec<i8> = tab.entries[..nb].iter().map(|e| e.len as i8).collect();
                let syms: Vec<i32> = tab.entries[..nb].iter().map(|e| i32::from(e.sym)).collect();
                match VlcTable::init_from_lengths(11, &lens, Some(&syms), 0) {
                    Ok(v) => coeff_vlc.push(Some(v)),
                    Err(e) => return e,
                }
            }
        }
        self.coeff_vlc = coeff_vlc;

        self.allocate_tables()
    }

    /// `allocate_tables`.
    fn allocate_tables(&mut self) -> i32 {
        self.free_tables();
        let y_fragment_count = (self.fragment_width[0] * self.fragment_height[0]) as usize;
        let c_fragment_count = (self.fragment_width[1] * self.fragment_height[1]) as usize;
        let fragment_count = self.fragment_count as usize;
        let superblock_count = self.superblock_count as usize;

        let yuv_mb = self.yuv_macroblock_count as usize;
        self.superblock_coding
            .resize(superblock_count.max(yuv_mb), 0);
        self.superblock_coding.fill_if_len(superblock_count.max(yuv_mb));
        self.all_fragments = vec![Vp3Fragment::default(); fragment_count];
        self.num_kf_coded_fragment = [-1; 3];
        self.coded_fragment_list = Default::default();
        self.coded_fragment_offsets = [0; 3];
        self.dct_tokens_base = vec![0i16; fragment_count * 64];
        self.motion_val = [
            vec![[0i8; 2]; y_fragment_count],
            vec![[0i8; 2]; c_fragment_count],
        ];
        self.superblock_fragments = vec![0i32; superblock_count * 16];
        self.macroblock_coding = vec![0u8; self.macroblock_count as usize + 1];
        self.dc_pred_row = vec![VP4Predictor::reset(); self.y_superblock_width as usize * 4];

        self.init_block_mapping();
        0
    }
}

trait FillIfLen {
    fn fill_if_len(&mut self, n: usize);
}

impl FillIfLen for Vec<u8> {
    fn fill_if_len(&mut self, n: usize) {
        if self.len() != n {
            self.resize(n, 0);
        }
    }
}

// ============================================================================
// Frame decode
// ============================================================================

impl Vp3State {
    /// `ff_progress_frame_get_buffer`: (re)allocate the working frame to the
    /// coded size and lay out the plane bases / strides.
    fn allocate_work_frame(&mut self) {
        let width = self.width as usize;
        let height = self.height as usize;
        let cx = self.chroma_x_shift as usize;
        let cy = self.chroma_y_shift as usize;
        let cw = width >> cx;
        let ch = height >> cy;
        if self.current.width != width
            || self.current.height != height
            || self.current.data[0].len() != width * height
            || self.current.data[1].len() != cw * ch
            || self.current.data[2].len() != cw * ch
        {
            self.current = RefFrame::new(width, height, cx, cy);
        }
        for i in 0..3usize {
            let plane_width = if i != 0 { cw } else { width };
            let plane_height = if i != 0 { ch } else { height };
            // flipped_image: top-down, positive stride, data_offset 0.
            // else: bottom-up, negative stride from the last row.
            self.stride[i] = if self.flipped_image {
                plane_width as isize
            } else {
                -(plane_width as isize)
            };
            self.data_offset[i] = if self.flipped_image {
                0
            } else {
                (plane_height - 1) * plane_width
            };
            self.plane_base[i] = PLANE_BASE;
        }
        self.last_slice_end = 0;
    }

    /// `vp3_decode_frame` body.  Returns the frames produced (zero for
    /// consumed header packets, one for a decoded frame) or the error.
    fn decode_frame(&mut self, buf: &[u8], pts: i64, duration: i64) -> Result<Vec<AVFrame>, i32> {
        let vlcs = static_vlcs();
        let mut gb = GetBitContext::init_get_bits(buf);

        if self.theora != 0 && gb.get_bits1() != 0 {
            let ptype = gb.get_bits(7);
            gb.skip_bits_long(6 * 8); /* "theora" */

            if ptype == 0 {
                self.decode_end();
                let mut ret = self.theora_decode_header(&mut gb);
                if ret >= 0 {
                    ret = self.decode_init(0);
                }
                if ret < 0 {
                    self.decode_end();
                    return Err(ret);
                }
                return Ok(Vec::new());
            } else if ptype == 2 {
                self.decode_end();
                let mut ret = self.theora_decode_tables(&mut gb);
                if ret >= 0 {
                    ret = self.decode_init(0);
                }
                if ret < 0 {
                    self.decode_end();
                    return Err(ret);
                }
                return Ok(Vec::new());
            }

            // "Header packet passed to frame decoder, skipping"
            return Err(-1);
        }

        self.keyframe = gb.get_bits1() == 0;
        if !self.has_tables() {
            return Err(-1);
        }
        if self.theora == 0 {
            gb.skip_bits(1);
        }

        let last_qps = self.qps;

        self.nqps = 0;
        loop {
            let q = gb.get_bits(6) as i32;
            self.qps[self.nqps as usize] = q;
            self.nqps += 1;
            if !(self.theora >= 0x030200 && self.nqps < 3 && gb.get_bits1() != 0) {
                break;
            }
        }
        for i in self.nqps as usize..3 {
            self.qps[i] = -1;
        }

        self.skip_loop_filter = self.filter_limit_values[(self.qps[0] & 63) as usize] == 0;

        if self.qps[0] != last_qps[0] {
            self.init_loop_filter();
        }

        for i in 0..self.nqps as usize {
            // reinit all dequantizers if the first one changed, because
            // the DC of the first quantizer must be used for all matrices
            if self.qps[i] != last_qps[i] || self.qps[0] != last_qps[0] {
                self.init_dequantizer(i);
            }
        }

        let width = self.width as usize;
        let height = self.height as usize;
        let cx = self.chroma_x_shift as usize;
        let cy = self.chroma_y_shift as usize;

        // ff_progress_frame_get_buffer(last_frame) + FFSWAP(last_frame, current_frame)
        let new_current = match self.last_frame.take() {
            Some(prev) => match Arc::try_unwrap(prev) {
                Ok(f) => f,
                Err(arc) => (*arc).clone(),
            },
            None => RefFrame {
                data: Default::default(),
                width: 0,
                height: 0,
                key: false,
            },
        };
        let old_current = std::mem::replace(&mut self.current, new_current);
        self.last_frame = Some(Arc::new(old_current));
        self.current.key = self.keyframe;

        if self.edge_emu_buffer.len() < 9 * 4096 * 2 {
            self.edge_emu_base = 8 * 4096;
            self.edge_emu_buffer = vec![0u8; 9 * 4096 * 2];
        }

        if self.keyframe {
            if self.theora == 0 {
                gb.skip_bits(4); /* width code */
                gb.skip_bits(4); /* height code */
                if self.version != 0 {
                    let version = gb.get_bits(5) as i32;
                    if version >= 2 && self.version < 2 {
                        // The build supports VP4; version is taken from the
                        // stream (keyframe header) as in upstream.
                    }
                    self.version = version;
                }
            }
            if self.version != 0 || self.theora != 0 {
                let _ = gb.get_bits1(); /* keyframe coding type */
                gb.skip_bits(2); /* reserved? */

                if self.version >= 2 {
                    let _mb_height = gb.get_bits(8);
                    let _mb_width = gb.get_bits(8);
                    let _mb_width_mul = gb.get_bits(5);
                    let _mb_width_div = gb.get_bits(3);
                    let _mb_height_mul = gb.get_bits(5);
                    let _mb_height_div = gb.get_bits(3);
                    let _ = gb.get_bits(2);
                }
            }
            // C: ff_progress_frame_replace(&s->golden_frame, &s->current_frame)
            // - the golden frame is the *decoded* keyframe, assigned after
            // render (see below).
        } else if self.golden_frame.is_none() {
            // "vp3: first frame not a keyframe"
            let mut golden = RefFrame::new(width, height, cx, cy);
            golden.key = true;
            let golden = Arc::new(golden);
            self.last_frame = Some(golden.clone());
        }

        self.all_fragments.fill(Vp3Fragment::default());
        // C rebuilds the non-keyframe list every frame and keeps the
        // keyframe list cached across frames (num_kf_coded_fragment).
        self.coded_fragment_list[1].clear();
        self.coded_fragment_offsets = [0; 3];

        let ret = if self.version < 2 {
            self.unpack_superblocks(&mut gb, vlcs)
        } else {
            self.vp4_unpack_macroblocks(&mut gb, vlcs)
        };
        if ret < 0 {
            return Err(ret);
        }
        let ret = self.unpack_modes(&mut gb, vlcs);
        if ret < 0 {
            return Err(ret);
        }
        let ret = self.unpack_vectors(&mut gb, vlcs);
        if ret != 0 {
            return Err(ret);
        }
        let ret = self.unpack_block_qpis(&mut gb, vlcs);
        if ret < 0 {
            return Err(ret);
        }

        let ret = if self.version < 2 {
            self.unpack_dct_coeffs(&mut gb)
        } else {
            self.vp4_unpack_dct_coeffs(&mut gb)
        };
        if ret < 0 {
            return Err(ret);
        }

        self.allocate_work_frame();

        // render_slice uses current_frame when last_frame / golden_frame is
        // not available yet (first frame).
        let mut last_frame = self.last_frame.clone().unwrap();
        if last_frame.data[0].is_empty() {
            last_frame = Arc::new(self.current.clone());
        }
        let mut golden_frame = match self.golden_frame.clone() {
            Some(g) => g,
            None => Arc::new(self.current.clone()),
        };
        if golden_frame.data[0].is_empty() {
            golden_frame = Arc::new(self.current.clone());
        }
        let c_sbh = self.c_superblock_height;
        for i in 0..c_sbh {
            self.render_slice(i, &last_frame, &golden_frame);
        }
        drop(last_frame);
        drop(golden_frame);

        // filter the last row
        if self.version < 2 {
            for i in 0..3usize {
                let row =
                    (self.height >> (3 + usize::from(i != 0) * self.chroma_y_shift as usize)) - 1;
                self.apply_loop_filter(i, row, row + 1);
            }
        }

        if self.keyframe {
            // C: golden_frame references the decoded keyframe.
            self.golden_frame = Some(Arc::new(self.current.clone()));
        }
        self.last_frame = None;

        let frame = self.build_output(pts, duration);
        Ok(vec![frame])
    }

    /// Output frame: planes in normal top-down order with cropping info.
    /// FFmpeg emits the full coded frame and reports crop via frame fields.
    fn build_output(&self, pts: i64, duration: i64) -> AVFrame {
        let width = self.width as usize;
        let height = self.height as usize;
        let cx = self.chroma_x_shift as usize;
        let cy = self.chroma_y_shift as usize;
        let mut frame = AVFrame::new();
        // FFmpeg's AVFrame width/height are the visible frame dimensions
        // (avctx->width/height after cropping); the planes keep the coded
        // size and linesize.
        frame.width = self.visible_width;
        frame.height = self.visible_height;
        frame.format = self.pix_fmt;
        frame.pts = pts;
        frame.pkt_duration = duration;
        for plane in 0..3usize {
            let pw = if plane != 0 { width >> cx } else { width };
            let ph = if plane != 0 { height >> cy } else { height };
            // The C decoder writes bitstream rows with a negative stride when
            // !flipped_image (Theora's origin is bottom-left), which places
            // the display image top-down in the frame buffer; the AVFrame is
            // then referenced as-is with a positive linesize. So the plane
            // buffer is already in display order here.
            let out = self.current.data[plane][..pw * ph].to_vec();
            frame.buf[plane] = Some(AVBuffer::from_bytes(&out));
            frame.linesize[plane] = pw as i32;
        }
        frame
    }
}

// ============================================================================
// Xiph header splitting (xiph.c)
// ============================================================================

/// `avpriv_split_xiph_headers`: returns the three header slices.
fn split_xiph_headers(extradata: &[u8], first_header_size: usize) -> Result<[&[u8]; 3], i32> {
    let n = extradata.len();
    if n >= 6 && u16::from_be_bytes([extradata[0], extradata[1]]) as usize == first_header_size {
        let mut lens = [0usize; 3];
        let mut starts = [0usize; 3];
        let mut off = 0usize;
        let mut overall_len = 6usize;
        for i in 0..3 {
            if off + 2 > n {
                return Err(AVERROR_INVALIDDATA);
            }
            lens[i] = u16::from_be_bytes([extradata[off], extradata[off + 1]]) as usize;
            off += 2;
            starts[i] = off;
            if lens[i] > n - off {
                return Err(AVERROR_INVALIDDATA);
            }
            off += lens[i];
            if overall_len > n - lens[i] {
                return Err(AVERROR_INVALIDDATA);
            }
            overall_len += lens[i];
        }
        Ok([
            &extradata[starts[0]..starts[0] + lens[0]],
            &extradata[starts[1]..starts[1] + lens[1]],
            &extradata[starts[2]..starts[2] + lens[2]],
        ])
    } else if n >= 3 && n < (i32::MAX - 0x1ff) as usize && extradata[0] == 2 {
        let mut pos = 1usize;
        let mut overall_len = 3usize;
        let mut lens = [0usize; 3];
        for i in 0..2 {
            let mut l = 0usize;
            while pos < n && extradata[pos] == 0xff {
                l += 0xff;
                overall_len += 0xff + 1;
                pos += 1;
            }
            if pos >= n || overall_len > n {
                return Err(AVERROR_INVALIDDATA);
            }
            l += extradata[pos] as usize;
            overall_len += extradata[pos] as usize;
            pos += 1;
            if overall_len > n {
                return Err(AVERROR_INVALIDDATA);
            }
            lens[i] = l;
        }
        let start0 = pos;
        lens[2] = n - overall_len;
        let s0 = &extradata[start0..start0 + lens[0]];
        let s1 = &extradata[start0 + lens[0]..start0 + lens[0] + lens[1]];
        let s2 = &extradata[start0 + lens[0] + lens[1]..start0 + lens[0] + lens[1] + lens[2]];
        Ok([s0, s1, s2])
    } else {
        Err(-1)
    }
}

// ============================================================================
// Public decoder
// ============================================================================

/// Theora / VP3 / VP4 decoder.
pub struct Vp3Decoder {
    codec_id: i32,
    s: Vp3State,
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl Default for Vp3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp3Decoder {
    /// Create a Theora/VP3 decoder.  The codec id defaults to
    /// `AV_CODEC_ID_THEORA`; `open` also honours `AVCodecParameters::codec_id`
    /// (so VP3 streams work with this constructor too).  Use
    /// [`Vp3Decoder::new_for`] to pick a codec without parameters.
    #[must_use]
    pub fn new() -> Self {
        Self::new_for(AV_CODEC_ID_THEORA)
    }

    /// Create a decoder for a specific codec id (`AV_CODEC_ID_THEORA`,
    /// `AV_CODEC_ID_VP3` or `AV_CODEC_ID_VP4`).
    #[must_use]
    pub fn new_for(codec_id: i32) -> Self {
        Self {
            codec_id,
            s: Vp3State::new(codec_id),
            par: None,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    /// The codec name ("theora", "vp3" or "vp4").
    #[must_use]
    pub fn codec_name(&self) -> &'static str {
        match self.codec_id {
            AV_CODEC_ID_VP4 => "vp4",
            AV_CODEC_ID_VP3 => "vp3",
            _ => "theora",
        }
    }

    /// Pixel format of decoded frames (AV_PIX_FMT_*), valid after `open`.
    #[must_use]
    pub fn pixel_format(&self) -> i32 {
        self.s.pix_fmt
    }

    /// `(coded_width, coded_height, visible_width, visible_height)`, valid
    /// after `open` (the coded size is the 16-aligned frame size).
    #[must_use]
    pub fn dimensions(&self) -> (i32, i32, i32, i32) {
        (
            self.s.coded_width,
            self.s.coded_height,
            self.s.visible_width,
            self.s.visible_height,
        )
    }

    /// Left/top crop offsets (upper-left origin) of the visible picture
    /// inside the coded frame.
    #[must_use]
    pub fn crop_offsets(&self) -> (usize, usize) {
        (self.s.offset_x, self.s.offset_y)
    }

    /// Theora frame rate (identification header), reduced; 0/1 if unknown.
    #[must_use]
    pub fn framerate(&self) -> rustmpeg_util::AVRational {
        self.s.framerate
    }

    /// Theora sample aspect ratio, reduced; 0/1 if unknown.
    #[must_use]
    pub fn sample_aspect_ratio(&self) -> rustmpeg_util::AVRational {
        self.s.sample_aspect_ratio
    }
}

impl Decoder for Vp3Decoder {
    /// Equivalent of the native init functions (`theora_decode_init` /
    /// `vp3_decode_init`).
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        if par.codec_id == AV_CODEC_ID_THEORA
            || par.codec_id == AV_CODEC_ID_VP3
            || par.codec_id == AV_CODEC_ID_VP4
        {
            self.codec_id = par.codec_id;
        }
        // A fresh open restarts the decoder.
        self.s.decode_end();
        self.s = Vp3State::new(self.codec_id);
        self.queue.clear();
        self.flushed = false;

        if self.codec_id == AV_CODEC_ID_THEORA {
            self.s.theora = 1;
            if par.extradata.is_empty() {
                return Err(-1);
            }
            let headers = split_xiph_headers(&par.extradata, 42)?;
            if self.s.theora_decode_init_headers(&headers) != 0 {
                return Err(-1);
            }
        } else {
            self.s.width = par.width;
            self.s.height = par.height;
            self.s.visible_width = par.width;
            self.s.visible_height = par.height;
        }
        let ret = self.s.decode_init(par.codec_tag);
        if ret < 0 {
            self.s.decode_end();
            return Err(ret);
        }
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                self.flushed = false;
                let data = pkt.data();
                match self.s.decode_frame(data, pkt.pts, pkt.duration) {
                    Ok(frames) => {
                        for f in frames {
                            self.queue.push_back(f);
                        }
                        Ok(())
                    }
                    // vp3_decode_frame returns the error to the caller; no
                    // frame is queued and the next packet starts afresh.
                    Err(e) => Err(e),
                }
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            Ok(f)
        } else if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.s.decode_flush();
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        self.codec_name()
    }
}

