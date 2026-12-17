//! Chinese AVS video (AVS1-P2, JiZhun profile) decoder.
//!
//! Literal port of `libavcodec/cavsdec.c`, `cavs.c`, `cavsdata.c`,
//! `cavs_parser.c` and `cavs.h` from FFmpeg release/9.1, together with the
//! C DSP routines it calls (`cavsdsp.c`, the 8-bit `h264chroma` MC, the
//! `qpeldsp` pixel copy primitives and `videodsp`'s `emulated_edge_mc`).
//!
//! Differences from C are confined to memory safety: every pixel access is
//! bounds checked (out-of-range reads yield 0, writes are dropped), all
//! arithmetic that could overflow uses wrapping operations, and malformed
//! bitstreams surface as `AVERROR_INVALIDDATA` instead of undefined
//! behaviour. For valid streams the decoded pixels are identical.
//!
//! Supported: AVS1-P2 JiZhun profile (`profile_id == 0x20`), yuv420p output,
//! progressive and field-structured pictures, low-delay and reordering
//! streams, I/P/B macroblock types including B direct/symmetric modes.
//! Limits inherited from upstream: non-JiZhun profiles (including AVS+) are
//! rejected with `AVERROR_PATCHWELCOME`; the chroma-format field is ignored
//! and output is always 4:2:0; slice weighting (weighted prediction) is
//! parsed but not applied (the C decoder only logs); and `avctx->framerate`
//! has no place on the Rust frame, so the frame-rate code is parsed and
//! discarded.

use rustmpeg_bitstream::golomb::{get_se_golomb, get_ue_golomb, get_ue_golomb_31};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CAVS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder, Parser};
use rustmpeg_util::char::{av_clip, av_clip_uint8};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};

use crate::cavs_tables::{
    ALPHA_TAB, BETA_TAB, CBP_TAB, CHROMA_DEC, CHROMA_QP, DEQUANT_MUL, DEQUANT_SHIFT, Dec2dvlc,
    INTER_DEC, INTRA_DEC, LEFT_MODIFIER_C, LEFT_MODIFIER_L, MV_SCAN, PARTITION_FLAGS, SCAN3X3,
    TC_TAB, TOP_MODIFIER_C, TOP_MODIFIER_L, ZIGZAG_DIRECT,
};

// Start codes (cavs.h).
const SLICE_MAX_START_CODE: u32 = 0x0000_01af;
const EXT_START_CODE: u32 = 0x0000_01b5;
const USER_START_CODE: u32 = 0x0000_01b2;
const CAVS_START_CODE: u32 = 0x0000_01b0;
const PIC_I_START_CODE: u32 = 0x0000_01b3;
const PIC_PB_START_CODE: u32 = 0x0000_01b6;

// Neighbour availability flags.
const A_AVAIL: i32 = 1;
const B_AVAIL: i32 = 2;
const C_AVAIL: i32 = 4;
const D_AVAIL: i32 = 8;

const NOT_AVAIL: i16 = -1;
const REF_INTRA: i16 = -2;
const REF_DIR: i16 = -3;

const ESCAPE_CODE: u32 = 59;

const FWD0: u8 = 0x01;
const FWD1: u8 = 0x02;
const BWD0: u8 = 0x04;
const BWD1: u8 = 0x08;
const SYM0: u8 = 0x10;
const SYM1: u8 = 0x20;
const SPLITH: u8 = 0x40;
const SPLITV: u8 = 0x80;

const MV_BWD_OFFS: usize = 12;
const MV_STRIDE: usize = 4;

// enum cavs_mb
const I_8X8: i32 = 0;
const P_SKIP: i32 = 1;
const P_16X16: i32 = 2;
const P_16X8: i32 = 3;
const P_8X16: i32 = 4;
const P_8X8: i32 = 5;
const B_SKIP: i32 = 6;
const B_DIRECT: i32 = 7;
const B_FWD_16X16: i32 = 8;
const B_BWD_16X16: i32 = 9;
const B_SYM_16X16: i32 = 10;
const B_8X8: i32 = 29;

// enum cavs_sub_mb
const B_SUB_DIRECT: u32 = 0;
const B_SUB_FWD: u32 = 1;
const B_SUB_BWD: u32 = 2;
const B_SUB_SYM: u32 = 3;

// enum cavs_intra_luma
const INTRA_L_VERT: usize = 0;
const INTRA_L_HORIZ: usize = 1;
const INTRA_L_LP: usize = 2;
const INTRA_L_DOWN_LEFT: usize = 3;
const INTRA_L_DOWN_RIGHT: usize = 4;
const INTRA_L_LP_LEFT: usize = 5;
const INTRA_L_LP_TOP: usize = 6;
const INTRA_L_DC_128: usize = 7;

// enum cavs_intra_chroma
const INTRA_C_LP: usize = 0;
const INTRA_C_HORIZ: usize = 1;
const INTRA_C_VERT: usize = 2;
const INTRA_C_PLANE: usize = 3;
const INTRA_C_LP_LEFT: usize = 4;
const INTRA_C_LP_TOP: usize = 5;
const INTRA_C_DC_128: usize = 6;

// enum cavs_mv_pred
const MV_PRED_MEDIAN: i32 = 0;
const MV_PRED_LEFT: i32 = 1;
const MV_PRED_TOP: i32 = 2;
const MV_PRED_TOPRIGHT: i32 = 3;
const MV_PRED_PSKIP: i32 = 4;
const MV_PRED_BSKIP: i32 = 5;

// enum cavs_block
const BLK_16X16: i32 = 0;
const BLK_16X8: i32 = 1;
const BLK_8X16: i32 = 2;
const BLK_8X8: i32 = 3;

// enum cavs_mv_loc
const MV_FWD_D3: usize = 0;
const MV_FWD_B2: usize = 1;
const MV_FWD_B3: usize = 2;
const MV_FWD_C2: usize = 3;
const MV_FWD_A1: usize = 4;
const MV_FWD_X0: usize = 5;
const MV_FWD_X1: usize = 6;
const MV_FWD_A3: usize = 8;
const MV_FWD_X2: usize = 9;
const MV_FWD_X3: usize = 10;
const MV_BWD_D3: usize = MV_BWD_OFFS;
const MV_BWD_B2: usize = MV_BWD_OFFS + 1;
const MV_BWD_B3: usize = MV_BWD_OFFS + 2;
const MV_BWD_C2: usize = MV_BWD_OFFS + 3;
const MV_BWD_A1: usize = MV_BWD_OFFS + 4;
const MV_BWD_X0: usize = MV_BWD_OFFS + 5;
const MV_BWD_X1: usize = MV_BWD_OFFS + 6;
#[allow(dead_code)]
const MV_BWD_A3: usize = MV_BWD_OFFS + 8;
const MV_BWD_X2: usize = MV_BWD_OFFS + 9;
const MV_BWD_X3: usize = MV_BWD_OFFS + 10;

// AV_PICTURE_TYPE_* (libavutil/avutil.h).
const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_P: i32 = 2;
const AV_PICTURE_TYPE_B: i32 = 3;

/// `cavs_vector`.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct CavsVector {
    x: i16,
    y: i16,
    dist: i16,
    ref_: i16,
}

impl CavsVector {
    const fn new(x: i16, y: i16, dist: i16, ref_: i16) -> Self {
        Self { x, y, dist, ref_ }
    }
}

/// `CAVS_DIR_MV`.
const CAVS_DIR_MV: CavsVector = CavsVector::new(0, 0, 1, REF_DIR);
/// `CAVS_INTRA_MV`.
const CAVS_INTRA_MV: CavsVector = CavsVector::new(0, 0, 1, REF_INTRA);
/// `un_mv`.
const UN_MV: CavsVector = CavsVector::new(0, 0, 1, NOT_AVAIL);

/// One decoded frame buffer: Y, U and V planes in a single allocation.
#[derive(Clone, Default)]
struct FrameBuf {
    data: Vec<u8>,
    l_stride: usize,
    c_stride: usize,
    y_size: usize,
    c_size: usize,
}

impl FrameBuf {
    fn new(mb_width: usize, mb_height: usize) -> Self {
        let width = mb_width * 16;
        let height = mb_height * 16;
        let l_stride = width;
        let c_stride = width / 2;
        let y_size = l_stride * height;
        let c_size = c_stride * (height / 2);
        Self {
            data: vec![0u8; y_size + 2 * c_size],
            l_stride,
            c_stride,
            y_size,
            c_size,
        }
    }

    #[inline]
    fn u_off(&self) -> usize {
        self.y_size
    }

    #[inline]
    fn v_off(&self) -> usize {
        self.y_size + self.c_size
    }

    fn take(&mut self) -> Self {
        std::mem::take(self)
    }
}

/// One DPB slot: `AVSFrame { AVFrame *f; int poc; }`. The poc survives an
/// `av_frame_unref` of the frame, exactly like the C struct.
#[derive(Clone, Default)]
struct DpbEntry {
    frame: Option<FrameBuf>,
    poc: i32,
}

/// `AVSContext`.
struct Cavs {
    // sequence header
    width: i32,
    height: i32,
    mb_width: usize,
    mb_height: usize,
    low_delay: i32,
    profile: i32,
    level: i32,
    aspect_ratio: i32,
    stream_revision: i32,
    // picture header
    progressive: i32,
    pic_structure: i32,
    skip_mode_flag: i32,
    loop_filter_disable: i32,
    alpha_offset: i32,
    beta_offset: i32,
    ref_flag: i32,
    // macroblock state
    mbx: usize,
    mby: usize,
    mbidx: usize,
    flags: i32,
    stc: u32,
    cy: usize,
    cu: usize,
    cv: usize,
    left_qp: i32,
    top_qp: Vec<u8>,
    mv: [CavsVector; 24],
    top_mv: [Vec<CavsVector>; 2],
    col_mv: Vec<CavsVector>,
    pred_mode_y: [i32; 9],
    top_pred_y: Vec<i32>,
    l_stride: usize,
    c_stride: usize,
    luma_scan: [usize; 4],
    qp: i32,
    qp_fixed: i32,
    pic_qp_fixed: i32,
    cbp: i32,
    permutated_scantable: [u8; 64],
    // borders kept for intra prediction / deblocking
    top_border_y: Vec<u8>,
    top_border_u: Vec<u8>,
    top_border_v: Vec<u8>,
    left_border_y: [u8; 26],
    left_border_u: [u8; 10],
    left_border_v: [u8; 10],
    intern_border_y: [u8; 26],
    topleft_border_y: u8,
    topleft_border_u: u8,
    topleft_border_v: u8,
    // reference bookkeeping
    col_type_base: Vec<u8>,
    sym_factor: i32,
    direct_den: [i32; 2],
    scale_den: [i32; 2],
    dist: [i32; 2],
    edge_emu_buffer: Vec<u8>,
    got_keyframe: bool,
    // frames
    cur: FrameBuf,
    cur_poc: i32,
    cur_pict_type: i32,
    dpb: [DpbEntry; 2],
}

impl Default for Cavs {
    fn default() -> Self {
        let mut mv = [CavsVector::default(); 24];
        // ff_cavs_init(): h->mv[7] = h->mv[19] = un_mv;
        mv[7] = UN_MV;
        mv[19] = UN_MV;
        Self {
            width: 0,
            height: 0,
            mb_width: 0,
            mb_height: 0,
            low_delay: 0,
            profile: 0,
            level: 0,
            aspect_ratio: 0,
            stream_revision: 0,
            progressive: 0,
            pic_structure: 0,
            skip_mode_flag: 0,
            loop_filter_disable: 0,
            alpha_offset: 0,
            beta_offset: 0,
            ref_flag: 0,
            mbx: 0,
            mby: 0,
            mbidx: 0,
            flags: 0,
            stc: 0,
            cy: 0,
            cu: 0,
            cv: 0,
            left_qp: 0,
            top_qp: Vec::new(),
            mv,
            top_mv: [Vec::new(), Vec::new()],
            col_mv: Vec::new(),
            pred_mode_y: [0; 9],
            top_pred_y: Vec::new(),
            l_stride: 0,
            c_stride: 0,
            luma_scan: [0, 8, 0, 0],
            qp: 0,
            qp_fixed: 0,
            pic_qp_fixed: 0,
            cbp: 0,
            permutated_scantable: ZIGZAG_DIRECT,
            top_border_y: Vec::new(),
            top_border_u: Vec::new(),
            top_border_v: Vec::new(),
            left_border_y: [0; 26],
            left_border_u: [0; 10],
            left_border_v: [0; 10],
            intern_border_y: [0; 26],
            topleft_border_y: 0,
            topleft_border_u: 0,
            topleft_border_v: 0,
            col_type_base: Vec::new(),
            sym_factor: 0,
            direct_den: [0; 2],
            scale_den: [0; 2],
            dist: [0; 2],
            edge_emu_buffer: Vec::new(),
            got_keyframe: false,
            cur: FrameBuf::default(),
            cur_poc: 0,
            cur_pict_type: 0,
            dpb: [DpbEntry::default(), DpbEntry::default()],
        }
    }
}

// ---------------------------------------------------------------------------
// small pixel helpers (bounds-checked stand-ins for raw pointer accesses)
// ---------------------------------------------------------------------------

#[inline]
fn pix(src: &[u8], off: isize) -> i32 {
    if off < 0 {
        return 0;
    }
    src.get(off as usize).copied().unwrap_or(0) as i32
}

#[inline]
fn put_px(dst: &mut [u8], off: usize, v: i32) {
    if let Some(p) = dst.get_mut(off) {
        *p = v as u8;
    }
}

#[inline]
fn put_u8(dst: &mut [u8], off: isize, v: i32) {
    if off >= 0 {
        put_px(dst, off as usize, v);
    }
}

#[inline]
fn crop(v: i32) -> i32 {
    v.clamp(0, 255)
}

// ---------------------------------------------------------------------------
// videodsp: emulated_edge_mc (8-bit)
// ---------------------------------------------------------------------------

/// `emulated_edge_mc_8`: copy a `block_w x block_h` block starting at
/// `(src_x, src_y)` of a `w x h` picture into `buf` (linesize
/// `buf_linesize`), replicating the edge pixels. `src_off` is the index of
/// `(src_x, src_y)` inside `src`; all reads are bounds checked.
#[allow(clippy::too_many_arguments)]
fn emulated_edge_mc(
    buf: &mut [u8],
    buf_linesize: usize,
    src: &[u8],
    src_off: isize,
    src_linesize: isize,
    block_w: usize,
    block_h: usize,
    mut src_x: i32,
    mut src_y: i32,
    w: i32,
    h: i32,
) {
    if w == 0 || h == 0 {
        return;
    }
    let mut off = src_off;
    if src_y >= h {
        off -= src_y as isize * src_linesize;
        off += (h - 1) as isize * src_linesize;
        src_y = h - 1;
    } else if src_y <= -(block_h as i32) {
        off -= src_y as isize * src_linesize;
        off += (1 - block_h as i32) as isize * src_linesize;
        src_y = 1 - block_h as i32;
    }
    if src_x >= w {
        off -= (1 + src_x - w) as isize;
        src_x = w - 1;
    } else if src_x <= -(block_w as i32) {
        off += (1 - block_w as i32 - src_x) as isize;
        src_x = 1 - block_w as i32;
    }

    let start_y = 0.max(-src_y) as usize;
    let start_x = 0.max(-src_x) as usize;
    let end_y = block_h.min((h - src_y) as usize);
    let end_x = block_w.min((w - src_x) as usize);

    let ww = end_x.saturating_sub(start_x);
    off += start_y as isize * src_linesize + start_x as isize;
    let mut buf_pos = start_x;

    let copy_row = |src: &[u8], off: isize, buf: &mut [u8], buf_pos: usize, n: usize| {
        for k in 0..n {
            let v = pix(src, off + k as isize) as u8;
            put_px(buf, buf_pos + k, v as i32);
        }
    };

    // top
    let mut y = 0usize;
    while y < start_y {
        copy_row(src, off, buf, buf_pos, ww);
        buf_pos += buf_linesize;
        y += 1;
    }
    // copy existing part
    while y < end_y {
        copy_row(src, off, buf, buf_pos, ww);
        off += src_linesize;
        buf_pos += buf_linesize;
        y += 1;
    }
    // bottom
    off -= src_linesize;
    while y < block_h {
        copy_row(src, off, buf, buf_pos, ww);
        buf_pos += buf_linesize;
        y += 1;
    }
    // left / right replication
    let mut row_start =
        buf_pos as isize - block_h as isize * buf_linesize as isize - start_x as isize;
    for _ in 0..block_h {
        if row_start >= 0 {
            let rs = row_start as usize;
            let base = pix(buf, rs as isize + start_x as isize);
            for x in 0..start_x {
                put_px(buf, rs + x, base);
            }
            let edge = if end_x >= 1 {
                pix(buf, rs as isize + end_x as isize - 1)
            } else {
                0
            };
            for x in end_x..block_w {
                put_px(buf, rs + x, edge);
            }
        }
        row_start += buf_linesize as isize;
    }
}

// ---------------------------------------------------------------------------
// h264chroma: 8-bit chroma motion compensation (h264chroma_template.c)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn h264_chroma_mc(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: isize,
    h: usize,
    x: i32,
    y: i32,
    width: usize,
    avg: bool,
) {
    let a = (8 - x) * (8 - y);
    let b = x * (8 - y);
    let c = (8 - x) * y;
    let d = x * y;
    for i in 0..h {
        for j in 0..width {
            // The non-D path indexes either the next column or the next row.
            let v = if d != 0 {
                a * pix(src, src_off + i as isize * src_stride + j as isize)
                    + b * pix(src, src_off + i as isize * src_stride + j as isize + 1)
                    + c * pix(src, src_off + (i as isize + 1) * src_stride + j as isize)
                    + d * pix(
                        src,
                        src_off + (i as isize + 1) * src_stride + j as isize + 1,
                    )
            } else if b + c != 0 {
                let e = b + c;
                let (dy, dx): (isize, isize) = if c != 0 { (1, 0) } else { (0, 1) };
                a * pix(src, src_off + i as isize * src_stride + j as isize)
                    + e * pix(
                        src,
                        src_off + (i as isize + dy) * src_stride + j as isize + dx,
                    )
            } else {
                a * pix(src, src_off + i as isize * src_stride + j as isize)
            };
            let out = (v + 32) >> 6;
            let pos = dst_off + i * dst_stride + j;
            let cur = dst.get(pos).copied().unwrap_or(0) as i32;
            let val = if avg { (cur + out + 1) >> 1 } else { out };
            put_px(dst, pos, val);
        }
    }
}

// ---------------------------------------------------------------------------
// qpeldsp / cavsdsp: luma quarter-pel motion compensation
// ---------------------------------------------------------------------------

const HPEL: [i32; 6] = [0, -1, 5, 5, -1, 0];
const QPEL_L: [i32; 6] = [-1, -2, 96, 42, -7, 0];
const QPEL_R: [i32; 6] = [0, -7, 42, 96, -2, -1];

/// One entry of the 16-entry qpel function table: which filters to run and
/// how to round/clip the result. `full` adds `64 * src` (the "egpr" variants).
struct QpelOp {
    h: Option<[i32; 6]>,
    v: Option<[i32; 6]>,
    shift: u32,
    round: i32,
    full: bool,
    full_dy: usize,
    full_dx: usize,
}

const QPEL_COPY: QpelOp = QpelOp {
    h: None,
    v: None,
    shift: 0,
    round: 0,
    full: false,
    full_dy: 0,
    full_dx: 0,
};
const QPEL_OPS: [QpelOp; 16] = [
    // 0: mc00 (handled as a plain copy)
    QPEL_COPY,
    // 1: mc10 h qpel_l
    QpelOp {
        h: Some(QPEL_L),
        v: None,
        shift: 7,
        round: 64,
        full: false,
        full_dy: 0,
        full_dx: 0,
    },
    // 2: mc20 h hpel
    QpelOp {
        h: Some(HPEL),
        v: None,
        shift: 3,
        round: 4,
        full: false,
        full_dy: 0,
        full_dx: 0,
    },
    // 3: mc30 h qpel_r
    QpelOp {
        h: Some(QPEL_R),
        v: None,
        shift: 7,
        round: 64,
        full: false,
        full_dy: 0,
        full_dx: 0,
    },
    // 4: mc01 v qpel_l
    QpelOp {
        h: None,
        v: Some(QPEL_L),
        shift: 7,
        round: 64,
        full: false,
        full_dy: 0,
        full_dx: 0,
    },
    // 5: mc11 hv egpr (full)
    QpelOp {
        h: Some(HPEL),
        v: Some(HPEL),
        shift: 7,
        round: 64,
        full: true,
        full_dy: 0,
        full_dx: 0,
    },
    // 6: mc21 hv ff
    QpelOp {
        h: Some(HPEL),
        v: Some(QPEL_L),
        shift: 10,
        round: 512,
        full: false,
        full_dy: 0,
        full_dx: 0,
    },
    // 7: mc31 hv egpr (full, src+1)
    QpelOp {
        h: Some(HPEL),
        v: Some(HPEL),
        shift: 7,
        round: 64,
        full: true,
        full_dy: 0,
        full_dx: 1,
    },
    // 8: mc02 v hpel
    QpelOp {
        h: None,
        v: Some(HPEL),
        shift: 3,
        round: 4,
        full: false,
        full_dy: 0,
        full_dx: 0,
    },
    // 9: mc12 hv ii
    QpelOp {
        h: Some(QPEL_L),
        v: Some(HPEL),
        shift: 10,
        round: 512,
        full: false,
        full_dy: 0,
        full_dx: 0,
    },
    // 10: mc22 hv jj
    QpelOp {
        h: Some(HPEL),
        v: Some(HPEL),
        shift: 6,
        round: 32,
        full: false,
        full_dy: 0,
        full_dx: 0,
    },
    // 11: mc32 hv kk
    QpelOp {
        h: Some(QPEL_R),
        v: Some(HPEL),
        shift: 10,
        round: 512,
        full: false,
        full_dy: 0,
        full_dx: 0,
    },
    // 12: mc03 v qpel_r
    QpelOp {
        h: None,
        v: Some(QPEL_R),
        shift: 7,
        round: 64,
        full: false,
        full_dy: 0,
        full_dx: 0,
    },
    // 13: mc13 hv egpr (full, src+stride)
    QpelOp {
        h: Some(HPEL),
        v: Some(HPEL),
        shift: 7,
        round: 64,
        full: true,
        full_dy: 1,
        full_dx: 0,
    },
    // 14: mc23 hv qq
    QpelOp {
        h: Some(HPEL),
        v: Some(QPEL_R),
        shift: 10,
        round: 512,
        full: false,
        full_dy: 0,
        full_dx: 0,
    },
    // 15: mc33 hv egpr (full, src+stride+1)
    QpelOp {
        h: Some(HPEL),
        v: Some(HPEL),
        shift: 7,
        round: 64,
        full: true,
        full_dy: 1,
        full_dx: 1,
    },
];

/// Output write for the qpel filters: `cm[...]` clip then optional average.
#[inline]
fn qpel_out(dst: &[u8], pos: usize, v: i32, avg: bool) -> i32 {
    let n = crop(v);
    if avg {
        let cur = dst.get(pos).copied().unwrap_or(0) as i32;
        (cur + n + 1) >> 1
    } else {
        n
    }
}

/// `cavs_filt8_{h,v,hv}_*` for one 8x8 block. `xy` is `(mx&3) | ((my&3)<<2)`.
#[allow(clippy::too_many_arguments)]
fn cavs_qpel8(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: isize,
    xy: usize,
    avg: bool,
) {
    if xy == 0 {
        // ff_put/avg_pixels8x8_c
        for y in 0..8 {
            for x in 0..8 {
                let v = pix(src, src_off + y as isize * src_stride + x as isize);
                let pos = dst_off + y * dst_stride + x;
                let o = if avg {
                    let cur = dst.get(pos).copied().unwrap_or(0) as i32;
                    (cur + v + 1) >> 1
                } else {
                    v
                };
                put_px(dst, pos, o);
            }
        }
        return;
    }
    let op = &QPEL_OPS[xy & 15];
    match (op.h, op.v) {
        (Some(hc), None) => {
            for y in 0..8 {
                for x in 0..8 {
                    let mut b = 0i32;
                    for (k, &c) in hc.iter().enumerate() {
                        b += c * pix(
                            src,
                            src_off + y as isize * src_stride + x as isize + k as isize - 2,
                        );
                    }
                    let v = (b + op.round) >> op.shift;
                    let pos = dst_off + y * dst_stride + x;
                    let o = qpel_out(dst, pos, v, avg);
                    put_px(dst, pos, o);
                }
            }
        }
        (None, Some(vc)) => {
            for y in 0..8 {
                for x in 0..8 {
                    let mut b = 0i32;
                    for (k, &c) in vc.iter().enumerate() {
                        b += c * pix(
                            src,
                            src_off + (y as isize + k as isize - 2) * src_stride + x as isize,
                        );
                    }
                    let v = (b + op.round) >> op.shift;
                    let pos = dst_off + y * dst_stride + x;
                    let o = qpel_out(dst, pos, v, avg);
                    put_px(dst, pos, o);
                }
            }
        }
        (Some(hc), Some(vc)) => {
            // Horizontal pass into a 13x8 int16 temp buffer (as C).
            let mut temp = [[0i32; 8]; 13];
            for r in 0..13 {
                for x in 0..8 {
                    let mut b = 0i32;
                    for (k, &c) in hc.iter().enumerate() {
                        b += c * pix(
                            src,
                            src_off + (r as isize - 2) * src_stride + x as isize + k as isize - 2,
                        );
                    }
                    temp[r][x] = b as i16 as i32;
                }
            }
            for y in 0..8 {
                for x in 0..8 {
                    let mut b = 0i32;
                    for (k, &c) in vc.iter().enumerate() {
                        b += c * temp[y + k][x];
                    }
                    if op.full {
                        b += 64
                            * pix(
                                src,
                                src_off
                                    + (y + op.full_dy) as isize * src_stride
                                    + (x + op.full_dx) as isize,
                            );
                    }
                    let v = (b + op.round) >> op.shift;
                    let pos = dst_off + y * dst_stride + x;
                    let o = qpel_out(dst, pos, v, avg);
                    put_px(dst, pos, o);
                }
            }
        }
        _ => {}
    }
}

/// `cavs_filt16_*`: four 8x8 quadrants.
#[allow(clippy::too_many_arguments)]
fn cavs_qpel16(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: isize,
    xy: usize,
    avg: bool,
) {
    for dy in 0..2 {
        for dx in 0..2 {
            cavs_qpel8(
                dst,
                dst_off + dy * 8 * dst_stride + dx * 8,
                dst_stride,
                src,
                src_off + dy as isize * 8 * src_stride + dx as isize * 8,
                src_stride,
                xy,
                avg,
            );
        }
    }
}

/// Dispatch on block size (16 or 8 wide).
#[allow(clippy::too_many_arguments)]
fn cavs_qpel(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: isize,
    src_stride: isize,
    size: usize,
    xy: usize,
    avg: bool,
) {
    if size == 16 {
        cavs_qpel16(dst, dst_off, dst_stride, src, src_off, src_stride, xy, avg);
    } else {
        cavs_qpel8(dst, dst_off, dst_stride, src, src_off, src_stride, xy, avg);
    }
}

// ---------------------------------------------------------------------------
// cavsdsp: inverse transform (cavs_idct8_add_c)
// ---------------------------------------------------------------------------

fn cavs_idct8_add(dst: &mut [u8], dst_off: usize, stride: usize, block: &mut [i16; 64]) {
    let mut src = *block;

    src[0] = src[0].wrapping_add(8);

    for i in 0..8 {
        let s = |j: usize| src[i * 8 + j] as i32;
        let a0 = 3 * s(1) - 2 * s(7);
        let a1 = 3 * s(3) + 2 * s(5);
        let a2 = 2 * s(3) - 3 * s(5);
        let a3 = 2 * s(1) + 3 * s(7);

        let b4 = 2 * (a0 + a1 + a3) + a1;
        let b5 = 2 * (a0 - a1 + a2) + a0;
        let b6 = 2 * (a3 - a2 - a1) + a3;
        let b7 = 2 * (a0 - a2 - a3) - a2;

        let a7 = 4 * s(2) - 10 * s(6);
        let a6 = 4 * s(6) + 10 * s(2);
        let a5 = 8 * (s(0) - s(4)) + 4;
        let a4 = 8 * (s(0) + s(4)) + 4;

        let b0 = a4 + a6;
        let b1 = a5 + a7;
        let b2 = a5 - a7;
        let b3 = a4 - a6;

        src[i * 8] = ((b0 + b4) >> 3) as i16;
        src[i * 8 + 1] = ((b1 + b5) >> 3) as i16;
        src[i * 8 + 2] = ((b2 + b6) >> 3) as i16;
        src[i * 8 + 3] = ((b3 + b7) >> 3) as i16;
        src[i * 8 + 4] = ((b3 - b7) >> 3) as i16;
        src[i * 8 + 5] = ((b2 - b6) >> 3) as i16;
        src[i * 8 + 6] = ((b1 - b5) >> 3) as i16;
        src[i * 8 + 7] = ((b0 - b4) >> 3) as i16;
    }
    for i in 0..8 {
        let s = |j: usize| src[j * 8 + i] as i32;
        let a0 = 3 * s(1) - 2 * s(7);
        let a1 = 3 * s(3) + 2 * s(5);
        let a2 = 2 * s(3) - 3 * s(5);
        let a3 = 2 * s(1) + 3 * s(7);

        let b4 = 2 * (a0 + a1 + a3) + a1;
        let b5 = 2 * (a0 - a1 + a2) + a0;
        let b6 = 2 * (a3 - a2 - a1) + a3;
        let b7 = 2 * (a0 - a2 - a3) - a2;

        let a7 = 4 * s(2) - 10 * s(6);
        let a6 = 4 * s(6) + 10 * s(2);
        let a5 = 8 * (s(0) - s(4));
        let a4 = 8 * (s(0) + s(4));

        let b0 = a4 + a6;
        let b1 = a5 + a7;
        let b2 = a5 - a7;
        let b3 = a4 - a6;

        let vals = [
            (b0 + b4) >> 7,
            (b1 + b5) >> 7,
            (b2 + b6) >> 7,
            (b3 + b7) >> 7,
            (b3 - b7) >> 7,
            (b2 - b6) >> 7,
            (b1 - b5) >> 7,
            (b0 - b4) >> 7,
        ];
        for (y, &v) in vals.iter().enumerate() {
            let pos = dst_off + y * stride + i;
            let cur = dst.get(pos).copied().unwrap_or(0) as i32;
            put_px(dst, pos, av_clip_uint8(cur + v) as i32);
        }
    }
}

// ---------------------------------------------------------------------------
// cavs.c: in-loop deblocking filter
// ---------------------------------------------------------------------------

#[inline]
fn lf_get(d: &[u8], off: isize) -> i32 {
    pix(d, off)
}

#[inline]
fn lf_set(d: &mut [u8], off: isize, v: i32) {
    put_u8(d, off, v);
}

fn loop_filter_l2(d: &mut [u8], base: isize, stride: isize, alpha: i32, beta: i32) {
    let p0 = lf_get(d, base - stride);
    let q0 = lf_get(d, base);
    if (p0 - q0).abs() < alpha
        && (lf_get(d, base - 2 * stride) - p0).abs() < beta
        && (lf_get(d, base + stride) - q0).abs() < beta
    {
        let s = p0 + q0 + 2;
        let alpha2 = (alpha >> 2) + 2;
        let p1 = lf_get(d, base - 2 * stride);
        let q1 = lf_get(d, base + stride);
        if (lf_get(d, base - 3 * stride) - p0).abs() < beta && (p0 - q0).abs() < alpha2 {
            lf_set(d, base - stride, (p1 + p0 + s) >> 2);
            lf_set(d, base - 2 * stride, (2 * p1 + s) >> 2);
        } else {
            lf_set(d, base - stride, (2 * p1 + s) >> 2);
        }
        if (lf_get(d, base + 2 * stride) - q0).abs() < beta && (q0 - p0).abs() < alpha2 {
            lf_set(d, base, (q1 + q0 + s) >> 2);
            lf_set(d, base + stride, (2 * q1 + s) >> 2);
        } else {
            lf_set(d, base, (2 * q1 + s) >> 2);
        }
    }
}

fn loop_filter_l1(d: &mut [u8], base: isize, stride: isize, alpha: i32, beta: i32, tc: i32) {
    let p0 = lf_get(d, base - stride);
    let q0 = lf_get(d, base);
    let p1 = lf_get(d, base - 2 * stride);
    let q1 = lf_get(d, base + stride);
    if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
        let delta = av_clip(((q0 - p0) * 3 + p1 - q1 + 4) >> 3, -tc, tc);
        let np0 = av_clip_uint8(p0 + delta) as i32;
        let nq0 = av_clip_uint8(q0 - delta) as i32;
        lf_set(d, base - stride, np0);
        lf_set(d, base, nq0);
        let p2 = lf_get(d, base - 3 * stride);
        if (p2 - p0).abs() < beta {
            let delta2 = av_clip(((np0 - p1) * 3 + p2 - nq0 + 4) >> 3, -tc, tc);
            lf_set(d, base - 2 * stride, av_clip_uint8(p1 + delta2) as i32);
        }
        let q2 = lf_get(d, base + 2 * stride);
        if (q2 - q0).abs() < beta {
            let delta2 = av_clip(((q1 - nq0) * 3 + np0 - q2 + 4) >> 3, -tc, tc);
            lf_set(d, base + stride, av_clip_uint8(q1 - delta2) as i32);
        }
    }
}

fn loop_filter_c2(d: &mut [u8], base: isize, stride: isize, alpha: i32, beta: i32) {
    let p0 = lf_get(d, base - stride);
    let q0 = lf_get(d, base);
    if (p0 - q0).abs() < alpha
        && (lf_get(d, base - 2 * stride) - p0).abs() < beta
        && (lf_get(d, base + stride) - q0).abs() < beta
    {
        let s = p0 + q0 + 2;
        let alpha2 = (alpha >> 2) + 2;
        let p1 = lf_get(d, base - 2 * stride);
        let q1 = lf_get(d, base + stride);
        if (lf_get(d, base - 3 * stride) - p0).abs() < beta && (p0 - q0).abs() < alpha2 {
            lf_set(d, base - stride, (p1 + p0 + s) >> 2);
        } else {
            lf_set(d, base - stride, (2 * p1 + s) >> 2);
        }
        if (lf_get(d, base + 2 * stride) - q0).abs() < beta && (q0 - p0).abs() < alpha2 {
            lf_set(d, base, (q1 + q0 + s) >> 2);
        } else {
            lf_set(d, base, (2 * q1 + s) >> 2);
        }
    }
}

fn loop_filter_c1(d: &mut [u8], base: isize, stride: isize, alpha: i32, beta: i32, tc: i32) {
    let p0 = lf_get(d, base - stride);
    let q0 = lf_get(d, base);
    let p1 = lf_get(d, base - 2 * stride);
    let q1 = lf_get(d, base + stride);
    if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
        let delta = av_clip(((q0 - p0) * 3 + p1 - q1 + 4) >> 3, -tc, tc);
        lf_set(d, base - stride, av_clip_uint8(p0 + delta) as i32);
        lf_set(d, base, av_clip_uint8(q0 - delta) as i32);
    }
}

fn cavs_filter_lv(
    d: &mut [u8],
    base: usize,
    stride: usize,
    alpha: i32,
    beta: i32,
    tc: i32,
    bs1: i32,
    bs2: i32,
) {
    if bs1 == 2 {
        for i in 0..16 {
            loop_filter_l2(d, (base + i * stride) as isize, 1, alpha, beta);
        }
    } else {
        if bs1 != 0 {
            for i in 0..8 {
                loop_filter_l1(d, (base + i * stride) as isize, 1, alpha, beta, tc);
            }
        }
        if bs2 != 0 {
            for i in 8..16 {
                loop_filter_l1(d, (base + i * stride) as isize, 1, alpha, beta, tc);
            }
        }
    }
}

fn cavs_filter_lh(
    d: &mut [u8],
    base: usize,
    stride: usize,
    alpha: i32,
    beta: i32,
    tc: i32,
    bs1: i32,
    bs2: i32,
) {
    if bs1 == 2 {
        for i in 0..16 {
            loop_filter_l2(d, (base + i) as isize, stride as isize, alpha, beta);
        }
    } else {
        if bs1 != 0 {
            for i in 0..8 {
                loop_filter_l1(d, (base + i) as isize, stride as isize, alpha, beta, tc);
            }
        }
        if bs2 != 0 {
            for i in 8..16 {
                loop_filter_l1(d, (base + i) as isize, stride as isize, alpha, beta, tc);
            }
        }
    }
}

fn cavs_filter_cv(
    d: &mut [u8],
    base: usize,
    stride: usize,
    alpha: i32,
    beta: i32,
    tc: i32,
    bs1: i32,
    bs2: i32,
) {
    if bs1 == 2 {
        for i in 0..8 {
            loop_filter_c2(d, (base + i * stride) as isize, 1, alpha, beta);
        }
    } else {
        if bs1 != 0 {
            for i in 0..4 {
                loop_filter_c1(d, (base + i * stride) as isize, 1, alpha, beta, tc);
            }
        }
        if bs2 != 0 {
            for i in 4..8 {
                loop_filter_c1(d, (base + i * stride) as isize, 1, alpha, beta, tc);
            }
        }
    }
}

fn cavs_filter_ch(
    d: &mut [u8],
    base: usize,
    stride: usize,
    alpha: i32,
    beta: i32,
    tc: i32,
    bs1: i32,
    bs2: i32,
) {
    if bs1 == 2 {
        for i in 0..8 {
            loop_filter_c2(d, (base + i) as isize, stride as isize, alpha, beta);
        }
    } else {
        if bs1 != 0 {
            for i in 0..4 {
                loop_filter_c1(d, (base + i) as isize, stride as isize, alpha, beta, tc);
            }
        }
        if bs2 != 0 {
            for i in 4..8 {
                loop_filter_c1(d, (base + i) as isize, stride as isize, alpha, beta, tc);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// cavs.c: spatial intra prediction
// ---------------------------------------------------------------------------

fn intra_pred_vert(d: &mut [u8], off: usize, stride: usize, top: &[u8], _left: &[u8]) {
    for y in 0..8 {
        for x in 0..8 {
            put_px(
                d,
                off + y * stride + x,
                top.get(1 + x).copied().unwrap_or(0) as i32,
            );
        }
    }
}

fn intra_pred_horiz(d: &mut [u8], off: usize, stride: usize, _top: &[u8], left: &[u8]) {
    for y in 0..8 {
        let a = left.get(y + 1).copied().unwrap_or(0) as i32;
        for x in 0..8 {
            put_px(d, off + y * stride + x, a);
        }
    }
}

fn intra_pred_dc_128(d: &mut [u8], off: usize, stride: usize, _top: &[u8], _left: &[u8]) {
    for y in 0..8 {
        for x in 0..8 {
            put_px(d, off + y * stride + x, 128);
        }
    }
}

fn intra_pred_plane(d: &mut [u8], off: usize, stride: usize, top: &[u8], left: &[u8]) {
    let mut ih = 0i32;
    let mut iv = 0i32;
    for x in 0..4 {
        let t = |i: usize| top.get(i).copied().unwrap_or(0) as i32;
        let l = |i: usize| left.get(i).copied().unwrap_or(0) as i32;
        ih += (x as i32 + 1) * (t(5 + x) - t(3 - x));
        iv += (x as i32 + 1) * (l(5 + x) - l(3 - x));
    }
    let ia = ((top.get(8).copied().unwrap_or(0) as i32)
        + (left.get(8).copied().unwrap_or(0) as i32))
        << 4;
    let ih = (17 * ih + 16) >> 5;
    let iv = (17 * iv + 16) >> 5;
    for y in 0..8 {
        for x in 0..8 {
            let v = (ia + (x as i32 - 3) * ih + (y as i32 - 3) * iv + 16) >> 5;
            put_px(d, off + y * stride + x, crop(v));
        }
    }
}

#[inline]
fn lowpass(a: &[u8], i: usize) -> i32 {
    let g = |k: usize| a.get(k).copied().unwrap_or(0) as i32;
    (g(i.wrapping_sub(1)) + 2 * g(i) + g(i + 1) + 2) >> 2
}

fn intra_pred_lp(d: &mut [u8], off: usize, stride: usize, top: &[u8], left: &[u8]) {
    for y in 0..8 {
        for x in 0..8 {
            let v = (lowpass(top, x + 1) + lowpass(left, y + 1)) >> 1;
            put_px(d, off + y * stride + x, v);
        }
    }
}

fn intra_pred_down_left(d: &mut [u8], off: usize, stride: usize, top: &[u8], left: &[u8]) {
    for y in 0..8 {
        for x in 0..8 {
            let v = (lowpass(top, x + y + 2) + lowpass(left, x + y + 2)) >> 1;
            put_px(d, off + y * stride + x, v);
        }
    }
}

fn intra_pred_down_right(d: &mut [u8], off: usize, stride: usize, top: &[u8], left: &[u8]) {
    let g = |a: &[u8], i: usize| a.get(i).copied().unwrap_or(0) as i32;
    for y in 0..8 {
        for x in 0..8 {
            let v = if x == y {
                (g(left, 1) + 2 * g(top, 0) + g(top, 1) + 2) >> 2
            } else if x > y {
                lowpass(top, x - y)
            } else {
                lowpass(left, y - x)
            };
            put_px(d, off + y * stride + x, v);
        }
    }
}

fn intra_pred_lp_left(d: &mut [u8], off: usize, stride: usize, _top: &[u8], left: &[u8]) {
    for y in 0..8 {
        let v = lowpass(left, y + 1);
        for x in 0..8 {
            put_px(d, off + y * stride + x, v);
        }
    }
}

fn intra_pred_lp_top(d: &mut [u8], off: usize, stride: usize, top: &[u8], _left: &[u8]) {
    for y in 0..8 {
        for x in 0..8 {
            put_px(d, off + y * stride + x, lowpass(top, x + 1));
        }
    }
}

fn intra_pred_luma(mode: i32) -> fn(&mut [u8], usize, usize, &[u8], &[u8]) {
    match mode {
        m if m == INTRA_L_VERT as i32 => intra_pred_vert,
        m if m == INTRA_L_HORIZ as i32 => intra_pred_horiz,
        m if m == INTRA_L_LP as i32 => intra_pred_lp,
        m if m == INTRA_L_DOWN_LEFT as i32 => intra_pred_down_left,
        m if m == INTRA_L_DOWN_RIGHT as i32 => intra_pred_down_right,
        m if m == INTRA_L_LP_LEFT as i32 => intra_pred_lp_left,
        m if m == INTRA_L_LP_TOP as i32 => intra_pred_lp_top,
        m if m == INTRA_L_DC_128 as i32 => intra_pred_dc_128,
        _ => intra_pred_dc_128,
    }
}

fn intra_pred_chroma(mode: usize) -> fn(&mut [u8], usize, usize, &[u8], &[u8]) {
    match mode {
        INTRA_C_LP => intra_pred_lp,
        INTRA_C_HORIZ => intra_pred_horiz,
        INTRA_C_VERT => intra_pred_vert,
        INTRA_C_PLANE => intra_pred_plane,
        INTRA_C_LP_LEFT => intra_pred_lp_left,
        INTRA_C_LP_TOP => intra_pred_lp_top,
        INTRA_C_DC_128 => intra_pred_dc_128,
        _ => intra_pred_dc_128,
    }
}

// ---------------------------------------------------------------------------
// helpers shared by the macroblock decoder
// ---------------------------------------------------------------------------

fn set_mvs(mv: &mut [CavsVector; 24], i: usize, size: i32) {
    let v = mv.get(i).copied().unwrap_or_default();
    match size {
        BLK_16X16 => {
            if let Some(p) = mv.get_mut(i + MV_STRIDE) {
                *p = v;
            }
            if let Some(p) = mv.get_mut(i + MV_STRIDE + 1) {
                *p = v;
            }
            if let Some(p) = mv.get_mut(i + 1) {
                *p = v;
            }
        }
        BLK_16X8 => {
            if let Some(p) = mv.get_mut(i + 1) {
                *p = v;
            }
        }
        BLK_8X16 => {
            if let Some(p) = mv.get_mut(i + MV_STRIDE) {
                *p = v;
            }
        }
        _ => {}
    }
}

fn modify_pred_i8(table: &[i8], mode: &mut i32) {
    let m = table.get(*mode as usize).copied().unwrap_or(-1) as i32;
    *mode = if m < 0 { 0 } else { m };
}

fn modify_pred_u32(table: &[i8], mode: &mut u32) {
    let m = table.get(*mode as usize).copied().unwrap_or(-1) as i32;
    *mode = if m < 0 { 0 } else { m as u32 };
}

/// `median3_c` (mathops.h).
fn median3_c(a: i32, b: i32, c: i32) -> i32 {
    let (max2, min2) = if a >= b { (a, b) } else { (b, a) };
    let m = if c >= max2 { max2 } else { c };
    if m >= min2 { m } else { min2 }
}

fn alloc_zeroed(n: usize) -> Result<Vec<u8>, i32> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| rustmpeg_util::averror(12))?;
    v.resize(n, 0);
    Ok(v)
}

impl Cavs {
    // -----------------------------------------------------------------------
    // allocation / init (cavs.c, cavsdec.c)
    // -----------------------------------------------------------------------

    fn init_top_lines(&mut self) -> Result<(), i32> {
        let mbw = self.mb_width;
        let mbh = self.mb_height;
        self.top_qp = alloc_zeroed(mbw)?;
        self.top_mv = [
            vec![CavsVector::default(); mbw * 2 + 1],
            vec![CavsVector::default(); mbw * 2 + 1],
        ];
        self.top_pred_y = vec![0i32; mbw * 2];
        self.top_border_y = alloc_zeroed((mbw + 1) * 16)?;
        // C allocates exactly mb_width*10 bytes; one extra MB of zero padding
        // keeps the `mbx*10+11` access in bounds even for inconsistent state.
        self.top_border_u = alloc_zeroed((mbw + 1) * 10)?;
        self.top_border_v = alloc_zeroed((mbw + 1) * 10)?;
        self.col_mv = vec![CavsVector::default(); mbw * mbh * 4];
        self.col_type_base = alloc_zeroed(mbw * mbh)?;
        Ok(())
    }

    fn init_pic(&mut self) -> Result<(), i32> {
        for i in (0..=20).step_by(4) {
            self.mv[i] = UN_MV;
        }
        self.mv[MV_BWD_X0] = CAVS_DIR_MV;
        set_mvs(&mut self.mv, MV_BWD_X0, BLK_16X16);
        self.mv[MV_FWD_X0] = CAVS_DIR_MV;
        set_mvs(&mut self.mv, MV_FWD_X0, BLK_16X16);
        self.pred_mode_y[3] = NOT_AVAIL as i32;
        self.pred_mode_y[6] = NOT_AVAIL as i32;
        self.cy = 0;
        self.cu = self.cur.u_off();
        self.cv = self.cur.v_off();
        self.l_stride = self.cur.l_stride;
        self.c_stride = self.cur.c_stride;
        self.luma_scan[2] = 8 * self.l_stride;
        self.luma_scan[3] = 8 * self.l_stride + 8;
        self.mbx = 0;
        self.mby = 0;
        self.mbidx = 0;
        self.flags = 0;
        Ok(())
    }

    fn init_mb(&mut self) {
        for i in 0..3 {
            self.mv[MV_FWD_B2 + i] = self.top_mv[0]
                .get(self.mbx * 2 + i)
                .copied()
                .unwrap_or_default();
            self.mv[MV_BWD_B2 + i] = self.top_mv[1]
                .get(self.mbx * 2 + i)
                .copied()
                .unwrap_or_default();
        }
        self.pred_mode_y[1] = self.top_pred_y.get(self.mbx * 2).copied().unwrap_or(0);
        self.pred_mode_y[2] = self.top_pred_y.get(self.mbx * 2 + 1).copied().unwrap_or(0);
        if self.flags & B_AVAIL == 0 {
            self.mv[MV_FWD_B2] = UN_MV;
            self.mv[MV_FWD_B3] = UN_MV;
            self.mv[MV_BWD_B2] = UN_MV;
            self.mv[MV_BWD_B3] = UN_MV;
            self.pred_mode_y[1] = NOT_AVAIL as i32;
            self.pred_mode_y[2] = NOT_AVAIL as i32;
            self.flags &= !(C_AVAIL | D_AVAIL);
        } else if self.mbx != 0 {
            self.flags |= D_AVAIL;
        }
        if self.mbx + 1 == self.mb_width {
            self.flags &= !C_AVAIL;
        }
        if self.flags & C_AVAIL == 0 {
            self.mv[MV_FWD_C2] = UN_MV;
            self.mv[MV_BWD_C2] = UN_MV;
        }
        if self.flags & D_AVAIL == 0 {
            self.mv[MV_FWD_D3] = UN_MV;
            self.mv[MV_BWD_D3] = UN_MV;
        }
    }

    fn next_mb(&mut self) -> bool {
        self.flags |= A_AVAIL;
        self.cy += 16;
        self.cu += 8;
        self.cv += 8;
        for i in (0..=20).step_by(4) {
            self.mv[i] = self.mv[i + 2];
        }
        if let Some(s) = self.top_mv[0].get_mut(self.mbx * 2) {
            *s = self.mv[MV_FWD_X2];
        }
        if let Some(s) = self.top_mv[0].get_mut(self.mbx * 2 + 1) {
            *s = self.mv[MV_FWD_X3];
        }
        if let Some(s) = self.top_mv[1].get_mut(self.mbx * 2) {
            *s = self.mv[MV_BWD_X2];
        }
        if let Some(s) = self.top_mv[1].get_mut(self.mbx * 2 + 1) {
            *s = self.mv[MV_BWD_X3];
        }
        self.mbidx += 1;
        self.mbx += 1;
        if self.mbx == self.mb_width {
            self.flags = B_AVAIL | C_AVAIL;
            self.pred_mode_y[3] = NOT_AVAIL as i32;
            self.pred_mode_y[6] = NOT_AVAIL as i32;
            for i in (0..=20).step_by(4) {
                self.mv[i] = UN_MV;
            }
            self.mbx = 0;
            self.mby += 1;
            self.cy = self.mby * 16 * self.l_stride;
            self.cu = self.cur.u_off() + self.mby * 8 * self.c_stride;
            self.cv = self.cur.v_off() + self.mby * 8 * self.c_stride;
            if self.mby == self.mb_height {
                return false;
            }
        }
        true
    }

    // -----------------------------------------------------------------------
    // intra prediction borders and modes (cavs.c)
    // -----------------------------------------------------------------------

    fn load_intra_pred_luma(&mut self, block: usize) -> ([u8; 18], [u8; 26]) {
        let mut top = [0u8; 18];
        let mut left = [0u8; 26];
        let mbx = self.mbx;
        let ls = self.l_stride;
        let cy = self.cy;
        match block {
            0 => {
                self.left_border_y[0] = self.left_border_y[1];
                let v = self.left_border_y[16];
                self.left_border_y[17..26].fill(v);
                for i in 0..16 {
                    top[1 + i] = self.top_border_y.get(mbx * 16 + i).copied().unwrap_or(0);
                }
                top[17] = top[16];
                top[0] = top[1];
                if (self.flags & A_AVAIL) != 0 && (self.flags & B_AVAIL) != 0 {
                    self.left_border_y[0] = self.topleft_border_y;
                    top[0] = self.topleft_border_y;
                }
                left[..26].copy_from_slice(&self.left_border_y);
            }
            1 => {
                for i in 0..8 {
                    self.intern_border_y[i + 1] =
                        self.cur.data.get(cy + 7 + i * ls).copied().unwrap_or(0);
                }
                let v8 = self.intern_border_y[8];
                self.intern_border_y[9..18].fill(v8);
                self.intern_border_y[0] = self.intern_border_y[1];
                for i in 0..8 {
                    top[1 + i] = self
                        .top_border_y
                        .get(mbx * 16 + 8 + i)
                        .copied()
                        .unwrap_or(0);
                }
                if (self.flags & C_AVAIL) != 0 {
                    for i in 0..8 {
                        top[9 + i] = self
                            .top_border_y
                            .get((mbx + 1) * 16 + i)
                            .copied()
                            .unwrap_or(0);
                    }
                } else {
                    let v = top[8];
                    top[9..18].fill(v);
                }
                top[17] = top[16];
                top[0] = top[1];
                if (self.flags & B_AVAIL) != 0 {
                    let v = self.top_border_y.get(mbx * 16 + 7).copied().unwrap_or(0);
                    self.intern_border_y[0] = v;
                    top[0] = v;
                }
                left[..26].copy_from_slice(&self.intern_border_y);
            }
            2 => {
                for i in 0..16 {
                    top[1 + i] = self.cur.data.get(cy + 7 * ls + i).copied().unwrap_or(0);
                }
                top[17] = top[16];
                top[0] = top[1];
                if (self.flags & A_AVAIL) != 0 {
                    top[0] = self.left_border_y[8];
                }
                left[..18].copy_from_slice(&self.left_border_y[8..26]);
            }
            _ => {
                for i in 0..8 {
                    self.intern_border_y[i + 9] = self
                        .cur
                        .data
                        .get(cy + 7 + (i + 8) * ls)
                        .copied()
                        .unwrap_or(0);
                }
                let v = self.intern_border_y[16];
                self.intern_border_y[17..26].fill(v);
                for i in 0..9 {
                    top[i] = self.cur.data.get(cy + 7 + 7 * ls + i).copied().unwrap_or(0);
                }
                let v = top[8];
                top[9..18].fill(v);
                left[..18].copy_from_slice(&self.intern_border_y[8..26]);
            }
        }
        (top, left)
    }

    fn load_intra_pred_chroma(&mut self) {
        self.left_border_u[9] = self.left_border_u[8];
        self.left_border_v[9] = self.left_border_v[8];
        let mbx = self.mbx;
        if (self.flags & C_AVAIL) != 0 {
            self.top_border_u[mbx * 10 + 9] = self.top_border_u[mbx * 10 + 11];
            self.top_border_v[mbx * 10 + 9] = self.top_border_v[mbx * 10 + 11];
        } else {
            self.top_border_u[mbx * 10 + 9] = self.top_border_u[mbx * 10 + 8];
            self.top_border_v[mbx * 10 + 9] = self.top_border_v[mbx * 10 + 8];
        }
        if (self.flags & A_AVAIL) != 0 && (self.flags & B_AVAIL) != 0 {
            self.top_border_u[mbx * 10] = self.topleft_border_u;
            self.left_border_u[0] = self.topleft_border_u;
            self.top_border_v[mbx * 10] = self.topleft_border_v;
            self.left_border_v[0] = self.topleft_border_v;
        } else {
            self.left_border_u[0] = self.left_border_u[1];
            self.left_border_v[0] = self.left_border_v[1];
            self.top_border_u[mbx * 10] = self.top_border_u[mbx * 10 + 1];
            self.top_border_v[mbx * 10] = self.top_border_v[mbx * 10 + 1];
        }
    }

    fn modify_mb_i(&mut self, pred_mode_uv: &mut u32) {
        self.pred_mode_y[3] = self.pred_mode_y[5];
        self.pred_mode_y[6] = self.pred_mode_y[8];
        if let Some(s) = self.top_pred_y.get_mut(self.mbx * 2) {
            *s = self.pred_mode_y[7];
        }
        if let Some(s) = self.top_pred_y.get_mut(self.mbx * 2 + 1) {
            *s = self.pred_mode_y[8];
        }
        if (self.flags & A_AVAIL) == 0 {
            modify_pred_i8(&LEFT_MODIFIER_L, &mut self.pred_mode_y[4]);
            modify_pred_i8(&LEFT_MODIFIER_L, &mut self.pred_mode_y[7]);
            modify_pred_u32(&LEFT_MODIFIER_C, pred_mode_uv);
        }
        if (self.flags & B_AVAIL) == 0 {
            modify_pred_i8(&TOP_MODIFIER_L, &mut self.pred_mode_y[4]);
            modify_pred_i8(&TOP_MODIFIER_L, &mut self.pred_mode_y[5]);
            modify_pred_u32(&TOP_MODIFIER_C, pred_mode_uv);
        }
    }

    fn set_intra_mode_default(&mut self) {
        if self.stream_revision > 0 {
            self.pred_mode_y[3] = NOT_AVAIL as i32;
            self.pred_mode_y[6] = NOT_AVAIL as i32;
            if let Some(s) = self.top_pred_y.get_mut(self.mbx * 2) {
                *s = NOT_AVAIL as i32;
            }
            if let Some(s) = self.top_pred_y.get_mut(self.mbx * 2 + 1) {
                *s = NOT_AVAIL as i32;
            }
        } else {
            self.pred_mode_y[3] = INTRA_L_LP as i32;
            self.pred_mode_y[6] = INTRA_L_LP as i32;
            if let Some(s) = self.top_pred_y.get_mut(self.mbx * 2) {
                *s = INTRA_L_LP as i32;
            }
            if let Some(s) = self.top_pred_y.get_mut(self.mbx * 2 + 1) {
                *s = INTRA_L_LP as i32;
            }
        }
    }

    fn set_mv_intra(&mut self) {
        self.mv[MV_FWD_X0] = CAVS_INTRA_MV;
        set_mvs(&mut self.mv, MV_FWD_X0, BLK_16X16);
        self.mv[MV_BWD_X0] = CAVS_INTRA_MV;
        set_mvs(&mut self.mv, MV_BWD_X0, BLK_16X16);
        if self.cur_pict_type != AV_PICTURE_TYPE_B {
            if let Some(p) = self.col_type_base.get_mut(self.mbidx) {
                *p = I_8X8 as u8;
            }
        }
    }

    // -----------------------------------------------------------------------
    // motion vectors (cavs.c)
    // -----------------------------------------------------------------------

    fn store_mvs(&mut self) {
        for k in 0..4 {
            let v = self.mv[MV_SCAN[k] as usize];
            if let Some(p) = self.col_mv.get_mut(self.mbidx * 4 + k) {
                *p = v;
            }
        }
    }

    fn mv_pred_direct(&mut self, fw_idx: usize, col_idx: usize) {
        let col = self.col_mv.get(col_idx).copied().unwrap_or_default();
        let den = self.direct_den.get(col.ref_ as usize).copied().unwrap_or(0) as u32;
        let dist_fw = self.dist[1] as i32;
        let dist_bw = self.dist[0] as i32;
        let m = (col.x as i32) >> 15;
        let mu = m as u32;
        let scale = |dist: i32| -> u32 {
            den.wrapping_add(
                den.wrapping_mul(col.x as i32 as u32)
                    .wrapping_mul(dist as u32)
                    ^ mu,
            )
            .wrapping_sub(mu)
            .wrapping_sub(1)
                >> 14
        };
        let fw = (scale(dist_fw) ^ mu).wrapping_sub(mu) as i32;
        let bw = mu.wrapping_sub(scale(dist_bw) ^ mu) as i32;
        if let Some(p) = self.mv.get_mut(fw_idx) {
            p.dist = self.dist[1] as i16;
            p.ref_ = 1;
            p.x = fw as i16;
        }
        if let Some(p) = self.mv.get_mut(fw_idx + MV_BWD_OFFS) {
            p.dist = self.dist[0] as i16;
            p.ref_ = 0;
            p.x = bw as i16;
        }
        // y coordinate uses the same formula with col.y
        let m = (col.y as i32) >> 15;
        let mu = m as u32;
        let scale = |dist: i32| -> u32 {
            den.wrapping_add(
                den.wrapping_mul(col.y as i32 as u32)
                    .wrapping_mul(dist as u32)
                    ^ mu,
            )
            .wrapping_sub(mu)
            .wrapping_sub(1)
                >> 14
        };
        let fw = (scale(dist_fw) ^ mu).wrapping_sub(mu) as i32;
        let bw = mu.wrapping_sub(scale(dist_bw) ^ mu) as i32;
        if let Some(p) = self.mv.get_mut(fw_idx) {
            p.y = fw as i16;
        }
        if let Some(p) = self.mv.get_mut(fw_idx + MV_BWD_OFFS) {
            p.y = bw as i16;
        }
    }

    fn mv_pred_sym(&mut self, src_idx: usize, size: i32) {
        let src = self.mv.get(src_idx).copied().unwrap_or_default();
        let dst_idx = src_idx + MV_BWD_OFFS;
        let sx = -(((src.x as i32)
            .wrapping_mul(self.sym_factor)
            .wrapping_add(256))
            >> 9);
        let sy = -(((src.y as i32)
            .wrapping_mul(self.sym_factor)
            .wrapping_add(256))
            >> 9);
        if let Some(p) = self.mv.get_mut(dst_idx) {
            p.x = sx as i16;
            p.y = sy as i16;
            p.ref_ = 0;
            p.dist = self.dist[0] as i16;
        }
        set_mvs(&mut self.mv, dst_idx, size);
    }

    fn scale_mv(&self, src: CavsVector, distp: i32) -> (i32, i32) {
        let den = self
            .scale_den
            .get(src.ref_.max(0) as usize)
            .copied()
            .unwrap_or(0) as i64;
        let x = ((src.x as i64) * distp as i64 * den + 256 + ((src.x as i32) >> 15) as i64) >> 9;
        let y = ((src.y as i64) * distp as i64 * den + 256 + ((src.y as i32) >> 15) as i64) >> 9;
        (x as i32, y as i32)
    }

    fn mv_pred_median(&self, dist: i32, na: usize, nb: usize, nc: usize) -> (i32, i32) {
        let mv_a = self.mv.get(na).copied().unwrap_or_default();
        let mv_b = self.mv.get(nb).copied().unwrap_or_default();
        let mv_c = self.mv.get(nc).copied().unwrap_or_default();
        let (ax, ay) = self.scale_mv(mv_a, dist);
        let (bx, by) = self.scale_mv(mv_b, dist);
        let (cx, cy) = self.scale_mv(mv_c, dist);
        let len_ab = (ax - bx).abs() + (ay - by).abs();
        let len_bc = (bx - cx).abs() + (by - cy).abs();
        let len_ca = (cx - ax).abs() + (cy - ay).abs();
        let len_mid = median3_c(len_ab, len_bc, len_ca);
        if len_mid == len_ab {
            (cx, cy)
        } else if len_mid == len_bc {
            (ax, ay)
        } else {
            (bx, by)
        }
    }

    fn ff_cavs_mv(
        &mut self,
        gb: &mut GetBitContext,
        np: usize,
        nc: usize,
        mode: i32,
        size: i32,
        reference: i32,
    ) -> Result<(), i32> {
        let mut mv_p = self.mv.get(np).copied().unwrap_or_default();
        let mv_a = self.mv.get(np.wrapping_sub(1)).copied().unwrap_or_default();
        let mv_b = self.mv.get(np.wrapping_sub(4)).copied().unwrap_or_default();
        let mut mv_c_idx = nc;
        let mut mv_c = self.mv.get(nc).copied().unwrap_or_default();

        mv_p.ref_ = reference as i16;
        mv_p.dist = self.dist.get(mv_p.ref_ as usize).copied().unwrap_or(0) as i16;
        if mv_c.ref_ == NOT_AVAIL || np == MV_FWD_X3 || np == MV_BWD_X3 {
            mv_c_idx = np.wrapping_sub(5); // top-left (mvD)
            mv_c = self.mv.get(mv_c_idx).copied().unwrap_or_default();
        }
        let mut mv_p2: Option<CavsVector> = None;
        if mode == MV_PRED_PSKIP
            && (mv_a.ref_ == NOT_AVAIL
                || mv_b.ref_ == NOT_AVAIL
                || (mv_a.x as i32 | mv_a.y as i32 | mv_a.ref_ as i32) == 0
                || (mv_b.x as i32 | mv_b.y as i32 | mv_b.ref_ as i32) == 0)
        {
            mv_p2 = Some(UN_MV);
        } else if mv_a.ref_ >= 0 && mv_b.ref_ < 0 && mv_c.ref_ < 0 {
            mv_p2 = Some(mv_a);
        } else if mv_a.ref_ < 0 && mv_b.ref_ >= 0 && mv_c.ref_ < 0 {
            mv_p2 = Some(mv_b);
        } else if mv_a.ref_ < 0 && mv_b.ref_ < 0 && mv_c.ref_ >= 0 {
            mv_p2 = Some(mv_c);
        } else if mode == MV_PRED_LEFT && mv_a.ref_ == reference as i16 {
            mv_p2 = Some(mv_a);
        } else if mode == MV_PRED_TOP && mv_b.ref_ == reference as i16 {
            mv_p2 = Some(mv_b);
        } else if mode == MV_PRED_TOPRIGHT && mv_c.ref_ == reference as i16 {
            mv_p2 = Some(mv_c);
        }
        if let Some(p2) = mv_p2 {
            mv_p.x = p2.x;
            mv_p.y = p2.y;
        } else {
            let (x, y) = self.mv_pred_median(
                mv_p.dist as i32,
                np.wrapping_sub(1),
                np.wrapping_sub(4),
                mv_c_idx,
            );
            mv_p.x = x as i16;
            mv_p.y = y as i16;
        }
        if mode < MV_PRED_PSKIP {
            let se_x = get_se_golomb(gb)?;
            let se_y = get_se_golomb(gb)?;
            let mx = (se_x as u32).wrapping_add(mv_p.x as u32) as i32;
            let my = (se_y as u32).wrapping_add(mv_p.y as u32) as i32;
            if mx != mx as i16 as i32 || my != my as i16 as i32 {
                // C logs "MV out of supported range" and keeps the predictor.
            } else {
                mv_p.x = mx as i16;
                mv_p.y = my as i16;
            }
        }
        if let Some(p) = self.mv.get_mut(np) {
            *p = mv_p;
        }
        set_mvs(&mut self.mv, np, size);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // residual data (cavsdec.c)
    // -----------------------------------------------------------------------

    /// kth-order exponential golomb code.
    fn get_ue_code(gb: &mut GetBitContext, order: i32) -> Result<u32, i32> {
        let ret = get_ue_golomb(gb)? as u32;
        if ret >= ((1u32 << 31) >> order) {
            return Err(AVERROR_INVALIDDATA);
        }
        if order != 0 {
            Ok((ret << order) + gb.get_bits(order))
        } else {
            Ok(ret)
        }
    }

    /// `dequant`: inverse scan + dequantization into `block`.
    fn dequant(
        scan: &[u8; 64],
        level_buf: &[i16; 65],
        run_buf: &[u8; 65],
        mul: i32,
        shift: i32,
        coeff_num: usize,
        block: &mut [i16; 64],
    ) -> Result<(), i32> {
        let round = 1i32 << (shift - 1);
        let mut pos: i32 = -1;
        for k in (0..coeff_num).rev() {
            pos += run_buf[k] as i32;
            if pos > 63 {
                return Err(AVERROR_INVALIDDATA);
            }
            let idx = scan.get(pos as usize).copied().unwrap_or(0) as usize;
            let v = (level_buf[k] as i32).wrapping_mul(mul).wrapping_add(round) >> shift;
            if let Some(p) = block.get_mut(idx) {
                *p = v as i16;
            }
        }
        Ok(())
    }

    fn decode_residual_block(
        &mut self,
        gb: &mut GetBitContext,
        table: &'static [Dec2dvlc],
        esc_golomb_order: i32,
        qp: i32,
        dst_off: usize,
        stride: usize,
    ) -> Result<(), i32> {
        let mut level_buf = [0i16; 65];
        let mut run_buf = [0u8; 65];
        let mut block = [0i16; 64];
        let mut ri = 0usize;
        let mut i = 0usize;
        while i < 65 {
            let r = table.get(ri).ok_or(AVERROR_INVALIDDATA)?;
            let level_code = Self::get_ue_code(gb, r.golomb_order as i32)?;
            let level: i32;
            let run: u32;
            if level_code >= ESCAPE_CODE {
                let run_v = ((level_code - ESCAPE_CODE) >> 1) + 1;
                if run_v > 64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let esc_code = Self::get_ue_code(gb, esc_golomb_order)? as i32;
                if !(0..=32767).contains(&esc_code) {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut lv = esc_code
                    + if run_v > r.max_run as u32 {
                        1
                    } else {
                        r.level_add.get(run_v as usize).copied().unwrap_or(0) as i32
                    };
                while lv > r.inc_limit {
                    ri += 1;
                    let rr = table.get(ri).ok_or(AVERROR_INVALIDDATA)?;
                    if lv <= rr.inc_limit {
                        break;
                    }
                }
                let mask = -((level_code & 1) as i32);
                lv = (lv ^ mask) - mask;
                level = lv;
                run = run_v;
            } else {
                let rl = r
                    .rltab
                    .get(level_code as usize)
                    .copied()
                    .ok_or(AVERROR_INVALIDDATA)?;
                if rl[0] == 0 {
                    break;
                }
                level = rl[0] as i32;
                run = rl[1] as u32;
                ri = ri.wrapping_add(rl[2] as usize);
            }
            level_buf[i] = level as i16;
            run_buf[i] = run as u8;
            i += 1;
        }
        let mul = DEQUANT_MUL.get(qp as usize).copied().unwrap_or(0) as i32;
        let shift = DEQUANT_SHIFT.get(qp as usize).copied().unwrap_or(14) as i32;
        let scan = self.permutated_scantable;
        Self::dequant(&scan, &level_buf, &run_buf, mul, shift, i, &mut block)?;
        cavs_idct8_add(&mut self.cur.data, dst_off, stride, &mut block);
        Ok(())
    }

    fn decode_residual_chroma(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        if self.cbp & (1 << 4) != 0 {
            let qp = CHROMA_QP.get(self.qp as usize).copied().unwrap_or(0) as i32;
            let (cu, cs) = (self.cu, self.c_stride);
            self.decode_residual_block(gb, &CHROMA_DEC, 0, qp, cu, cs)?;
        }
        if self.cbp & (1 << 5) != 0 {
            let qp = CHROMA_QP.get(self.qp as usize).copied().unwrap_or(0) as i32;
            let (cv, cs) = (self.cv, self.c_stride);
            self.decode_residual_block(gb, &CHROMA_DEC, 0, qp, cv, cs)?;
        }
        Ok(())
    }

    fn decode_residual_inter(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let cbp = get_ue_golomb(gb)?;
        if cbp < 0 || cbp as u32 > 63 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.cbp = CBP_TAB.get(cbp as usize).copied().unwrap_or([0, 0])[1] as i32;

        if self.cbp != 0 && self.qp_fixed == 0 {
            let se = get_se_golomb(gb)?;
            self.qp = self.qp.wrapping_add(se) & 63;
        }
        for block in 0..4 {
            if self.cbp & (1 << block) != 0 {
                let (dst, ls) = (self.cy + self.luma_scan[block], self.l_stride);
                self.decode_residual_block(gb, &INTER_DEC, 0, self.qp, dst, ls)?;
            }
        }
        self.decode_residual_chroma(gb)
    }

    // -----------------------------------------------------------------------
    // deblocking filter (cavs.c)
    // -----------------------------------------------------------------------

    fn filter(&mut self, mb_type: i32) {
        let mbx = self.mbx;
        let (ls, cs) = (self.l_stride, self.c_stride);
        let (cy, cu, cv) = (self.cy, self.cu, self.cv);

        // save un-deblocked lines
        self.topleft_border_y = self.top_border_y.get(mbx * 16 + 15).copied().unwrap_or(0);
        self.topleft_border_u = self.top_border_u.get(mbx * 10 + 8).copied().unwrap_or(0);
        self.topleft_border_v = self.top_border_v.get(mbx * 10 + 8).copied().unwrap_or(0);
        for i in 0..16 {
            let v = self.cur.data.get(cy + 15 * ls + i).copied().unwrap_or(0);
            if let Some(p) = self.top_border_y.get_mut(mbx * 16 + i) {
                *p = v;
            }
        }
        for i in 0..8 {
            let u = self.cur.data.get(cu + 7 * cs + i).copied().unwrap_or(0);
            if let Some(p) = self.top_border_u.get_mut(mbx * 10 + 1 + i) {
                *p = u;
            }
            let v = self.cur.data.get(cv + 7 * cs + i).copied().unwrap_or(0);
            if let Some(p) = self.top_border_v.get_mut(mbx * 10 + 1 + i) {
                *p = v;
            }
        }
        for i in 0..8 {
            self.left_border_y[i * 2 + 1] = self
                .cur
                .data
                .get(cy + 15 + (i * 2) * ls)
                .copied()
                .unwrap_or(0);
            self.left_border_y[i * 2 + 2] = self
                .cur
                .data
                .get(cy + 15 + (i * 2 + 1) * ls)
                .copied()
                .unwrap_or(0);
            self.left_border_u[i + 1] = self.cur.data.get(cu + 7 + i * cs).copied().unwrap_or(0);
            self.left_border_v[i + 1] = self.cur.data.get(cv + 7 + i * cs).copied().unwrap_or(0);
        }

        if self.loop_filter_disable == 0 {
            let mut bs = [0i32; 8];
            if mb_type == I_8X8 {
                bs = [2; 8];
            } else {
                let mv = self.mv;
                let pf = PARTITION_FLAGS.get(mb_type as usize).copied().unwrap_or(0);
                let b = i32::from(mb_type > P_8X8);
                if pf & SPLITV != 0 {
                    bs[2] = get_bs(&mv, MV_FWD_X0, MV_FWD_X1, b);
                    bs[3] = get_bs(&mv, MV_FWD_X2, MV_FWD_X3, b);
                }
                if pf & SPLITH != 0 {
                    bs[6] = get_bs(&mv, MV_FWD_X0, MV_FWD_X2, b);
                    bs[7] = get_bs(&mv, MV_FWD_X1, MV_FWD_X3, b);
                }
                bs[0] = get_bs(&mv, MV_FWD_A1, MV_FWD_X0, b);
                bs[1] = get_bs(&mv, MV_FWD_A3, MV_FWD_X2, b);
                bs[4] = get_bs(&mv, MV_FWD_B2, MV_FWD_X0, b);
                bs[5] = get_bs(&mv, MV_FWD_B3, MV_FWD_X1, b);
            }
            if bs.iter().any(|&v| v != 0) {
                let (ao, bo) = (self.alpha_offset, self.beta_offset);
                if self.flags & A_AVAIL != 0 {
                    let qp_avg = (self.qp + self.left_qp + 1) >> 1;
                    let (alpha, beta, tc) = set_params(qp_avg, ao, bo);
                    cavs_filter_lv(&mut self.cur.data, cy, ls, alpha, beta, tc, bs[0], bs[1]);
                    let cq = |q: i32| CHROMA_QP.get(q as usize).copied().unwrap_or(0) as i32;
                    let qp_avg = (cq(self.qp) + cq(self.left_qp) + 1) >> 1;
                    let (alpha, beta, tc) = set_params(qp_avg, ao, bo);
                    cavs_filter_cv(&mut self.cur.data, cu, cs, alpha, beta, tc, bs[0], bs[1]);
                    cavs_filter_cv(&mut self.cur.data, cv, cs, alpha, beta, tc, bs[0], bs[1]);
                }
                let qp_avg = self.qp;
                let (alpha, beta, tc) = set_params(qp_avg, ao, bo);
                cavs_filter_lv(
                    &mut self.cur.data,
                    cy + 8,
                    ls,
                    alpha,
                    beta,
                    tc,
                    bs[2],
                    bs[3],
                );
                cavs_filter_lh(
                    &mut self.cur.data,
                    cy + 8 * ls,
                    ls,
                    alpha,
                    beta,
                    tc,
                    bs[6],
                    bs[7],
                );

                if self.flags & B_AVAIL != 0 {
                    let tq = self.top_qp.get(mbx).copied().unwrap_or(0) as i32;
                    let qp_avg = (self.qp + tq + 1) >> 1;
                    let (alpha, beta, tc) = set_params(qp_avg, ao, bo);
                    cavs_filter_lh(&mut self.cur.data, cy, ls, alpha, beta, tc, bs[4], bs[5]);
                    let cq = |q: i32| CHROMA_QP.get(q as usize).copied().unwrap_or(0) as i32;
                    let qp_avg = (cq(self.qp) + cq(tq) + 1) >> 1;
                    let (alpha, beta, tc) = set_params(qp_avg, ao, bo);
                    cavs_filter_ch(&mut self.cur.data, cu, cs, alpha, beta, tc, bs[4], bs[5]);
                    cavs_filter_ch(&mut self.cur.data, cv, cs, alpha, beta, tc, bs[4], bs[5]);
                }
            }
        }
        self.left_qp = self.qp;
        if let Some(p) = self.top_qp.get_mut(mbx) {
            *p = self.qp as u8;
        }
    }

    // -----------------------------------------------------------------------
    // motion compensation (cavs.c)
    // -----------------------------------------------------------------------

    fn inter(&mut self, mb_type: i32) {
        if PARTITION_FLAGS.get(mb_type as usize).copied().unwrap_or(0) == 0 {
            // 16x16
            self.mc_part_std(8, 0, 0, MV_FWD_X0, 16);
        } else {
            self.mc_part_std(4, 0, 0, MV_FWD_X0, 8);
            self.mc_part_std(4, 4, 0, MV_FWD_X1, 8);
            self.mc_part_std(4, 0, 4, MV_FWD_X2, 8);
            self.mc_part_std(4, 4, 4, MV_FWD_X3, 8);
        }
    }

    fn mc_part_std(
        &mut self,
        chroma_height: usize,
        x_offset: usize,
        y_offset: usize,
        mv_idx: usize,
        size: usize,
    ) {
        let ls = self.l_stride;
        let cs = self.c_stride;
        let dest_y = self.cy + x_offset * 2 + y_offset * ls * 2;
        let dest_cb = self.cu + x_offset + y_offset * cs;
        let dest_cr = self.cv + x_offset + y_offset * cs;
        let xo = x_offset + 8 * self.mbx;
        let yo = y_offset + 8 * self.mby;

        let mv = self.mv.get(mv_idx).copied().unwrap_or_default();
        let mut avg = false;
        if mv.ref_ >= 0 {
            let ref_idx = mv.ref_ as usize;
            self.mc_dir_part(
                ref_idx,
                chroma_height,
                dest_y,
                dest_cb,
                dest_cr,
                xo,
                yo,
                size,
                mv,
                false,
            );
            avg = true;
        }
        let mv2 = self
            .mv
            .get(mv_idx + MV_BWD_OFFS)
            .copied()
            .unwrap_or_default();
        if mv2.ref_ >= 0 {
            self.mc_dir_part(
                0,
                chroma_height,
                dest_y,
                dest_cb,
                dest_cr,
                xo,
                yo,
                size,
                mv2,
                avg,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mc_dir_part(
        &mut self,
        ref_idx: usize,
        chroma_height: usize,
        dest_y: usize,
        dest_cb: usize,
        dest_cr: usize,
        src_x_offset: usize,
        src_y_offset: usize,
        size: usize,
        mv: CavsVector,
        avg: bool,
    ) {
        let Some(pic) = self.dpb.get(ref_idx).and_then(|e| e.frame.as_ref()) else {
            return;
        };
        let ls = self.l_stride as isize;
        let cs = self.c_stride as isize;
        let mx = mv.x as i32 + src_x_offset as i32 * 8;
        let my = mv.y as i32 + src_y_offset as i32 * 8;
        let luma_xy = ((mx & 3) + ((my & 3) << 2)) as usize;
        let full_mx = mx >> 2;
        let full_my = my >> 2;
        let pic_width = (16 * self.mb_width) as i32;
        let pic_height = (16 * self.mb_height) as i32;
        let mut src_y = full_mx as isize + full_my as isize * ls;
        let src_cb = pic.u_off() as isize + (mx >> 3) as isize + ((my >> 3) as isize) * cs;
        let src_cr = pic.v_off() as isize + (mx >> 3) as isize + ((my >> 3) as isize) * cs;
        let mut extra_width = 0;
        let mut extra_height = 0;
        if mx & 7 != 0 {
            extra_width -= 3;
        }
        if my & 7 != 0 {
            extra_height -= 3;
        }
        let mut emu = false;
        if full_mx < -extra_width
            || full_my < -extra_height
            || full_mx + 16 > pic_width + extra_width
            || full_my + 16 > pic_height + extra_height
        {
            let eoff = src_y - 2 - 2 * ls;
            emulated_edge_mc(
                &mut self.edge_emu_buffer,
                ls as usize,
                &pic.data,
                eoff,
                ls,
                16 + 5,
                16 + 5,
                full_mx - 2,
                full_my - 2,
                pic_width,
                pic_height,
            );
            src_y = 2 + 2 * ls;
            emu = true;
        }

        if emu {
            cavs_qpel(
                &mut self.cur.data,
                dest_y,
                self.l_stride,
                &self.edge_emu_buffer,
                src_y,
                ls,
                size,
                luma_xy,
                avg,
            );
        } else {
            cavs_qpel(
                &mut self.cur.data,
                dest_y,
                self.l_stride,
                &pic.data,
                src_y,
                ls,
                size,
                luma_xy,
                avg,
            );
        }

        let cw = if size == 16 { 8 } else { 4 };
        let xf = mx & 7;
        let yf = my & 7;
        // chroma U
        if emu {
            emulated_edge_mc(
                &mut self.edge_emu_buffer,
                cs as usize,
                &pic.data,
                src_cb,
                cs,
                9,
                9,
                mx >> 3,
                my >> 3,
                pic_width >> 1,
                pic_height >> 1,
            );
            h264_chroma_mc(
                &mut self.cur.data,
                dest_cb,
                self.c_stride,
                &self.edge_emu_buffer,
                0,
                cs,
                chroma_height,
                xf,
                yf,
                cw,
                avg,
            );
        } else {
            h264_chroma_mc(
                &mut self.cur.data,
                dest_cb,
                self.c_stride,
                &pic.data,
                src_cb,
                cs,
                chroma_height,
                xf,
                yf,
                cw,
                avg,
            );
        }
        // chroma V
        if emu {
            emulated_edge_mc(
                &mut self.edge_emu_buffer,
                cs as usize,
                &pic.data,
                src_cr,
                cs,
                9,
                9,
                mx >> 3,
                my >> 3,
                pic_width >> 1,
                pic_height >> 1,
            );
            h264_chroma_mc(
                &mut self.cur.data,
                dest_cr,
                self.c_stride,
                &self.edge_emu_buffer,
                0,
                cs,
                chroma_height,
                xf,
                yf,
                cw,
                avg,
            );
        } else {
            h264_chroma_mc(
                &mut self.cur.data,
                dest_cr,
                self.c_stride,
                &pic.data,
                src_cr,
                cs,
                chroma_height,
                xf,
                yf,
                cw,
                avg,
            );
        }
    }

    // -----------------------------------------------------------------------
    // macroblock decoding (cavsdec.c)
    // -----------------------------------------------------------------------

    fn decode_mb_i(&mut self, gb: &mut GetBitContext, mut cbp_code: i32) -> Result<(), i32> {
        self.init_mb();

        // get intra prediction modes from stream
        for block in 0..4usize {
            let pos = SCAN3X3[block] as usize;
            let na = self
                .pred_mode_y
                .get(pos.wrapping_sub(1))
                .copied()
                .unwrap_or(0);
            let nb = self
                .pred_mode_y
                .get(pos.wrapping_sub(3))
                .copied()
                .unwrap_or(0);
            let mut predpred = na.min(nb);
            if predpred == NOT_AVAIL as i32 {
                predpred = INTRA_L_LP as i32;
            }
            if gb.get_bits1() == 0 {
                let rem_mode = gb.get_bits(2) as i32;
                predpred = rem_mode + i32::from(rem_mode >= predpred);
            }
            if let Some(p) = self.pred_mode_y.get_mut(pos) {
                *p = predpred;
            }
        }
        let mut pred_mode_uv = get_ue_golomb_31(gb) as u32;
        if pred_mode_uv > 6 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.modify_mb_i(&mut pred_mode_uv);

        // get coded block pattern
        if self.cur_pict_type == AV_PICTURE_TYPE_I {
            cbp_code = get_ue_golomb(gb)?;
        }
        if cbp_code < 0 || cbp_code as u32 > 63 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.cbp = CBP_TAB.get(cbp_code as usize).copied().unwrap_or([0, 0])[0] as i32;
        if self.cbp != 0 && self.qp_fixed == 0 {
            let se = get_se_golomb(gb)?;
            self.qp = self.qp.wrapping_add(se) & 63; // qp_delta
        }

        // luma intra prediction interleaved with residual decode/transform/add
        for block in 0..4usize {
            let d = self.cy + self.luma_scan[block];
            let (top, left) = self.load_intra_pred_luma(block);
            let mode = self
                .pred_mode_y
                .get(SCAN3X3[block] as usize)
                .copied()
                .unwrap_or(0);
            let f = intra_pred_luma(mode);
            let stride = self.l_stride;
            f(&mut self.cur.data, d, stride, &top, &left);
            if self.cbp & (1 << block) != 0 {
                self.decode_residual_block(gb, &INTRA_DEC, 1, self.qp, d, stride)?;
            }
        }

        // chroma intra prediction
        self.load_intra_pred_chroma();
        let mbx = self.mbx;
        let mut top_u = [0u8; 10];
        let mut top_v = [0u8; 10];
        for i in 0..10 {
            top_u[i] = self.top_border_u.get(mbx * 10 + i).copied().unwrap_or(0);
            top_v[i] = self.top_border_v.get(mbx * 10 + i).copied().unwrap_or(0);
        }
        let left_u = self.left_border_u;
        let left_v = self.left_border_v;
        let f = intra_pred_chroma(pred_mode_uv as usize);
        let (cu, cv, cs) = (self.cu, self.cv, self.c_stride);
        f(&mut self.cur.data, cu, cs, &top_u, &left_u);
        f(&mut self.cur.data, cv, cs, &top_v, &left_v);

        self.decode_residual_chroma(gb)?;
        self.filter(I_8X8);
        self.set_mv_intra();
        Ok(())
    }

    fn decode_mb_p(&mut self, gb: &mut GetBitContext, mb_type: i32) -> Result<(), i32> {
        self.init_mb();
        match mb_type {
            P_SKIP => {
                self.ff_cavs_mv(gb, MV_FWD_X0, MV_FWD_C2, MV_PRED_PSKIP, BLK_16X16, 0)?;
            }
            P_16X16 => {
                let r = if self.ref_flag != 0 {
                    0
                } else {
                    gb.get_bits1() as i32
                };
                self.ff_cavs_mv(gb, MV_FWD_X0, MV_FWD_C2, MV_PRED_MEDIAN, BLK_16X16, r)?;
            }
            P_16X8 => {
                let r0 = if self.ref_flag != 0 {
                    0
                } else {
                    gb.get_bits1() as i32
                };
                let r2 = if self.ref_flag != 0 {
                    0
                } else {
                    gb.get_bits1() as i32
                };
                self.ff_cavs_mv(gb, MV_FWD_X0, MV_FWD_C2, MV_PRED_TOP, BLK_16X8, r0)?;
                self.ff_cavs_mv(gb, MV_FWD_X2, MV_FWD_A1, MV_PRED_LEFT, BLK_16X8, r2)?;
            }
            P_8X16 => {
                let r0 = if self.ref_flag != 0 {
                    0
                } else {
                    gb.get_bits1() as i32
                };
                let r1 = if self.ref_flag != 0 {
                    0
                } else {
                    gb.get_bits1() as i32
                };
                self.ff_cavs_mv(gb, MV_FWD_X0, MV_FWD_B3, MV_PRED_LEFT, BLK_8X16, r0)?;
                self.ff_cavs_mv(gb, MV_FWD_X1, MV_FWD_C2, MV_PRED_TOPRIGHT, BLK_8X16, r1)?;
            }
            P_8X8 => {
                let mut r = [0i32; 4];
                for v in r.iter_mut() {
                    *v = if self.ref_flag != 0 {
                        0
                    } else {
                        gb.get_bits1() as i32
                    };
                }
                self.ff_cavs_mv(gb, MV_FWD_X0, MV_FWD_B3, MV_PRED_MEDIAN, BLK_8X8, r[0])?;
                self.ff_cavs_mv(gb, MV_FWD_X1, MV_FWD_C2, MV_PRED_MEDIAN, BLK_8X8, r[1])?;
                self.ff_cavs_mv(gb, MV_FWD_X2, MV_FWD_X1, MV_PRED_MEDIAN, BLK_8X8, r[2])?;
                self.ff_cavs_mv(gb, MV_FWD_X3, MV_FWD_X0, MV_PRED_MEDIAN, BLK_8X8, r[3])?;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        self.inter(mb_type);
        self.set_intra_mode_default();
        self.store_mvs();
        if mb_type != P_SKIP {
            self.decode_residual_inter(gb)?;
        }
        self.filter(mb_type);
        if let Some(p) = self.col_type_base.get_mut(self.mbidx) {
            *p = mb_type as u8;
        }
        Ok(())
    }

    fn decode_mb_b(&mut self, gb: &mut GetBitContext, mb_type: i32) -> Result<(), i32> {
        self.init_mb();

        // reset all MVs
        self.mv[MV_FWD_X0] = CAVS_DIR_MV;
        set_mvs(&mut self.mv, MV_FWD_X0, BLK_16X16);
        self.mv[MV_BWD_X0] = CAVS_DIR_MV;
        set_mvs(&mut self.mv, MV_BWD_X0, BLK_16X16);
        match mb_type {
            B_SKIP | B_DIRECT => {
                if self.col_type_base.get(self.mbidx).copied().unwrap_or(0) == 0 {
                    // intra MB at co-location: do in-plane prediction
                    self.ff_cavs_mv(gb, MV_FWD_X0, MV_FWD_C2, MV_PRED_BSKIP, BLK_16X16, 1)?;
                    self.ff_cavs_mv(gb, MV_BWD_X0, MV_BWD_C2, MV_PRED_BSKIP, BLK_16X16, 0)?;
                } else {
                    // direct prediction from co-located P MB, block-wise
                    for block in 0..4 {
                        self.mv_pred_direct(MV_SCAN[block] as usize, self.mbidx * 4 + block);
                    }
                }
            }
            B_FWD_16X16 => {
                self.ff_cavs_mv(gb, MV_FWD_X0, MV_FWD_C2, MV_PRED_MEDIAN, BLK_16X16, 1)?;
            }
            B_SYM_16X16 => {
                self.ff_cavs_mv(gb, MV_FWD_X0, MV_FWD_C2, MV_PRED_MEDIAN, BLK_16X16, 1)?;
                self.mv_pred_sym(MV_FWD_X0, BLK_16X16);
            }
            B_BWD_16X16 => {
                self.ff_cavs_mv(gb, MV_BWD_X0, MV_BWD_C2, MV_PRED_MEDIAN, BLK_16X16, 0)?;
            }
            B_8X8 => {
                const TMP_UNUSED_INX: usize = 7;
                let mut flags: usize = 0;
                let mut sub_type = [0u32; 4];
                for st in sub_type.iter_mut() {
                    *st = gb.get_bits(2);
                }
                for block in 0..4usize {
                    match sub_type[block] {
                        B_SUB_DIRECT => {
                            if self.col_type_base.get(self.mbidx).copied().unwrap_or(0) == 0 {
                                // intra MB at co-location, do in-plane prediction
                                if flags == 0 {
                                    // if col-MB is intra, current block size is 16x16 (AVS 9.9.1)
                                    if block > 0 {
                                        self.mv[TMP_UNUSED_INX] = self.mv[MV_FWD_X0];
                                        self.mv[TMP_UNUSED_INX + MV_BWD_OFFS] =
                                            self.mv[MV_FWD_X0 + MV_BWD_OFFS];
                                    }
                                    self.ff_cavs_mv(
                                        gb,
                                        MV_FWD_X0,
                                        MV_FWD_C2,
                                        MV_PRED_BSKIP,
                                        BLK_8X8,
                                        1,
                                    )?;
                                    self.ff_cavs_mv(
                                        gb,
                                        MV_FWD_X0 + MV_BWD_OFFS,
                                        MV_FWD_C2 + MV_BWD_OFFS,
                                        MV_PRED_BSKIP,
                                        BLK_8X8,
                                        0,
                                    )?;
                                    if block > 0 {
                                        flags = MV_SCAN[block] as usize;
                                        self.mv[flags] = self.mv[MV_FWD_X0];
                                        self.mv[flags + MV_BWD_OFFS] =
                                            self.mv[MV_FWD_X0 + MV_BWD_OFFS];
                                        self.mv[MV_FWD_X0] = self.mv[TMP_UNUSED_INX];
                                        self.mv[MV_FWD_X0 + MV_BWD_OFFS] =
                                            self.mv[TMP_UNUSED_INX + MV_BWD_OFFS];
                                    } else {
                                        flags = MV_FWD_X0;
                                    }
                                } else {
                                    self.mv[MV_SCAN[block] as usize] = self.mv[flags];
                                    self.mv[MV_SCAN[block] as usize + MV_BWD_OFFS] =
                                        self.mv[flags + MV_BWD_OFFS];
                                }
                            } else {
                                self.mv_pred_direct(
                                    MV_SCAN[block] as usize,
                                    self.mbidx * 4 + block,
                                );
                            }
                        }
                        B_SUB_FWD => {
                            self.ff_cavs_mv(
                                gb,
                                MV_SCAN[block] as usize,
                                (MV_SCAN[block] as usize).wrapping_sub(3),
                                MV_PRED_MEDIAN,
                                BLK_8X8,
                                1,
                            )?;
                        }
                        B_SUB_SYM => {
                            self.ff_cavs_mv(
                                gb,
                                MV_SCAN[block] as usize,
                                (MV_SCAN[block] as usize).wrapping_sub(3),
                                MV_PRED_MEDIAN,
                                BLK_8X8,
                                1,
                            )?;
                            self.mv_pred_sym(MV_SCAN[block] as usize, BLK_8X8);
                        }
                        _ => {}
                    }
                }
                for block in 0..4usize {
                    if sub_type[block] == B_SUB_BWD {
                        self.ff_cavs_mv(
                            gb,
                            MV_SCAN[block] as usize + MV_BWD_OFFS,
                            MV_SCAN[block] as usize + MV_BWD_OFFS - 3,
                            MV_PRED_MEDIAN,
                            BLK_8X8,
                            0,
                        )?;
                    }
                }
            }
            _ => {
                if mb_type <= B_SYM_16X16 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let flags = PARTITION_FLAGS.get(mb_type as usize).copied().unwrap_or(0);
                if mb_type & 1 != 0 {
                    // 16x8 macroblock types
                    if flags & FWD0 != 0 {
                        self.ff_cavs_mv(gb, MV_FWD_X0, MV_FWD_C2, MV_PRED_TOP, BLK_16X8, 1)?;
                    }
                    if flags & SYM0 != 0 {
                        self.mv_pred_sym(MV_FWD_X0, BLK_16X8);
                    }
                    if flags & FWD1 != 0 {
                        self.ff_cavs_mv(gb, MV_FWD_X2, MV_FWD_A1, MV_PRED_LEFT, BLK_16X8, 1)?;
                    }
                    if flags & SYM1 != 0 {
                        self.mv_pred_sym(MV_FWD_X2, BLK_16X8);
                    }
                    if flags & BWD0 != 0 {
                        self.ff_cavs_mv(gb, MV_BWD_X0, MV_BWD_C2, MV_PRED_TOP, BLK_16X8, 0)?;
                    }
                    if flags & BWD1 != 0 {
                        self.ff_cavs_mv(gb, MV_BWD_X2, MV_BWD_A1, MV_PRED_LEFT, BLK_16X8, 0)?;
                    }
                } else {
                    // 8x16 macroblock types
                    if flags & FWD0 != 0 {
                        self.ff_cavs_mv(gb, MV_FWD_X0, MV_FWD_B3, MV_PRED_LEFT, BLK_8X16, 1)?;
                    }
                    if flags & SYM0 != 0 {
                        self.mv_pred_sym(MV_FWD_X0, BLK_8X16);
                    }
                    if flags & FWD1 != 0 {
                        self.ff_cavs_mv(gb, MV_FWD_X1, MV_FWD_C2, MV_PRED_TOPRIGHT, BLK_8X16, 1)?;
                    }
                    if flags & SYM1 != 0 {
                        self.mv_pred_sym(MV_FWD_X1, BLK_8X16);
                    }
                    if flags & BWD0 != 0 {
                        self.ff_cavs_mv(gb, MV_BWD_X0, MV_BWD_B3, MV_PRED_LEFT, BLK_8X16, 0)?;
                    }
                    if flags & BWD1 != 0 {
                        self.ff_cavs_mv(gb, MV_BWD_X1, MV_BWD_C2, MV_PRED_TOPRIGHT, BLK_8X16, 0)?;
                    }
                }
            }
        }
        self.inter(mb_type);
        self.set_intra_mode_default();
        if mb_type != B_SKIP {
            self.decode_residual_inter(gb)?;
        }
        self.filter(mb_type);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // slice / picture / sequence level (cavsdec.c)
    // -----------------------------------------------------------------------

    fn decode_slice_header(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        if self.stc >= self.mb_height as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.mby = self.stc as usize;
        self.mbidx = self.mby * self.mb_width;

        // mark top macroblocks as unavailable
        self.flags &= !(B_AVAIL | C_AVAIL);
        if self.pic_qp_fixed == 0 {
            self.qp_fixed = gb.get_bits1() as i32;
            self.qp = gb.get_bits(6) as i32;
        }
        // inter frame or second slice can have weighting params
        if self.cur_pict_type != AV_PICTURE_TYPE_I
            || (self.pic_structure == 0 && self.mby >= self.mb_width / 2)
        {
            if gb.get_bits1() != 0 {
                // C logs "weighted prediction not yet supported" and continues
            }
        }
        Ok(())
    }

    fn check_for_slice(&mut self, gb: &mut GetBitContext) -> bool {
        if self.mbx != 0 {
            return false;
        }
        let mut align = (-gb.get_bits_count()) & 7;
        // check for stuffing byte
        if align == 0 && gb.show_bits(8) == 0x80 {
            align = 8;
        }
        if (gb.show_bits_long(24 + align) & 0xFFFFFF) == 0x000001 {
            gb.skip_bits_long(24 + align);
            self.stc = gb.get_bits(8);
            if self.stc >= self.mb_height as u32 {
                return false;
            }
            let _ = self.decode_slice_header(gb);
            return true;
        }
        false
    }

    fn decode_pic(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        if self.top_qp.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }

        self.cur = FrameBuf::new(self.mb_width, self.mb_height);

        gb.skip_bits(16); // bbv_dwlay
        if self.stc == PIC_PB_START_CODE {
            self.cur_pict_type = gb.get_bits(2) as i32 + AV_PICTURE_TYPE_I;
            if self.cur_pict_type > AV_PICTURE_TYPE_B {
                return Err(AVERROR_INVALIDDATA);
            }
            if self.dpb[0].frame.is_none()
                || (self.dpb[1].frame.is_none() && self.cur_pict_type == AV_PICTURE_TYPE_B)
            {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            self.cur_pict_type = AV_PICTURE_TYPE_I;
            if gb.get_bits1() != 0 {
                gb.skip_bits(24); // time_code
            }
            // old clips were progressive low_delay; bump revision otherwise
            if self.low_delay != 0 || (gb.show_bits(9) & 1) == 0 {
                self.stream_revision = 1;
            } else if (gb.show_bits(11) & 3) != 0 {
                self.stream_revision = 1;
            }
            if self.stream_revision > 0 {
                gb.skip_bits(1); // marker_bit
            }
        }

        if gb.bits_left() < 23 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.init_pic()?;
        self.cur_poc = gb.get_bits(8) as i32 * 2;

        // get temporal distances and MV scaling factors
        if self.cur_pict_type != AV_PICTURE_TYPE_B {
            self.dist[0] = (self.cur_poc - self.dpb[0].poc) & 511;
        } else {
            self.dist[0] = (self.dpb[0].poc - self.cur_poc) & 511;
        }
        self.dist[1] = (self.cur_poc - self.dpb[1].poc) & 511;
        self.scale_den[0] = if self.dist[0] != 0 {
            512 / self.dist[0]
        } else {
            0
        };
        self.scale_den[1] = if self.dist[1] != 0 {
            512 / self.dist[1]
        } else {
            0
        };
        if self.cur_pict_type == AV_PICTURE_TYPE_B {
            self.sym_factor = self.dist[0] * self.scale_den[1];
            if self.sym_factor.abs() > 32768 {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            self.direct_den[0] = if self.dist[0] != 0 {
                16384 / self.dist[0]
            } else {
                0
            };
            self.direct_den[1] = if self.dist[1] != 0 {
                16384 / self.dist[1]
            } else {
                0
            };
        }

        if self.low_delay != 0 {
            let _ = get_ue_golomb(gb); // bbv_check_times
        }
        self.progressive = gb.get_bits1() as i32;
        self.pic_structure = 1;
        if self.progressive == 0 {
            self.pic_structure = gb.get_bits1() as i32;
        }
        if self.pic_structure == 0 && self.stc == PIC_PB_START_CODE {
            gb.skip_bits1(); // advanced_pred_mode_disable
        }
        gb.skip_bits1(); // top_field_first
        gb.skip_bits1(); // repeat_first_field
        self.pic_qp_fixed = gb.get_bits1() as i32;
        self.qp_fixed = self.pic_qp_fixed;
        self.qp = gb.get_bits(6) as i32;
        if self.cur_pict_type == AV_PICTURE_TYPE_I {
            if self.progressive == 0 && self.pic_structure == 0 {
                gb.skip_bits1();
            }
            gb.skip_bits(4); // reserved bits
        } else {
            if !(self.cur_pict_type == AV_PICTURE_TYPE_B && self.pic_structure == 1) {
                self.ref_flag = gb.get_bits1() as i32;
            }
            gb.skip_bits(4); // reserved bits
            self.skip_mode_flag = gb.get_bits1() as i32;
        }
        self.loop_filter_disable = gb.get_bits1() as i32;
        if self.loop_filter_disable == 0 && gb.get_bits1() != 0 {
            let a = get_se_golomb(gb)?;
            let b = get_se_golomb(gb)?;
            self.alpha_offset = a;
            self.beta_offset = b;
            if !(-64..=64).contains(&a) || !(-64..=64).contains(&b) {
                self.alpha_offset = 0;
                self.beta_offset = 0;
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            self.alpha_offset = 0;
            self.beta_offset = 0;
        }

        #[allow(unused_assignments)]
        let mut ret: Result<(), i32> = Ok(());
        let mut skip_count: i64 = -1;
        match self.cur_pict_type {
            AV_PICTURE_TYPE_I => loop {
                self.check_for_slice(gb);
                ret = self.decode_mb_i(gb, 0);
                if ret.is_err() {
                    break;
                }
                if !self.next_mb() {
                    break;
                }
            },
            AV_PICTURE_TYPE_P => loop {
                if self.check_for_slice(gb) {
                    skip_count = -1;
                }
                if self.skip_mode_flag != 0 && skip_count < 0 {
                    if gb.bits_left() < 1 {
                        ret = Err(AVERROR_INVALIDDATA);
                        break;
                    }
                    match get_ue_golomb(gb) {
                        Ok(v) => skip_count = v as i64,
                        Err(e) => {
                            ret = Err(e);
                            break;
                        }
                    }
                    if skip_count < 0 {
                        ret = Err(AVERROR_INVALIDDATA);
                        break;
                    }
                }
                if self.skip_mode_flag != 0 && {
                    let s = skip_count;
                    skip_count -= 1;
                    s != 0
                } {
                    ret = self.decode_mb_p(gb, P_SKIP);
                } else {
                    if gb.bits_left() < 1 {
                        ret = Err(AVERROR_INVALIDDATA);
                        break;
                    }
                    let mb_type = match get_ue_golomb(gb) {
                        Ok(v) => v + P_SKIP + self.skip_mode_flag,
                        Err(e) => {
                            ret = Err(e);
                            break;
                        }
                    };
                    if mb_type > P_8X8 {
                        ret = self.decode_mb_i(gb, mb_type - P_8X8 - 1);
                    } else {
                        ret = self.decode_mb_p(gb, mb_type);
                    }
                }
                if ret.is_err() {
                    break;
                }
                if !self.next_mb() {
                    break;
                }
            },
            _ => loop {
                // AV_PICTURE_TYPE_B
                if self.check_for_slice(gb) {
                    skip_count = -1;
                }
                if self.skip_mode_flag != 0 && skip_count < 0 {
                    if gb.bits_left() < 1 {
                        ret = Err(AVERROR_INVALIDDATA);
                        break;
                    }
                    match get_ue_golomb(gb) {
                        Ok(v) => skip_count = v as i64,
                        Err(e) => {
                            ret = Err(e);
                            break;
                        }
                    }
                    if skip_count < 0 {
                        ret = Err(AVERROR_INVALIDDATA);
                        break;
                    }
                }
                if self.skip_mode_flag != 0 && {
                    let s = skip_count;
                    skip_count -= 1;
                    s != 0
                } {
                    ret = self.decode_mb_b(gb, B_SKIP);
                } else {
                    if gb.bits_left() < 1 {
                        ret = Err(AVERROR_INVALIDDATA);
                        break;
                    }
                    let mb_type = match get_ue_golomb(gb) {
                        Ok(v) => v + B_SKIP + self.skip_mode_flag,
                        Err(e) => {
                            ret = Err(e);
                            break;
                        }
                    };
                    if mb_type > B_8X8 {
                        ret = self.decode_mb_i(gb, mb_type - B_8X8 - 1);
                    } else {
                        ret = self.decode_mb_b(gb, mb_type);
                    }
                }
                if ret.is_err() {
                    break;
                }
                if !self.next_mb() {
                    break;
                }
            },
        }

        if ret.is_ok() && self.cur_pict_type != AV_PICTURE_TYPE_B {
            // av_frame_unref(DPB[1]); swap(cur, DPB[1]); swap(DPB[0], DPB[1])
            self.dpb[1].frame = None;
            let old_frame = self.dpb[1].frame.take();
            let old_poc = self.dpb[1].poc;
            self.dpb[1].frame = Some(self.cur.take());
            self.dpb[1].poc = self.cur_poc;
            self.cur = old_frame.unwrap_or_default();
            self.cur_poc = old_poc;
            self.dpb.swap(0, 1);
        }
        ret
    }

    fn decode_seq_header(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        self.profile = gb.get_bits(8) as i32;
        if self.profile != 0x20 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        self.level = gb.get_bits(8) as i32;
        gb.skip_bits1(); // progressive sequence

        let width = gb.get_bits(14) as i32;
        let height = gb.get_bits(14) as i32;
        if (self.width != 0 || self.height != 0) && (self.width != width || self.height != height) {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip_bits(2); // chroma format
        gb.skip_bits(3); // sample_precision
        self.aspect_ratio = gb.get_bits(4) as i32;
        let frame_rate_code = gb.get_bits(4) as i32;
        let _ = frame_rate_code; // framerate is not carried on the Rust frame
        gb.skip_bits(18); // bit_rate_lower
        gb.skip_bits1(); // marker_bit
        gb.skip_bits(12); // bit_rate_upper
        self.low_delay = gb.get_bits1() as i32;

        self.width = width;
        self.height = height;
        self.mb_width = ((width + 15) >> 4) as usize;
        self.mb_height = ((height + 15) >> 4) as usize;
        if self.top_qp.is_empty() {
            self.init_top_lines()?;
        }
        if self.edge_emu_buffer.is_empty() {
            self.edge_emu_buffer = alloc_zeroed(self.mb_width * 16 * 48 + 64)?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // packet level (cavsdec.c cavs_decode_frame)
    // -----------------------------------------------------------------------

    fn decode_frame_inner(&mut self, data: &[u8], out: &mut Vec<AVFrame>) -> Result<(), i32> {
        self.stc = 0;
        let mut buf_pos = 0usize;
        let mut stc: u32 = u32::MAX;
        let mut frame_start = 0;
        let mut out_frame: Option<AVFrame> = None;
        loop {
            buf_pos = find_start_code(data, buf_pos, &mut stc);
            if (stc & 0xFFFF_FE00) != 0 || buf_pos == data.len() {
                break;
            }
            let input_size = data.len() - buf_pos;
            let mut gb = GetBitContext::init_get_bits(&data[buf_pos..buf_pos + input_size]);
            match stc {
                CAVS_START_CODE => {
                    let _ = self.decode_seq_header(&mut gb);
                }
                PIC_I_START_CODE | PIC_PB_START_CODE => {
                    if stc == PIC_I_START_CODE && !self.got_keyframe {
                        self.dpb[0].frame = None;
                        self.dpb[1].frame = None;
                        self.got_keyframe = true;
                    }
                    if frame_start > 1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    frame_start += 1;
                    out_frame = None; // C unrefs the previously produced frame
                    if !self.got_keyframe {
                        continue;
                    }
                    self.stc = stc;
                    if self.decode_pic(&mut gb).is_err() {
                        continue;
                    }
                    if self.cur_pict_type != AV_PICTURE_TYPE_B {
                        let idx = usize::from(self.low_delay == 0);
                        if let Some(f) = self.dpb.get(idx).and_then(|e| e.frame.as_ref()) {
                            out_frame = Some(self.visible_frame(f));
                        }
                    } else {
                        let f = self.cur.take();
                        out_frame = Some(self.visible_frame(&f));
                    }
                }
                EXT_START_CODE | USER_START_CODE => {}
                _ => {
                    if stc <= SLICE_MAX_START_CODE {
                        let _ = self.decode_slice_header(&mut gb);
                    }
                }
            }
        }
        if let Some(f) = out_frame {
            out.push(f);
        }
        Ok(())
    }

    fn decode_flush(&mut self, out: &mut Vec<AVFrame>) {
        if self.low_delay == 0 {
            if let Some(f) = self.dpb[0].frame.take() {
                out.push(self.visible_frame(&f));
            }
        }
    }

    fn visible_frame(&self, buf: &FrameBuf) -> AVFrame {
        let w = self.width.max(0) as usize;
        let h = self.height.max(0) as usize;
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_YUV420P;
        f.width = self.width;
        f.height = self.height;
        for p in 0..3 {
            let (pw, ph, stride, off) = if p == 0 {
                (w, h, buf.l_stride, 0usize)
            } else {
                let off = if p == 1 { buf.u_off() } else { buf.v_off() };
                ((w + 1) / 2, (h + 1) / 2, buf.c_stride, off)
            };
            if pw == 0 || ph == 0 || stride == 0 {
                continue;
            }
            let mut plane = vec![0u8; pw * ph];
            for y in 0..ph {
                for x in 0..pw {
                    plane[y * pw + x] = buf.data.get(off + y * stride + x).copied().unwrap_or(0);
                }
            }
            f.buf[p] = Some(AVBuffer::from_bytes(&plane));
            f.linesize[p] = pw as i32;
        }
        f
    }
}

// ---------------------------------------------------------------------------
// cavs.c: boundary strength / filter parameters
// ---------------------------------------------------------------------------

/// `get_bs`: boundary strength between two motion vectors.
fn get_bs(mv: &[CavsVector; 24], idx_p: usize, idx_q: usize, b: i32) -> i32 {
    let mut p = mv.get(idx_p).copied().unwrap_or_default();
    let mut q = mv.get(idx_q).copied().unwrap_or_default();
    if p.ref_ == REF_INTRA || q.ref_ == REF_INTRA {
        return 2;
    }
    if (p.x as i32 - q.x as i32).abs() >= 4
        || (p.y as i32 - q.y as i32).abs() >= 4
        || p.ref_ != q.ref_
    {
        return 1;
    }
    if b != 0 {
        p = mv.get(idx_p + MV_BWD_OFFS).copied().unwrap_or_default();
        q = mv.get(idx_q + MV_BWD_OFFS).copied().unwrap_or_default();
        if (p.x as i32 - q.x as i32).abs() >= 4
            || (p.y as i32 - q.y as i32).abs() >= 4
            || p.ref_ != q.ref_
        {
            return 1;
        }
    }
    0
}

/// `SET_PARAMS`: map the average QP (plus offsets) through the filter tabs.
fn set_params(qp_avg: i32, alpha_offset: i32, beta_offset: i32) -> (i32, i32, i32) {
    let idx = |v: i32| v.clamp(0, 63) as usize;
    let alpha = ALPHA_TAB
        .get(idx(qp_avg + alpha_offset))
        .copied()
        .unwrap_or(0) as i32;
    let beta = BETA_TAB
        .get(idx(qp_avg + beta_offset))
        .copied()
        .unwrap_or(0) as i32;
    let tc = TC_TAB.get(idx(qp_avg + alpha_offset)).copied().unwrap_or(0) as i32;
    (alpha, beta, tc)
}

// ---------------------------------------------------------------------------
// startcode.h: avpriv_find_start_code
// ---------------------------------------------------------------------------

/// Literal port of `avpriv_find_start_code`: returns the position just past
/// the next start code (or `end`), updating the 32-bit `state`.
fn find_start_code(p: &[u8], mut pos: usize, state: &mut u32) -> usize {
    let end = p.len();
    if pos >= end {
        return end;
    }
    for _ in 0..3 {
        let tmp = *state << 8;
        *state = tmp.wrapping_add(p.get(pos).copied().unwrap_or(0) as u32);
        pos += 1;
        if tmp == 0x100 || pos == end {
            return pos;
        }
    }
    while pos < end {
        let p1 = p.get(pos - 1).copied().unwrap_or(0);
        let p2 = p.get(pos - 2).copied().unwrap_or(0);
        let p3 = p.get(pos - 3).copied().unwrap_or(0);
        if p1 > 1 {
            pos += 3;
        } else if p2 != 0 {
            pos += 2;
        } else if p3 != 0 || p1 != 1 {
            pos += 1;
        } else {
            pos += 1;
            break;
        }
    }
    let q = pos.min(end).saturating_sub(4);
    *state = u32::from_be_bytes([
        p.get(q).copied().unwrap_or(0),
        p.get(q + 1).copied().unwrap_or(0),
        p.get(q + 2).copied().unwrap_or(0),
        p.get(q + 3).copied().unwrap_or(0),
    ]);
    q + 4
}

// ---------------------------------------------------------------------------
// parser (cavs_parser.c + ff_combine_frame from parser.c)
// ---------------------------------------------------------------------------

/// `END_NOT_FOUND` (parser.h).
const END_NOT_FOUND: i32 = -100;
/// `AV_INPUT_BUFFER_PADDING_SIZE` (defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `ParseContext` (parser_internal.h), the subset `ff_combine_frame` uses.
#[derive(Default)]
struct ParseContext {
    buffer: Vec<u8>,
    index: usize,
    last_index: usize,
    overread_index: usize,
    overread: i32,
    state: i32,
    state64: u64,
}

impl ParseContext {
    /// Port of `ff_combine_frame`: append `buf` to the parse buffer and, once
    /// `next` marks a frame boundary, return the completed frame.
    fn combine_frame(&mut self, next: i32, buf: &[u8]) -> Result<Option<Vec<u8>>, i32> {
        // Copy overread bytes from last frame into buffer.
        while self.overread > 0 {
            let b = self.buffer.get(self.overread_index).copied().unwrap_or(0);
            if self.index < self.buffer.len() {
                self.buffer[self.index] = b;
            } else {
                self.buffer.push(b);
            }
            self.index += 1;
            self.overread_index += 1;
            self.overread -= 1;
        }

        if next > buf.len() as i32 {
            return Err(-22); // AVERROR(EINVAL)
        }
        let mut next = next;
        // flush remaining if EOF
        if buf.is_empty() && next == END_NOT_FOUND {
            next = 0;
        }
        self.last_index = self.index;

        if next == END_NOT_FOUND {
            self.buffer.extend_from_slice(buf);
            self.index += buf.len();
            return Ok(None);
        }

        let frame_len = self.index as i64 + next as i64;
        self.overread_index = frame_len.max(0) as usize;

        let frame;
        if self.index != 0 {
            // append to buffer: next + padding bytes (the tail is zero-filled)
            let need = next + AV_INPUT_BUFFER_PADDING_SIZE as i32;
            if need > 0 {
                for k in 0..need as usize {
                    self.buffer.push(buf.get(k).copied().unwrap_or(0));
                }
            }
            self.index = 0;
            let n = frame_len.max(0) as usize;
            frame = Some(self.buffer.get(..n).unwrap_or(&self.buffer[..]).to_vec());
        } else {
            let n = next.max(0) as usize;
            frame = Some(buf.get(..n).unwrap_or(buf).to_vec());
        }

        // store overread bytes (never reached for CAVS: next >= 0)
        if next < -8 {
            self.overread += -8 - next;
            next = -8;
        }
        while next < 0 {
            let idx = self.last_index as i64 + next as i64;
            let b = if idx >= 0 {
                self.buffer.get(idx as usize).copied().unwrap_or(0)
            } else {
                0
            };
            self.state = (((self.state as u32) << 8) | b as u32) as i32;
            self.state64 = (self.state64 << 8) | b as u64;
            self.overread += 1;
            next += 1;
        }
        Ok(frame)
    }
}

/// CAVS elementary-stream parser (`cavs_parser.c`): splits the stream into
/// coded pictures at picture/sequence start codes. The metadata side of
/// `cavs_parse_frame` (width/height/pict_type/key_frame) has no counterpart
/// in this crate's [`Parser`] trait and is not carried.
#[derive(Default)]
pub struct CavsParser {
    frame_start_found: i32,
    state: u32,
    pc: ParseContext,
}

impl CavsParser {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `cavs_find_frame_end`.
    fn find_frame_end(&mut self, buf: &[u8]) -> i32 {
        let mut pic_found = self.frame_start_found;
        let mut state = self.state;
        let mut i = 0usize;
        if pic_found == 0 {
            while i < buf.len() {
                state = (state << 8) | buf[i] as u32;
                i += 1;
                if state == PIC_I_START_CODE || state == PIC_PB_START_CODE {
                    pic_found = 1;
                    break;
                }
            }
        }
        if pic_found != 0 {
            // EOF considered as end of frame
            if buf.is_empty() {
                return 0;
            }
            while i < buf.len() {
                state = (state << 8) | buf[i] as u32;
                if state == PIC_I_START_CODE
                    || state == PIC_PB_START_CODE
                    || state == CAVS_START_CODE
                {
                    self.frame_start_found = 0;
                    self.state = u32::MAX; // C: pc->state = -1
                    return i as i32 - 3;
                }
                i += 1;
            }
        }
        self.frame_start_found = pic_found;
        self.state = state;
        END_NOT_FOUND
    }
}

impl Parser for CavsParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let next = self.find_frame_end(data);
        let frame = self.pc.combine_frame(next, data)?;
        let consumed = if next == END_NOT_FOUND {
            data.len()
        } else {
            next.max(0) as usize
        };
        let pkt = match frame {
            Some(f) if !f.is_empty() => Some(AVPacket::new(&f)),
            _ => None,
        };
        Ok((consumed, pkt))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_CAVS
    }
}

// ---------------------------------------------------------------------------
// decoder interface
// ---------------------------------------------------------------------------

/// CAVS (AVS1-P2 JiZhun) decoder.
pub struct CavsDecoder {
    c: Cavs,
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
}

impl Default for CavsDecoder {
    fn default() -> Self {
        Self {
            c: Cavs::default(),
            queue: std::collections::VecDeque::new(),
            flushed: false,
        }
    }
}

impl CavsDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Decoder for CavsDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        let mut out: Vec<AVFrame> = Vec::new();
        match packet {
            None => {
                self.c.decode_flush(&mut out);
                self.flushed = true;
                for f in out {
                    self.queue.push_back(f);
                }
                Ok(())
            }
            Some(pkt) => {
                self.flushed = false;
                let r = self.c.decode_frame_inner(pkt.data(), &mut out);
                for f in out {
                    self.queue.push_back(f);
                }
                r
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
        self.c.got_keyframe = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_CAVS
    }

    fn name(&self) -> &'static str {
        "cavs"
    }
}

#[cfg(test)]
mod golden {
    use super::*;

    /// One golden record: the header line plus the following body lines.
    fn records(txt: &str) -> Vec<(&str, Vec<Vec<i32>>)> {
        let lines: Vec<&str> = txt.lines().collect();
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < lines.len() {
            let line = lines[i];
            if line.starts_with('#') || line.trim().is_empty() {
                i += 1;
                continue;
            }
            let tag = line.split_whitespace().next().unwrap_or("");
            let nbody = match tag {
                "idct" | "pred" | "qpel" | "chroma" => 3,
                "filt" => 2,
                _ => 0,
            };
            let mut body = Vec::new();
            for k in 0..nbody {
                body.push(
                    lines
                        .get(i + 1 + k)
                        .unwrap_or(&"")
                        .split_whitespace()
                        .skip(1)
                        .filter_map(|t| t.parse::<i32>().ok())
                        .collect::<Vec<i32>>(),
                );
            }
            out.push((line, body));
            i += 1 + nbody;
        }
        out
    }

    fn u8s(v: &[i32]) -> Vec<u8> {
        v.iter().map(|&x| x as u8).collect()
    }

    /// All DSP-level golden vectors captured from the upstream C
    /// implementation (FFmpeg release/9.1, compiled with gcc):
    /// `cavs_idct8_add_c`, the intra predictors and loop filters of
    /// `cavs.c`, the qpel filters of `cavsdsp.c` and the 8-bit H.264
    /// chroma motion compensation. Stored in `tests/cavs/dsp_golden.txt`.
    #[test]
    fn dsp_golden_vectors() {
        let txt = include_str!("../tests/cavs/dsp_golden.txt");
        let mut n_idct = 0;
        let mut n_pred = 0;
        let mut n_filt = 0;
        let mut n_qpel = 0;
        let mut n_chroma = 0;
        for (hdr, body) in records(txt) {
            let toks: Vec<&str> = hdr.split_whitespace().collect();
            match toks[0] {
                "idct" => {
                    let mut block: [i16; 64] = [0; 64];
                    for (b, &v) in block.iter_mut().zip(body[0].iter()) {
                        *b = v as i16;
                    }
                    let mut dst = u8s(&body[1]);
                    let want = u8s(&body[2]);
                    let mut framedata = vec![0u8; 64 + 8 * 7];
                    for y in 0..8 {
                        framedata[y * 8..y * 8 + 8].copy_from_slice(&dst[y * 8..y * 8 + 8]);
                    }
                    cavs_idct8_add(&mut framedata, 0, 8, &mut block);
                    for y in 0..8 {
                        dst[y * 8..y * 8 + 8].copy_from_slice(&framedata[y * 8..y * 8 + 8]);
                    }
                    assert_eq!(dst, want, "idct case {n_idct}");
                    n_idct += 1;
                }
                "pred" => {
                    let top = u8s(&body[0]);
                    let left = u8s(&body[1]);
                    let want = u8s(&body[2]);
                    let mode = match toks[1] {
                        "vert" => 0,
                        "horiz" => 1,
                        "lp" => 2,
                        "down_left" => 3,
                        "down_right" => 4,
                        "lp_left" => 5,
                        "lp_top" => 6,
                        _ => 7,
                    };
                    let mut d = vec![0u8; 8 * 16];
                    intra_pred_luma(mode)(&mut d, 0, 16, &top, &left);
                    for y in 0..8 {
                        assert_eq!(
                            &d[y * 16..y * 16 + 8],
                            &want[y * 8..y * 8 + 8],
                            "pred {} row {y}",
                            toks[1]
                        );
                    }
                    n_pred += 1;
                }
                "filt" => {
                    let kind: usize = toks[1].parse().unwrap();
                    let alpha: i32 = toks[2].parse().unwrap();
                    let beta: i32 = toks[3].parse().unwrap();
                    let tc: i32 = toks[4].parse().unwrap();
                    let bs1: i32 = toks[5].parse().unwrap();
                    let bs2: i32 = toks[6].parse().unwrap();
                    let base: usize = toks[7].parse().unwrap();
                    let mut frame = u8s(&body[0]);
                    let want = u8s(&body[1]);
                    match kind {
                        0 => cavs_filter_lv(&mut frame, base, 32, alpha, beta, tc, bs1, bs2),
                        1 => cavs_filter_lh(&mut frame, base, 32, alpha, beta, tc, bs1, bs2),
                        2 => cavs_filter_cv(&mut frame, base, 32, alpha, beta, tc, bs1, bs2),
                        _ => cavs_filter_ch(&mut frame, base, 32, alpha, beta, tc, bs1, bs2),
                    }
                    assert_eq!(frame, want, "filt case {n_filt}");
                    n_filt += 1;
                }
                "qpel" => {
                    let sz: usize = toks[1].parse().unwrap();
                    let avg = toks[2] != "0";
                    let xy: usize = toks[3].parse().unwrap();
                    let src = u8s(&body[0]);
                    let mut dst = u8s(&body[1]);
                    let want = u8s(&body[2]);
                    cavs_qpel(&mut dst, 0, 16, &src, 2 * 24 + 2, 16, sz, xy, avg);
                    assert_eq!(dst, want, "qpel sz={sz} avg={avg} xy={xy}");
                    n_qpel += 1;
                }
                _ => {
                    // "chroma w avg x y h"
                    let w: usize = toks[1].parse().unwrap();
                    let avg = toks[2] != "0";
                    let x: i32 = toks[3].parse().unwrap();
                    let y: i32 = toks[4].parse().unwrap();
                    let hh: usize = toks[5].parse().unwrap();
                    let src = u8s(&body[0]);
                    let mut dst = u8s(&body[1]);
                    let want = u8s(&body[2]);
                    h264_chroma_mc(&mut dst, 0, 8, &src, 13, 8, hh, x, y, w, avg);
                    assert_eq!(dst, want, "chroma w={w} avg={avg} x={x} y={y} h={hh}");
                    n_chroma += 1;
                }
            }
        }
        assert_eq!(n_idct, 8);
        assert_eq!(n_pred, 8);
        assert_eq!(n_filt, 16);
        assert_eq!(n_qpel, 64);
        assert_eq!(n_chroma, 72);
    }
}
