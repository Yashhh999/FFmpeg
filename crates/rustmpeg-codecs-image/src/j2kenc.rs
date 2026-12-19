//! JPEG 2000 encoder - literal port of `libavcodec/j2kenc.c`, plus the
//! encode-side halves of `libavcodec/jpeg2000.c` (component/precinct/band
//! setup, `ff_jpeg2000_init_component`, `ff_jpeg2000_reinit`) and
//! `libavcodec/jpeg2000dwt.c` (forward DWT, see [`crate::j2kenc_dwt`]).
//!
//! The C encoder writes into a pre-allocated packet through raw pointers and
//! relies on the caller's frame buffers. This safe port keeps the same
//! arithmetic and control flow but grows a `Vec<u8>` for the packet and
//! bounds every sample read: malformed parameters give an error code instead
//! of a crash.
//!
//! Supported by the literal port: every pixel format the C encoder lists
//! (8/16-bit packed and planar, PAL8), all five progression orders, multiple
//! tiles, SOP/EPH markers, and the layer-rate (`-layer_rates`) rate control.
//! The encoder is deterministic: with identical inputs the output is
//! byte-identical to FFmpeg 9.1's native `jpeg2000` encoder.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::collapsible_if,
    clippy::collapsible_match,
    clippy::identity_op,
    clippy::manual_range_contains,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::new_without_default,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::while_immutable_condition
)]

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEG2000};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use rustmpeg_util::mathematics::av_rescale;
use rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, AVPacket};

use crate::j2kenc_dwt::{DwtContext, FF_DWT53, FF_DWT97, FF_DWT97_INT};
use crate::jpeg2000::{
    getrefctxno, getsigctxno, getsgnctxno, T1_REF, T1_SGN_E, T1_SGN_N, T1_SGN_S, T1_SGN_W, T1_SIG,
    T1_SIG_E, T1_SIG_N, T1_SIG_NB, T1_SIG_NE, T1_SIG_NW, T1_SIG_S, T1_SIG_SE, T1_SIG_SW, T1_SIG_W,
    T1_VIS,
};
use crate::mqcenc::MqcEncoder;

const NMSEDEC_BITS: i32 = 7;
const NMSEDEC_FRACBITS: i32 = NMSEDEC_BITS - 1;
const WMSEDEC_SHIFT: i32 = 13;
const LAMBDA_SCALE: i64 = 100_000_000i64 << (WMSEDEC_SHIFT - 13);

const CODEC_JP2: i32 = 1;
#[allow(dead_code)]
const CODEC_J2K: i32 = 0;

const JPEG2000_MAX_RESLEVELS: usize = 33;
const JPEG2000_MAX_DECLEVELS: usize = 33;
#[allow(dead_code)]
const JPEG2000_MAX_PASSES: usize = 100;

const JPEG2000_SOC: u16 = 0xff4f;
const JPEG2000_SIZ: u16 = 0xff51;
const JPEG2000_COD: u16 = 0xff52;
const JPEG2000_QCD: u16 = 0xff5c;
const JPEG2000_COM: u16 = 0xff64;
const JPEG2000_SOT: u16 = 0xff90;
const JPEG2000_SOP: u16 = 0xff91;
const JPEG2000_EPH: u16 = 0xff92;
const JPEG2000_SOD: u16 = 0xff93;
const JPEG2000_EOC: u16 = 0xffd9;

const JPEG2000_QSTY_NONE: u8 = 0;
const JPEG2000_QSTY_SE: u8 = 2;

const JPEG2000_CSTY_SOP: u8 = 0x02;
const JPEG2000_CSTY_EPH: u8 = 0x04;

const JPEG2000_PGOD_LRCP: i32 = 0x00;
const JPEG2000_PGOD_RLCP: i32 = 0x01;
const JPEG2000_PGOD_RPCL: i32 = 0x02;
const JPEG2000_PGOD_PCRL: i32 = 0x03;
const JPEG2000_PGOD_CPRL: i32 = 0x04;

#[allow(dead_code)]
const CBLK_BYPASS: u8 = 0x01;
#[allow(dead_code)]
const CBLK_TERMALL: u8 = 0x04;

const MQC_CX_UNI: usize = 17;
const MQC_CX_RL: usize = 18;

/// `JPEG2000_T1_SGN`.
const T1_SGN: i32 = 0x8000;

const LIBAVCODEC_IDENT: &str = "Lavc63.24.100";

const FF_INPUT_BUFFER_MIN_SIZE: usize = 16384;

const AVPALETTE_COUNT: usize = 256;

const F_LFTG_K: f32 = 1.230_174_1;
const F_LFTG_X: f32 = 0.812_893_07;

// [dwt_type][band][rlevel] (multiplied by 10000)
const DWT_NORMS: [[[i32; 10]; 4]; 2] = [
    [
        [10000, 19650, 41770, 84030, 169000, 338400, 676900, 1353000, 2706000, 5409000],
        [20220, 39890, 83550, 170400, 342700, 686300, 1373000, 2746000, 5490000, 0],
        [20220, 39890, 83550, 170400, 342700, 686300, 1373000, 2746000, 5490000, 0],
        [20800, 38650, 83070, 171800, 347100, 695900, 1393000, 2786000, 5572000, 0],
    ],
    [
        [10000, 15000, 27500, 53750, 106800, 213400, 426700, 853300, 1707000, 3413000],
        [10380, 15920, 29190, 57030, 113300, 226400, 452500, 904800, 1809000, 0],
        [10380, 15920, 29190, 57030, 113300, 226400, 452500, 904800, 1809000, 0],
        [7186, 9218, 15860, 30430, 60190, 120100, 240000, 479700, 959300, 0],
    ],
];

#[inline]
fn av_log2(v: i32) -> i32 {
    if v <= 0 {
        0
    } else {
        31 - (v as u32).leading_zeros() as i32
    }
}

#[inline]
fn ceildivpow2(a: i32, b: i32) -> i32 {
    -((-(i64::from(a))) >> b) as i32
}

#[inline]
fn ffmax(a: i32, b: i32) -> i32 {
    if a > b {
        a
    } else {
        b
    }
}

#[inline]
fn ffmin(a: i32, b: i32) -> i32 {
    if a < b {
        a
    } else {
        b
    }
}

// ---------------------------------------------------------------------------
// Model structures (jpeg2000.h)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct TgtNode {
    val: i32,
    temp_val: i32,
    vis: i32,
    parent: i32,
}

#[derive(Clone)]
#[allow(dead_code)] // fields mirror jpeg2000.h
struct CodingStyle {
    nreslevels: i32,
    nreslevels2decode: i32,
    log2_cblk_width: u8,
    log2_cblk_height: u8,
    transform: u8,
    csty: u8,
    nlayers: u8,
    mct: u8,
    cblk_style: u8,
    prog_order: u8,
    log2_prec_widths: [u8; JPEG2000_MAX_RESLEVELS],
    log2_prec_heights: [u8; JPEG2000_MAX_RESLEVELS],
    init: u8,
}

impl Default for CodingStyle {
    fn default() -> Self {
        Self {
            nreslevels: 0,
            nreslevels2decode: 0,
            log2_cblk_width: 0,
            log2_cblk_height: 0,
            transform: 0,
            csty: 0,
            nlayers: 0,
            mct: 0,
            cblk_style: 0,
            prog_order: 0,
            log2_prec_widths: [0; JPEG2000_MAX_RESLEVELS],
            log2_prec_heights: [0; JPEG2000_MAX_RESLEVELS],
            init: 0,
        }
    }
}

#[derive(Clone)]
struct QuantStyle {
    expn: [u8; JPEG2000_MAX_DECLEVELS * 3],
    mant: [u16; JPEG2000_MAX_DECLEVELS * 3],
    quantsty: u8,
    nguardbits: u8,
}

impl Default for QuantStyle {
    fn default() -> Self {
        Self {
            expn: [0; JPEG2000_MAX_DECLEVELS * 3],
            mant: [0; JPEG2000_MAX_DECLEVELS * 3],
            quantsty: 0,
            nguardbits: 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Pass {
    rate: u16,
    disto: i64,
    flushed: [u8; 4],
    flushed_len: i32,
}

#[derive(Clone, Copy, Default)]
struct Layer {
    data_start: usize,
    data_len: i32,
    npasses: i32,
    disto: f64,
    cum_passes: i32,
}

#[derive(Clone, Default)]
struct Cblk {
    npasses: u8,
    ninclpasses: u8,
    nonzerobits: u8,
    incl: u8,
    length: u16,
    lblock: u8,
    data: Vec<u8>,
    passes: Vec<Pass>,
    layers: Vec<Layer>,
    coord: [[i32; 2]; 2],
}

#[derive(Clone, Default)]
struct Prec {
    nb_codeblocks_width: i32,
    nb_codeblocks_height: i32,
    zerobits: Vec<TgtNode>,
    cblkincl: Vec<TgtNode>,
    cblk: Vec<Cblk>,
    decoded_layers: i32,
    coord: [[i32; 2]; 2],
}

#[derive(Clone, Default)]
struct Band {
    coord: [[i32; 2]; 2],
    log2_cblk_width: i32,
    log2_cblk_height: i32,
    i_stepsize: i32,
    f_stepsize: f32,
    prec: Vec<Prec>,
}

#[derive(Clone, Default)]
struct ResLevel {
    nbands: u8,
    coord: [[i32; 2]; 2],
    num_precincts_x: i32,
    num_precincts_y: i32,
    log2_prec_width: u8,
    log2_prec_height: u8,
    band: Vec<Band>,
}

struct Component {
    reslevel: Vec<ResLevel>,
    dwt: Option<DwtContext>,
    f_data: Vec<f32>,
    i_data: Vec<i32>,
    coord: [[i32; 2]; 2],
    coord_o: [[i32; 2]; 2],
    #[allow(dead_code)]
    roi_shift: u8,
}

impl Default for Component {
    fn default() -> Self {
        Self {
            reslevel: Vec::new(),
            dwt: None,
            f_data: Vec::new(),
            i_data: Vec::new(),
            coord: [[0; 2]; 2],
            coord_o: [[0; 2]; 2],
            roi_shift: 0,
        }
    }
}

#[derive(Default)]
struct Tile {
    comp: Vec<Component>,
    layer_rates: Vec<f64>,
}

// ---------------------------------------------------------------------------
// Bitstream writer (j2kenc.c put_bits / j2k_flush / bytestream_put_*)
// ---------------------------------------------------------------------------

struct BitWriter {
    buf: Vec<u8>,
    pos: usize,
    bit_index: i32,
    capacity: usize,
}

impl BitWriter {
    fn new(capacity: usize) -> Self {
        Self {
            buf: Vec::new(),
            pos: 0,
            bit_index: 8,
            capacity,
        }
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.pos = 0;
        self.bit_index = 8;
    }

    fn remaining(&self) -> i64 {
        self.capacity as i64 - self.pos as i64
    }

    fn ensure(&mut self) {
        while self.buf.len() <= self.pos {
            self.buf.push(0);
        }
    }

    /// `put_bits(s, val, n)`.
    fn put_bits(&mut self, val: i32, n: i32) {
        let val = val.wrapping_shl(7);
        let mut n = n;
        while n > 0 {
            n -= 1;
            if self.bit_index == 8 {
                self.ensure();
                self.bit_index = i32::from(self.buf[self.pos] == 0xff);
                self.pos += 1;
                self.ensure();
                self.buf[self.pos] = 0;
            }
            self.ensure();
            self.buf[self.pos] |= (val >> self.bit_index) as u8;
            self.bit_index += 1;
        }
    }

    /// `put_num(s, num, n)`.
    fn put_num(&mut self, num: i32, n: i32) {
        let mut n = n;
        while {
            n -= 1;
            n >= 0
        } {
            self.put_bits((num >> n) & 1, 1);
        }
    }

    /// `j2k_flush`.
    fn j2k_flush(&mut self) {
        if self.bit_index != 0 {
            self.bit_index = 0;
            self.ensure();
            if self.buf[self.pos] == 0xff {
                self.pos += 1;
                self.ensure();
                self.buf[self.pos] = 0;
            }
            self.pos += 1;
        }
    }

    fn put_byte(&mut self, v: u8) {
        self.ensure();
        self.buf[self.pos] = v;
        self.pos += 1;
    }

    fn put_be16(&mut self, v: u16) {
        self.put_byte((v >> 8) as u8);
        self.put_byte(v as u8);
    }

    fn put_be24(&mut self, v: u32) {
        self.put_byte((v >> 16) as u8);
        self.put_byte((v >> 8) as u8);
        self.put_byte(v as u8);
    }

    fn put_be32(&mut self, v: u32) {
        self.put_byte((v >> 24) as u8);
        self.put_byte((v >> 16) as u8);
        self.put_byte((v >> 8) as u8);
        self.put_byte(v as u8);
    }

    fn put_buffer(&mut self, data: &[u8]) {
        for &b in data {
            self.put_byte(b);
        }
    }

    /// `AV_WB32(ptr, v)` at an absolute offset.
    fn patch_be32(&mut self, at: usize, v: u32) {
        if at + 4 <= self.buf.len() {
            self.buf[at] = (v >> 24) as u8;
            self.buf[at + 1] = (v >> 16) as u8;
            self.buf[at + 2] = (v >> 8) as u8;
            self.buf[at + 3] = v as u8;
        }
    }

    fn output(&self) -> Vec<u8> {
        self.buf[..self.pos.min(self.buf.len())].to_vec()
    }
}

// ---------------------------------------------------------------------------
// Tag trees (j2kenc.c tag_tree_code / tag_tree_update + jpeg2000.c init)
// ---------------------------------------------------------------------------

fn tag_tree_size(w0: i32, h0: i32) -> i32 {
    let mut w = w0;
    let mut h = h0;
    let mut res: i64 = 0;
    while w > 1 || h > 1 {
        res += i64::from(w) * i64::from(h);
        w = (w + 1) >> 1;
        h = (h + 1) >> 1;
    }
    (res + 1) as i32
}

fn tag_tree_init(w0: i32, h0: i32) -> Vec<TgtNode> {
    let mut w = w0;
    let mut h = h0;
    let size = tag_tree_size(w0, h0).max(1) as usize;
    let mut res = vec![TgtNode { parent: -1, ..TgtNode::default() }; size];
    let mut t = 0usize;
    while w > 1 || h > 1 {
        let pw = w;
        let ph = h;
        w = (w + 1) >> 1;
        h = (h + 1) >> 1;
        let t2 = t + (pw * ph) as usize;
        for i in 0..ph {
            for j in 0..pw {
                let idx = t + (i * pw + j) as usize;
                if let Some(node) = res.get_mut(idx) {
                    node.parent = (t2 + ((i >> 1) * w + (j >> 1)) as usize) as i32;
                }
            }
        }
        t = t2;
    }
    if let Some(n) = res.get_mut(t) {
        n.parent = -1;
    }
    res
}

/// `ff_tag_tree_zero`.
fn tag_tree_zero(nodes: &mut [TgtNode], val: i32) {
    for n in nodes.iter_mut() {
        n.val = val;
        n.temp_val = 0;
        n.vis = 0;
    }
}

/// `tag_tree_code`.
fn tag_tree_code(bw: &mut BitWriter, nodes: &mut [TgtNode], node: usize, threshold: i32) {
    let mut stack = [0usize; 30];
    let mut sp: i32 = -1;
    let mut curval = 0i32;
    let mut n = node;

    while nodes.get(n).map_or(false, |x| x.parent >= 0) {
        sp += 1;
        if sp < 30 {
            stack[sp as usize] = n;
        }
        n = nodes[n].parent as usize;
    }

    loop {
        let Some(nd) = nodes.get_mut(n) else { break };
        if curval > nd.temp_val {
            nd.temp_val = curval;
        } else {
            curval = nd.temp_val;
        }

        if nd.val >= threshold {
            bw.put_bits(0, threshold - curval);
            curval = threshold;
        } else {
            bw.put_bits(0, nd.val - curval);
            curval = nd.val;
            if nd.vis == 0 {
                bw.put_bits(1, 1);
                nd.vis = 1;
            }
        }

        nd.temp_val = curval;
        if sp < 0 {
            break;
        }
        n = stack[sp as usize];
        sp -= 1;
    }
}

/// `tag_tree_update`.
fn tag_tree_update(nodes: &mut [TgtNode], mut node: usize) {
    while nodes.get(node).map_or(false, |x| x.parent >= 0) {
        let parent = nodes[node].parent as usize;
        if nodes.get(parent).map_or(true, |p| p.val <= nodes[node].val) {
            break;
        }
        nodes[parent].val = nodes[node].val;
        node = parent;
    }
}

// ---------------------------------------------------------------------------
// NMSEDEC lookup tables (init_luts)
// ---------------------------------------------------------------------------

struct NmsedecLuts {
    sig: [i32; 1 << 7],
    sig0: [i32; 1 << 7],
    r#ref: [i32; 1 << 7],
    ref0: [i32; 1 << 7],
}

impl NmsedecLuts {
    fn init() -> Self {
        let mut l = Self { sig: [0; 128], sig0: [0; 128], r#ref: [0; 128], ref0: [0; 128] };
        let mask = !((1i32 << NMSEDEC_FRACBITS) - 1);
        for i in 0..(1i32 << NMSEDEC_BITS) {
            let idx = i as usize;
            l.sig[idx] = ffmax(((3 * i) << (13 - NMSEDEC_FRACBITS)) - (9 << 11), 0);
            l.sig0[idx] = ffmax(((i * i + (1 << (NMSEDEC_FRACBITS - 1))) & mask) << 1, 0);
            let a = ((i >> (NMSEDEC_BITS - 2)) & 2) + 1;
            l.r#ref[idx] = ffmax(
                (a - 2) * (i << (13 - NMSEDEC_FRACBITS)) + (1 << 13) - (a * a << 11),
                0,
            );
            l.ref0[idx] = ffmax(
                ((i * i - (i << NMSEDEC_BITS) + (1 << (2 * NMSEDEC_FRACBITS))
                    + (1 << (NMSEDEC_FRACBITS - 1)))
                    & mask)
                    << 1,
                0,
            );
        }
        l
    }

    /// `getnmsedec_sig`.
    fn get_sig(&self, x: i32, bpno: i32) -> i32 {
        if bpno > NMSEDEC_FRACBITS {
            self.sig[((x >> (bpno - NMSEDEC_FRACBITS)) & ((1 << NMSEDEC_BITS) - 1)) as usize]
        } else {
            self.sig0[(x & ((1 << NMSEDEC_BITS) - 1)) as usize]
        }
    }

    /// `getnmsedec_ref`.
    fn get_ref(&self, x: i32, bpno: i32) -> i32 {
        if bpno > NMSEDEC_FRACBITS {
            self.r#ref[((x >> (bpno - NMSEDEC_FRACBITS)) & ((1 << NMSEDEC_BITS) - 1)) as usize]
        } else {
            self.ref0[(x & ((1 << NMSEDEC_BITS) - 1)) as usize]
        }
    }
}

// ---------------------------------------------------------------------------
// Tier-1 encoder context
// ---------------------------------------------------------------------------

struct T1EncContext {
    data: Vec<i32>,
    flags: Vec<i32>,
    mqc: MqcEncoder,
    stride: i32,
}

impl T1EncContext {
    fn new(stride: i32, height: i32) -> Self {
        Self {
            data: vec![0; (stride * height).max(0) as usize],
            flags: vec![0; (stride * (height + 2)).max(0) as usize],
            mqc: MqcEncoder::new(0),
            stride,
        }
    }
}

fn set_significance(t1: &mut T1EncContext, x: i32, y: i32, negative: bool) {
    let x = x + 1;
    let y = y + 1;
    let stride = t1.stride;
    let idx = |yy: i32, xx: i32| (yy * stride + xx) as usize;
    if let Some(f) = t1.flags.get_mut(idx(y, x)) {
        *f |= T1_SIG;
    }
    if negative {
        if let Some(f) = t1.flags.get_mut(idx(y, x + 1)) {
            *f |= T1_SIG_W | T1_SGN_W;
        }
        if let Some(f) = t1.flags.get_mut(idx(y, x - 1)) {
            *f |= T1_SIG_E | T1_SGN_E;
        }
        if let Some(f) = t1.flags.get_mut(idx(y + 1, x)) {
            *f |= T1_SIG_N | T1_SGN_N;
        }
        if let Some(f) = t1.flags.get_mut(idx(y - 1, x)) {
            *f |= T1_SIG_S | T1_SGN_S;
        }
    } else {
        if let Some(f) = t1.flags.get_mut(idx(y, x + 1)) {
            *f |= T1_SIG_W;
        }
        if let Some(f) = t1.flags.get_mut(idx(y, x - 1)) {
            *f |= T1_SIG_E;
        }
        if let Some(f) = t1.flags.get_mut(idx(y + 1, x)) {
            *f |= T1_SIG_N;
        }
        if let Some(f) = t1.flags.get_mut(idx(y - 1, x)) {
            *f |= T1_SIG_S;
        }
    }
    if let Some(f) = t1.flags.get_mut(idx(y + 1, x + 1)) {
        *f |= T1_SIG_NW;
    }
    if let Some(f) = t1.flags.get_mut(idx(y + 1, x - 1)) {
        *f |= T1_SIG_NE;
    }
    if let Some(f) = t1.flags.get_mut(idx(y - 1, x + 1)) {
        *f |= T1_SIG_SW;
    }
    if let Some(f) = t1.flags.get_mut(idx(y - 1, x - 1)) {
        *f |= T1_SIG_SE;
    }
}

#[inline]
fn flag(t1: &T1EncContext, y: i32, x: i32) -> i32 {
    t1.flags.get((y * t1.stride + x) as usize).copied().unwrap_or(0)
}

#[inline]
fn sample(t1: &T1EncContext, y: i32, x: i32) -> i32 {
    t1.data.get((y * t1.stride + x) as usize).copied().unwrap_or(0)
}

fn encode_sigpass(
    t1: &mut T1EncContext,
    width: i32,
    height: i32,
    bandno: usize,
    nmsedec: &mut i32,
    bpno: i32,
    luts: &NmsedecLuts,
) {
    let mask = 1i32 << (bpno + NMSEDEC_FRACBITS);
    let mut y0 = 0;
    while y0 < height {
        for x in 0..width {
            let mut y = y0;
            while y < height && y < y0 + 4 {
                let f = flag(t1, y + 1, x + 1);
                if f & T1_SIG == 0 && f & T1_SIG_NB != 0 {
                    let ctxno = getsigctxno(f, bandno) as usize;
                    let bit = i32::from(sample(t1, y, x) & mask != 0);
                    t1.mqc.encode(ctxno, bit);
                    if bit != 0 {
                        let f = flag(t1, y + 1, x + 1);
                        let (ctxno, xorbit) = getsgnctxno(f);
                        t1.mqc.encode(ctxno as usize, (f >> 15) ^ i32::from(xorbit));
                        *nmsedec += luts.get_sig(sample(t1, y, x), bpno + NMSEDEC_FRACBITS);
                        let neg = flag(t1, y + 1, x + 1) >> 15 != 0;
                        set_significance(t1, x, y, neg);
                    }
                    if let Some(slot) = t1.flags.get_mut(((y + 1) * t1.stride + x + 1) as usize) {
                        *slot |= T1_VIS;
                    }
                }
                y += 1;
            }
        }
        y0 += 4;
    }
}

fn encode_refpass(
    t1: &mut T1EncContext,
    width: i32,
    height: i32,
    nmsedec: &mut i32,
    bpno: i32,
    luts: &NmsedecLuts,
) {
    let mask = 1i32 << (bpno + NMSEDEC_FRACBITS);
    let mut y0 = 0;
    while y0 < height {
        for x in 0..width {
            let mut y = y0;
            while y < height && y < y0 + 4 {
                let f = flag(t1, y + 1, x + 1);
                if f & (T1_SIG | T1_VIS) == T1_SIG {
                    let ctxno = getrefctxno(f);
                    *nmsedec += luts.get_ref(sample(t1, y, x), bpno + NMSEDEC_FRACBITS);
                    let bit = i32::from(sample(t1, y, x) & mask != 0);
                    t1.mqc.encode(ctxno, bit);
                    if let Some(slot) = t1.flags.get_mut(((y + 1) * t1.stride + x + 1) as usize) {
                        *slot |= T1_REF;
                    }
                }
                y += 1;
            }
        }
        y0 += 4;
    }
}

fn encode_clnpass(
    t1: &mut T1EncContext,
    width: i32,
    height: i32,
    bandno: usize,
    nmsedec: &mut i32,
    bpno: i32,
    luts: &NmsedecLuts,
) {
    let mask = 1i32 << (bpno + NMSEDEC_FRACBITS);
    let mut y0 = 0;
    while y0 < height {
        for x in 0..width {
            let aggregated = y0 + 3 < height
                && !((flag(t1, y0 + 1, x + 1) & (T1_SIG_NB | T1_VIS | T1_SIG)) != 0
                    || (flag(t1, y0 + 2, x + 1) & (T1_SIG_NB | T1_VIS | T1_SIG)) != 0
                    || (flag(t1, y0 + 3, x + 1) & (T1_SIG_NB | T1_VIS | T1_SIG)) != 0
                    || (flag(t1, y0 + 4, x + 1) & (T1_SIG_NB | T1_VIS | T1_SIG)) != 0);
            if aggregated {
                // aggregation mode
                let mut rlen = 0;
                while rlen < 4 {
                    if sample(t1, y0 + rlen, x) & mask != 0 {
                        break;
                    }
                    rlen += 1;
                }
                t1.mqc.encode(MQC_CX_RL, i32::from(rlen != 4));
                if rlen == 4 {
                    continue;
                }
                t1.mqc.encode(MQC_CX_UNI, rlen >> 1);
                t1.mqc.encode(MQC_CX_UNI, rlen & 1);
                let mut y = y0 + rlen;
                while y < y0 + 4 {
                    let f = flag(t1, y + 1, x + 1);
                    if f & (T1_SIG | T1_VIS) == 0 {
                        let ctxno = getsigctxno(f, bandno) as usize;
                        let bit = i32::from(sample(t1, y, x) & mask != 0);
                        if y > y0 + rlen {
                            t1.mqc.encode(ctxno, bit);
                        }
                        if bit != 0 {
                            let f = flag(t1, y + 1, x + 1);
                            let (ctxno, xorbit) = getsgnctxno(f);
                            *nmsedec += luts.get_sig(sample(t1, y, x), bpno + NMSEDEC_FRACBITS);
                            t1.mqc.encode(ctxno as usize, (f >> 15) ^ i32::from(xorbit));
                            set_significance(t1, x, y, f >> 15 != 0);
                        }
                    }
                    if let Some(slot) = t1.flags.get_mut(((y + 1) * t1.stride + x + 1) as usize) {
                        *slot &= !T1_VIS;
                    }
                    y += 1;
                }
            } else {
                let mut y = y0;
                while y < y0 + 4 && y < height {
                    let f = flag(t1, y + 1, x + 1);
                    if f & (T1_SIG | T1_VIS) == 0 {
                        let ctxno = getsigctxno(f, bandno) as usize;
                        let bit = i32::from(sample(t1, y, x) & mask != 0);
                        t1.mqc.encode(ctxno, bit);
                        if bit != 0 {
                            let f = flag(t1, y + 1, x + 1);
                            let (ctxno, xorbit) = getsgnctxno(f);
                            *nmsedec += luts.get_sig(sample(t1, y, x), bpno + NMSEDEC_FRACBITS);
                            t1.mqc.encode(ctxno as usize, (f >> 15) ^ i32::from(xorbit));
                            set_significance(t1, x, y, f >> 15 != 0);
                        }
                    }
                    if let Some(slot) = t1.flags.get_mut(((y + 1) * t1.stride + x + 1) as usize) {
                        *slot &= !T1_VIS;
                    }
                    y += 1;
                }
            }
        }
        y0 += 4;
    }
}

/// `encode_cblk`.
fn encode_cblk(
    t1: &mut T1EncContext,
    cblk: &mut Cblk,
    width: i32,
    height: i32,
    bandpos: usize,
    luts: &NmsedecLuts,
) {
    let mut pass_t = 2i32;
    let mut max = 0i32;
    let mut wmsedec: i64 = 0;

    let flen = ((t1.stride * (height + 2)).max(0) as usize).min(t1.flags.len());
    t1.flags[..flen].fill(0);

    for y in 0..height {
        for x in 0..width {
            let idx = (y * t1.stride + x) as usize;
            if let Some(v) = t1.data.get_mut(idx) {
                if *v < 0 {
                    if let Some(slot) = t1.flags.get_mut(((y + 1) * t1.stride + x + 1) as usize) {
                        *slot |= T1_SGN;
                    }
                    *v = v.wrapping_neg();
                }
                max = ffmax(max, *v);
            }
        }
    }

    if max == 0 {
        cblk.nonzerobits = 0;
    } else {
        cblk.nonzerobits = (av_log2(max) + 1 - NMSEDEC_FRACBITS) as u8;
    }
    let mut bpno = i32::from(cblk.nonzerobits) - 1;

    t1.mqc = MqcEncoder::new(0);
    cblk.passes.clear();

    let mut passno = 0usize;
    while bpno >= 0 {
        let mut nmsedec = 0i32;
        match pass_t {
            0 => encode_sigpass(t1, width, height, bandpos, &mut nmsedec, bpno, luts),
            1 => encode_refpass(t1, width, height, &mut nmsedec, bpno, luts),
            _ => encode_clnpass(t1, width, height, bandpos, &mut nmsedec, bpno, luts),
        }

        let mut flushed = [0u8; 4];
        let (rate, flushed_len) = t1.mqc.flush_to(&mut flushed);
        let rate = rate - flushed_len;
        if cblk.passes.len() <= passno {
            cblk.passes.push(Pass::default());
        }
        cblk.passes[passno].rate = rate as u16;
        cblk.passes[passno].flushed = flushed;
        cblk.passes[passno].flushed_len = flushed_len;

        wmsedec += i64::from(nmsedec) << (2 * bpno);
        cblk.passes[passno].disto = wmsedec;

        passno += 1;
        pass_t += 1;
        if pass_t == 3 {
            pass_t = 0;
            bpno -= 1;
        }
    }
    cblk.npasses = passno as u8;
    cblk.ninclpasses = passno as u8;

    if passno > 0 {
        let mut flushed = [0u8; 4];
        let (rate, flushed_len) = t1.mqc.flush_to(&mut flushed);
        cblk.passes[passno - 1].rate = (rate - flushed_len) as u16;
        cblk.passes[passno - 1].flushed = flushed;
        cblk.passes[passno - 1].flushed_len = flushed_len;
    }

    cblk.data = t1.mqc.coded_data().to_vec();
}

// ---------------------------------------------------------------------------
// Encoder context
// ---------------------------------------------------------------------------

/// Encoder options (AVOptions of the native `jpeg2000` encoder).
#[derive(Clone, Debug)]
pub struct J2kEncOptions {
    /// `format`: 0 = raw codestream (`j2k`), 1 = JP2 container (`jp2`).
    pub format: i32,
    /// `pred`: 0 = 9/7 irreversible integer DWT, 1 = 5/3 reversible DWT.
    pub pred: i32,
    pub sop: i32,
    pub eph: i32,
    /// Progression order, 0..=4 (LRCP, RLCP, RPCL, PCRL, CPRL).
    pub prog: i32,
    pub tile_width: i32,
    pub tile_height: i32,
    /// `layer_rates` string (comma separated).
    pub layer_rates: Option<String>,
    /// `AV_CODEC_FLAG_BITEXACT`: suppress the COM marker.
    pub bitexact: bool,
}

impl Default for J2kEncOptions {
    fn default() -> Self {
        Self {
            format: CODEC_JP2,
            pred: 0,
            sop: 0,
            eph: 0,
            prog: 0,
            tile_width: 256,
            tile_height: 256,
            layer_rates: None,
            bitexact: false,
        }
    }
}

struct EncCtx {
    width: i32,
    height: i32,
    cbps: [u8; 4],
    comp_remap: [u8; 4],
    chroma_shift: [i32; 2],
    planar: u8,
    ncomponents: i32,
    tile_width: i32,
    tile_height: i32,
    num_xtiles: i32,
    num_ytiles: i32,
    bw: BitWriter,
    lambda: i64,
    codsty: CodingStyle,
    qntsty: QuantStyle,
    tile: Vec<Tile>,
    layer_rates: [i32; 100],
    compression_rate_enc: u8,
    format: i32,
    pred: i32,
    sop: i32,
    eph: i32,
    prog: i32,
    nlayers: i32,
    lr_str: Option<String>,
    luts: NmsedecLuts,
    pix_fmt: i32,
    bitexact: bool,
}

impl EncCtx {
    fn init(width: i32, height: i32, pix_fmt: i32, opts: &J2kEncOptions) -> Result<Self, i32> {
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if opts.tile_width <= 0 || opts.tile_height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let desc = av_pix_fmt_desc_get(pix_fmt).ok_or(AVERROR_INVALIDDATA)?;

        let mut s = Self {
            width,
            height,
            cbps: [0; 4],
            comp_remap: [0; 4],
            chroma_shift: [0; 2],
            planar: 0,
            ncomponents: 0,
            tile_width: opts.tile_width,
            tile_height: opts.tile_height,
            num_xtiles: 0,
            num_ytiles: 0,
            bw: BitWriter::new(
                (width as usize)
                    .saturating_mul(height as usize)
                    .saturating_mul(9)
                    .saturating_add(FF_INPUT_BUFFER_MIN_SIZE),
            ),
            lambda: 0,
            codsty: CodingStyle::default(),
            qntsty: QuantStyle::default(),
            tile: Vec::new(),
            layer_rates: [0; 100],
            compression_rate_enc: 0,
            format: opts.format,
            pred: opts.pred,
            sop: opts.sop,
            eph: opts.eph,
            prog: opts.prog,
            nlayers: 1,
            lr_str: opts.layer_rates.clone(),
            luts: NmsedecLuts::init(),
            pix_fmt,
            bitexact: opts.bitexact,
        };

        if s.parse_layer_rates() != 0 {
            s.nlayers = 1;
            s.layer_rates[0] = 0;
            s.compression_rate_enc = 0;
        }

        if pix_fmt == AV_PIX_FMT_PAL8 && (s.pred != 0 || s.format != CODEC_JP2) {
            s.pred = 1;
            s.format = CODEC_JP2;
        }

        // defaults (TODO in C: non-standard precinct size not settable)
        s.codsty.log2_prec_widths = [15; JPEG2000_MAX_RESLEVELS];
        s.codsty.log2_prec_heights = [15; JPEG2000_MAX_RESLEVELS];
        s.codsty.nreslevels2decode = 7;
        s.codsty.nreslevels = 7;
        s.codsty.nlayers = s.nlayers as u8;
        s.codsty.log2_cblk_width = 4;
        s.codsty.log2_cblk_height = 4;
        s.codsty.transform = if s.pred != 0 { FF_DWT53 } else { FF_DWT97_INT };

        s.qntsty.nguardbits = 1;

        if s.codsty.transform == FF_DWT53 {
            s.qntsty.quantsty = JPEG2000_QSTY_NONE;
        } else {
            s.qntsty.quantsty = JPEG2000_QSTY_SE;
        }

        s.ncomponents = desc.nb_components;
        for i in 0..4 {
            s.cbps[i] = desc.comp[i].depth as u8;
            s.comp_remap[i] = i as u8;
        }

        if desc.flags & AV_PIX_FMT_FLAG_PLANAR != 0 && s.ncomponents > 1 {
            s.planar = 1;
            s.chroma_shift = [desc.log2_chroma_w, desc.log2_chroma_h];
            if desc.flags & AV_PIX_FMT_FLAG_RGB != 0 {
                s.comp_remap[0] = 2;
                s.comp_remap[1] = 0;
                s.comp_remap[2] = 1;
            }
        }

        s.init_quantization();
        s.init_tiles()?;
        Ok(s)
    }

    /// `parse_layer_rates`.
    fn parse_layer_rates(&mut self) -> i32 {
        let Some(lr) = self.lr_str.clone() else {
            self.nlayers = 1;
            self.layer_rates[0] = 0;
            self.compression_rate_enc = 0;
            return 0;
        };
        let mut nlayers = 0usize;
        let mut tokens = lr.split(',');
        let first = tokens.next().unwrap_or("");
        let rate: i32 = first.trim().parse().unwrap_or(0);
        if rate != 0 {
            self.layer_rates[0] = if rate <= 1 { 0 } else { rate };
            nlayers += 1;
        } else {
            return AVERROR_INVALIDDATA;
        }
        for token in tokens {
            let rate: i32 = token.trim().parse().unwrap_or(0);
            if rate != 0 {
                if nlayers >= 100 {
                    return AVERROR_INVALIDDATA;
                }
                self.layer_rates[nlayers] = if rate <= 1 { 0 } else { rate };
                nlayers += 1;
            } else {
                return AVERROR_INVALIDDATA;
            }
        }
        for i in 1..nlayers {
            if self.layer_rates[i] >= self.layer_rates[i - 1] {
                return AVERROR_INVALIDDATA;
            }
        }
        self.nlayers = nlayers as i32;
        self.compression_rate_enc = 1;
        0
    }

    /// `init_quantization`.
    fn init_quantization(&mut self) {
        for compno in 0..self.ncomponents as usize {
            let mut gbandno = 0usize;
            for reslevelno in 0..self.codsty.nreslevels as usize {
                let nbands = if reslevelno != 0 { 3 } else { 1 };
                let lev = self.codsty.nreslevels - reslevelno as i32 - 1;
                for bandno in 0..nbands {
                    let (expn, mant);
                    if self.codsty.transform == FF_DWT97_INT {
                        let bandpos = bandno + usize::from(reslevelno > 0);
                        let ss = 81_920_000i32 / DWT_NORMS[0][bandpos][lev.clamp(0, 9) as usize];
                        let log = av_log2(ss);
                        mant = (if 11 - log < 0 { ss >> (log - 11) } else { ss << (11 - log) })
                            & 0x7ff;
                        expn = i32::from(self.cbps[compno]) - log + 13;
                    } else {
                        expn = (((bandno & 2) >> 1) as i32 + i32::from(reslevelno > 0))
                            + i32::from(self.cbps[compno]);
                        mant = 0;
                    }
                    if let Some(slot) = self.qntsty.expn.get_mut(gbandno) {
                        *slot = expn as u8;
                    }
                    if let Some(slot) = self.qntsty.mant.get_mut(gbandno) {
                        *slot = mant as u16;
                    }
                    gbandno += 1;
                }
            }
        }
    }

    /// `init_tiles`.
    fn init_tiles(&mut self) -> Result<(), i32> {
        // ff_jpeg2000_ceildiv(width, tile_width)
        self.num_xtiles =
            ((i64::from(self.width) + i64::from(self.tile_width) - 1) / i64::from(self.tile_width))
                as i32;
        self.num_ytiles = ((i64::from(self.height) + i64::from(self.tile_height) - 1)
            / i64::from(self.tile_height)) as i32;

        let total = (self.num_xtiles as i64) * (self.num_ytiles as i64);
        if total < 0 || total > 1_000_000 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.tile = (0..total as usize).map(|_| Tile::default()).collect();

        let mut tileno = 0usize;
        for tiley in 0..self.num_ytiles {
            for tilex in 0..self.num_xtiles {
                let ncomp = self.ncomponents as usize;
                let mut comps: Vec<Component> = (0..ncomp).map(|_| Component::default()).collect();
                let layer_rates = vec![0.0f64; self.nlayers as usize];

                for compno in 0..ncomp {
                    let comp = &mut comps[compno];
                    comp.coord[0][0] = tilex * self.tile_width;
                    comp.coord[0][1] = ffmin((tilex + 1) * self.tile_width, self.width);
                    comp.coord[1][0] = tiley * self.tile_height;
                    comp.coord[1][1] = ffmin((tiley + 1) * self.tile_height, self.height);
                    comp.coord_o = comp.coord;
                    if (compno as i32 + 1) & 2 != 0 {
                        for i in 0..2 {
                            for j in 0..2 {
                                comp.coord[i][j] =
                                    ceildivpow2(comp.coord[i][j], self.chroma_shift[i]);
                                comp.coord_o[i][j] = comp.coord[i][j];
                            }
                        }
                    }

                    let dx = if (compno as i32 + 1) & 2 != 0 {
                        1 << self.chroma_shift[0]
                    } else {
                        1
                    };
                    let dy = if (compno as i32 + 1) & 2 != 0 {
                        1 << self.chroma_shift[1]
                    } else {
                        1
                    };
                    init_component(
                        comp,
                        &self.codsty,
                        &self.qntsty,
                        i32::from(self.cbps[compno]),
                        dx,
                        dy,
                    )?;
                }

                if let Some(tile) = self.tile.get_mut(tileno) {
                    tile.comp = comps;
                    tile.layer_rates = layer_rates;
                }
                let Self { tile, layer_rates, ncomponents, cbps, chroma_shift, nlayers, .. } = self;
                if let Some(t) = tile.get_mut(tileno) {
                    for compno in 0..ncomp {
                        let scale = (if (compno as i32 + 1) & 2 != 0 {
                            1 << chroma_shift[0]
                        } else {
                            1
                        }) * (if (compno as i32 + 1) & 2 != 0 {
                            1 << chroma_shift[1]
                        } else {
                            1
                        });
                        let tilew = t.comp[compno].coord[0][1] - t.comp[compno].coord[0][0];
                        let tileh = t.comp[compno].coord[1][1] - t.comp[compno].coord[1][0];
                        for layno in 0..*nlayers as usize {
                            if layer_rates[layno] > 0 {
                                t.layer_rates[layno] += (tilew as f64) * (tileh as f64)
                                    * f64::from(*ncomponents)
                                    * f64::from(cbps[compno])
                                    / (f64::from(layer_rates[layno])
                                        * 8.0
                                        * f64::from(scale));
                            } else {
                                t.layer_rates[layno] = 0.0;
                            }
                        }
                    }
                }
                tileno += 1;
            }
        }
        Ok(())
    }

    /// `copy_frame_8` / `copy_frame_16`.
    fn copy_frame(&mut self, frame: &AVFrame, sixteen: bool) {
        let ncomp = self.ncomponents as usize;
        for tileno in 0..(self.num_xtiles * self.num_ytiles) as usize {
            let Some(tile) = self.tile.get_mut(tileno) else { continue };
            if self.planar != 0 {
                for compno in 0..ncomp {
                    let icompno = self.comp_remap[compno] as usize;
                    let comp = &mut tile.comp[compno];
                    let cbps = i32::from(self.cbps[compno]);
                    let plane = frame.plane(icompno);
                    let linesize = frame.linesize[icompno] as i64;
                    let bpp: i64 = if sixteen { 2 } else { 1 };
                    let stride = if bpp == 1 { linesize } else { linesize / 2 };
                    let mut dst = 0usize;
                    let mut line = comp.coord[1][0] as i64 * stride * bpp
                        + comp.coord[0][0] as i64 * bpp;
                    for _y in comp.coord[1][0]..comp.coord[1][1] {
                        let mut off = line;
                        for _x in comp.coord[0][0]..comp.coord[0][1] {
                            let v = read_sample(plane, off, sixteen);
                            if let Some(slot) = comp.i_data.get_mut(dst) {
                                *slot = v - (1 << (cbps - 1));
                            }
                            dst += 1;
                            off += bpp;
                        }
                        line += linesize;
                    }
                }
            } else {
                let c0 = tile.comp[0].coord;
                let linesize = frame.linesize[0] as i64;
                let bpp: i64 = if sixteen { 2 } else { 1 };
                let plane = frame.plane(0);
                let mut line =
                    c0[1][0] as i64 * linesize + c0[0][0] as i64 * ncomp as i64 * bpp;
                let mut i = 0usize;
                for _y in c0[1][0]..c0[1][1] {
                    let mut off = line;
                    for _x in c0[0][0]..c0[0][1] {
                        for compno in 0..ncomp {
                            let cbps = i32::from(self.cbps[compno]);
                            let v = read_sample(plane, off, sixteen);
                            if let Some(slot) = tile.comp[compno].i_data.get_mut(i) {
                                *slot = v - (1 << (cbps - 1));
                            }
                            off += bpp;
                        }
                        i += 1;
                    }
                    line += linesize;
                }
            }
        }
    }

    /// `reinit` (ff_jpeg2000_reinit over every tile component).
    fn reinit(&mut self) {
        for tileno in 0..(self.num_xtiles * self.num_ytiles) as usize {
            let Some(tile) = self.tile.get_mut(tileno) else { continue };
            for compno in 0..self.ncomponents as usize {
                let Some(comp) = tile.comp.get_mut(compno) else { continue };
                for reslevel in comp.reslevel.iter_mut() {
                    for band in reslevel.band.iter_mut() {
                        for prec in band.prec.iter_mut() {
                            tag_tree_zero(&mut prec.zerobits, 0);
                            tag_tree_zero(&mut prec.cblkincl, 0);
                            for cblk in prec.cblk.iter_mut() {
                                cblk.length = 0;
                                cblk.lblock = 3;
                            }
                        }
                    }
                }
            }
        }
    }

    // --- header writers ---------------------------------------------------

    fn put_siz(&mut self) -> i32 {
        if self.bw.remaining() < 40 + 3 * i64::from(self.ncomponents) {
            return -1;
        }
        let ncomp = self.ncomponents;
        self.bw.put_be16(JPEG2000_SIZ);
        self.bw.put_be16((38 + 3 * ncomp) as u16);
        self.bw.put_be16(0); // Rsiz
        self.bw.put_be32(self.width as u32);
        self.bw.put_be32(self.height as u32);
        self.bw.put_be32(0);
        self.bw.put_be32(0);
        self.bw.put_be32(self.tile_width as u32);
        self.bw.put_be32(self.tile_height as u32);
        self.bw.put_be32(0);
        self.bw.put_be32(0);
        self.bw.put_be16(ncomp as u16);
        for i in 0..ncomp as usize {
            self.bw.put_byte(self.cbps[i] - 1);
            let subs = (i as i32 + 1) & 2 != 0;
            self.bw.put_byte(if subs { 1 << self.chroma_shift[0] } else { 1 } as u8);
            self.bw.put_byte(if subs { 1 << self.chroma_shift[1] } else { 1 } as u8);
        }
        0
    }

    fn put_cod(&mut self) -> i32 {
        if self.bw.remaining() < 14 {
            return -1;
        }
        let mut scod = 0u8;
        if self.sop != 0 {
            scod |= JPEG2000_CSTY_SOP;
        }
        if self.eph != 0 {
            scod |= JPEG2000_CSTY_EPH;
        }
        self.bw.put_be16(JPEG2000_COD);
        self.bw.put_be16(12);
        self.bw.put_byte(scod);
        self.bw.put_byte(self.prog as u8);
        self.bw.put_be16(self.nlayers as u16);
        self.bw.put_byte(0);
        self.bw.put_byte((self.codsty.nreslevels - 1) as u8);
        self.bw.put_byte(self.codsty.log2_cblk_width - 2);
        self.bw.put_byte(self.codsty.log2_cblk_height - 2);
        self.bw.put_byte(0);
        self.bw.put_byte(u8::from(self.codsty.transform == FF_DWT53));
        0
    }

    fn put_qcd(&mut self) -> i32 {
        let nres = self.codsty.nreslevels;
        let size = if self.qntsty.quantsty == JPEG2000_QSTY_NONE {
            4 + 3 * (nres - 1)
        } else {
            5 + 6 * (nres - 1)
        };
        if self.bw.remaining() < i64::from(size + 2) {
            return -1;
        }
        self.bw.put_be16(JPEG2000_QCD);
        self.bw.put_be16(size as u16);
        self.bw.put_byte((self.qntsty.nguardbits << 5) | self.qntsty.quantsty);
        let count = (nres * 3 - 2) as usize;
        if self.qntsty.quantsty == JPEG2000_QSTY_NONE {
            for i in 0..count {
                self.bw.put_byte(self.qntsty.expn[i].wrapping_shl(3));
            }
        } else {
            for i in 0..count {
                self.bw
                    .put_be16((u16::from(self.qntsty.expn[i]) << 11) | self.qntsty.mant[i]);
            }
        }
        0
    }

    fn put_com(&mut self) -> i32 {
        let size = 4 + LIBAVCODEC_IDENT.len() as i32;
        if self.bitexact {
            return 0;
        }
        if self.bw.remaining() < i64::from(size + 2) {
            return -1;
        }
        self.bw.put_be16(JPEG2000_COM);
        self.bw.put_be16(size as u16);
        self.bw.put_be16(1);
        self.bw.put_buffer(LIBAVCODEC_IDENT.as_bytes());
        0
    }

    fn put_sot(&mut self, tileno: i32) -> Option<usize> {
        if self.bw.remaining() < 12 {
            return None;
        }
        self.bw.put_be16(JPEG2000_SOT);
        self.bw.put_be16(10);
        self.bw.put_be16(tileno as u16);
        let psotptr = self.bw.pos;
        self.bw.put_be32(0);
        self.bw.put_byte(0);
        self.bw.put_byte(1);
        Some(psotptr)
    }

    // --- packet encoding --------------------------------------------------

    /// `putnumpasses`.
    fn putnumpasses(bw: &mut BitWriter, n: i32) {
        if n == 1 {
            bw.put_num(0, 1);
        } else if n == 2 {
            bw.put_num(2, 2);
        } else if n <= 5 {
            bw.put_num(0xc | (n - 3), 4);
        } else if n <= 36 {
            bw.put_num(0x1e0 | (n - 6), 9);
        } else {
            bw.put_num(0xff80 | (n - 37), 16);
        }
    }

    /// `encode_packet`.
    #[allow(clippy::too_many_arguments)]
    fn encode_packet(
        bw: &mut BitWriter,
        rlevel: &mut ResLevel,
        layno: i32,
        precno: usize,
        expn: &[u8],
        numgbits: u8,
        packetno: i32,
        nlayers: i32,
        sop: i32,
        eph: i32,
    ) -> i32 {
        if sop != 0 {
            bw.put_be16(JPEG2000_SOP);
            bw.put_be16(4);
            bw.put_be16(packetno as u16);
        }

        // init bitstream
        bw.ensure();
        bw.buf[bw.pos] = 0;
        bw.bit_index = 0;

        // header
        if layno == 0 {
            for bandno in 0..rlevel.nbands as usize {
                let band = &mut rlevel.band[bandno];
                if band.coord[0][0] < band.coord[0][1] && band.coord[1][0] < band.coord[1][1] {
                    let prec = &mut band.prec[precno];
                    let nb_cblks = prec.nb_codeblocks_height * prec.nb_codeblocks_width;
                    tag_tree_zero(&mut prec.zerobits, 99);
                    tag_tree_zero(&mut prec.cblkincl, 99);
                    for pos in 0..nb_cblks.max(0) as usize {
                        let cblk = &mut prec.cblk[pos];
                        prec.zerobits[pos].val = i32::from(expn[bandno])
                            + i32::from(numgbits)
                            - 1
                            - i32::from(cblk.nonzerobits);
                        cblk.incl = 0;
                        cblk.lblock = 3;
                        tag_tree_update(&mut prec.zerobits, pos);
                        let mut i = 0usize;
                        while i < nlayers as usize {
                            if cblk.layers.get(i).map_or(0, |l| l.npasses) > 0 {
                                prec.cblkincl[pos].val = i as i32;
                                break;
                            }
                            i += 1;
                        }
                        if i == nlayers as usize {
                            prec.cblkincl[pos].val = i as i32;
                        }
                        tag_tree_update(&mut prec.cblkincl, pos);
                    }
                }
            }
        }

        // is the packet empty?
        let mut empty = true;
        'outer: for bandno in 0..rlevel.nbands as usize {
            let band = &rlevel.band[bandno];
            if band.coord[0][0] < band.coord[0][1] && band.coord[1][0] < band.coord[1][1] {
                let prec = &band.prec[precno];
                for cblk in prec.cblk.iter() {
                    if cblk.layers.get(layno as usize).map_or(0, |l| l.npasses) != 0 {
                        empty = false;
                        break 'outer;
                    }
                }
            }
        }

        if bw.remaining() < 3 {
            return -1;
        }

        bw.put_bits(i32::from(!empty), 1);
        if empty {
            bw.j2k_flush();
            if eph != 0 {
                bw.put_be16(JPEG2000_EPH);
            }
            return 0;
        }

        for bandno in 0..rlevel.nbands as usize {
            let band = &mut rlevel.band[bandno];
            let prec = &mut band.prec[precno];
            let cblknw = prec.nb_codeblocks_width;

            if band.coord[0][0] == band.coord[0][1] || band.coord[1][0] == band.coord[1][1] {
                continue;
            }

            let mut pos = 0usize;
            for _yi in 0..prec.nb_codeblocks_height.max(0) {
                for _xi in 0..cblknw.max(0) {
                    if bw.remaining() < 20 {
                        return -1;
                    }
                    let cblk = &mut prec.cblk[pos];
                    let layer = cblk.layers.get(layno as usize).copied().unwrap_or_default();

                    // inclusion information
                    if cblk.incl == 0 {
                        tag_tree_code(bw, &mut prec.cblkincl, pos, layno + 1);
                    } else {
                        bw.put_bits(i32::from(layer.npasses > 0), 1);
                    }

                    if layer.npasses == 0 {
                        pos += 1;
                        continue;
                    }

                    // zerobits information
                    if cblk.incl == 0 {
                        tag_tree_code(bw, &mut prec.zerobits, pos, 100);
                        cblk.incl = 1;
                    }

                    // number of passes
                    Self::putnumpasses(bw, layer.npasses);

                    let mut length = layer.data_len;
                    if layno == nlayers - 1 && layer.cum_passes != 0 {
                        length += cblk
                            .passes
                            .get((layer.cum_passes - 1) as usize)
                            .map_or(0, |p| p.flushed_len);
                    }
                    let mut llen = 0i32;
                    if i32::from(cblk.lblock) + av_log2(layer.npasses) < av_log2(length) + 1 {
                        llen =
                            av_log2(length) + 1 - i32::from(cblk.lblock) - av_log2(layer.npasses);
                    }

                    // length of code block
                    cblk.lblock = cblk.lblock.wrapping_add(llen as u8);
                    bw.put_bits(1, llen);
                    bw.put_bits(0, 1);
                    bw.put_num(length, i32::from(cblk.lblock) + av_log2(layer.npasses));
                    pos += 1;
                }
            }
        }

        if bw.remaining() < 2 + 2 * i64::from(eph) {
            return -1;
        }

        bw.j2k_flush();
        if eph != 0 {
            bw.put_be16(JPEG2000_EPH);
        }

        // data
        for bandno in 0..rlevel.nbands as usize {
            let band = &rlevel.band[bandno];
            let prec = &band.prec[precno];
            let cblknw = prec.nb_codeblocks_width;
            for yi in 0..prec.nb_codeblocks_height.max(0) {
                for xi in 0..cblknw.max(0) {
                    let cblk = &prec.cblk[(yi * cblknw + xi) as usize];
                    let layer = cblk.layers.get(layno as usize).copied().unwrap_or_default();
                    if layer.npasses != 0 {
                        if bw.remaining() < i64::from(layer.data_len) + 2 {
                            return -1;
                        }
                        let start = layer.data_start;
                        let end = (start + layer.data_len.max(0) as usize).min(cblk.data.len());
                        let chunk = if start <= end { &cblk.data[start..end] } else { &[] };
                        bw.put_buffer(chunk);
                        if layno == nlayers - 1 && layer.cum_passes != 0 {
                            if let Some(p) = cblk.passes.get((layer.cum_passes - 1) as usize) {
                                let flen = p.flushed_len.max(0) as usize;
                                let take = flen.min(4);
                                bw.put_buffer(&p.flushed[..take]);
                            }
                        }
                    }
                }
            }
        }
        0
    }

    /// One `encode_packet` call at a given band/precinct, advancing the packet
    /// counter like the C `packetno++` call sites.
    #[allow(clippy::too_many_arguments)]
    fn packet_at(
        &mut self,
        tileno: usize,
        compno: usize,
        reslevelno: usize,
        precno: usize,
        layno: i32,
        packetno: &mut i32,
        nlayers: i32,
    ) -> i32 {
        let off = if reslevelno != 0 { 3 * reslevelno - 2 } else { 0 };
        let expn = &self.qntsty.expn[off..];
        let numgbits = self.qntsty.nguardbits;
        let sop = self.sop;
        let eph = self.eph;
        let ret = Self::encode_packet(
            &mut self.bw,
            &mut self.tile[tileno].comp[compno].reslevel[reslevelno],
            layno,
            precno,
            expn,
            numgbits,
            *packetno,
            nlayers,
            sop,
            eph,
        );
        *packetno += 1;
        ret
    }

    /// `encode_packets` - all five progression orders.
    fn encode_packets(&mut self, tileno: usize, nlayers: i32) -> i32 {
        let mut packetno = 0i32;
        let nreslevels = self.codsty.nreslevels;
        let ncomp = self.ncomponents;
        let prog = self.prog;
        let mut tile_coord = [[0i32; 2]; 2];
        let col = tileno as i32 % self.num_xtiles;
        let row = tileno as i32 / self.num_xtiles;
        tile_coord[0][0] = col * self.tile_width;
        tile_coord[0][1] = ffmin(tile_coord[0][0] + self.tile_width, self.width);
        tile_coord[1][0] = row * self.tile_height;
        tile_coord[1][1] = ffmin(tile_coord[1][0] + self.tile_height, self.height);

        match prog {
            JPEG2000_PGOD_LRCP => {
                for layno in 0..nlayers {
                    for reslevelno in 0..nreslevels as usize {
                        for compno in 0..ncomp as usize {
                            let nprec = (self.tile[tileno].comp[compno].reslevel[reslevelno]
                                .num_precincts_x
                                * self.tile[tileno].comp[compno].reslevel[reslevelno]
                                    .num_precincts_y)
                                .max(0) as usize;
                            for precno in 0..nprec {
                                let ret = self.packet_at(
                                    tileno, compno, reslevelno, precno, layno, &mut packetno,
                                    nlayers,
                                );
                                if ret < 0 {
                                    return ret;
                                }
                            }
                        }
                    }
                }
            }
            JPEG2000_PGOD_RLCP => {
                for reslevelno in 0..nreslevels as usize {
                    for layno in 0..nlayers {
                        for compno in 0..ncomp as usize {
                            let nprec = (self.tile[tileno].comp[compno].reslevel[reslevelno]
                                .num_precincts_x
                                * self.tile[tileno].comp[compno].reslevel[reslevelno]
                                    .num_precincts_y)
                                .max(0) as usize;
                            for precno in 0..nprec {
                                let ret = self.packet_at(
                                    tileno, compno, reslevelno, precno, layno, &mut packetno,
                                    nlayers,
                                );
                                if ret < 0 {
                                    return ret;
                                }
                            }
                        }
                    }
                }
            }
            JPEG2000_PGOD_RPCL => {
                for reslevelno in 0..nreslevels as usize {
                    let mut step_x: i32 = 30;
                    let mut step_y: i32 = 30;
                    for compno in 0..ncomp as usize {
                        let reducedresno = nreslevels - 1 - reslevelno as i32;
                        let rlevel = &self.tile[tileno].comp[compno].reslevel[reslevelno];
                        step_x = ffmin(step_x, i32::from(rlevel.log2_prec_width) + reducedresno);
                        step_y = ffmin(step_y, i32::from(rlevel.log2_prec_height) + reducedresno);
                    }
                    let step_x = 1i32 << step_x.min(30);
                    let step_y = 1i32 << step_y.min(30);
                    let mut y = tile_coord[1][0];
                    while y < tile_coord[1][1] {
                        let mut x = tile_coord[0][0];
                        while x < tile_coord[0][1] {
                            for compno in 0..ncomp as usize {
                                let reducedresno = nreslevels - 1 - reslevelno as i32;
                                let rlevel = &self.tile[tileno].comp[compno].reslevel[reslevelno];
                                let log_subsampling = [
                                    if (compno as i32 + 1) & 2 != 0 { self.chroma_shift[0] } else { 0 },
                                    if (compno as i32 + 1) & 2 != 0 { self.chroma_shift[1] } else { 0 },
                                ];
                                let trx0 = ceildivpow2(tile_coord[0][0], log_subsampling[0] + reducedresno);
                                let try0 = ceildivpow2(tile_coord[1][0], log_subsampling[1] + reducedresno);
                                if !prec_pos_check(y, tile_coord[1][0], try0, reducedresno, rlevel.log2_prec_height, log_subsampling[1]) {
                                    continue;
                                }
                                if !prec_pos_check(x, tile_coord[0][0], trx0, reducedresno, rlevel.log2_prec_width, log_subsampling[0]) {
                                    continue;
                                }
                                let prcx = ((ceildivpow2(x, log_subsampling[0] + reducedresno) as u32)
                                    >> rlevel.log2_prec_width)
                                    .wrapping_sub(
                                        (ceildivpow2(self.tile[tileno].comp[compno].coord_o[0][0], reducedresno) as u32)
                                            >> rlevel.log2_prec_width,
                                    );
                                let prcy = ((ceildivpow2(y, log_subsampling[1] + reducedresno) as u32)
                                    >> rlevel.log2_prec_height)
                                    .wrapping_sub(
                                        (ceildivpow2(self.tile[tileno].comp[compno].coord_o[1][0], reducedresno) as u32)
                                            >> rlevel.log2_prec_height,
                                    );
                                if prcx >= rlevel.num_precincts_x as u32
                                    || prcy >= rlevel.num_precincts_y as u32
                                {
                                    continue;
                                }
                                let precno = prcx as i64 + i64::from(rlevel.num_precincts_x) * i64::from(prcy);
                                for layno in 0..nlayers {
                                    let ret = self.packet_at(
                                        tileno, compno, reslevelno, precno as usize, layno,
                                        &mut packetno, nlayers,
                                    );
                                    if ret < 0 {
                                        return ret;
                                    }
                                }
                            }
                            x = (x / step_x + 1) * step_x;
                        }
                        y = (y / step_y + 1) * step_y;
                    }
                }
            }
            JPEG2000_PGOD_PCRL => {
                let mut step_x: i32 = 32;
                let mut step_y: i32 = 32;
                for compno in 0..ncomp as usize {
                    for reslevelno in 0..nreslevels as usize {
                        let reducedresno = nreslevels - 1 - reslevelno as i32;
                        let rlevel = &self.tile[tileno].comp[compno].reslevel[reslevelno];
                        step_x = ffmin(step_x, i32::from(rlevel.log2_prec_width) + reducedresno);
                        step_y = ffmin(step_y, i32::from(rlevel.log2_prec_height) + reducedresno);
                    }
                }
                if step_x >= 31 || step_y >= 31 {
                    return AVERROR_PATCHWELCOME;
                }
                let step_x = 1i32 << step_x;
                let step_y = 1i32 << step_y;

                let mut y = tile_coord[1][0];
                while y < tile_coord[1][1] {
                    let mut x = tile_coord[0][0];
                    while x < tile_coord[0][1] {
                        for compno in 0..ncomp as usize {
                            let log_subsampling = [
                                if (compno as i32 + 1) & 2 != 0 { self.chroma_shift[0] } else { 0 },
                                if (compno as i32 + 1) & 2 != 0 { self.chroma_shift[1] } else { 0 },
                            ];
                            for reslevelno in 0..nreslevels as usize {
                                let reducedresno = nreslevels - 1 - reslevelno as i32;
                                let rlevel = &self.tile[tileno].comp[compno].reslevel[reslevelno];
                                let trx0 = ceildivpow2(tile_coord[0][0], log_subsampling[0] + reducedresno);
                                let try0 = ceildivpow2(tile_coord[1][0], log_subsampling[1] + reducedresno);
                                if !prec_pos_check(y, tile_coord[1][0], try0, reducedresno, rlevel.log2_prec_height, log_subsampling[1]) {
                                    continue;
                                }
                                if !prec_pos_check(x, tile_coord[0][0], trx0, reducedresno, rlevel.log2_prec_width, log_subsampling[0]) {
                                    continue;
                                }
                                let prcx = ((ceildivpow2(x, log_subsampling[0] + reducedresno) as u32)
                                    >> rlevel.log2_prec_width)
                                    .wrapping_sub(
                                        (ceildivpow2(self.tile[tileno].comp[compno].coord_o[0][0], reducedresno) as u32)
                                            >> rlevel.log2_prec_width,
                                    );
                                let prcy = ((ceildivpow2(y, log_subsampling[1] + reducedresno) as u32)
                                    >> rlevel.log2_prec_height)
                                    .wrapping_sub(
                                        (ceildivpow2(self.tile[tileno].comp[compno].coord_o[1][0], reducedresno) as u32)
                                            >> rlevel.log2_prec_height,
                                    );
                                if prcx >= rlevel.num_precincts_x as u32
                                    || prcy >= rlevel.num_precincts_y as u32
                                {
                                    continue;
                                }
                                let precno = prcx as i64 + i64::from(rlevel.num_precincts_x) * i64::from(prcy);
                                for layno in 0..nlayers {
                                    let ret = self.packet_at(
                                        tileno, compno, reslevelno, precno as usize, layno,
                                        &mut packetno, nlayers,
                                    );
                                    if ret < 0 {
                                        return ret;
                                    }
                                }
                            }
                        }
                        x = (x / step_x + 1) * step_x;
                    }
                    y = (y / step_y + 1) * step_y;
                }
            }
            JPEG2000_PGOD_CPRL => {
                for compno in 0..ncomp as usize {
                    let log_subsampling = [
                        if (compno as i32 + 1) & 2 != 0 { self.chroma_shift[0] } else { 0 },
                        if (compno as i32 + 1) & 2 != 0 { self.chroma_shift[1] } else { 0 },
                    ];
                    let mut step_x: i32 = 32;
                    let mut step_y: i32 = 32;
                    for reslevelno in 0..nreslevels as usize {
                        let reducedresno = nreslevels - 1 - reslevelno as i32;
                        let rlevel = &self.tile[tileno].comp[compno].reslevel[reslevelno];
                        step_x = ffmin(step_x, i32::from(rlevel.log2_prec_width) + reducedresno);
                        step_y = ffmin(step_y, i32::from(rlevel.log2_prec_height) + reducedresno);
                    }
                    if step_x >= 31 || step_y >= 31 {
                        return AVERROR_PATCHWELCOME;
                    }
                    let step_x = 1i32 << step_x;
                    let step_y = 1i32 << step_y;

                    let mut y = tile_coord[1][0];
                    while y < tile_coord[1][1] {
                        let mut x = tile_coord[0][0];
                        while x < tile_coord[0][1] {
                            for reslevelno in 0..nreslevels as usize {
                                let reducedresno = nreslevels - 1 - reslevelno as i32;
                                let rlevel = &self.tile[tileno].comp[compno].reslevel[reslevelno];
                                let trx0 = ceildivpow2(tile_coord[0][0], log_subsampling[0] + reducedresno);
                                let try0 = ceildivpow2(tile_coord[1][0], log_subsampling[1] + reducedresno);
                                if !prec_pos_check(y, tile_coord[1][0], try0, reducedresno, rlevel.log2_prec_height, log_subsampling[1]) {
                                    continue;
                                }
                                if !prec_pos_check(x, tile_coord[0][0], trx0, reducedresno, rlevel.log2_prec_width, log_subsampling[0]) {
                                    continue;
                                }
                                let prcx = ((ceildivpow2(x, log_subsampling[0] + reducedresno) as u32)
                                    >> rlevel.log2_prec_width)
                                    .wrapping_sub(
                                        (ceildivpow2(self.tile[tileno].comp[compno].coord_o[0][0], reducedresno) as u32)
                                            >> rlevel.log2_prec_width,
                                    );
                                let prcy = ((ceildivpow2(y, log_subsampling[1] + reducedresno) as u32)
                                    >> rlevel.log2_prec_height)
                                    .wrapping_sub(
                                        (ceildivpow2(self.tile[tileno].comp[compno].coord_o[1][0], reducedresno) as u32)
                                            >> rlevel.log2_prec_height,
                                    );
                                if prcx >= rlevel.num_precincts_x as u32
                                    || prcy >= rlevel.num_precincts_y as u32
                                {
                                    continue;
                                }
                                let precno = prcx as i64 + i64::from(rlevel.num_precincts_x) * i64::from(prcy);
                                for layno in 0..nlayers {
                                    let ret = self.packet_at(
                                        tileno, compno, reslevelno, precno as usize, layno,
                                        &mut packetno, nlayers,
                                    );
                                    if ret < 0 {
                                        return ret;
                                    }
                                }
                            }
                            x = (x / step_x + 1) * step_x;
                        }
                        y = (y / step_y + 1) * step_y;
                    }
                }
            }
            _ => {}
        }
        0
    }
}

/// The two conditions guarding precinct existence in the RPCL/PCRL/CPRL
/// loops of `encode_packets`: `!(pos % (1 << shift) == 0 ||
/// (pos == tile_start && (tr0 << reducedresno) % (1 << (reducedresno + log2_prec))))`.
fn prec_pos_check(
    pos: i32,
    tile_start: i32,
    tr0: i32,
    reducedresno: i32,
    log2_prec: u8,
    log_subsampling: i32,
) -> bool {
    let shift = (i32::from(log2_prec) + reducedresno + log_subsampling).clamp(0, 63) as u32;
    if (pos as u64) % (1u64 << shift) == 0 {
        return true;
    }
    if pos == tile_start {
        let shift2 = (reducedresno + i32::from(log2_prec)).clamp(0, 31) as u32;
        if ((tr0 as u32) << reducedresno) % (1u32 << shift2) == 0 {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Rate control (makelayer / makelayers / truncpasses)
// ---------------------------------------------------------------------------

impl EncCtx {
    fn makelayer(&mut self, layno: i32, thresh: f64, tileno: usize, final_pass: bool) {
        let ncomp = self.ncomponents as usize;
        let nres = self.codsty.nreslevels as usize;
        for compno in 0..ncomp {
            for resno in 0..nres {
                let nprec = (self.tile[tileno].comp[compno].reslevel[resno].num_precincts_x
                    * self.tile[tileno].comp[compno].reslevel[resno].num_precincts_y)
                    .max(0) as usize;
                for precno in 0..nprec {
                    let nbands = self.tile[tileno].comp[compno].reslevel[resno].nbands as usize;
                    for bandno in 0..nbands {
                        let nblk = (self.tile[tileno].comp[compno].reslevel[resno].band[bandno]
                            .prec[precno]
                            .nb_codeblocks_height
                            * self.tile[tileno].comp[compno].reslevel[resno].band[bandno]
                                .prec[precno]
                                .nb_codeblocks_width)
                            .max(0) as usize;
                        for cblkno in 0..nblk {
                            let cblk = &mut self.tile[tileno].comp[compno].reslevel[resno].band
                                [bandno]
                                .prec[precno]
                                .cblk[cblkno];
                            if layno == 0 {
                                cblk.ninclpasses = 0;
                            }
                            let mut n = i32::from(cblk.ninclpasses);
                            if thresh < 0.0 {
                                n = i32::from(cblk.npasses);
                            } else {
                                for passno in i32::from(cblk.ninclpasses)..i32::from(cblk.npasses) {
                                    let (dr, dd) = if n == 0 {
                                        (
                                            i32::from(cblk.passes[passno as usize].rate),
                                            cblk.passes[passno as usize].disto as f64,
                                        )
                                    } else {
                                        (
                                            i32::from(cblk.passes[passno as usize].rate)
                                                - i32::from(cblk.passes[(n - 1) as usize].rate),
                                            cblk.passes[passno as usize].disto as f64
                                                - cblk.passes[(n - 1) as usize].disto as f64,
                                        )
                                    };
                                    if dr == 0 {
                                        if dd != 0.0 {
                                            n = passno + 1;
                                        }
                                        continue;
                                    }
                                    if thresh - (dd / f64::from(dr)) < f64::EPSILON {
                                        n = passno + 1;
                                    }
                                }
                            }
                            let nincl = i32::from(cblk.ninclpasses);
                            let layer = &mut cblk.layers[layno as usize];
                            layer.npasses = n - nincl;
                            layer.cum_passes = n;

                            if layer.npasses == 0 {
                                layer.disto = 0.0;
                                layer.data_len = 0;
                                continue;
                            }

                            if nincl == 0 {
                                layer.data_len = i32::from(cblk.passes[(n - 1) as usize].rate);
                                layer.data_start = 0;
                                layer.disto = cblk.passes[(n - 1) as usize].disto as f64;
                            } else {
                                layer.data_len = i32::from(cblk.passes[(n - 1) as usize].rate)
                                    - i32::from(cblk.passes[(nincl - 1) as usize].rate);
                                layer.data_start =
                                    cblk.passes[(nincl - 1) as usize].rate as usize;
                                layer.disto = cblk.passes[(n - 1) as usize].disto as f64
                                    - cblk.passes[(nincl - 1) as usize].disto as f64;
                            }
                            if final_pass {
                                cblk.ninclpasses = n as u8;
                            }
                        }
                    }
                }
            }
        }
    }

    fn makelayers(&mut self, tileno: usize) {
        let mut min = f64::MAX;
        let mut max = 0.0f64;
        let mut thresh = 0.0f64;

        for compno in 0..self.ncomponents as usize {
            for reslevelno in 0..self.codsty.nreslevels as usize {
                let nprec = (self.tile[tileno].comp[compno].reslevel[reslevelno].num_precincts_x
                    * self.tile[tileno].comp[compno].reslevel[reslevelno].num_precincts_y)
                    .max(0) as usize;
                for precno in 0..nprec {
                    let nbands = self.tile[tileno].comp[compno].reslevel[reslevelno].nbands as usize;
                    for bandno in 0..nbands {
                        let nblk = (self.tile[tileno].comp[compno].reslevel[reslevelno].band
                            [bandno]
                            .prec[precno]
                            .nb_codeblocks_height
                            * self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno]
                                .prec[precno]
                                .nb_codeblocks_width)
                            .max(0) as usize;
                        for cblkno in 0..nblk {
                            let cblk = &self.tile[tileno].comp[compno].reslevel[reslevelno].band
                                [bandno]
                                .prec[precno]
                                .cblk[cblkno];
                            for passno in 0..cblk.npasses as usize {
                                let (dr, dd) = if passno == 0 {
                                    (
                                        i32::from(cblk.passes[passno].rate),
                                        cblk.passes[passno].disto as f64,
                                    )
                                } else {
                                    (
                                        i32::from(cblk.passes[passno].rate)
                                            - i32::from(cblk.passes[passno - 1].rate),
                                        cblk.passes[passno].disto as f64
                                            - cblk.passes[passno - 1].disto as f64,
                                    )
                                };
                                if dr <= 0 {
                                    continue;
                                }
                                let drslope = dd / f64::from(dr);
                                if drslope < min {
                                    min = drslope;
                                }
                                if drslope > max {
                                    max = drslope;
                                }
                            }
                        }
                    }
                }
            }
        }

        for layno in 0..self.nlayers {
            let mut lo = min;
            let mut hi = max;
            let mut stable_thresh = 0.0f64;
            let mut good_thresh = 0.0f64;
            if self.layer_rates[layno as usize] == 0 {
                good_thresh = -1.0;
            } else {
                for _ in 0..128 {
                    let stream_pos = self.bw.pos;
                    thresh = (lo + hi) / 2.0;
                    self.makelayer(layno, thresh, tileno, false);
                    let ret = self.encode_packets(tileno, layno + 1);
                    let used = self.bw.pos as f64 - stream_pos as f64;
                    self.bw.buf.truncate(stream_pos);
                    self.bw.pos = stream_pos;
                    if used > self.tile[tileno].layer_rates[layno as usize].ceil() || ret < 0 {
                        lo = thresh;
                        continue;
                    }
                    hi = thresh;
                    stable_thresh = thresh;
                }
            }
            if good_thresh >= 0.0 {
                good_thresh = if stable_thresh == 0.0 { thresh } else { stable_thresh };
            }
            self.makelayer(layno, good_thresh, tileno, true);
        }
    }
}

/// `getcut`.
fn getcut(cblk: &Cblk, lambda: u64) -> i32 {
    let mut res = 0usize;
    for passno in 0..cblk.npasses as usize {
        let dr = i32::from(cblk.passes[passno].rate)
            - if res != 0 {
                i32::from(cblk.passes[res - 1].rate)
            } else {
                0
            };
        let dd = cblk.passes[passno].disto
            - if res != 0 {
                cblk.passes[res - 1].disto
            } else {
                0
            };
        if dd as u64 >= (i64::from(dr) * lambda as i64) as u64 {
            res = passno + 1;
        }
    }
    res as i32
}

impl EncCtx {
    fn truncpasses(&mut self, tileno: usize) {
        let lambda = self.lambda;
        let transform53 = self.codsty.transform == FF_DWT53;
        for compno in 0..self.ncomponents as usize {
            let mut lev = self.codsty.nreslevels - 1;
            for reslevelno in 0..self.codsty.nreslevels as usize {
                let nprec = (self.tile[tileno].comp[compno].reslevel[reslevelno].num_precincts_x
                    * self.tile[tileno].comp[compno].reslevel[reslevelno].num_precincts_y)
                    .max(0) as usize;
                for precno in 0..nprec {
                    let nbands = self.tile[tileno].comp[compno].reslevel[reslevelno].nbands as usize;
                    for bandno in 0..nbands {
                        let bandpos = bandno + usize::from(reslevelno > 0);
                        let i_stepsize = self.tile[tileno].comp[compno].reslevel[reslevelno]
                            .band[bandno]
                            .i_stepsize;
                        let dwt_norm = (i64::from(
                            DWT_NORMS[usize::from(transform53)][bandpos][lev.clamp(0, 9) as usize],
                        ) * i64::from(i_stepsize))
                            >> 15;
                        let lambda_prime = av_rescale(
                            lambda,
                            1i64 << WMSEDEC_SHIFT,
                            dwt_norm.wrapping_mul(dwt_norm),
                        );
                        let nblk = (self.tile[tileno].comp[compno].reslevel[reslevelno].band
                            [bandno]
                            .prec[precno]
                            .nb_codeblocks_height
                            * self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno]
                                .prec[precno]
                                .nb_codeblocks_width)
                            .max(0) as usize;
                        for cblkno in 0..nblk {
                            let cblk = &mut self.tile[tileno].comp[compno].reslevel[reslevelno]
                                .band[bandno]
                                .prec[precno]
                                .cblk[cblkno];
                            let nincl = getcut(cblk, lambda_prime as u64);
                            cblk.ninclpasses = nincl as u8;
                            let layer = &mut cblk.layers[0];
                            layer.data_start = 0;
                            layer.cum_passes = nincl;
                            layer.npasses = nincl;
                            if nincl != 0 {
                                layer.data_len = i32::from(cblk.passes[(nincl - 1) as usize].rate);
                            }
                        }
                    }
                }
                lev -= 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tile encoding (tier-1 + rate control + tier-2)
// ---------------------------------------------------------------------------

impl EncCtx {
    fn encode_tile(&mut self, tileno: usize) -> i32 {
        let nres = self.codsty.nreslevels as usize;
        let ncomp = self.ncomponents as usize;
        let stride = (1i32 << self.codsty.log2_cblk_width) + 2;
        let transform53 = self.codsty.transform == FF_DWT53;

        for compno in 0..ncomp {
            {
                let comp = &mut self.tile[tileno].comp[compno];
                if let Some(dwt) = comp.dwt.as_mut() {
                    let ret = dwt.encode(&mut comp.i_data);
                    if ret < 0 {
                        return ret;
                    }
                }
            }

            for reslevelno in 0..nres {
                let nbands = self.tile[tileno].comp[compno].reslevel[reslevelno].nbands as usize;
                for bandno in 0..nbands {
                    let bandpos = bandno + usize::from(reslevelno > 0);
                    // we support only 1 precinct per band in the encoder
                    let (nb_h, nb_w) = {
                        let band = &self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno];
                        (
                            band.prec.first().map_or(0, |p| p.nb_codeblocks_height),
                            band.prec.first().map_or(0, |p| p.nb_codeblocks_width),
                        )
                    };
                    if self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno].coord
                        [0][0]
                        == self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno].coord
                            [0][1]
                        || self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno].coord
                            [1][0]
                            == self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno]
                                .coord[1][1]
                    {
                        continue;
                    }

                    let mut yy0 = if bandno == 0 {
                        0
                    } else {
                        self.tile[tileno].comp[compno].reslevel[reslevelno - 1].coord[1][1]
                            - self.tile[tileno].comp[compno].reslevel[reslevelno - 1].coord[1][0]
                    };
                    let y0 = yy0;
                    let mut yy1 = ffmin(
                        ceildivpow2(
                            self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno]
                                .coord[1][0]
                                + 1,
                            self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno]
                                .log2_cblk_height,
                        ) << self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno]
                            .log2_cblk_height,
                        self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno].coord
                            [1][1],
                    ) - self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno].coord
                        [1][0]
                        + yy0;

                    let mut cblkno = 0usize;
                    for _cblky in 0..nb_h.max(0) {
                        let mut xx0 = if reslevelno == 0 || bandno == 1 {
                            0
                        } else {
                            self.tile[tileno].comp[compno].reslevel[reslevelno - 1].coord[0][1]
                                - self.tile[tileno].comp[compno].reslevel[reslevelno - 1]
                                    .coord[0][0]
                        };
                        let x0 = xx0;
                        let mut xx1 = ffmin(
                            ceildivpow2(
                                self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno]
                                    .coord[0][0]
                                    + 1,
                                self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno]
                                    .log2_cblk_width,
                            ) << self.tile[tileno].comp[compno].reslevel[reslevelno].band
                                [bandno]
                                .log2_cblk_width,
                            self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno]
                                .coord[0][1],
                        ) - self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno]
                            .coord[0][0]
                            + xx0;

                        for _cblkx in 0..nb_w.max(0) {
                            let mut t1 = T1EncContext::new(stride, yy1 - yy0);
                            {
                                let comp = &self.tile[tileno].comp[compno];
                                let comp_w = comp.coord[0][1] - comp.coord[0][0];
                                if transform53 {
                                    for y in yy0..yy1 {
                                        let mut ptr = (y - yy0) * t1.stride;
                                        for x in xx0..xx1 {
                                            let v = comp
                                                .i_data
                                                .get((comp_w * y + x) as usize)
                                                .copied()
                                                .unwrap_or(0);
                                            if let Some(slot) = t1.data.get_mut(ptr as usize) {
                                                *slot = v.wrapping_mul(1 << NMSEDEC_FRACBITS);
                                            }
                                            ptr += 1;
                                        }
                                    }
                                } else {
                                    let i_stepsize = self.tile[tileno].comp[compno].reslevel
                                        [reslevelno]
                                        .band[bandno]
                                        .i_stepsize;
                                    if i_stepsize == 0 {
                                        return AVERROR_INVALIDDATA;
                                    }
                                    // C: (int64_t)(16384 * 65536 / i_stepsize) - the
                                    // division happens in int before the cast.
                                    let multiplier =
                                        i64::from(16_384i32.wrapping_mul(65_536) / i_stepsize);
                                    for y in yy0..yy1 {
                                        let mut ptr = (y - yy0) * t1.stride;
                                        for x in xx0..xx1 {
                                            let mut v = comp
                                                .i_data
                                                .get((comp_w * y + x) as usize)
                                                .copied()
                                                .unwrap_or(0);
                                            v = ((i64::from(v) * multiplier)
                                                >> (15 - NMSEDEC_FRACBITS))
                                                as i32;
                                            if let Some(slot) = t1.data.get_mut(ptr as usize) {
                                                *slot = v;
                                            }
                                            ptr += 1;
                                        }
                                    }
                                }
                            }
                            {
                                let prec = &mut self.tile[tileno].comp[compno].reslevel
                                    [reslevelno]
                                    .band[bandno]
                                    .prec[0];
                                if cblkno >= prec.cblk.len() {
                                    cblkno += 1;
                                    continue;
                                }
                                encode_cblk(
                                    &mut t1,
                                    &mut prec.cblk[cblkno],
                                    xx1 - xx0,
                                    yy1 - yy0,
                                    bandpos,
                                    &self.luts,
                                );
                            }
                            xx0 = xx1;
                            xx1 = ffmin(
                                xx1 + (1 << self.tile[tileno].comp[compno].reslevel[reslevelno]
                                    .band[bandno]
                                    .log2_cblk_width),
                                self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno]
                                    .coord[0][1]
                                    - self.tile[tileno].comp[compno].reslevel[reslevelno].band
                                        [bandno]
                                        .coord[0][0]
                                    + x0,
                            );
                            cblkno += 1;
                        }
                        yy0 = yy1;
                        yy1 = ffmin(
                            yy1 + (1 << self.tile[tileno].comp[compno].reslevel[reslevelno].band
                                [bandno]
                                .log2_cblk_height),
                            self.tile[tileno].comp[compno].reslevel[reslevelno].band[bandno]
                                .coord[1][1]
                                - self.tile[tileno].comp[compno].reslevel[reslevelno].band
                                    [bandno]
                                    .coord[1][0]
                                + y0,
                        );
                    }
                }
            }
        }

        if self.compression_rate_enc != 0 {
            self.makelayers(tileno);
        } else {
            self.truncpasses(tileno);
        }

        self.encode_packets(tileno, self.nlayers)
    }
}

// ---------------------------------------------------------------------------
// Frame encoding (encode_frame)
// ---------------------------------------------------------------------------

impl EncCtx {
    fn encode_frame_pkt(&mut self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        if frame.width != self.width
            || frame.height != self.height
            || frame.format != self.pix_fmt
        {
            return Err(AVERROR_INVALIDDATA);
        }
        self.bw.reset();
        self.lambda = i64::from(frame.quality) * LAMBDA_SCALE;

        let sixteen = self.cbps[0] > 8;
        self.copy_frame(frame, sixteen);
        self.reinit();

        if self.format == CODEC_JP2 {
            self.bw.put_be32(0x0000_000C);
            self.bw.put_be32(0x6A50_2020);
            self.bw.put_be32(0x0D0A_870A);

            let chunkstart = self.bw.pos;
            self.bw.put_be32(0);
            self.bw.put_buffer(b"ftyp");
            self.bw.put_buffer(b"jp2 ");
            self.bw.put_be32(0);
            self.bw.put_buffer(b"jp2 ");
            let end = self.bw.pos;
            self.bw.patch_be32(chunkstart, (end - chunkstart) as u32);

            let jp2hstart = self.bw.pos;
            self.bw.put_be32(0);
            self.bw.put_buffer(b"jp2h");

            let chunkstart = self.bw.pos;
            self.bw.put_be32(0);
            self.bw.put_buffer(b"ihdr");
            self.bw.put_be32(self.height as u32);
            self.bw.put_be32(self.width as u32);
            self.bw.put_be16(self.ncomponents as u16);
            self.bw.put_byte(self.cbps[0]);
            self.bw.put_byte(7);
            self.bw.put_byte(0);
            self.bw.put_byte(0);
            let end = self.bw.pos;
            self.bw.patch_be32(chunkstart, (end - chunkstart) as u32);

            let chunkstart = self.bw.pos;
            self.bw.put_be32(0);
            self.bw.put_buffer(b"colr");
            self.bw.put_byte(1);
            self.bw.put_byte(0);
            self.bw.put_byte(0);
            let desc = av_pix_fmt_desc_get(self.pix_fmt).ok_or(AVERROR_INVALIDDATA)?;
            if desc.flags & AV_PIX_FMT_FLAG_RGB != 0 || self.pix_fmt == AV_PIX_FMT_PAL8 {
                self.bw.put_be32(16);
            } else if self.ncomponents == 1 {
                self.bw.put_be32(17);
            } else {
                self.bw.put_be32(18);
            }
            let end = self.bw.pos;
            self.bw.patch_be32(chunkstart, (end - chunkstart) as u32);

            if self.pix_fmt == AV_PIX_FMT_PAL8 {
                let palette = frame.plane(1);
                let chunkstart = self.bw.pos;
                self.bw.put_be32(0);
                self.bw.put_buffer(b"pclr");
                self.bw.put_be16(AVPALETTE_COUNT as u16);
                self.bw.put_byte(3);
                self.bw.put_be24(0x07_07_07);
                for i in 0..AVPALETTE_COUNT {
                    let o = i * 4;
                    let v = u32::from(palette.get(o).copied().unwrap_or(0))
                        | (u32::from(palette.get(o + 1).copied().unwrap_or(0)) << 8)
                        | (u32::from(palette.get(o + 2).copied().unwrap_or(0)) << 16);
                    self.bw.put_be24(v);
                }
                let end = self.bw.pos;
                self.bw.patch_be32(chunkstart, (end - chunkstart) as u32);

                let chunkstart = self.bw.pos;
                self.bw.put_be32(0);
                self.bw.put_buffer(b"cmap");
                for i in 0..3u32 {
                    self.bw.put_be16(0);
                    self.bw.put_byte(1);
                    self.bw.put_byte(i as u8);
                }
                let end = self.bw.pos;
                self.bw.patch_be32(chunkstart, (end - chunkstart) as u32);
            }
            let end = self.bw.pos;
            self.bw.patch_be32(jp2hstart, (end - jp2hstart) as u32);

            let jp2cstart = self.bw.pos;
            self.bw.put_be32(0);
            self.bw.put_buffer(b"jp2c");

            if self.bw.remaining() < 2 {
                return Err(-1);
            }
            self.bw.put_be16(JPEG2000_SOC);
            if self.put_siz() < 0 {
                return Err(-1);
            }
            if self.put_cod() < 0 {
                return Err(-1);
            }
            if self.put_qcd() < 0 {
                return Err(-1);
            }
            if self.put_com() < 0 {
                return Err(-1);
            }

            let ntiles = (self.num_xtiles * self.num_ytiles) as usize;
            for tileno in 0..ntiles {
                let psotptr = self.put_sot(tileno as i32).ok_or(-1i32)?;
                if self.bw.remaining() < 2 {
                    return Err(-1);
                }
                self.bw.put_be16(JPEG2000_SOD);
                let ret = self.encode_tile(tileno);
                if ret < 0 {
                    return Err(ret);
                }
                let psot = (self.bw.pos - psotptr + 6) as u32;
                self.bw.patch_be32(psotptr, psot);
            }
            if self.bw.remaining() < 2 {
                return Err(-1);
            }
            self.bw.put_be16(JPEG2000_EOC);

            let end = self.bw.pos;
            self.bw.patch_be32(jp2cstart, (end - jp2cstart) as u32);
            Ok(self.bw.output())
        } else {
            if self.bw.remaining() < 2 {
                return Err(-1);
            }
            self.bw.put_be16(JPEG2000_SOC);
            if self.put_siz() < 0 {
                return Err(-1);
            }
            if self.put_cod() < 0 {
                return Err(-1);
            }
            if self.put_qcd() < 0 {
                return Err(-1);
            }
            if self.put_com() < 0 {
                return Err(-1);
            }

            let ntiles = (self.num_xtiles * self.num_ytiles) as usize;
            for tileno in 0..ntiles {
                let psotptr = self.put_sot(tileno as i32).ok_or(-1i32)?;
                if self.bw.remaining() < 2 {
                    return Err(-1);
                }
                self.bw.put_be16(JPEG2000_SOD);
                let ret = self.encode_tile(tileno);
                if ret < 0 {
                    return Err(ret);
                }
                let psot = (self.bw.pos - psotptr + 6) as u32;
                self.bw.patch_be32(psotptr, psot);
            }
            if self.bw.remaining() < 2 {
                return Err(-1);
            }
            self.bw.put_be16(JPEG2000_EOC);
            Ok(self.bw.output())
        }
    }
}

// ---------------------------------------------------------------------------
// Component/precinct/band setup (jpeg2000.c encode side)
// ---------------------------------------------------------------------------

/// `ff_jpeg2000_exp2fi`: 2^x for integer x, as an f32 built from its IEEE bits.
fn exp2fi(x: i32) -> f32 {
    f32::from_bits((((x.clamp(-126, 128)) + 127) as u32) << 23)
}

/// `ff_jpeg2000_band_stepsize`.
fn band_stepsize(
    codsty: &CodingStyle,
    qntsty: &QuantStyle,
    bandno: usize,
    gbandno: usize,
    reslevelno: usize,
    cbps: i32,
) -> f32 {
    let mut fss: f32;
    match qntsty.quantsty {
        JPEG2000_QSTY_NONE => {
            fss = 1.0;
        }
        // QSTY_SI falls through to QSTY_SE in C.
        _ => {
            let gain = cbps;
            fss = exp2fi(gain - i32::from(qntsty.expn[gbandno]));
            fss = (f64::from(fss) * (f64::from(qntsty.mant[gbandno]) / 2048.0 + 1.0)) as f32;
        }
    }
    if codsty.transform != FF_DWT53 {
        let mut lband = 0;
        match bandno + usize::from(reslevelno > 0) {
            1 | 2 => {
                fss *= F_LFTG_X * 2.0;
                lband = 1;
            }
            3 => {
                fss *= F_LFTG_X * F_LFTG_X * 4.0;
            }
            _ => {}
        }
        let exponent = 2 * (codsty.nreslevels2decode - reslevelno as i32) + lband - 2;
        fss = (f64::from(fss) * f64::powf(f64::from(F_LFTG_K), f64::from(exponent))) as f32;
    }
    if fss > (i32::MAX >> 15) as f32 {
        return 0.0;
    }
    fss
}

/// `init_prec` (encoder variant: allocates layers).
fn init_prec(
    band: &mut Band,
    npx: i32,
    lpw: u8,
    lph: u8,
    bandno: usize,
    precno: usize,
    reslevelno: usize,
    log2_bpw: u8,
    log2_bph: u8,
    prev_coord: Option<[[i32; 2]; 2]>,
    nlayers: usize,
) -> Result<(), i32> {
    let prec = &mut band.prec[precno];
    prec.decoded_layers = 0;

    prec.coord[0][0] = ((band.coord[0][0] >> lpw) + precno as i32 % npx) * (1 << log2_bpw);
    prec.coord[1][0] = ((band.coord[1][0] >> lph) + precno as i32 / npx) * (1 << log2_bph);
    prec.coord[0][1] = prec.coord[0][0] + (1 << log2_bpw);
    prec.coord[0][0] = ffmax(prec.coord[0][0], band.coord[0][0]);
    prec.coord[0][1] = ffmin(prec.coord[0][1], band.coord[0][1]);
    prec.coord[1][1] = prec.coord[1][0] + (1 << log2_bph);
    prec.coord[1][0] = ffmax(prec.coord[1][0], band.coord[1][0]);
    prec.coord[1][1] = ffmin(prec.coord[1][1], band.coord[1][1]);

    prec.nb_codeblocks_width = ceildivpow2(prec.coord[0][1], band.log2_cblk_width)
        - (prec.coord[0][0] >> band.log2_cblk_width);
    prec.nb_codeblocks_height = ceildivpow2(prec.coord[1][1], band.log2_cblk_height)
        - (prec.coord[1][0] >> band.log2_cblk_height);

    prec.cblkincl = tag_tree_init(prec.nb_codeblocks_width, prec.nb_codeblocks_height);
    prec.zerobits = tag_tree_init(prec.nb_codeblocks_width, prec.nb_codeblocks_height);

    let nb = (prec.nb_codeblocks_width as i64) * i64::from(prec.nb_codeblocks_height);
    if nb < 0 || nb > i64::from(i32::MAX) {
        return Err(-12);
    }
    prec.cblk = (0..nb as usize).map(|_| Cblk::default()).collect();

    for cblkno in 0..nb as usize {
        let cblk = &mut prec.cblk[cblkno];
        let cx0 = (prec.coord[0][0] >> band.log2_cblk_width) << band.log2_cblk_width;
        let cx0 = cx0 + ((cblkno as i32 % prec.nb_codeblocks_width) << band.log2_cblk_width);
        cblk.coord[0][0] = ffmax(cx0, prec.coord[0][0]);
        let cy0 = (prec.coord[1][0] >> band.log2_cblk_height) << band.log2_cblk_height;
        let cy0 = cy0 + ((cblkno as i32 / prec.nb_codeblocks_width) << band.log2_cblk_height);
        cblk.coord[1][0] = ffmax(cy0, prec.coord[1][0]);
        cblk.coord[0][1] = ffmin(cx0 + (1 << band.log2_cblk_width), prec.coord[0][1]);
        cblk.coord[1][1] = ffmin(cy0 + (1 << band.log2_cblk_height), prec.coord[1][1]);

        let bpos = bandno + usize::from(reslevelno > 0);
        if bpos & 1 != 0 {
            let prev = prev_coord.ok_or(AVERROR_INVALIDDATA)?;
            cblk.coord[0][0] += prev[0][1] - prev[0][0];
            cblk.coord[0][1] += prev[0][1] - prev[0][0];
        }
        if bpos & 2 != 0 {
            let prev = prev_coord.ok_or(AVERROR_INVALIDDATA)?;
            cblk.coord[1][0] += prev[1][1] - prev[1][0];
            cblk.coord[1][1] += prev[1][1] - prev[1][0];
        }

        cblk.lblock = 3;
        cblk.length = 0;
        cblk.npasses = 0;
        cblk.layers = vec![Layer::default(); nlayers];
    }
    Ok(())
}

/// `init_band`.
fn init_band(
    codsty: &CodingStyle,
    qntsty: &QuantStyle,
    cbps: i32,
    comp_coord_o: [[i32; 2]; 2],
    reslevel: &mut ResLevel,
    bandno: usize,
    gbandno: usize,
    reslevelno: usize,
    prev_coord: Option<[[i32; 2]; 2]>,
    nlayers: usize,
) -> Result<(), i32> {
    let declvl = codsty.nreslevels - reslevelno as i32;
    let npx = reslevel.num_precincts_x;
    let npy = reslevel.num_precincts_y;
    let r_lpw = reslevel.log2_prec_width;
    let r_lph = reslevel.log2_prec_height;

    let band = &mut reslevel.band[bandno];
    band.f_stepsize = band_stepsize(codsty, qntsty, bandno, gbandno, reslevelno, cbps);
    band.i_stepsize = (band.f_stepsize * (1 << 15) as f32).floor() as i32;

    let (log2_bpw, log2_bph);
    if reslevelno == 0 {
        for i in 0..2 {
            for j in 0..2 {
                band.coord[i][j] = ceildivpow2(comp_coord_o[i][j], declvl - 1);
            }
        }
        log2_bpw = r_lpw;
        log2_bph = r_lph;
        band.log2_cblk_width = ffmin(i32::from(codsty.log2_cblk_width), i32::from(r_lpw));
        band.log2_cblk_height = ffmin(i32::from(codsty.log2_cblk_height), i32::from(r_lph));
    } else {
        for i in 0..2 {
            for j in 0..2 {
                band.coord[i][j] = ceildivpow2(
                    comp_coord_o[i][j] - ((((bandno as i32 + 1) >> i) & 1) << (declvl - 1)),
                    declvl,
                );
            }
        }
        band.log2_cblk_width = ffmin(i32::from(codsty.log2_cblk_width), i32::from(r_lpw) - 1);
        band.log2_cblk_height = ffmin(i32::from(codsty.log2_cblk_height), i32::from(r_lph) - 1);
        log2_bpw = r_lpw - 1;
        log2_bph = r_lph - 1;
    }

    let nb_precincts = (i64::from(npx) * i64::from(npy)).max(0) as usize;
    band.prec = (0..nb_precincts).map(|_| Prec::default()).collect();
    for precno in 0..nb_precincts {
        init_prec(
            band, npx, r_lpw, r_lph, bandno, precno, reslevelno, log2_bpw, log2_bph,
            prev_coord, nlayers,
        )?;
    }
    Ok(())
}

/// `ff_jpeg2000_init_component` (encoder variant).
fn init_component(
    comp: &mut Component,
    codsty: &CodingStyle,
    qntsty: &QuantStyle,
    cbps: i32,
    dx: i32,
    dy: i32,
) -> Result<(), i32> {
    if codsty.nreslevels2decode <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    comp.dwt = Some(DwtContext::init(
        comp.coord,
        codsty.nreslevels2decode - 1,
        codsty.transform,
    )?);

    let w = comp.coord[0][1] - comp.coord[0][0];
    let h = comp.coord[1][1] - comp.coord[1][0];
    if w <= 0 || h <= 0 || i64::from(w) * i64::from(h) > i64::from(i32::MAX) {
        return Err(AVERROR_INVALIDDATA);
    }
    if w > 32768 || h > 32768 {
        return Err(AVERROR_PATCHWELCOME);
    }
    let csize = (w as usize).saturating_mul(h as usize);
    if codsty.transform == FF_DWT97 {
        comp.f_data = vec![0.0; csize];
        comp.i_data.clear();
    } else {
        comp.i_data = vec![0; csize];
        comp.f_data.clear();
    }
    comp.reslevel = (0..codsty.nreslevels as usize)
        .map(|_| ResLevel::default())
        .collect();

    for reslevelno in 0..codsty.nreslevels as usize {
        let declvl = codsty.nreslevels - reslevelno as i32;
        let reslevel = &mut comp.reslevel[reslevelno];
        for i in 0..2 {
            for j in 0..2 {
                reslevel.coord[i][j] = ceildivpow2(comp.coord_o[i][j], declvl - 1);
            }
        }
        reslevel.log2_prec_width = codsty.log2_prec_widths[reslevelno];
        reslevel.log2_prec_height = codsty.log2_prec_heights[reslevelno];
        reslevel.nbands = if reslevelno == 0 { 1 } else { 3 };

        if reslevel.coord[0][1] == reslevel.coord[0][0] {
            reslevel.num_precincts_x = 0;
        } else {
            reslevel.num_precincts_x = ceildivpow2(
                reslevel.coord[0][1],
                i32::from(reslevel.log2_prec_width),
            ) - (reslevel.coord[0][0] >> reslevel.log2_prec_width);
        }
        if reslevel.coord[1][1] == reslevel.coord[1][0] {
            reslevel.num_precincts_y = 0;
        } else {
            reslevel.num_precincts_y = ceildivpow2(
                reslevel.coord[1][1],
                i32::from(reslevel.log2_prec_height),
            ) - (reslevel.coord[1][0] >> reslevel.log2_prec_height);
        }

        reslevel.band = (0..reslevel.nbands as usize).map(|_| Band::default()).collect();

        let nprec = i64::from(reslevel.num_precincts_x) * i64::from(reslevel.num_precincts_y);
        if nprec.saturating_mul(i64::from(reslevel.nbands))
            > i64::from(i32::MAX) / std::mem::size_of::<Prec>().max(1) as i64
        {
            return Err(-12);
        }
    }

    let comp_coord_o = comp.coord_o;
    let mut gbandno = 0usize;
    for reslevelno in 0..codsty.nreslevels as usize {
        let prev_coord = if reslevelno > 0 {
            Some(comp.reslevel[reslevelno - 1].coord)
        } else {
            None
        };
        let nbands = comp.reslevel[reslevelno].nbands as usize;
        for bandno in 0..nbands {
            let reslevel = &mut comp.reslevel[reslevelno];
            init_band(
                codsty, qntsty, cbps, comp_coord_o, reslevel, bandno, gbandno, reslevelno,
                prev_coord, codsty.nlayers as usize,
            )?;
            gbandno += 1;
        }
    }
    let _ = (dx, dy);
    Ok(())
}

// ---------------------------------------------------------------------------
// Public codec wrapper
// ---------------------------------------------------------------------------

/// JPEG 2000 encoder (`libavcodec/j2kenc.c`).
pub struct J2kEncoder {
    ctx: Option<EncCtx>,
    opts: J2kEncOptions,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl J2kEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ctx: None,
            opts: J2kEncOptions::default(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    #[must_use]
    pub fn with_options(opts: J2kEncOptions) -> Self {
        let mut s = Self::new();
        s.opts = opts;
        s
    }

    pub fn set_options(&mut self, opts: J2kEncOptions) {
        self.opts = opts;
    }

    pub fn options_mut(&mut self) -> &mut J2kEncOptions {
        &mut self.opts
    }

    /// Encode one frame directly (bypassing the packet queue).
    pub fn encode_frame(&mut self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let ctx = self.ctx.as_mut().ok_or(AVERROR_INVALIDDATA)?;
        ctx.encode_frame_pkt(frame)
    }
}

impl Default for J2kEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder for J2kEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ctx = EncCtx::init(par.width, par.height, par.format, &self.opts.clone())?;
        self.ctx = Some(ctx);
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = self.encode_frame(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_JPEG2000
    }

    fn name(&self) -> &'static str {
        "jpeg2000"
    }
}

impl J2kEncoder {
    /// Codec type, mirroring the C decoder/encoder registration.
    #[must_use]
    pub fn media_type(&self) -> i32 {
        AVMEDIA_TYPE_VIDEO
    }
}

// ---------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------

fn read_sample(plane: &[u8], off: i64, sixteen: bool) -> i32 {
    if off < 0 {
        return 0;
    }
    let off = off as usize;
    if sixteen {
        let lo = plane.get(off).copied().unwrap_or(0);
        let hi = plane.get(off + 1).copied().unwrap_or(0);
        i32::from(u16::from_le_bytes([lo, hi]))
    } else {
        i32::from(plane.get(off).copied().unwrap_or(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Differential vector against the pinned upstream C tier-1 encoder
    /// (j2kenc.c encode_sigpass/refpass/clnpass driven exactly like
    /// encode_cblk, gcc, release/9.1).
    fn t1_case(width: i32, height: i32, bandpos: usize, npasses: u8, rate: u16, expected: &str) {
        let stride = width + 2;
        let mut t1 = T1EncContext::new(stride, height);
        for y in 0..height {
            for x in 0..width {
                let v = (((y * width + x) * 53 + 17) % 211 - 105) * 37;
                t1.data[(y * stride + x) as usize] = v;
            }
        }
        let luts = NmsedecLuts::init();
        let mut cblk = Cblk::default();
        encode_cblk(&mut t1, &mut cblk, width, height, bandpos, &luts);

        assert_eq!(cblk.npasses, npasses, "npasses {width}x{height} band {bandpos}");
        assert_eq!(cblk.passes[usize::from(npasses) - 1].rate, rate, "rate");
        let mut hex = String::new();
        for b in &cblk.data {
            hex.push_str(&format!("{b:02X}"));
        }
        let last = cblk.passes[usize::from(npasses) - 1];
        for i in 0..last.flushed_len as usize {
            hex.push_str(&format!("{:02X}", last.flushed[i]));
        }
        assert_eq!(hex, expected, "tier-1 bytes {width}x{height} band {bandpos}");
    }

    #[test]
    fn tier1_matches_c() {
        t1_case(8, 8, 0, 16, 45,
            "11603DABEE6E24214A5B9DCBBF3B43BC230BBC8578B5DD2942DA085334D009ADF24154EC391EC1B5794E3C1D2F9733");
        t1_case(7, 5, 2, 16, 32,
            "1038D4B839F94E64319A0918722126B83575593D975BDCB5116F69FA56B038C55D8F");
        t1_case(13, 9, 1, 16, 99,
            "1185854D32CB9061A97921CF36059D72990790704966362250D0B59A140A0237A6B63AECE45317E61978C5DDDD17FCF3D3BB5675888A0B0BC95274F68A15A0202A207A465E4B7B385CDEB2B495CD4BFD2AA3285776561649DA769A68B06D56A6383A7F148D");
    }
}
