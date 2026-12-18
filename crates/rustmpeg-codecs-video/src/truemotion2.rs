//! Duck/ON2 TrueMotion 2 decoder - literal port of
//! `libavcodec/truemotion2.c` (release/9.1).
//!
//! The packet is a set of 7 Huffman-coded streams (chroma/luma high+low,
//! update, motion and block type) preceded by a 40-byte header. The decoder
//! keeps two internal Y/U/V planes (current and previous) with 4-pixel edge
//! padding and writes a `BGR24` frame where `R = Y + V`, `G = Y`, `B = Y + U`
//! (clipped to 8 bits).
//!
//! The C code computes many block predictors in `unsigned` arithmetic and
//! stores the wrapped results back into `int` planes; every such site uses
//! `wrapping_*` here so overflow behaves identically.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::{ff_vlc_init_from_lengths, get_vlc2, VlcTable};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TRUEMOTION2;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const TM2_ESCAPE: u32 = 0x8000_0000;
const TM2_DELTAS: usize = 64;

// Streams.
const TM2_C_HI: usize = 0;
const TM2_C_LO: usize = 1;
const TM2_L_HI: usize = 2;
const TM2_L_LO: usize = 3;
const TM2_UPD: usize = 4;
const TM2_MOT: usize = 5;
const TM2_TYPE: usize = 6;
const TM2_NUM_STREAMS: usize = 7;

// Block types.
const TM2_HI_RES: i32 = 0;
const TM2_MED_RES: i32 = 1;
const TM2_LOW_RES: i32 = 2;
const TM2_NULL_RES: i32 = 3;
const TM2_UPDATE: i32 = 4;
const TM2_STILL: i32 = 5;
const TM2_MOTION: i32 = 6;

const TM2_OLD_HEADER_MAGIC: u32 = 0x0000_0100;
const TM2_NEW_HEADER_MAGIC: u32 = 0x0000_0101;
const TM2_HEADER_SIZE: usize = 40;

/// `av_clip_uint8`.
#[inline]
fn clip_uint8(a: i32) -> u8 {
    if a & !0xFF != 0 {
        if a < 0 {
            0
        } else {
            0xFF
        }
    } else {
        a as u8
    }
}

/// An internal `int` plane with the C pointer offset baked in.
#[derive(Clone, Debug)]
struct Plane {
    data: Vec<i32>,
    stride: usize,
    pad: isize,
}

impl Plane {
    fn new(stride: usize, height: usize, pad: isize) -> Self {
        Self {
            data: vec![0; stride * height],
            stride,
            pad,
        }
    }

    #[inline]
    fn idx(&self, r: isize, c: isize) -> usize {
        let rr = (r + self.pad) as usize;
        let cc = (c + self.pad) as usize;
        rr * self.stride + cc
    }

    #[inline]
    fn at(&self, r: isize, c: isize) -> i32 {
        self.data[self.idx(r, c)]
    }

    #[inline]
    fn set(&mut self, r: isize, c: isize, v: i32) {
        let i = self.idx(r, c);
        self.data[i] = v;
    }
}

/// `TM2Codes`.
struct Tm2Codes {
    vlc: VlcTable,
    recode: Vec<i32>,
}

/// `TM2Huff`.
struct Tm2Huff {
    val_bits: i32,
    max_bits: i32,
    num: usize,
    max_num: usize,
    nums: Vec<i32>,
    lens: Vec<u8>,
}

/// TrueMotion 2 decoder.
#[derive(Debug)]
pub struct TrueMotion2Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,

    width: i32,
    height: i32,
    error: bool,

    tokens: [Vec<i32>; TM2_NUM_STREAMS],
    tok_lens: [usize; TM2_NUM_STREAMS],
    tok_ptrs: [usize; TM2_NUM_STREAMS],
    deltas: [[i32; TM2_DELTAS]; TM2_NUM_STREAMS],

    d: [u32; 4],
    cd: [u32; 4],
    last: Vec<i32>,

    y1: Plane,
    y2: Plane,
    u1: Plane,
    u2: Plane,
    v1: Plane,
    v2: Plane,
    cur: bool,
}

impl Default for TrueMotion2Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            error: false,
            tokens: Default::default(),
            tok_lens: [0; TM2_NUM_STREAMS],
            tok_ptrs: [0; TM2_NUM_STREAMS],
            deltas: [[0; TM2_DELTAS]; TM2_NUM_STREAMS],
            d: [0; 4],
            cd: [0; 4],
            last: Vec::new(),
            y1: Plane::new(1, 1, 4),
            y2: Plane::new(1, 1, 4),
            u1: Plane::new(1, 1, 2),
            u2: Plane::new(1, 1, 2),
            v1: Plane::new(1, 1, 2),
            v2: Plane::new(1, 1, 2),
            cur: false,
        }
    }
}

impl TrueMotion2Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    // ------------------------------------------------------------ streams

    /// `tm2_read_tree`: returns the length of the longest code.
    fn read_tree(
        &mut self,
        gb: &mut GetBitContext,
        length: i32,
        huff: &mut Tm2Huff,
    ) -> Result<i32, i32> {
        if length > huff.max_bits {
            return Err(AVERROR_INVALIDDATA);
        }

        if gb.get_bits1() == 0 {
            // literal
            let length = if length == 0 { 1 } else { length };
            if huff.num >= huff.max_num {
                return Err(AVERROR_INVALIDDATA);
            }
            huff.nums[huff.num] = gb.get_bits_long(huff.val_bits) as i32;
            huff.lens[huff.num] = length as u8;
            huff.num += 1;
            Ok(length)
        } else {
            let ret2 = self.read_tree(gb, length + 1, huff)?;
            let ret = self.read_tree(gb, length + 1, huff)?;
            Ok(ret.max(ret2))
        }
    }

    /// `tm2_build_huff_table`.
    fn build_huff_table(&mut self, gb: &mut GetBitContext) -> Result<Tm2Codes, i32> {
        let val_bits = gb.get_bits(5) as i32;
        let mut max_bits = gb.get_bits(5) as i32;
        let _min_bits = gb.get_bits(5) as i32;
        let nodes = gb.get_bits(17) as i32;

        if !(1..=32).contains(&val_bits) || !(0..=25).contains(&max_bits) {
            return Err(AVERROR_INVALIDDATA);
        }
        if nodes <= 0 || nodes > 0x10000 {
            return Err(AVERROR_INVALIDDATA);
        }
        if max_bits == 0 {
            max_bits = 1;
        }

        let max_num = ((nodes as usize) + 1) >> 1;
        let mut huff = Tm2Huff {
            val_bits,
            max_bits,
            num: 0,
            max_num,
            nums: vec![0; max_num],
            lens: vec![0u8; max_num],
        };

        let ret = self.read_tree(gb, 0, &mut huff)?;
        if ret != huff.max_bits || huff.num != huff.max_num {
            return Err(AVERROR_INVALIDDATA);
        }

        let lens: Vec<i8> = huff.lens.iter().map(|&l| l as i8).collect();
        let vlc = ff_vlc_init_from_lengths(huff.max_bits, &lens, None, 0)?;
        Ok(Tm2Codes {
            vlc,
            recode: huff.nums,
        })
    }

    /// `tm2_get_token`.
    fn get_token(&self, gb: &mut GetBitContext, code: &Tm2Codes) -> i32 {
        let val = get_vlc2(&code.vlc, gb, 1);
        if val < 0 {
            return -1;
        }
        code.recode[val as usize]
    }

    /// `tm2_read_header`.
    fn read_header(&self, buf: &[u8]) -> Result<(), i32> {
        let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        match magic {
            TM2_OLD_HEADER_MAGIC | TM2_NEW_HEADER_MAGIC => Ok(()),
            _ => Err(AVERROR_INVALIDDATA),
        }
    }

    /// `tm2_read_deltas`.
    fn read_deltas(&mut self, gb: &mut GetBitContext, stream_id: usize) -> Result<(), i32> {
        let d = gb.get_bits(9) as i32;
        let mb = gb.get_bits(5) as i32;

        if !(1..=TM2_DELTAS as i32).contains(&d) || mb < 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        for i in 0..d as usize {
            let v = gb.get_bits_long(mb);
            self.deltas[stream_id][i] = if v & (1 << (mb - 1)) != 0 {
                (v as i32).wrapping_sub(1i32 << mb)
            } else {
                v as i32
            };
        }
        for i in d as usize..TM2_DELTAS {
            self.deltas[stream_id][i] = 0;
        }
        Ok(())
    }

    /// `tm2_read_stream`: returns the number of bytes consumed.
    fn read_stream(&mut self, buf: &[u8], stream_id: usize) -> Result<usize, i32> {
        if buf.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = GetByte::new(buf);

        let mut len = gb.get_be32() as i32;
        if len == 0 {
            return Ok(4);
        }
        if len >= i32::MAX / 4 - 1 || len < 0 || (len as i64) * 4 + 4 > buf.len() as i64 {
            return Err(AVERROR_INVALIDDATA);
        }
        let skip = (len as usize) * 4 + 4;

        let mut toks = gb.get_be32();
        if toks & 1 != 0 {
            len = gb.get_be32() as i32;
            if len as u32 == TM2_ESCAPE {
                len = gb.get_be32() as i32;
            }
            if len > 0 {
                let pos = gb.tell();
                if skip <= pos {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut bit = GetBitContext::init_get_bits(&buf[pos..skip]);
                self.read_deltas(&mut bit, stream_id)?;
                let consumed = ((bit.get_bits_count() + 31) >> 5 << 2) as usize;
                gb.skip(consumed);
            }
        }

        // skip unused fields
        len = gb.get_be32() as i32;
        if len as u32 == TM2_ESCAPE {
            gb.skip(8);
        } else {
            gb.skip(4);
        }

        let pos = gb.tell();
        if skip <= pos {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut bit = GetBitContext::init_get_bits(&buf[pos..skip]);
        let codes = self.build_huff_table(&mut bit)?;
        let consumed = ((bit.get_bits_count() + 31) >> 5 << 2) as usize;
        gb.skip(consumed);

        toks >>= 1;
        if toks > 0x00FF_FFFF {
            return Err(AVERROR_INVALIDDATA);
        }
        let toks = toks as usize;
        self.tokens[stream_id] = vec![0; toks];
        self.tok_lens[stream_id] = toks;

        len = gb.get_be32() as i32;
        if len > 0 {
            let pos = gb.tell();
            if skip <= pos {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut bit = GetBitContext::init_get_bits(&buf[pos..skip]);
            for i in 0..toks {
                if bit.bits_left() <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.tokens[stream_id][i] = self.get_token(&mut bit, &codes);
                let tok = self.tokens[stream_id][i];
                if (stream_id <= TM2_MOT && tok >= TM2_DELTAS as i32) || tok < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        } else {
            if len < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            for i in 0..toks {
                self.tokens[stream_id][i] = codes.recode[0];
                if stream_id <= TM2_MOT && self.tokens[stream_id][i] >= TM2_DELTAS as i32 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }

        Ok(skip)
    }

    /// `GET_TOK`.
    fn get_tok(&mut self, type_: usize) -> i32 {
        if self.tok_ptrs[type_] >= self.tok_lens[type_] {
            self.error = true;
            return 0;
        }
        if type_ <= TM2_MOT {
            let tok = self.tokens[type_][self.tok_ptrs[type_]];
            if tok >= TM2_DELTAS as i32 {
                return 0;
            }
            self.tok_ptrs[type_] += 1;
            self.deltas[type_][tok as usize]
        } else {
            let t = self.tokens[type_][self.tok_ptrs[type_]];
            self.tok_ptrs[type_] += 1;
            t
        }
    }

    // ------------------------------------------------------------- blocks

    /// `tm2_apply_deltas` over the Y plane at block origin `(yrow, ycol)`.
    fn apply_deltas(&mut self, yrow: isize, ycol: isize, deltas: &[i32; 16], last_off: isize) {
        for j in 0..4usize {
            let mut ct = self.d[j];
            for i in 0..4usize {
                let d = deltas[i + j * 4] as u32;
                ct = ct.wrapping_add(d);
                let li = (last_off + i as isize) as usize;
                let nv = (self.last[li] as u32).wrapping_add(ct);
                self.last[li] = nv as i32;
                let clipped = i32::from(clip_uint8(self.last[li]));
                if self.cur {
                    self.y2.set(yrow + j as isize, ycol + i as isize, clipped);
                } else {
                    self.y1.set(yrow + j as isize, ycol + i as isize, clipped);
                }
            }
            self.d[j] = ct;
        }
    }

    /// `tm2_high_chroma`.
    fn high_chroma(
        plane: &mut Plane,
        row0: isize,
        col0: isize,
        last: &mut [i32],
        last_off: isize,
        cd: &mut [u32; 4],
        cd_off: usize,
        deltas: &[i32],
    ) {
        for j in 0..2usize {
            for i in 0..2usize {
                cd[cd_off + j] = cd[cd_off + j].wrapping_add(deltas[i + j * 2] as u32);
                let li = (last_off + i as isize) as usize;
                let nv = (last[li] as u32).wrapping_add(cd[cd_off + j]);
                last[li] = nv as i32;
                plane.set(row0 + j as isize, col0 + i as isize, last[li]);
            }
        }
    }

    /// `tm2_low_chroma`.
    #[allow(clippy::too_many_arguments)]
    fn low_chroma(
        plane: &mut Plane,
        row0: isize,
        col0: isize,
        last: &mut [i32],
        last_off: isize,
        cd: &mut [u32; 4],
        cd_off: usize,
        deltas: &[i32],
        bx: usize,
    ) {
        let prev = if bx > 0 {
            last[(last_off - 3) as usize]
        } else {
            0
        };
        let t = ((cd[cd_off].wrapping_add(cd[cd_off + 1])) as i32) >> 1;
        let l = ((prev as u32)
            .wrapping_sub(cd[cd_off])
            .wrapping_sub(cd[cd_off + 1])
            .wrapping_add(last[(last_off + 1) as usize] as u32) as i32)
            >> 1;
        cd[cd_off + 1] = cd[cd_off]
            .wrapping_add(cd[cd_off + 1])
            .wrapping_sub(t as u32);
        cd[cd_off] = t as u32;
        last[last_off as usize] = l;

        Self::high_chroma(plane, row0, col0, last, last_off, cd, cd_off, deltas);
    }

    fn hi_res_block(&mut self, bx: usize, by: usize) {
        let mut deltas = [0i32; 16];
        for i in 0..4usize {
            deltas[i] = self.get_tok(TM2_C_HI);
            deltas[i + 4] = self.get_tok(TM2_C_HI);
        }
        let (r, c) = (by as isize * 2, bx as isize * 2);
        let lo = self.width as isize + bx as isize * 4;
        if self.cur {
            Self::high_chroma(&mut self.u2, r, c, &mut self.last, lo, &mut self.cd, 0, &deltas[0..4]);
            Self::high_chroma(&mut self.v2, r, c, &mut self.last, lo + 2, &mut self.cd, 2, &deltas[4..8]);
        } else {
            Self::high_chroma(&mut self.u1, r, c, &mut self.last, lo, &mut self.cd, 0, &deltas[0..4]);
            Self::high_chroma(&mut self.v1, r, c, &mut self.last, lo + 2, &mut self.cd, 2, &deltas[4..8]);
        }

        for i in 0..16 {
            deltas[i] = self.get_tok(TM2_L_HI);
        }
        self.apply_deltas(by as isize * 4, bx as isize * 4, &deltas, bx as isize * 4);
    }

    fn med_res_block(&mut self, bx: usize, by: usize) {
        let mut deltas = [0i32; 16];
        deltas[0] = self.get_tok(TM2_C_LO);
        let (r, c) = (by as isize * 2, bx as isize * 2);
        let lo = self.width as isize + bx as isize * 4;
        if self.cur {
            Self::low_chroma(&mut self.u2, r, c, &mut self.last, lo, &mut self.cd, 0, &deltas[0..4], bx);
        } else {
            Self::low_chroma(&mut self.u1, r, c, &mut self.last, lo, &mut self.cd, 0, &deltas[0..4], bx);
        }
        deltas[0] = self.get_tok(TM2_C_LO);
        if self.cur {
            Self::low_chroma(&mut self.v2, r, c, &mut self.last, lo + 2, &mut self.cd, 2, &deltas[0..4], bx);
        } else {
            Self::low_chroma(&mut self.v1, r, c, &mut self.last, lo + 2, &mut self.cd, 2, &deltas[0..4], bx);
        }

        for i in 0..16 {
            deltas[i] = self.get_tok(TM2_L_HI);
        }
        self.apply_deltas(by as isize * 4, bx as isize * 4, &deltas, bx as isize * 4);
    }

    fn low_res_block(&mut self, bx: usize, by: usize) {
        let mut deltas = [0i32; 16];
        deltas[0] = self.get_tok(TM2_C_LO);
        let (r, c) = (by as isize * 2, bx as isize * 2);
        let lo = self.width as isize + bx as isize * 4;
        if self.cur {
            Self::low_chroma(&mut self.u2, r, c, &mut self.last, lo, &mut self.cd, 0, &deltas[0..4], bx);
        } else {
            Self::low_chroma(&mut self.u1, r, c, &mut self.last, lo, &mut self.cd, 0, &deltas[0..4], bx);
        }
        deltas[0] = self.get_tok(TM2_C_LO);
        if self.cur {
            Self::low_chroma(&mut self.v2, r, c, &mut self.last, lo + 2, &mut self.cd, 2, &deltas[0..4], bx);
        } else {
            Self::low_chroma(&mut self.v1, r, c, &mut self.last, lo + 2, &mut self.cd, 2, &deltas[0..4], bx);
        }

        for d in deltas.iter_mut() {
            *d = 0;
        }
        deltas[0] = self.get_tok(TM2_L_LO);
        deltas[2] = self.get_tok(TM2_L_LO);
        deltas[8] = self.get_tok(TM2_L_LO);
        deltas[10] = self.get_tok(TM2_L_LO);

        let l = bx * 4;
        let lm1 = l.wrapping_sub(1);
        self.last[l] = if bx > 0 {
            ((self.last[lm1] as u32)
                .wrapping_sub(self.d[0])
                .wrapping_sub(self.d[1])
                .wrapping_sub(self.d[2])
                .wrapping_sub(self.d[3])
                .wrapping_add(self.last[l + 1] as u32) as i32)
                >> 1
        } else {
            ((self.last[l + 1] as u32)
                .wrapping_sub(self.d[0])
                .wrapping_sub(self.d[1])
                .wrapping_sub(self.d[2])
                .wrapping_sub(self.d[3]) as i32)
                >> 1
        };
        self.last[l + 2] = (((self.last[l + 1] as u32).wrapping_add(self.last[l + 3] as u32))
            as i32)
            >> 1;

        let t1 = self.d[0].wrapping_add(self.d[1]) as i32;
        self.d[0] = (t1 >> 1) as u32;
        self.d[1] = t1.wrapping_sub(t1 >> 1) as u32;
        let t2 = self.d[2].wrapping_add(self.d[3]) as i32;
        self.d[2] = (t2 >> 1) as u32;
        self.d[3] = t2.wrapping_sub(t2 >> 1) as u32;

        self.apply_deltas(by as isize * 4, bx as isize * 4, &deltas, bx as isize * 4);
    }

    fn null_res_block(&mut self, bx: usize, by: usize) {
        let deltas = [0i32; 16];
        let (r, c) = (by as isize * 2, bx as isize * 2);
        let lo = self.width as isize + bx as isize * 4;
        if self.cur {
            Self::low_chroma(&mut self.u2, r, c, &mut self.last, lo, &mut self.cd, 0, &deltas[0..4], bx);
            Self::low_chroma(&mut self.v2, r, c, &mut self.last, lo + 2, &mut self.cd, 2, &deltas[0..4], bx);
        } else {
            Self::low_chroma(&mut self.u1, r, c, &mut self.last, lo, &mut self.cd, 0, &deltas[0..4], bx);
            Self::low_chroma(&mut self.v1, r, c, &mut self.last, lo + 2, &mut self.cd, 2, &deltas[0..4], bx);
        }

        let l = bx * 4;
        // `int ct` in C: the sum is computed unsigned then wrapped to int, and
        // `ct >> 2` is an arithmetic shift.
        let ct = self.d[0]
            .wrapping_add(self.d[1])
            .wrapping_add(self.d[2])
            .wrapping_add(self.d[3]) as i32;

        let mut left = if bx > 0 {
            (self.last[l - 1] as u32).wrapping_sub(ct as u32)
        } else {
            0
        };
        let right = self.last[l + 3] as u32;
        let diff = right.wrapping_sub(left) as i32;
        self.last[l] = left.wrapping_add((diff >> 2) as u32) as i32;
        self.last[l + 1] = left.wrapping_add((diff >> 1) as u32) as i32;
        self.last[l + 2] = right.wrapping_sub((diff >> 2) as u32) as i32;
        self.last[l + 3] = right as i32;
        {
            let tp = left;
            self.d[0] = tp.wrapping_add((ct >> 2) as u32).wrapping_sub(left);
            left = left.wrapping_add(self.d[0]);
            self.d[1] = tp.wrapping_add((ct >> 1) as u32).wrapping_sub(left);
            left = left.wrapping_add(self.d[1]);
            self.d[2] = tp
                .wrapping_add(ct as u32)
                .wrapping_sub((ct >> 2) as u32)
                .wrapping_sub(left);
            left = left.wrapping_add(self.d[2]);
            self.d[3] = tp.wrapping_add(ct as u32).wrapping_sub(left);
        }
        self.apply_deltas(by as isize * 4, bx as isize * 4, &deltas, bx as isize * 4);
    }

    fn still_block(&mut self, bx: usize, by: usize) {
        let (yr, yc) = (by as isize * 4, bx as isize * 4);
        let (ur, uc) = (by as isize * 2, bx as isize * 2);

        for j in 0..2usize {
            for i in 0..2usize {
                let (u, v) = if self.cur {
                    (self.u1.at(ur + j as isize, uc + i as isize), self.v1.at(ur + j as isize, uc + i as isize))
                } else {
                    (self.u2.at(ur + j as isize, uc + i as isize), self.v2.at(ur + j as isize, uc + i as isize))
                };
                if self.cur {
                    self.u2.set(ur + j as isize, uc + i as isize, u);
                    self.v2.set(ur + j as isize, uc + i as isize, v);
                } else {
                    self.u1.set(ur + j as isize, uc + i as isize, u);
                    self.v1.set(ur + j as isize, uc + i as isize, v);
                }
            }
        }

        let l = bx * 4;
        let cl = self.width as usize + l;
        self.cd[0] = (self.plane_cur_u(ur, uc + 1) as u32).wrapping_sub(self.last[cl + 1] as u32);
        self.cd[1] = (self.plane_cur_u(ur + 1, uc + 1) as u32)
            .wrapping_sub(self.plane_cur_u(ur, uc + 1) as u32);
        self.last[cl] = self.plane_cur_u(ur + 1, uc);
        self.last[cl + 1] = self.plane_cur_u(ur + 1, uc + 1);
        self.cd[2] = (self.plane_cur_v(ur, uc + 1) as u32).wrapping_sub(self.last[cl + 3] as u32);
        self.cd[3] = (self.plane_cur_v(ur + 1, uc + 1) as u32)
            .wrapping_sub(self.plane_cur_v(ur, uc + 1) as u32);
        self.last[cl + 2] = self.plane_cur_v(ur + 1, uc);
        self.last[cl + 3] = self.plane_cur_v(ur + 1, uc + 1);

        let (yo0, yo1, yo2, yo3) = if self.cur {
            (
                self.y1.at(yr, yc + 3),
                self.y1.at(yr + 1, yc + 3),
                self.y1.at(yr + 2, yc + 3),
                self.y1.at(yr + 3, yc + 3),
            )
        } else {
            (
                self.y2.at(yr, yc + 3),
                self.y2.at(yr + 1, yc + 3),
                self.y2.at(yr + 2, yc + 3),
                self.y2.at(yr + 3, yc + 3),
            )
        };
        self.d[0] = (yo0 as u32).wrapping_sub(self.last[l + 3] as u32);
        self.d[1] = (yo1 as u32).wrapping_sub(yo0 as u32);
        self.d[2] = (yo2 as u32).wrapping_sub(yo1 as u32);
        self.d[3] = (yo3 as u32).wrapping_sub(yo2 as u32);

        for j in 0..4usize {
            for i in 0..4usize {
                let v = if self.cur {
                    self.y1.at(yr + j as isize, yc + i as isize)
                } else {
                    self.y2.at(yr + j as isize, yc + i as isize)
                };
                if self.cur {
                    self.y2.set(yr + j as isize, yc + i as isize, v);
                } else {
                    self.y1.set(yr + j as isize, yc + i as isize, v);
                }
                self.last[l + i] = v;
            }
        }
    }

    fn plane_cur_u(&self, r: isize, c: isize) -> i32 {
        if self.cur {
            self.u2.at(r, c)
        } else {
            self.u1.at(r, c)
        }
    }

    fn plane_cur_v(&self, r: isize, c: isize) -> i32 {
        if self.cur {
            self.v2.at(r, c)
        } else {
            self.v1.at(r, c)
        }
    }

    fn update_block(&mut self, bx: usize, by: usize) {
        let (yr, yc) = (by as isize * 4, bx as isize * 4);
        let (ur, uc) = (by as isize * 2, bx as isize * 2);

        for j in 0..2usize {
            for i in 0..2usize {
                let (uo, vo) = if self.cur {
                    (self.u1.at(ur + j as isize, uc + i as isize), self.v1.at(ur + j as isize, uc + i as isize))
                } else {
                    (self.u2.at(ur + j as isize, uc + i as isize), self.v2.at(ur + j as isize, uc + i as isize))
                };
                let du = self.get_tok(TM2_UPD);
                let dv = self.get_tok(TM2_UPD);
                if self.cur {
                    self.u2.set(ur + j as isize, uc + i as isize, uo.wrapping_add(du));
                    self.v2.set(ur + j as isize, uc + i as isize, vo.wrapping_add(dv));
                } else {
                    self.u1.set(ur + j as isize, uc + i as isize, uo.wrapping_add(du));
                    self.v1.set(ur + j as isize, uc + i as isize, vo.wrapping_add(dv));
                }
            }
        }

        let l = bx * 4;
        let cl = self.width as usize + l;
        self.cd[0] = (self.plane_cur_u(ur, uc + 1) as u32).wrapping_sub(self.last[cl + 1] as u32);
        self.cd[1] = (self.plane_cur_u(ur + 1, uc + 1) as u32)
            .wrapping_sub(self.plane_cur_u(ur, uc + 1) as u32);
        self.last[cl] = self.plane_cur_u(ur + 1, uc);
        self.last[cl + 1] = self.plane_cur_u(ur + 1, uc + 1);
        self.cd[2] = (self.plane_cur_v(ur, uc + 1) as u32).wrapping_sub(self.last[cl + 3] as u32);
        self.cd[3] = (self.plane_cur_v(ur + 1, uc + 1) as u32)
            .wrapping_sub(self.plane_cur_v(ur, uc + 1) as u32);
        self.last[cl + 2] = self.plane_cur_v(ur + 1, uc);
        self.last[cl + 3] = self.plane_cur_v(ur + 1, uc + 1);

        let (yo0, yo1, yo2, yo3) = if self.cur {
            (
                self.y1.at(yr, yc + 3),
                self.y1.at(yr + 1, yc + 3),
                self.y1.at(yr + 2, yc + 3),
                self.y1.at(yr + 3, yc + 3),
            )
        } else {
            (
                self.y2.at(yr, yc + 3),
                self.y2.at(yr + 1, yc + 3),
                self.y2.at(yr + 2, yc + 3),
                self.y2.at(yr + 3, yc + 3),
            )
        };
        self.d[0] = (yo0 as u32).wrapping_sub(self.last[l + 3] as u32);
        self.d[1] = (yo1 as u32).wrapping_sub(yo0 as u32);
        self.d[2] = (yo2 as u32).wrapping_sub(yo1 as u32);
        self.d[3] = (yo3 as u32).wrapping_sub(yo2 as u32);

        for j in 0..4usize {
            let d0 = self.last[l + 3] as u32;
            for i in 0..4usize {
                let base = if self.cur {
                    self.y1.at(yr + j as isize, yc + i as isize)
                } else {
                    self.y2.at(yr + j as isize, yc + i as isize)
                };
                let tok = self.get_tok(TM2_UPD);
                let nv = (base as u32).wrapping_add(tok as u32) as i32;
                if self.cur {
                    self.y2.set(yr + j as isize, yc + i as isize, nv);
                } else {
                    self.y1.set(yr + j as isize, yc + i as isize, nv);
                }
                self.last[l + i] = nv;
            }
            self.d[j] = (self.last[l + 3] as u32).wrapping_sub(d0);
        }
    }

    fn motion_block(&mut self, bx: usize, by: usize) {
        let (yr, yc) = (by as isize * 4, bx as isize * 4);
        let (ur, uc) = (by as isize * 2, bx as isize * 2);

        let mut mx = self.get_tok(TM2_MOT);
        let mut my = self.get_tok(TM2_MOT);
        mx = mx.clamp(-(bx as i32 * 4 + 4), self.width - bx as i32 * 4);
        my = my.clamp(-(by as i32 * 4 + 4), self.height - by as i32 * 4);

        if 4 * bx as i32 + mx < 0
            || 4 * by as i32 + my < 0
            || 4 * bx as i32 + mx + 4 > self.width
            || 4 * by as i32 + my + 4 > self.height
        {
            return;
        }

        let mxi = mx as isize;
        let myi = my as isize;
        for j in 0..2usize {
            for i in 0..2usize {
                let (u, v) = if self.cur {
                    (
                        self.u1.at(ur + j as isize + (myi >> 1), uc + i as isize + (mxi >> 1)),
                        self.v1.at(ur + j as isize + (myi >> 1), uc + i as isize + (mxi >> 1)),
                    )
                } else {
                    (
                        self.u2.at(ur + j as isize + (myi >> 1), uc + i as isize + (mxi >> 1)),
                        self.v2.at(ur + j as isize + (myi >> 1), uc + i as isize + (mxi >> 1)),
                    )
                };
                if self.cur {
                    self.u2.set(ur + j as isize, uc + i as isize, u);
                    self.v2.set(ur + j as isize, uc + i as isize, v);
                } else {
                    self.u1.set(ur + j as isize, uc + i as isize, u);
                    self.v1.set(ur + j as isize, uc + i as isize, v);
                }
            }
        }

        let l = bx * 4;
        let cl = self.width as usize + l;
        self.cd[0] = (self.plane_cur_u(ur, uc + 1) as u32).wrapping_sub(self.last[cl + 1] as u32);
        self.cd[1] = (self.plane_cur_u(ur + 1, uc + 1) as u32)
            .wrapping_sub(self.plane_cur_u(ur, uc + 1) as u32);
        self.last[cl] = self.plane_cur_u(ur + 1, uc);
        self.last[cl + 1] = self.plane_cur_u(ur + 1, uc + 1);
        self.cd[2] = (self.plane_cur_v(ur, uc + 1) as u32).wrapping_sub(self.last[cl + 3] as u32);
        self.cd[3] = (self.plane_cur_v(ur + 1, uc + 1) as u32)
            .wrapping_sub(self.plane_cur_v(ur, uc + 1) as u32);
        self.last[cl + 2] = self.plane_cur_v(ur + 1, uc);
        self.last[cl + 3] = self.plane_cur_v(ur + 1, uc + 1);

        for j in 0..4usize {
            for i in 0..4usize {
                let v = if self.cur {
                    self.y1.at(yr + j as isize + myi, yc + i as isize + mxi)
                } else {
                    self.y2.at(yr + j as isize + myi, yc + i as isize + mxi)
                };
                if self.cur {
                    self.y2.set(yr + j as isize, yc + i as isize, v);
                } else {
                    self.y1.set(yr + j as isize, yc + i as isize, v);
                }
            }
        }

        // calculate deltas from the copied luma (block rows 0..3, col 3)
        let (y0, y1, y2, y3) = if self.cur {
            (
                self.y2.at(yr, yc + 3),
                self.y2.at(yr + 1, yc + 3),
                self.y2.at(yr + 2, yc + 3),
                self.y2.at(yr + 3, yc + 3),
            )
        } else {
            (
                self.y1.at(yr, yc + 3),
                self.y1.at(yr + 1, yc + 3),
                self.y1.at(yr + 2, yc + 3),
                self.y1.at(yr + 3, yc + 3),
            )
        };
        self.d[0] = (y0 as u32).wrapping_sub(self.last[l + 3] as u32);
        self.d[1] = (y1 as u32).wrapping_sub(y0 as u32);
        self.d[2] = (y2 as u32).wrapping_sub(y1 as u32);
        self.d[3] = (y3 as u32).wrapping_sub(y2 as u32);
        for i in 0..4usize {
            self.last[l + i] = if self.cur {
                self.y2.at(yr + 3, yc + i as isize)
            } else {
                self.y1.at(yr + 3, yc + i as isize)
            };
        }
    }

    fn decode_blocks(&mut self) -> Result<bool, i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        let (bw, bh) = (w >> 2, h >> 2);
        let mut keyframe = true;

        self.tok_ptrs = [0; TM2_NUM_STREAMS];

        if self.tok_lens[TM2_TYPE] < bw * bh {
            return Err(AVERROR_INVALIDDATA);
        }

        for v in self.last.iter_mut() {
            *v = 0;
        }

        for j in 0..bh {
            self.d = [0; 4];
            self.cd = [0; 4];
            for i in 0..bw {
                let type_ = self.get_tok(TM2_TYPE);
                match type_ {
                    TM2_HI_RES => self.hi_res_block(i, j),
                    TM2_MED_RES => self.med_res_block(i, j),
                    TM2_LOW_RES => self.low_res_block(i, j),
                    TM2_NULL_RES => self.null_res_block(i, j),
                    TM2_UPDATE => {
                        self.update_block(i, j);
                        keyframe = false;
                    }
                    TM2_STILL => {
                        self.still_block(i, j);
                        keyframe = false;
                    }
                    TM2_MOTION => {
                        self.motion_block(i, j);
                        keyframe = false;
                    }
                    _ => {}
                }
                if self.error {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }
        Ok(keyframe)
    }

    fn make_frame(&self) -> AVFrame {
        let (w, h) = (self.width as usize, self.height as usize);
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24;
        let stride = w * 3;
        let mut out = vec![0u8; stride * h];

        let (yp, up, vp) = if self.cur {
            (&self.y2, &self.u2, &self.v2)
        } else {
            (&self.y1, &self.u1, &self.v1)
        };
        for j in 0..h {
            for i in 0..w {
                let yv = yp.at(j as isize, i as isize);
                let uv = up.at((j >> 1) as isize, (i >> 1) as isize);
                let vv = vp.at((j >> 1) as isize, (i >> 1) as isize);
                out[j * stride + 3 * i] = clip_uint8(yv.wrapping_add(vv));
                out[j * stride + 3 * i + 1] = clip_uint8(yv);
                out[j * stride + 3 * i + 2] = clip_uint8(yv.wrapping_add(uv));
            }
        }
        frame.linesize[0] = stride as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let buf_size = data.len() & !3usize;
        if buf_size < TM2_HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        // bswap_buf: reverse every 32-bit word.
        let mut buffer = vec![0u8; buf_size];
        for i in 0..buf_size / 4 {
            buffer[4 * i] = data[4 * i + 3];
            buffer[4 * i + 1] = data[4 * i + 2];
            buffer[4 * i + 2] = data[4 * i + 1];
            buffer[4 * i + 3] = data[4 * i];
        }

        self.error = false;
        self.read_header(&buffer)?;

        let mut offset = TM2_HEADER_SIZE;
        let order = [TM2_C_HI, TM2_C_LO, TM2_L_HI, TM2_L_LO, TM2_UPD, TM2_MOT, TM2_TYPE];
        for &stream in &order {
            if offset >= buf_size {
                return Err(AVERROR_INVALIDDATA);
            }
            let consumed = match self.read_stream(&buffer[offset..], stream) {
                Ok(v) => v,
                Err(e) => {
                    if self.tok_lens[stream] > 0 {
                        self.tokens[stream] = vec![0; self.tok_lens[stream]];
                    }
                    return Err(e);
                }
            };
            offset += consumed;
        }

        let _ = self.decode_blocks(); // C still outputs a frame on block errors
        let frame = self.make_frame();
        self.cur = !self.cur;
        Ok(frame)
    }
}

impl Decoder for TrueMotion2Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let w = par.width;
        let h = par.height;
        if w <= 0 || h <= 0 || (w & 3) != 0 || (h & 3) != 0 {
            return Err(-22);
        }
        self.width = w;
        self.height = h;

        self.last = vec![0; (w as usize) * 2];

        let yw = w as usize + 8;
        let yh = h as usize + 8;
        self.y1 = Plane::new(yw, yh, 4);
        self.y2 = Plane::new(yw, yh, 4);

        let uw = (yw + 1) >> 1;
        let uh = (yh + 1) >> 1;
        self.u1 = Plane::new(uw, uh, 2);
        self.u2 = Plane::new(uw, uh, 2);
        self.v1 = Plane::new(uw, uh, 2);
        self.v2 = Plane::new(uw, uh, 2);

        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let frame = self.decode_packet(pkt.data())?;
                self.queue.push_back(frame);
                Ok(())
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
        self.cur = false;
        for p in [
            &mut self.y1, &mut self.y2, &mut self.u1, &mut self.u2, &mut self.v1, &mut self.v2,
        ] {
            for v in p.data.iter_mut() {
                *v = 0;
            }
        }
        for v in self.last.iter_mut() {
            *v = 0;
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_TRUEMOTION2
    }

    fn name(&self) -> &'static str {
        "truemotion2"
    }
}

// ------------------------------------------------------- bytestream helper

/// `GetByteContext` with checked big-endian accessors.
#[derive(Clone, Copy)]
struct GetByte<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> GetByte<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.data.len() - self.pos
    }

    fn tell(&self) -> usize {
        self.pos
    }

    fn skip(&mut self, n: usize) {
        self.pos += n.min(self.bytes_left());
    }

    fn get_be32(&mut self) -> u32 {
        if self.bytes_left() < 4 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u32::from_be_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }
}
