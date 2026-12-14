//! Iterated Systems ClearVideo decoder - port of clearvideo.c (release/9.1).

use crate::clearvideo_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CLEARVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

const MV_ESC: i32 = 0x13;
const BIAS_ESC: i32 = 1;

#[derive(Clone, Copy, Debug, Default)]
struct Mv {
    x: i32,
    y: i32,
}

#[derive(Clone)]
struct LevelCodes {
    flags_cb: Option<VlcTable>,
    mv_cb: Option<VlcTable>,
    bias_cb: Option<VlcTable>,
}

fn build_vlc_from_counts(counts: &[u8; 16], syms: &[u16], start: usize) -> VlcTable {
    let mut lens: Vec<i8> = Vec::new();
    let mut num: usize = 0;
    for i in 0..16 {
        let mut count = counts[i] as usize;
        if count == 255 {
            count = 303;
        }
        let end = num + count;
        while num < end {
            lens.push((i + 1) as i8);
            num += 1;
        }
    }
    let s: Vec<i32> = syms[start..start + num].iter().map(|&v| v as i32).collect();
    VlcTable::init_from_lengths(9, &lens, Some(&s), 0).unwrap()
}

struct StaticVlcs {
    dc: VlcTable,
    ac: VlcTable,
    lev: Vec<LevelCodes>,
}

fn static_vlcs() -> &'static StaticVlcs {
    static T: OnceLock<StaticVlcs> = OnceLock::new();
    T.get_or_init(|| {
        let dc_syms: Vec<i32> = CLV_DC_SYMS.iter().map(|&v| v as i32).collect();
        let dc_lens: Vec<i8> = CLV_DC_LENS.iter().map(|&v| v as i8).collect();
        let dc = VlcTable::init_from_lengths(9, &dc_lens, Some(&dc_syms), -63).unwrap();
        let ac_syms: Vec<i32> = CLV_AC_SYMS.iter().map(|&v| v as i32).collect();
        let ac = VlcTable::init_from_lengths(9, &CLV_AC_BITS, Some(&ac_syms), 0).unwrap();
        let mut lev: Vec<LevelCodes> = (0..10)
            .map(|_| LevelCodes { flags_cb: None, mv_cb: None, bias_cb: None })
            .collect();
        let mut mv_start = 0usize;
        let mut bias_start = 0usize;
        let mut k = 0usize;
        let mut j = 0usize;
        for i in 0..10 {
            if 0x36F & (1 << i) != 0 {
                lev[i].mv_cb = Some(build_vlc_from_counts(&CLV_MV_LEN_COUNTS[k], &CLV_MV_SYMS, mv_start));
                let total: usize = CLV_MV_LEN_COUNTS[k].iter().map(|&c| if c == 255 { 303 } else { c as usize }).sum();
                mv_start += total;
                k += 1;
            }
            if i == 9 {
                break;
            }
            if 0x1B7 & (1 << i) != 0 {
                let flens: Vec<i8> = CLV_FLAGS_BITS[j].iter().map(|&v| v as i8).collect();
                let fsyms: Vec<i32> = CLV_FLAGS_SYMS[j].iter().map(|&v| v as i32).collect();
                lev[i].flags_cb = Some(VlcTable::init_from_lengths(9, &flens, Some(&fsyms), 0).unwrap());
                lev[i + 1].bias_cb = Some(build_vlc_from_counts(&CLV_BIAS_LEN_COUNTS[j], &CLV_BIAS_SYMS, bias_start));
                let total: usize = CLV_BIAS_LEN_COUNTS[j].iter().map(|&c| if c == 255 { 303 } else { c as usize }).sum();
                bias_start += total;
                j += 1;
            }
        }
        StaticVlcs { dc, ac, lev }
    })
}

fn dct_template(blk: &mut [i16; 64], step: usize, bias: i32, shift: u32, dshift: u32, comp: bool) {
    let op = |x: i32| -> i32 { if comp { (x + 4) >> 3 } else { x } };
    let b = |i: usize| blk[i * step] as i32;
    let t0 = op(2841 * b(1) + 565 * b(7));
    let t1 = op(565 * b(1) - 2841 * b(7));
    let t2 = op(1609 * b(5) + 2408 * b(3));
    let t3 = op(2408 * b(5) - 1609 * b(3));
    let t4 = op(1108 * b(2) - 2676 * b(6));
    let t5 = op(2676 * b(2) + 1108 * b(6));
    let t6 = ((b(0) + b(4)) * (1 << dshift)) + bias;
    let t7 = ((b(0) - b(4)) * (1 << dshift)) + bias;
    let t8 = t0 + t2;
    let t9 = t0 - t2;
    let ta = ((181u32.wrapping_mul((t9 + (t1 - t3)) as u32).wrapping_add(0x80)) >> 8) as i32;
    let tb = ((181u32.wrapping_mul((t9 - (t1 - t3)) as u32).wrapping_add(0x80)) >> 8) as i32;
    let tc = t1 + t3;
    blk[0 * step] = ((t6 + t5 + t8) >> shift) as i16;
    blk[1 * step] = ((t7 + t4 + ta) >> shift) as i16;
    blk[2 * step] = ((t7 - t4 + tb) >> shift) as i16;
    blk[3 * step] = ((t6 - t5 + tc) >> shift) as i16;
    blk[4 * step] = ((t6 - t5 - tc) >> shift) as i16;
    blk[5 * step] = ((t7 - t4 - tb) >> shift) as i16;
    blk[6 * step] = ((t7 + t4 - ta) >> shift) as i16;
    blk[7 * step] = ((t6 + t5 - t8) >> shift) as i16;
}

fn clv_dct(block: &mut [i16; 64]) {
    // C: rows with step=1 (ROP), then columns with step=8 (COP).
    for i in 0..8 {
        let mut slice: Vec<i16> = (0..8).map(|k| block[i * 8 + k]).collect();
        let mut tmp = [0i16; 64];
        for k in 0..8 { tmp[k] = slice[k]; }
        dct_template(&mut tmp, 1, 0x80, 8, 11, false);
        for k in 0..8 { block[i * 8 + k] = tmp[k]; }
        let _ = &mut slice;
    }
    for i in 0..8 {
        let mut tmp = [0i16; 64];
        for r in 0..8 { tmp[r * 8] = block[r * 8 + i]; }
        dct_template(&mut tmp, 8, 0x2000, 14, 8, true);
        for r in 0..8 { block[r * 8 + i] = tmp[r * 8]; }
    }
}

const ZIGZAG_DIRECT: [usize; 64] = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63];

fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let mut v = [a, b, c];
    v.sort_unstable();
    v[1]
}

#[derive(Debug)]
pub struct ClearVideoDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    coded_w: i32,
    coded_h: i32,
    tile_size: i32,
    tile_shift: i32,
    mb_width: i32,
    mb_height: i32,
    pmb_width: i32,
    pmb_height: i32,
    pic: Vec<Vec<u8>>,
    prev: Vec<Vec<u8>>,
    have_prev: bool,
    mvi_mv: Vec<Mv>,
    mvi_top: bool,
    luma_dc_quant: i32,
    chroma_dc_quant: i32,
    ac_quant: i32,
    top_dc: [i32; 3],
    left_dc: [i32; 4],
    codec_tag: u32,
}

impl Default for ClearVideoDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            coded_w: 0,
            coded_h: 0,
            tile_size: 16,
            tile_shift: 4,
            mb_width: 0,
            mb_height: 0,
            pmb_width: 0,
            pmb_height: 0,
            pic: Vec::new(),
            prev: Vec::new(),
            have_prev: false,
            mvi_mv: Vec::new(),
            mvi_top: true,
            luma_dc_quant: 32,
            chroma_dc_quant: 32,
            ac_quant: 0,
            top_dc: [32; 3],
            left_dc: [32; 4],
            codec_tag: 0,
        }
    }
}

impl ClearVideoDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn plane_dims(&self, plane: usize) -> (usize, usize) {
        if plane == 0 {
            (self.coded_w as usize, self.coded_h as usize)
        } else {
            ((self.coded_w >> 1) as usize, (self.coded_h >> 1) as usize)
        }
    }

    fn decode_block(&self, gb: &mut GetBitContext, blk: &mut [i16; 64], has_ac: bool, ac_quant: i32) -> Result<(), i32> {
        let st = static_vlcs();
        blk.fill(0);
        blk[0] = st.dc.get_vlc2(gb, 9) as i16;
        if !has_ac {
            return Ok(());
        }
        let mut idx: i32 = 1;
        let mut last = false;
        while idx < 64 && !last {
            let val = st.ac.get_vlc2(gb, 9);
            if val < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let (mut is_last, skip, mut v) = if val != 0x1BFF {
                let l = val >> 12;
                let s = (val >> 4) & 0xFF;
                let mut vv = val & 0xF;
                if gb.get_bits(1) != 0 {
                    vv = -vv;
                }
                (l != 0, s, vv)
            } else {
                let l = gb.get_bits(1) != 0;
                let s = gb.get_bits(6) as i32;
                let vv = gb.get_sbits(8);
                (l, s, vv)
            };
            if v != 0 {
                let aval = v.abs();
                let sign = v < 0;
                v = ac_quant * (2 * aval + 1);
                if ac_quant & 1 == 0 {
                    v -= 1;
                }
                if sign {
                    v = -v;
                }
            }
            idx += skip;
            if idx >= 64 {
                return Err(AVERROR_INVALIDDATA);
            }
            blk[ZIGZAG_DIRECT[idx as usize]] = v as i16;
            idx += 1;
            last = is_last;
            let _ = &mut is_last;
        }
        if idx <= 64 && last {
            Ok(())
        } else {
            Err(-1)
        }
    }

    fn decode_mb(&mut self, gb: &mut GetBitContext, x: i32, y: i32) -> Result<(), i32> {
        let mut has_ac = [false; 6];
        for i in 0..6 {
            has_ac[i] = gb.get_bits(1) != 0;
        }
        let stride = self.coded_w as usize;
        let mut block = [0i16; 64];
        for i in 0..4 {
            self.decode_block(gb, &mut block, has_ac[i], self.ac_quant)?;
            if x == 0 && i & 1 == 0 {
                block[0] = (block[0] as i32 + self.top_dc[0]) as i16;
                self.top_dc[0] = block[0] as i32;
            } else {
                block[0] = (block[0] as i32 + self.left_dc[(i & 2) >> 1]) as i16;
            }
            self.left_dc[(i & 2) >> 1] = block[0] as i32;
            block[0] = (block[0] as i32 * self.luma_dc_quant) as i16;
            clv_dct(&mut block);
            let bx = x as usize * 16 + (i & 1) * 8;
            let by = y as usize * 16 + (i / 2) * 8;
            for r in 0..8 {
                for c in 0..8 {
                    let v = (block[r * 8 + c] as i32).clamp(0, 255) as u8;
                    self.pic[0][(by + r) * stride + bx + c] = v;
                }
            }
        }
        let cstride = (self.coded_w / 2) as usize;
        for i in 1..3usize {
            self.decode_block(gb, &mut block, has_ac[i + 3], self.ac_quant)?;
            if x == 0 {
                block[0] = (block[0] as i32 + self.top_dc[i]) as i16;
                self.top_dc[i] = block[0] as i32;
            } else {
                block[0] = (block[0] as i32 + self.left_dc[i + 1]) as i16;
            }
            self.left_dc[i + 1] = block[0] as i32;
            block[0] = (block[0] as i32 * self.chroma_dc_quant) as i16;
            clv_dct(&mut block);
            let bx = x as usize * 8;
            let by = y as usize * 8;
            for r in 0..8 {
                for c in 0..8 {
                    let v = (block[r * 8 + c] as i32).clamp(0, 255) as u8;
                    self.pic[i][(by + r) * cstride + bx + c] = v;
                }
            }
        }
        Ok(())
    }

    fn copy_block(&self, dst: &mut Vec<Vec<u8>>, src: &Vec<Vec<u8>>, plane: usize, x: i32, y: i32, dx: i32, dy: i32, size: i32, bias: i32) -> Result<(), i32> {
        let shift = if plane > 0 { 1 } else { 0 };
        let sx = x + dx;
        let sy = y + dy;
        let cw = self.coded_w >> shift;
        let ch = self.coded_h >> shift;
        if x < 0 || sx < 0 || y < 0 || sy < 0 || x + size > cw || y + size > ch || sx + size > cw || sy + size > ch {
            return Err(AVERROR_INVALIDDATA);
        }
        let sstride = cw as usize;
        for r in 0..size as usize {
            for c in 0..size as usize {
                let sv = src[plane][(sy as usize + r) * sstride + sx as usize + c] as i32 + bias;
                dst[plane][(y as usize + r) * sstride + x as usize + c] = sv.clamp(0, 255) as u8;
            }
        }
        Ok(())
    }
}

impl ClearVideoDecoder {
    fn mvi_reset(&mut self) {
        self.mvi_top = true;
        self.mvi_mv = vec![Mv::default(); (self.pmb_width as usize) * 2];
    }

    fn mvi_predict(&mut self, mb_x: i32, mb_y: i32) -> Mv {
        let stride = self.pmb_width;
        let pred = if self.mvi_top {
            if mb_x > 0 {
                self.mvi_mv[(stride + mb_x - 1) as usize]
            } else {
                Mv::default()
            }
        } else if mb_x == 0 || mb_x == self.pmb_width - 1 {
            self.mvi_mv[mb_x as usize]
        } else {
            let a = self.mvi_mv[(stride + mb_x - 1) as usize];
            let b = self.mvi_mv[mb_x as usize];
            let c = self.mvi_mv[(mb_x + 1) as usize];
            Mv { x: mid_pred(a.x, b.x, c.x), y: mid_pred(a.y, b.y, c.y) }
        };
        let left_mv = -(mb_x * self.tile_size);
        let right_mv = (self.pmb_width - mb_x - 1) * self.tile_size;
        let top_mv = -(mb_y * self.tile_size);
        let bot_mv = (self.pmb_height - mb_y - 1) * self.tile_size;
        let res = Mv {
            x: pred.x.clamp(left_mv, right_mv),
            y: pred.y.clamp(top_mv, bot_mv),
        };
        self.mvi_mv[(stride + mb_x) as usize] = res;
        res
    }

    fn mvi_update_row(&mut self) {
        self.mvi_top = false;
        let stride = self.pmb_width as usize;
        for i in 0..stride {
            self.mvi_mv[i] = self.mvi_mv[stride + i];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_tile(
        &mut self,
        gb: &mut GetBitContext,
        lev_idx: usize,
        dst: &mut Vec<Vec<u8>>,
        plane: usize,
        x: i32,
        y: i32,
        size: i32,
        root_mv: Mv,
        pred: Option<usize>,
    ) -> Result<(), i32> {
        let st = static_vlcs();
        let stride_w = self.pmb_width;
        let mut flags = 0;
        let mut bias: i32 = 0;
        let mut mv = Mv::default();
        if let Some(fc) = &st.lev[lev_idx].flags_cb {
            flags = fc.get_vlc2(gb, 9);
        }
        if let Some(mc) = &st.lev[lev_idx].mv_cb {
            let mv_code = mc.get_vlc2(gb, 9);
            if mv_code != MV_ESC {
                mv.x = (mv_code & 0xFF) as i8 as i32;
                mv.y = ((mv_code >> 8) & 0xFF) as i8 as i32;
            } else {
                mv.x = gb.get_sbits(8);
                mv.y = gb.get_sbits(8);
            }
            if let Some(pi) = pred {
                self.mvi_mv[pi].x += mv.x;
                self.mvi_mv[pi].y += mv.y;
            }
            let _ = stride_w;
        }
        mv.x += root_mv.x;
        mv.y += root_mv.y;
        if let Some(bc) = &st.lev[lev_idx].bias_cb {
            let bias_val = bc.get_vlc2(gb, 9);
            if bias_val != BIAS_ESC {
                bias = bias_val as i16 as i32;
            } else {
                bias = gb.get_sbits(16);
            }
        }
        let src = self.prev.clone();
        if flags != 0 {
            let hsize = size >> 1;
            for i in 0..4 {
                let xoff = if i & 2 == 0 { 0 } else { hsize };
                let yoff = if i & 1 == 0 { 0 } else { hsize };
                if flags & (1 << i) != 0 {
                    self.decode_tile(gb, lev_idx + 1, dst, plane, x + xoff, y + yoff, hsize, root_mv, None)?;
                } else {
                    self.copy_block(dst, &src, plane, x + xoff, y + yoff, mv.x, mv.y, hsize, bias)?;
                }
            }
        } else {
            self.copy_block(dst, &src, plane, x, y, mv.x, mv.y, size, bias)?;
        }
        Ok(())
    }

    fn extend_edges(&mut self) {
        for comp in 0..3 {
            let (w, h) = self.plane_dims(comp);
            let size = if comp == 0 { self.tile_size as usize } else { (self.tile_size >> 1) as usize };
            if size == 0 {
                continue;
            }
            let right = size - (w & (size - 1));
            let bottom = size - (h & (size - 1));
            if right == size && bottom == size {
                continue;
            }
            let stride = w;
            if right != size {
                for j in 0..h {
                    for i in 0..right {
                        self.pic[comp][j * stride + w + i] = 0x80;
                    }
                }
            }
            if bottom != size {
                for j in 0..bottom {
                    for _ in 0..stride {
                        // C memset whole stride row
                    }
                    for i in 0..stride {
                        self.pic[comp][(h + j) * stride + i] = 0x80;
                    }
                    let _ = j;
                }
            }
        }
    }

    fn alloc_planes(&mut self) {
        let (w0, h0) = self.plane_dims(0);
        let (w1, h1) = self.plane_dims(1);
        self.pic = vec![vec![0u8; w0 * h0], vec![0u8; w1 * h1], vec![0u8; w1 * h1]];
        self.prev = vec![vec![0u8; w0 * h0], vec![0u8; w1 * h1], vec![0u8; w1 * h1]];
    }

    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pos = 0usize;
        if self.codec_tag == mktag(b'C', b'L', b'V', b'1') as u32 {
            if data.len() < 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            let skip = data[0] as usize;
            pos = 1 + (skip + 1) * 8;
            if pos > data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if pos >= data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let frame_type = data[pos];
        pos += 1;
        if frame_type & 0x7F == 0x30 {
            return Ok(None);
        }
        let mut gb = GetBitContext::init_get_bits(&data[pos..]);
        if frame_type & 0x2 != 0 {
            if (data.len() as i32) < self.mb_width * self.mb_height {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut hdr_pos = pos;
            let _ = &mut hdr_pos;
            // be32 frame size, then ac_quant byte (BE reader semantics via byte offsets)
            pos += 4;
            if pos >= data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            self.ac_quant = data[pos] as i32;
            pos += 1;
            self.luma_dc_quant = 32;
            self.chroma_dc_quant = 32;
            gb = GetBitContext::init_get_bits(&data[pos..]);
            self.top_dc = [32; 3];
            self.left_dc = [32; 4];
            if self.pic.is_empty() {
                self.alloc_planes();
            }
            for j in 0..self.mb_height {
                for i in 0..self.mb_width {
                    self.decode_mb(&mut gb, i, j)?;
                }
            }
            self.extend_edges();
        } else {
            if (self.pmb_width * self.pmb_height) as i64 > 8 * (data.len() - pos) as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            if self.pic.is_empty() {
                self.alloc_planes();
            }
            if !self.have_prev {
                return Err(AVERROR_INVALIDDATA);
            }
            self.pic = self.prev.clone();
            self.mvi_reset();
            for j in 0..self.pmb_height {
                for i in 0..self.pmb_width {
                    if gb.bits_left() <= 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mv = self.mvi_predict(i, j);
                    let pred_idx = (self.pmb_width + i) as usize;
                    if gb.get_bits(1) != 0 {
                        for plane in 0..3 {
                            let (x, y, size) = if plane == 0 {
                                (i << self.tile_shift, j << self.tile_shift, 1 << self.tile_shift)
                            } else {
                                (i << (self.tile_shift - 1), j << (self.tile_shift - 1), 1 << (self.tile_shift - 1))
                            };
                            let (mx, my) = if plane == 0 { (mv.x, mv.y) } else { (mv.x / 2, mv.y / 2) };
                            let src = self.prev.clone();
                            let mut dst = self.pic.clone();
                            self.copy_block(&mut dst, &src, plane, x, y, mx, my, size, 0)?;
                            self.pic = dst;
                        }
                    } else {
                        let size = 1 << self.tile_shift;
                        let mut dst = self.pic.clone();
                        self.decode_tile(&mut gb, 0, &mut dst, 0, i << self.tile_shift, j << self.tile_shift, size, mv, Some(pred_idx))?;
                        self.pic = dst;
                        let csize = 1 << (self.tile_shift - 1);
                        let cmv = Mv { x: self.mvi_mv[pred_idx].x / 2, y: self.mvi_mv[pred_idx].y / 2 };
                        let mut dst = self.pic.clone();
                        self.decode_tile(&mut gb, 4, &mut dst, 1, i << (self.tile_shift - 1), j << (self.tile_shift - 1), csize, cmv, None)?;
                        self.pic = dst;
                        let mut dst = self.pic.clone();
                        self.decode_tile(&mut gb, 7, &mut dst, 2, i << (self.tile_shift - 1), j << (self.tile_shift - 1), csize, cmv, None)?;
                        self.pic = dst;
                    }
                }
                self.mvi_update_row();
            }
            self.extend_edges();
        }
        self.prev = self.pic.clone();
        self.have_prev = true;
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = 0; // YUV420P
        for pi in 0..3 {
            frame.buf[pi] = Some(AVBuffer::from_bytes(&self.pic[pi]));
            frame.linesize[pi] = self.plane_dims(pi).0 as i32;
        }
        Ok(Some(frame))
    }
}

impl Decoder for ClearVideoDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let tile_size = if par.extradata.len() == 110 {
            u32::from_le_bytes(par.extradata[94..98].try_into().unwrap()) as i32
        } else if par.extradata.len() == 150 {
            u32::from_be_bytes(par.extradata[134..138].try_into().unwrap()) as i32
        } else if par.extradata.is_empty() {
            16
        } else {
            return Err(AVERROR_INVALIDDATA);
        };
        if tile_size <= 0 || (tile_size & (tile_size - 1)) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.tile_size = tile_size;
        self.tile_shift = tile_size.trailing_zeros() as i32;
        if self.tile_shift < 1 || self.tile_shift > 30 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.codec_tag = par.codec_tag;
        let ts = 1 << self.tile_shift;
        self.coded_w = (par.width + ts - 1) / ts * ts;
        self.coded_h = (par.height + ts - 1) / ts * ts;
        self.mb_width = (par.width + 15) / 16;
        self.mb_height = (par.height + 15) / 16;
        self.pmb_width = (par.width + tile_size - 1) >> self.tile_shift;
        self.pmb_height = (par.height + tile_size - 1) >> self.tile_shift;
        let _ = static_vlcs();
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
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if let Some(f) = self.decode(pkt.data())? {
                    self.queue.push_back(f);
                }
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
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_CLEARVIDEO
    }
    fn name(&self) -> &'static str {
        "clearvideo"
    }
}
