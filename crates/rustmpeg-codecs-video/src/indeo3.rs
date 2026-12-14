//! Intel Indeo 3 decoder - port of libavcodec/indeo3.c (release/9.1).

use crate::indeo3_tables::{VqEntry, VQ_TAB};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_INDEO3;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn le16(b: &[u8], o: usize) -> usize { (b[o] as usize) | ((b[o + 1] as usize) << 8) }
fn le32(b: &[u8], o: usize) -> u32 { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) }

fn build_requant_tab() -> [[u8; 128]; 8] {
    let offsets = [1i32, 1, 2, -3, -3, 3, 4, 4];
    let deltas = [0i32, 1, 0, 4, 4, 1, 0, 1];
    let mut tab = [[0u8; 128]; 8];
    for i in 0..8 {
        let step = (i + 2) as i32;
        for j in 0..128 {
            tab[i][j] = (((j as i32 + offsets[i]) / step) * step + deltas[i]) as u8;
        }
    }
    tab[0][127] = 126; tab[1][119] = 118; tab[1][120] = 118;
    tab[2][126] = 124; tab[2][127] = 124;
    tab[6][124] = 120; tab[6][125] = 120; tab[6][126] = 120; tab[6][127] = 120;
    tab[1][7] = 10; tab[4][8] = 10;
    tab
}

#[derive(Clone, Copy)]
struct Cell {
    xpos: i32, ypos: i32, width: i32, height: i32,
    tree: u8, mv: Option<usize>,
}

#[derive(Clone)]
struct Plane { pitch: usize, width: usize, height: usize, bufs: [Vec<u8>; 2] }

fn align_up(v: usize, a: usize) -> usize { (v + a - 1) / a * a }

pub struct Indeo3Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32, height: i32,
    planes: [Plane; 3],
    buf_sel: usize,
    requant: [[u8; 128]; 8],
    cb_offset: u8,
    alt_quant: Vec<u8>,
}

impl Default for Indeo3Decoder {
    fn default() -> Self {
        let empty = || Plane { pitch: 16, width: 0, height: 0, bufs: [Vec::new(), Vec::new()] };
        Self {
            queue: VecDeque::new(), flushed: false, opened: false,
            width: 0, height: 0,
            planes: [empty(), empty(), empty()],
            buf_sel: 0,
            requant: build_requant_tab(),
            cb_offset: 0, alt_quant: Vec::new(),
        }
    }
}

impl Indeo3Decoder {
    #[must_use]
    pub fn new() -> Self { Self::default() }

    fn alloc_buffers(&mut self, lw: usize, lh: usize) -> Result<(), i32> {
        let lw = align_up(lw, 2);
        let lh = align_up(lh, 2);
        if lw < 16 || lw > 640 || lh < 16 || lh > 480 || lw & 1 != 0 || lh & 1 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = lw as i32;
        self.height = lh as i32;
        let cw = align_up(lw >> 2, 4);
        let ch = align_up(lh >> 2, 4);
        let lp = align_up(lw, 16);
        let cp = align_up(cw, 16);
        for p in 0..3 {
            let (bw, bh, pitch) = if p == 0 { (lw, lh, lp) } else { (cw, ch, cp) };
            let size = pitch * (bh + 1);
            let mut bufs: [Vec<u8>; 2] = [vec![0u8; size], vec![0u8; size]];
            for b in bufs.iter_mut() {
                let (first, rest) = b.split_at_mut(pitch);
                first.fill(0x40);
                rest.fill(0);
            }
            self.planes[p] = Plane { pitch, width: bw, height: bh, bufs };
        }
        Ok(())
    }

    fn copy_cell(&mut self, pi: usize, cell: &Cell, mc: &[i8]) -> Result<(), i32> {
        let (mv_y, mv_x) = match cell.mv {
            Some(idx) => (mc[idx] as i32, mc[idx + 1] as i32),
            None => (0, 0),
        };
        let plane = &self.planes[pi];
        let pitch = plane.pitch as i64;
        let dst_off = ((cell.ypos << 2) as i64) * pitch + (cell.xpos << 2) as i64 + pitch as i64;
        if (cell.ypos << 2) + mv_y < -1
            || (cell.xpos << 2) + mv_x < 0
            || (((cell.ypos + cell.height) << 2) as i64) + mv_y as i64 > plane.height as i64
            || (((cell.xpos + cell.width) << 2) as i64) + mv_x as i64 > plane.width as i64
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let src_off = dst_off + mv_y as i64 * pitch + mv_x as i64;
        let h = (cell.height << 2) as usize;
        let wbytes = (cell.width << 2) as usize;
        let src = self.planes[pi].bufs[self.buf_sel ^ 1].clone();
        let dst = &mut self.planes[pi].bufs[self.buf_sel];
        let pitch = self.planes[pi].pitch;
        for r in 0..h {
            let s = src_off as usize + r * pitch;
            let d = dst_off as usize + r * pitch;
            dst[d..d + wbytes].copy_from_slice(&src[s..s + wbytes]);
        }
        Ok(())
    }
}

fn avg_bytes(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for i in 0..dst.len() {
        dst[i] = (((a[i] as u16 + b[i] as u16) >> 1) & 0x7F) as u8;
    }
}
fn replicate64_into(dst: &mut [u8], a: &[u8]) {
    dst[0] = a[0]; dst[1] = a[0]; dst[2] = a[2]; dst[3] = a[2];
    dst[4] = a[4]; dst[5] = a[4]; dst[6] = a[6]; dst[7] = a[6];
}
fn replicate32_into(dst: &mut [u8], a: &[u8]) {
    dst[0] = a[0]; dst[1] = a[0]; dst[2] = a[2]; dst[3] = a[2];
}

// decode_cell_data: block_off/ref_off are absolute offsets into plane bufs (incl. prediction line pitch).
#[allow(clippy::too_many_arguments)]
impl Indeo3Decoder {
    fn decode_cell_data(
        &mut self,
        pi: usize,
        cell: &Cell,
        block_off: usize,
        ref_off: i64,
        ref_buf: usize,
        mode: i32,
        delta: [&'static VqEntry; 2],
        swap_quads: [bool; 2],
        data: &[u8],
        dpos: &mut usize,
    ) -> Result<(), i32> {
        let pitch = self.planes[pi].pitch as i64;
        let v_zoom: i32 = if (3..=4).contains(&mode) { 1 } else if mode == 10 && cell.mv.is_none() { 1 } else if mode == 11 { 1 } else { 0 };
        let h_zoom: i32 = if mode == 10 && cell.mv.is_none() { 1 } else { 0 };
        if cell.height & v_zoom != 0 || cell.width & h_zoom != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let blk_row_offset = (pitch << (2 + v_zoom)) - ((cell.width << 2) as i64);
        let line_offset = if v_zoom != 0 { pitch } else { 0 };
        let mut rle_blocks: i32 = 0;
        let mut skip_flag: i32 = 0;
        let mut is_first_row = true;
        let mut blockp = block_off as i64;
        let mut refp_base = ref_off;
        let mut y = 0i32;
        while y < cell.height {
            let mut x = 0i32;
            while x < cell.width {
                let mut dstp = blockp;
                let mut refp = refp_base;
                if rle_blocks > 0 {
                    if mode <= 4 {
                        if cell.mv.is_some() || skip_flag == 0 {
                            self.copy4_lines(pi, dstp as usize, ref_buf, refp as usize, (4 << v_zoom) as usize);
                        }
                    } else if mode == 10 && cell.mv.is_none() {
                        self.rle8_copy(pi, dstp as usize, refp as usize, is_first_row);
                    }
                    rle_blocks -= 1;
                } else {
                    let mut line = 0i32;
                    while line < 4 {
                        let mut num_lines: i32 = 1;
                        let is_top = is_first_row && line == 0;
                        let dtab: &'static VqEntry = if mode <= 4 { delta[(line & 1) as usize] } else { delta[1] };
                        if *dpos >= data.len() {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let code = data[*dpos];
                        *dpos += 1;
                        if (code as usize) < 248 {
                            let (dyad1, dyad2): (usize, usize);
                            if (code as usize) < dtab.num_dyads {
                                if *dpos >= data.len() {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                dyad1 = data[*dpos] as usize;
                                *dpos += 1;
                                dyad2 = code as usize;
                                if dyad1 >= dtab.num_dyads || dyad1 >= 248 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                            } else {
                                let c = code as usize - dtab.num_dyads;
                                let (mut d1, mut d2) = (c / dtab.quad_exp, c % dtab.quad_exp);
                                if swap_quads[(line & 1) as usize] {
                                    std::mem::swap(&mut d1, &mut d2);
                                }
                                dyad1 = d1;
                                dyad2 = d2;
                            }
                            if mode <= 4 {
                                self.apply_delta4(pi, dstp as usize, refp as usize, ref_buf, line_offset, dtab, dyad1, dyad2, mode, is_top, cell);
                            } else if mode == 10 && cell.mv.is_none() {
                                self.apply_delta8(pi, dstp as usize, refp as usize, dtab, dyad1, dyad2, is_top, cell);
                            } else {
                                self.apply_delta_inter(pi, dstp as usize, dtab, dyad1, dyad2, mode);
                            }
                        } else {
                            match code {
                                252 => {
                                    skip_flag = 0;
                                    rle_blocks = 1;
                                    num_lines = 257 - 253 - line;
                                    if num_lines <= 0 { return Err(AVERROR_INVALIDDATA); }
                                    if mode <= 4 {
                                        self.copy4_lines(pi, dstp as usize, ref_buf, refp as usize, (num_lines << v_zoom) as usize);
                                    } else if mode == 10 && cell.mv.is_none() {
                                        self.rle_m10_copy(pi, dstp as usize, refp as usize, num_lines as usize, is_top);
                                    }
                                }
                                255 | 254 | 253 => {
                                    num_lines = 257 - code as i32 - line;
                                    if num_lines <= 0 { return Err(AVERROR_INVALIDDATA); }
                                    if mode <= 4 {
                                        self.copy4_lines(pi, dstp as usize, ref_buf, refp as usize, (num_lines << v_zoom) as usize);
                                    } else if mode == 10 && cell.mv.is_none() {
                                        self.rle_m10_copy(pi, dstp as usize, refp as usize, num_lines as usize, is_top);
                                    }
                                }
                                251 => {
                                    if *dpos >= data.len() { return Err(AVERROR_INVALIDDATA); }
                                    let c = data[*dpos];
                                    *dpos += 1;
                                    rle_blocks = (c & 0x1F) as i32 - 1;
                                    if c >= 64 || rle_blocks < 0 { return Err(AVERROR_INVALIDDATA); }
                                    skip_flag = (c & 0x20) as i32;
                                    num_lines = 4 - line;
                                    if mode >= 10 || cell.mv.is_some() || skip_flag == 0 {
                                        if mode <= 4 {
                                            self.copy4_lines(pi, dstp as usize, ref_buf, refp as usize, (num_lines << v_zoom) as usize);
                                        } else if mode == 10 && cell.mv.is_none() {
                                            self.rle_m10_copy(pi, dstp as usize, refp as usize, num_lines as usize, is_top);
                                        }
                                    }
                                }
                                249 => {
                                    skip_flag = 1;
                                    rle_blocks = 1;
                                    if line != 0 { return Err(AVERROR_INVALIDDATA); }
                                    num_lines = 4;
                                    if cell.mv.is_some() {
                                        if mode <= 4 {
                                            self.copy4_lines(pi, dstp as usize, ref_buf, refp as usize, 4);
                                        } else if mode == 10 && cell.mv.is_none() {
                                            self.rle_m10_copy(pi, dstp as usize, refp as usize, 4, is_top);
                                        }
                                    }
                                }
                                250 => {
                                    if line != 0 { return Err(AVERROR_INVALIDDATA); }
                                    num_lines = 4;
                                    if cell.mv.is_some() {
                                        if mode <= 4 {
                                            self.copy4_lines(pi, dstp as usize, ref_buf, refp as usize, 4);
                                        } else if mode == 10 && cell.mv.is_none() {
                                            self.rle_m10_copy(pi, dstp as usize, refp as usize, 4, is_top);
                                        }
                                    }
                                }
                                _ => return Err(AVERROR_INVALIDDATA),
                            }
                        }
                        line += num_lines;
                        refp += pitch * ((num_lines << v_zoom) as i64);
                        dstp += pitch * ((num_lines << v_zoom) as i64);
                    }
                }
                blockp += 4 << h_zoom;
                refp_base += 4 << h_zoom;
                x += 1 + h_zoom;
            }
            refp_base += blk_row_offset;
            blockp += blk_row_offset;
            is_first_row = false;
            y += 1 + v_zoom;
        }
        Ok(())
    }

    fn copy4_lines(&mut self, pi: usize, dst: usize, ref_buf: usize, refoff: usize, nrows: usize) {
        let pitch = self.planes[pi].pitch;
        let sel = self.buf_sel;
        if ref_buf == sel {
            for r in 0..nrows {
                let tmp: [u8; 4] = self.planes[pi].bufs[sel][refoff + r * pitch..refoff + r * pitch + 4].try_into().unwrap();
                self.planes[pi].bufs[sel][dst + r * pitch..dst + r * pitch + 4].copy_from_slice(&tmp);
            }
        } else {
            let src = self.planes[pi].bufs[ref_buf].clone();
            for r in 0..nrows {
                self.planes[pi].bufs[sel][dst + r * pitch..dst + r * pitch + 4]
                    .copy_from_slice(&src[refoff + r * pitch..refoff + r * pitch + 4]);
            }
        }
    }

    fn rle8_copy(&mut self, pi: usize, dst: usize, refoff: usize, is_first: bool) {
        let pitch = self.planes[pi].pitch;
        let sel = self.buf_sel;
        let srcrow: [u8; 8] = self.planes[pi].bufs[sel][refoff..refoff + 8].try_into().unwrap();
        if is_first {
            let mut pix = [0u8; 8];
            replicate64_into(&mut pix, &srcrow);
            for r in 1..8 {
                self.planes[pi].bufs[sel][dst + r * pitch..dst + r * pitch + 8].copy_from_slice(&pix);
            }
            let below: Vec<u8> = self.planes[pi].bufs[sel][dst + pitch..dst + pitch + 8].to_vec();
            let mut out = [0u8; 8];
            avg_bytes(&mut out, &srcrow, &below);
            self.planes[pi].bufs[sel][dst..dst + 8].copy_from_slice(&out);
        } else {
            for r in 0..8 {
                self.planes[pi].bufs[sel][dst + r * pitch..dst + r * pitch + 8].copy_from_slice(&srcrow);
            }
        }
    }

    fn rle_m10_copy(&mut self, pi: usize, dst: usize, refoff: usize, num_lines: usize, is_top: bool) {
        let pitch = self.planes[pi].pitch;
        let sel = self.buf_sel;
        let srcrow: [u8; 8] = self.planes[pi].bufs[sel][refoff..refoff + 8].try_into().unwrap();
        if is_top {
            let mut pix = [0u8; 8];
            replicate64_into(&mut pix, &srcrow);
            for r in 1..(num_lines * 2) {
                self.planes[pi].bufs[sel][dst + r * pitch..dst + r * pitch + 8].copy_from_slice(&pix);
            }
            let below: Vec<u8> = self.planes[pi].bufs[sel][dst + pitch..dst + pitch + 8].to_vec();
            let mut out = [0u8; 8];
            avg_bytes(&mut out, &srcrow, &below);
            self.planes[pi].bufs[sel][dst..dst + 8].copy_from_slice(&out);
        } else {
            for r in 0..num_lines * 2 {
                self.planes[pi].bufs[sel][dst + r * pitch..dst + r * pitch + 8].copy_from_slice(&srcrow);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_delta4(&mut self, pi: usize, dst: usize, refoff: usize, ref_buf: usize, line_offset: i64, dtab: &'static VqEntry, dyad1: usize, dyad2: usize, mode: i32, is_top: bool, cell: &Cell) {
        let pitch = self.planes[pi].pitch;
        let sel = self.buf_sel;
        let d1 = dtab.deltas[dyad1] as u32;
        let d2 = dtab.deltas[dyad2] as u32;
        let lo = line_offset as usize;
        let r0: [u8; 2] = self.planes[pi].bufs[ref_buf][refoff..refoff + 2].try_into().unwrap();
        let r1: [u8; 2] = self.planes[pi].bufs[ref_buf][refoff + 2..refoff + 4].try_into().unwrap();
        let v0 = (((u16::from_le_bytes(r0) as u32).wrapping_add(d1)) & 0x7F7F) as u16;
        let v1 = (((u16::from_le_bytes(r1) as u32).wrapping_add(d2)) & 0x7F7F) as u16;
        self.planes[pi].bufs[sel][dst + lo..dst + lo + 2].copy_from_slice(&v0.to_le_bytes());
        self.planes[pi].bufs[sel][dst + lo + 2..dst + lo + 4].copy_from_slice(&v1.to_le_bytes());
        if mode >= 3 {
            if is_top && cell.ypos == 0 {
                let below: Vec<u8> = self.planes[pi].bufs[sel][dst + pitch..dst + pitch + 4].to_vec();
                self.planes[pi].bufs[sel][dst..dst + 4].copy_from_slice(&below);
            } else {
                let refrow: Vec<u8> = self.planes[pi].bufs[ref_buf][refoff..refoff + 4].to_vec();
                let below: Vec<u8> = self.planes[pi].bufs[sel][dst + pitch..dst + pitch + 4].to_vec();
                let mut out = [0u8; 4];
                avg_bytes(&mut out, &refrow, &below);
                self.planes[pi].bufs[sel][dst..dst + 4].copy_from_slice(&out);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_delta8(&mut self, pi: usize, dst: usize, refoff: usize, dtab: &'static VqEntry, dyad1: usize, dyad2: usize, is_top: bool, cell: &Cell) {
        let pitch = self.planes[pi].pitch;
        let sel = self.buf_sel;
        let d1 = dtab.deltas_m10[dyad1] as u32;
        let d2 = dtab.deltas_m10[dyad2] as u32;
        let snap = self.planes[pi].bufs[sel].clone();
        let get32 = |o: usize, top: bool| -> [u8; 4] {
            let mut t = [0u8; 4];
            if top {
                replicate32_into(&mut t, &snap[o..o + 4]);
            } else {
                t.copy_from_slice(&snap[o..o + 4]);
            }
            t
        };
        let a = get32(refoff, is_top);
        let b = get32(refoff + 4, is_top);
        let va = ((u32::from_le_bytes(a)).wrapping_add(d1) & 0x7F7F_7F7F).to_le_bytes();
        let vb = ((u32::from_le_bytes(b)).wrapping_add(d2) & 0x7F7F_7F7F).to_le_bytes();
        self.planes[pi].bufs[sel][dst + pitch..dst + pitch + 4].copy_from_slice(&va);
        self.planes[pi].bufs[sel][dst + pitch + 4..dst + pitch + 8].copy_from_slice(&vb);
        if is_top && cell.ypos == 0 {
            let below: Vec<u8> = self.planes[pi].bufs[sel][dst + pitch..dst + pitch + 8].to_vec();
            self.planes[pi].bufs[sel][dst..dst + 8].copy_from_slice(&below);
        } else {
            let refrow: Vec<u8> = snap[refoff..refoff + 8].to_vec();
            let below: Vec<u8> = self.planes[pi].bufs[sel][dst + pitch..dst + pitch + 8].to_vec();
            let mut out = [0u8; 8];
            avg_bytes(&mut out, &refrow, &below);
            self.planes[pi].bufs[sel][dst..dst + 8].copy_from_slice(&out);
        }
    }

    fn apply_delta_inter(&mut self, pi: usize, dst: usize, dtab: &'static VqEntry, dyad1: usize, dyad2: usize, mode: i32) {
        let pitch = self.planes[pi].pitch;
        let sel = self.buf_sel;
        if mode == 10 {
            let d1 = dtab.deltas_m10[dyad1] as u32;
            let d2 = dtab.deltas_m10[dyad2] as u32;
            for row in [0usize, pitch] {
                let cur: [u8; 4] = self.planes[pi].bufs[sel][dst + row..dst + row + 4].try_into().unwrap();
                let v = ((u32::from_le_bytes(cur)).wrapping_add(d1) & 0x7F7F_7F7F).to_le_bytes();
                self.planes[pi].bufs[sel][dst + row..dst + row + 4].copy_from_slice(&v);
                let cur: [u8; 4] = self.planes[pi].bufs[sel][dst + row + 4..dst + row + 8].try_into().unwrap();
                let v = ((u32::from_le_bytes(cur)).wrapping_add(d2) & 0x7F7F_7F7F).to_le_bytes();
                self.planes[pi].bufs[sel][dst + row + 4..dst + row + 8].copy_from_slice(&v);
            }
        } else {
            let d1 = dtab.deltas[dyad1] as u32;
            let d2 = dtab.deltas[dyad2] as u32;
            for row in [0usize, pitch] {
                let cur: [u8; 2] = self.planes[pi].bufs[sel][dst + row..dst + row + 2].try_into().unwrap();
                let v = (((u16::from_le_bytes(cur) as u32).wrapping_add(d1)) & 0x7F7F) as u16;
                self.planes[pi].bufs[sel][dst + row..dst + row + 2].copy_from_slice(&v.to_le_bytes());
                let cur: [u8; 2] = self.planes[pi].bufs[sel][dst + row + 2..dst + row + 4].try_into().unwrap();
                let v = (((u16::from_le_bytes(cur) as u32).wrapping_add(d2)) & 0x7F7F) as u16;
                self.planes[pi].bufs[sel][dst + row + 2..dst + row + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
}

// ---- decode_cell + bintree + frame headers ----
use rustmpeg_bitstream::reader::GetBitContext as Gbc2;

pub struct PlaneState<'a> {
    gb: Gbc2<'a>,
    need_resync: bool,
    skip_bits: i32,
    next_cell_data: usize,
    mc: Vec<i8>,
    num_vectors: usize,
    data: &'a [u8],
    last_byte: usize,
}

impl Indeo3Decoder {
    fn decode_cell(
        &mut self,
        pi: usize,
        cell: &Cell,
        data: &[u8],
        dpos: &mut usize,
        mc: &[i8],
    ) -> Result<(), i32> {
        if *dpos >= data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let code = data[*dpos];
        *dpos += 1;
        let mode = (code >> 4) as i32;
        let mut vq_index = (code & 0xF) as i32;
        let pitch = self.planes[pi].pitch as i64;
        let offset = ((cell.ypos << 2) as i64) * pitch + (cell.xpos << 2) as i64 + pitch;
        let block_off = offset as usize;
        let (ref_off, ref_buf): (i64, usize);
        if cell.mv.is_none() {
            ref_off = block_off as i64 - pitch;
            ref_buf = self.buf_sel;
        } else if mode >= 10 {
            self.copy_cell(pi, cell, mc)?;
            ref_off = block_off as i64;
            ref_buf = self.buf_sel;
        } else {
            let idx = cell.mv.unwrap();
            let (mv_y, mv_x) = (mc[idx] as i32, mc[idx + 1] as i32);
            let plane = &self.planes[pi];
            if (cell.ypos << 2) + mv_y < -1
                || (cell.xpos << 2) + mv_x < 0
                || ((cell.ypos + cell.height) << 2) + mv_y > plane.height as i32
                || ((cell.xpos + cell.width) << 2) + mv_x > plane.width as i32
            {
                return Err(AVERROR_INVALIDDATA);
            }
            ref_off = offset + mv_y as i64 * pitch + mv_x as i64;
            ref_buf = self.buf_sel ^ 1;
        }
        let (prim_indx, second_indx) = if mode == 1 || mode == 4 {
            let c = self.alt_quant.get(vq_index as usize).copied().unwrap_or(0);
            (
                ((c >> 4) as i32) + self.cb_offset as i32,
                ((c & 0xF) as i32) + self.cb_offset as i32,
            )
        } else {
            vq_index += self.cb_offset as i32;
            (vq_index, vq_index)
        };
        if prim_indx >= 24 || second_indx >= 24 || prim_indx < 0 || second_indx < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let delta = [&VQ_TAB[second_indx as usize], &VQ_TAB[prim_indx as usize]];
        let swap_quads = [second_indx >= 16, prim_indx >= 16];
        if vq_index >= 8 && cell.mv.is_some() && mode < 10 || vq_index >= 8 && ref_buf == self.buf_sel {
            let _ = vq_index;
        }
        if vq_index >= 8 {
            // requantize ref row (C: only first cell-width*4 pixels of ref row0... actually ref_block[x] for x<width*4, single row)
            let n = (cell.width << 2) as usize;
            let tab = self.requant[(vq_index & 7) as usize];
            let rb = ref_buf;
            let sel = self.buf_sel;
            let _ = sel;
            let start = ref_off as usize;
            for x in 0..n {
                let v = self.planes[pi].bufs[rb][start + x];
                self.planes[pi].bufs[rb][start + x] = tab[(v & 127) as usize];
            }
        }
        match mode {
            0 | 1 | 3 | 4 => {
                if mode >= 3 && cell.mv.is_some() {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.decode_cell_data(pi, cell, block_off, ref_off, ref_buf, mode, delta, swap_quads, data, dpos)
            }
            10 | 11 => {
                if mode == 11 && cell.mv.is_none() {
                    return Err(AVERROR_INVALIDDATA);
                }
                if mode == 10 && cell.mv.is_none() {
                    self.decode_cell_data(pi, cell, block_off, ref_off, ref_buf, mode, delta, swap_quads, data, dpos)
                } else {
                    self.decode_cell_data(pi, cell, block_off, block_off as i64, self.buf_sel, mode, delta, swap_quads, data, dpos)
                }
            }
            _ => Err(AVERROR_INVALIDDATA),
        }
    }

    fn check_cell(&self, pi: usize, cell: &Cell) -> Result<(), i32> {
        let plane = &self.planes[pi];
        if cell.xpos + cell.width > (plane.width >> 2) as i32
            || cell.ypos + cell.height > (plane.height >> 2) as i32
        {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn decode_plane(&mut self, pi: usize, data: &[u8], strip_width: i32) -> Result<(), i32> {
        if data.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let num_vectors = le32(data, 0) as usize;
        let dsize = data.len();
        if num_vectors > 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        if num_vectors * 2 + 4 > dsize {
            return Err(AVERROR_INVALIDDATA);
        }
        let mc: Vec<i8> = data[4..4 + num_vectors * 2].iter().map(|&b| b as i8).collect();
        let body_off = 4 + num_vectors * 2;
        let gb = Gbc2::init_get_bits(&data[body_off..]);
        let mut st = PlaneState {
            gb,
            need_resync: false,
            skip_bits: 0,
            next_cell_data: 0,
            mc,
            num_vectors,
            data,
            last_byte: dsize,
        };
        // NOTE: next_cell_data in C is an absolute pointer into plane data; byte_pos_of uses gb-relative.
        // We store absolute offsets: fix by initializing after creation below.
        st.next_cell_data = body_off;
        let plane = &self.planes[pi];
        let root = Cell {
            xpos: 0,
            ypos: 0,
            width: (plane.width >> 2) as i32,
            height: (plane.height >> 2) as i32,
            tree: 0,
            mv: None,
        };
        // Adjust: gb buffer starts at body_off; byte_pos_of returns relative; convert:
        // We instead track next_cell_data relative to data start by adding body_off when resyncing.
        // To keep single source of truth, PlaneState.data is full plane data and gb is over body slice;
        // byte_pos_of must add body_off. Handle by storing body_off in next_cell_data base:
        st.next_cell_data = body_off;
        // monkey-patch: wrap gb buffer offset via field abuse is avoided by recomputing in parse calls:
        // parse_bintree uses byte_pos_of(&st.gb) + BODY_OFF_PLACEHOLDER — replaced below with st-relative math.
        self.parse_bintree2(pi, &mut st, root, 2, 20, strip_width, body_off)
    }

    fn parse_bintree2(
        &mut self,
        pi: usize,
        st: &mut PlaneState,
        mut curr: Cell,
        _code0: i32,
        depth: i32,
        strip_width: i32,
        body_off: usize,
    ) -> Result<(), i32> {
        if depth <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        loop {
            if st.need_resync && st.gb.get_bits_count() & 7 == 0 {
                st.gb.skip_bits_long(st.skip_bits);
                st.skip_bits = 0;
                st.need_resync = false;
            }
            if st.gb.bits_left() < 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            let code = st.gb.get_bits(2) as i32;
            match code {
                0 | 1 => {
                    let mut child = curr;
                    if code == 0 {
                        child.height = split_size(curr.height);
                        curr.ypos += child.height;
                        curr.height -= child.height;
                    } else if curr.width > strip_width {
                        child.width = (if curr.width <= (strip_width << 1) { 1 } else { 2 }) * strip_width;
                        curr.xpos += child.width;
                        curr.width -= child.width;
                    } else {
                        child.width = split_size(curr.width);
                        curr.xpos += child.width;
                        curr.width -= child.width;
                    }
                    if curr.width <= 0 || child.width <= 0 || curr.height <= 0 || child.height <= 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.parse_bintree2(pi, st, child, code, depth - 1, strip_width, body_off)?;
                }
                2 => {
                    if curr.tree == 0 {
                        curr.mv = None;
                        curr.tree = 1;
                    } else {
                        if st.need_resync && st.gb.get_bits_count() & 7 == 0 {
                            st.gb.skip_bits_long(st.skip_bits);
                            st.skip_bits = 0;
                            st.need_resync = false;
                        }
                        let c2 = st.gb.get_bits(2) as i32;
                        if c2 >= 2 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        self.check_cell(pi, &curr)?;
                        if curr.mv.is_none() {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let mc = st.mc.clone();
                        self.copy_cell(pi, &curr, &mc)?;
                        return Ok(());
                    }
                }
                3 => {
                    if curr.tree == 0 {
                        if !st.need_resync {
                            st.next_cell_data = body_off + ((st.gb.get_bits_count() + 7) >> 3) as usize;
                        }
                        if st.next_cell_data >= st.last_byte {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let mv_idx = st.data[st.next_cell_data] as usize;
                        st.next_cell_data += 1;
                        if mv_idx >= st.num_vectors {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        curr.mv = Some(mv_idx << 1);
                        curr.tree = 1;
                        st.skip_bits += 8;
                        st.need_resync = true;
                    } else {
                        if !st.need_resync {
                            st.next_cell_data = body_off + ((st.gb.get_bits_count() + 7) >> 3) as usize;
                        }
                        self.check_cell(pi, &curr)?;
                        let start = st.next_cell_data;
                        let mut dpos = start;
                        let mc = st.mc.clone();
                        self.decode_cell(pi, &curr, st.data, &mut dpos, &mc)?;
                        let used = dpos - start;
                        st.skip_bits += (used as i32) << 3;
                        st.need_resync = true;
                        st.next_cell_data = dpos;
                        return Ok(());
                    }
                }
                _ => unreachable!(),
            }
        }
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        let frame_num = le32(data, 0);
        let word2 = le32(data, 4);
        let check_sum = le32(data, 8);
        let data_size0 = le32(data, 12);
        const FRMH: u32 = 0x464D5248; // MKBETAG('F','R','M','H')
        if (frame_num ^ word2 ^ data_size0 ^ FRMH) != check_sum {
            return Err(AVERROR_INVALIDDATA);
        }
        let bs_hdr_off = 16usize;
        let bs = &data[bs_hdr_off..];
        if bs.len() < 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if le16(bs, 0) != 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let flags = le16(bs, 2);
        let mut data_size = ((le32(bs, 4) + 7) >> 3) as usize;
        self.cb_offset = bs[8];
        if data_size == 16 {
            return Ok(None);
        }
        data_size = data_size.min(data.len() - 16);
        let height = le16(bs, 12) as i32;
        let width = le16(bs, 14) as i32;
        if width != self.width || height != self.height {
            if width < 16 || width > 640 || height < 16 || height > 480 || width & 3 != 0 || height & 3 != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.alloc_buffers(width as usize, height as usize)?;
        }
        let y_off = le32(bs, 16) as usize;
        let v_off = le32(bs, 20) as usize;
        let u_off = le32(bs, 24) as usize;
        // alt_quant follows header at bs+32.. (gb.buffer after skips: 2+2+4+1+3+2+2+4+4+4+4 = 32)
        self.alt_quant = bs[32..].to_vec();
        let starts = [y_off, v_off, u_off];
        let mut ends = [data_size; 3];
        for j in 0..3 {
            for i in 0..3 {
                if starts[i] < ends[j] && starts[i] > starts[j] {
                    ends[j] = starts[i];
                }
            }
        }
        let sizes = [ends[0] - starts[0], ends[2] - starts[2], ends[1] - starts[1]];
        let min_off = y_off.min(v_off).min(u_off);
        let max_off = y_off.max(v_off).max(u_off);
        if max_off >= data_size.saturating_sub(16)
            || min_off < 48
            || sizes.iter().any(|&s| s == 0)
        {
            return Err(AVERROR_INVALIDDATA);
        }
        if flags & 2 != 0 {
            return Err(-mktag(b'P', b'A', b'W', b'E'));
        }
        if flags & (1 << 4) != 0 || flags & (1 << 5) != 0 {
            return Err(-mktag(b'P', b'A', b'W', b'E'));
        }
        self.buf_sel = ((flags >> 9) & 1) as usize;
        let ydata = &data[bs_hdr_off + y_off..bs_hdr_off + y_off + sizes[0]];
        let udata = &data[bs_hdr_off + u_off..bs_hdr_off + u_off + sizes[1]];
        let vdata = &data[bs_hdr_off + v_off..bs_hdr_off + v_off + sizes[2]];
        self.decode_plane(0, ydata, 40)?;
        self.decode_plane(1, udata, 10)?;
        self.decode_plane(2, vdata, 10)?;
        let w = self.width as usize;
        let h = self.height as usize;
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = 6; // YUV410P
        for pi in 0..3 {
            let plane = &self.planes[pi];
            let pw = plane.width;
            let ph = if pi == 0 { h.min(plane.height) } else { ((h + 3) >> 2).min(plane.height) };
            let mut out = vec![0u8; pw * ph];
            let pitch = plane.pitch;
            let src = &plane.bufs[self.buf_sel][pitch..];
            for yy in 0..ph {
                let srow = &src[yy * pitch..yy * pitch + pw];
                for (i, &v) in srow.iter().enumerate() {
                    out[yy * pw + i] = v.wrapping_shl(1);
                }
            }
            frame.buf[pi] = Some(AVBuffer::from_bytes(&out));
            frame.linesize[pi] = pw as i32;
        }
        let _ = w;
        Ok(Some(frame))
    }
}

fn split_size(size: i32) -> i32 {
    if size > 2 {
        (((size + 2) >> 2) << 1)
    } else {
        1
    }
}

fn byte_pos_of(gb: &Gbc2) -> usize {
    ((gb.get_bits_count() + 7) >> 3) as usize
}

impl Decoder for Indeo3Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.alloc_buffers(par.width as usize, par.height as usize)?;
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
                if let Some(f) = self.decode_frame_inner(pkt.data())? {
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
        AV_CODEC_ID_INDEO3
    }
    fn name(&self) -> &'static str {
        "indeo3"
    }
}
