//! Lagarith lossless decoder — port of `libavcodec/lagarith.c` +
//! `lagarithrac.c/h` (release/9.1). Range-coder planes decode
//! sequentially (upstream threads frames, identical output).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_LAGARITH;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

const LAG_BITS: [u8; 53] = [
    7, 7, 2, 7, 3, 4, 5, 6, 7, 7, 7,
    7, 7, 6, 7, 4, 5, 7, 7, 7, 7, 5,
    6, 7, 7, 7, 7, 7, 7, 6, 7, 7, 7,
    7, 7, 6, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7,
];
const LAG_CODES: [u32; 53] = [
    0x01, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x04, 0x05,
    0x08, 0x09, 0x0A, 0x0B, 0x0B, 0x0B, 0x0B, 0x10, 0x11, 0x12,
    0x13, 0x13, 0x13, 0x14, 0x15, 0x20, 0x21, 0x22, 0x23, 0x23,
    0x24, 0x25, 0x28, 0x29, 0x2A, 0x2B, 0x2B, 0x40, 0x41, 0x42,
    0x43, 0x44, 0x45, 0x48, 0x49, 0x4A, 0x4B, 0x50, 0x51, 0x52,
    0x53, 0x54, 0x55,
];
const LAG_SYMS: [i32; 53] = [
    20, 12, 0, 12, 1, 2, 4, 7, 7, 28,
    4, 25, 17, 10, 17, 3, 6, 2, 23, 15,
    15, 5, 9, 10, 31, 1, 22, 14, 14, 8,
    9, 30, 6, 27, 19, 11, 19, 0, 21, 13,
    13, 8, 29, 5, 26, 18, 18, 3, 24, 16,
    16, 11, 32,
];

fn lag_tab() -> &'static VlcTable {
    static T: OnceLock<VlcTable> = OnceLock::new();
    T.get_or_init(|| VlcTable::init_sparse(7, &LAG_BITS, &LAG_CODES, Some(&LAG_SYMS)).unwrap())
}

fn softfloat_reciprocal(denom: u32) -> u64 {
    let shift = (31 - (denom - 1).leading_zeros()) + 1;
    let mut ret: u64 = (1u64 << 52) / denom as u64;
    let mut err: u64 = (1u64 << 52) - ret * denom as u64;
    ret <<= shift;
    err <<= shift;
    err += (denom / 2) as u64;
    ret + err / denom as u64
}

fn softfloat_mul(x: u32, mantissa: u64) -> u32 {
    let mut l: u64 = x as u64 * (mantissa & 0xFFFF_FFFF);
    let mut h: u64 = x as u64 * (mantissa >> 32);
    h += l >> 32;
    l &= 0xFFFF_FFFF;
    l += 1u64 << (63 - (h >> 21).leading_zeros());
    h += l >> 32;
    (h >> 20) as u32
}

fn lag_calc_zero_run(x: i8) -> u8 {
    ((x.wrapping_mul(2)) ^ (x >> 7)) as u8
}

fn lag_decode_prob(gb: &mut GetBitContext) -> Result<u32, i32> {
    let bits = lag_tab().get_vlc2(gb, 1);
    if bits < 0 || bits > 31 {
        return Err(AVERROR_INVALIDDATA);
    }
    if bits == 0 {
        return Ok(0);
    }
    let val = gb.get_bits_long(bits);
    Ok(((val | (1u32 << bits)) - 1) as u32)
}

struct Rac {
    low: u32,
    range: u32,
    scale: u32,
    hash_shift: u32,
    stream: Vec<u8>,
    pos: usize,
    overread: i32,
    prob: [u32; 258],
    range_hash: [u8; 1024],
}

impl Rac {
    fn refill(&mut self) {
        while self.range <= 0x800000 {
            self.low <<= 8;
            self.range <<= 8;
            let b0 = self.stream.get(self.pos).copied().unwrap_or(0) as u32;
            let b1 = self.stream.get(self.pos + 1).copied().unwrap_or(0) as u32;
            self.low |= 0xFF & (((b0 << 8) | b1) >> 1);
            if self.pos < self.stream.len() {
                self.pos += 1;
            } else {
                self.overread += 1;
            }
        }
    }
    fn get(&mut self) -> u8 {
        self.refill();
        let range_scaled = self.range >> self.scale;
        let val: i32;
        if self.low < range_scaled.wrapping_mul(self.prob[255]) {
            if self.low < range_scaled.wrapping_mul(self.prob[1]) {
                val = 0;
            } else {
                let low_scaled = self.low / (range_scaled << self.hash_shift);
                let mut v = self.range_hash[low_scaled as usize] as i32;
                while self.low >= range_scaled.wrapping_mul(self.prob[(v + 1) as usize]) {
                    v += 1;
                }
                val = v;
            }
            self.range = range_scaled.wrapping_mul(self.prob[(val + 1) as usize] - self.prob[val as usize]);
        } else {
            val = 255;
            self.range = self.range.wrapping_sub(range_scaled.wrapping_mul(self.prob[255]));
        }
        if self.range == 0 {
            self.range = 0x80;
        }
        self.low = self.low.wrapping_sub(range_scaled.wrapping_mul(self.prob[val as usize]));
        val as u8
    }
}

fn lag_read_prob_header(gb: &mut GetBitContext) -> Result<([u32; 258], u32), i32> {
    let mut prob = [0u32; 258];
    prob[257] = u32::MAX;
    let mut cumul_prob: u32 = 0;
    let mut scaled_cumul_prob: u32 = 0;
    let mut nnz = 0i32;
    let mut i = 1usize;
    while i < 257 {
        prob[i] = lag_decode_prob(gb)?;
        if cumul_prob as u64 + prob[i] as u64 > u32::MAX as u64 {
            return Err(AVERROR_INVALIDDATA);
        }
        cumul_prob = cumul_prob.wrapping_add(prob[i]);
        if prob[i] == 0 {
            let p = lag_decode_prob(gb)? as usize;
            let run = p.min(256 - i);
            for _ in 0..run {
                i += 1;
                if i <= 256 {
                    prob[i] = 0;
                }
            }
            i += 1;
        } else {
            nnz += 1;
            i += 1;
        }
    }
    if cumul_prob == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    if nnz == 1 && (gb.show_bits(32) & 0xFFFFFF) != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut scale_factor = 31 - cumul_prob.leading_zeros();
    if cumul_prob & (cumul_prob - 1) != 0 {
        let mul = softfloat_reciprocal(cumul_prob);
        let mut ii = 1usize;
        while ii <= 128 {
            prob[ii] = softfloat_mul(prob[ii], mul);
            scaled_cumul_prob = scaled_cumul_prob.wrapping_add(prob[ii]);
            ii += 1;
        }
        while ii < 257 {
            prob[ii] = softfloat_mul(prob[ii], mul);
            scaled_cumul_prob = scaled_cumul_prob.wrapping_add(prob[ii]);
            ii += 1;
        }
        if scaled_cumul_prob <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        scale_factor += 1;
        if scale_factor >= 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let cumulative_target = 1u32 << scale_factor;
        if scaled_cumul_prob > cumulative_target {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut rem = cumulative_target - scaled_cumul_prob;
        let mut idx = 1usize;
        while rem > 0 {
            if prob[idx] != 0 {
                prob[idx] += 1;
                rem -= 1;
            }
            idx = (idx & 0x7F) + 1;
        }
    }
    if scale_factor > 23 {
        return Err(AVERROR_INVALIDDATA);
    }
    for i in 1..257 {
        prob[i] = prob[i].wrapping_add(prob[i - 1]);
    }
    Ok((prob, scale_factor))
}

fn rac_init(gb: &mut GetBitContext, prob: [u32; 258], scale: u32) -> Rac {
    gb.align_get_bits();
    let start = (gb.get_bits_count() / 8) as usize;
    let buf = gb.buffer();
    let stream: Vec<u8> = if start < buf.len() { buf[start..].to_vec() } else { Vec::new() };
    let first = stream.first().copied().unwrap_or(0) as u32;
    let hash_shift = scale.max(10) - 10;
    let mut range_hash = [0u8; 1024];
    let (mut i, mut j) = (0usize, 0usize);
    while i < 1024 {
        let r = (i as u32) << hash_shift;
        while prob[j + 1] <= r {
            j += 1;
        }
        range_hash[i] = j.min(255) as u8;
        i += 1;
    }
    Rac {
        low: first >> 1,
        range: 0x80,
        scale,
        hash_shift,
        stream,
        pos: 0,
        overread: 0,
        prob,
        range_hash,
    }
}

fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let t = a.min(b).max(c.min(a.max(b)));
    t
}

// Predictors operate on a packed plane with row stride `stride` samples.
// plane is row-major width*height (packed), matching C with packed linesize.

fn add_left_pred_row(plane: &mut [u8], y: usize, w: usize, init: i32) -> i32 {
    let mut acc = init;
    for x in 0..w {
        acc = acc.wrapping_add(plane[y * w + x] as i32);
        plane[y * w + x] = acc as u8;
    }
    acc
}

fn lag_pred_plane(plane: &mut [u8], w: usize, h: usize, is_yuv420p: bool) {
    for line in 0..h {
        if line == 0 {
            add_left_pred_row(plane, 0, w, 0);
        } else {
            let base = line * w;
            let mut l: i32 = plane[base - 1] as i32;
            let mut tl: i32 = if line == 1 {
                if is_yuv420p {
                    plane[base - w] as i32
                } else {
                    l
                }
            } else {
                plane[base - 2 * w - 1] as i32
            };
            for x in 0..w {
                let above = plane[base - w + x] as i32;
                let v = mid_pred(l, above, l + above - tl).wrapping_add(plane[base + x] as i32);
                let v8 = v as u8 as i32;
                plane[base + x] = v8 as u8;
                l = v8;
                tl = above;
            }
        }
    }
}

fn lag_pred_plane_yuy2(plane: &mut [u8], w: usize, h: usize, is_luma: bool, is_yuv422p: bool) {
    let _ = is_yuv422p;
    for line in 0..h {
        let base = line * w;
        if line == 0 {
            let first = plane[base] as i32;
            if is_luma {
                plane[base] = 0;
            }
            add_left_pred_row(plane, line, w, 0);
            if is_luma {
                plane[base] = first as u8;
            }
        } else if line == 1 {
            let head = if is_luma { 4 } else { 2 };
            let mut l: i32 = plane[base - 1] as i32;
            let mut tl: i32 = plane[head as usize - w - 1] as i32;
            for i in 0..head.min(w) {
                l += plane[base + i] as i32;
                plane[base + i] = l as u8;
            }
            for x in head..w {
                let above = plane[base - w + x] as i32;
                l = mid_pred(l & 0xFF, above, (l + above - tl) & 0xFF).wrapping_add(plane[base + x] as i32);
                tl = above;
                plane[base + x] = l as u8;
            }
        } else {
            let mut l: i32 = plane[base - 1] as i32;
            let mut tl: i32 = plane[base - 2 * w - 1] as i32;
            for x in 0..w {
                let above = plane[base - w + x] as i32;
                let v = mid_pred(l, above, l + above - tl).wrapping_add(plane[base + x] as i32);
                plane[base + x] = v as u8;
                l = v as u8 as i32;
                tl = above;
            }
        }
    }
}

pub struct LagCtx {
    zeros: i32,
    zeros_rem: u8,
}

fn lag_decode_line(
    ctx: &mut LagCtx,
    rac: &mut Rac,
    dst: &mut [u8],
    esc_count: i32,
) -> usize {
    let width = dst.len();
    let mut i = 0usize;
    let mut ret = 0usize;
    let esc = if esc_count == 0 { -1 } else { esc_count };
    loop {
        if ctx.zeros_rem > 0 {
            let count = (ctx.zeros_rem as usize).min(width - i);
            for d in dst[i..i + count].iter_mut() {
                *d = 0;
            }
            i += count;
            ctx.zeros_rem = ctx.zeros_rem.wrapping_sub(count as u8);
        }
        if i >= width {
            break;
        }
        while i < width {
            dst[i] = rac.get();
            ret += 1;
            if dst[i] != 0 {
                ctx.zeros = 0;
            } else {
                ctx.zeros += 1;
            }
            i += 1;
            if ctx.zeros == esc {
                let index = rac.get() as i8;
                ret += 1;
                ctx.zeros = 0;
                ctx.zeros_rem = lag_calc_zero_run(index);
                break;
            }
        }
        if ctx.zeros_rem == 0 && i < width {
            // continue inner loop via outer loop top
            continue;
        }
        if i >= width {
            break;
        }
    }
    ret
}

fn lag_decode_zero_run_line(
    ctx: &mut LagCtx,
    dst: &mut [u8],
    src: &[u8],
    esc_count: usize,
) -> Result<usize, i32> {
    let width = dst.len();
    let mask1: u8 = if esc_count < 2 { 0xFF } else { 0x00 };
    let _ = mask1;
    let mut dpos = 0usize;
    let mut spos = 0usize;
    let end = width.saturating_sub(2);
    // zeros_rem handling mirrors C output_zeros with bounds error
    if ctx.zeros_rem > 0 {
        let count = (ctx.zeros_rem as usize).min(width - dpos);
        if end - dpos < count {
            return Err(AVERROR_INVALIDDATA);
        }
        dpos += count;
        ctx.zeros_rem = ctx.zeros_rem.wrapping_sub(count as u8);
    }
    while dpos < end {
        // scan for zero_run marker
        let mut i = 0usize;
        let mut zero_run = false;
        loop {
            if dpos + i >= end {
                break;
            }
            i += 1;
            if i + 2 >= src.len() - spos + 0 {
                // C: i+2 >= src_end-src
                if i + 2 >= src.len().saturating_sub(spos) {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            let m1 = if esc_count < 2 { src[spos + i + 1] } else { 0 };
            let m2 = if esc_count < 3 { src[spos + i + 2] } else { 0 };
            if (src[spos + i - 1] | m1 | m2) == 0 {
                zero_run = true;
                break;
            }
            if dpos + i >= end {
                break;
            }
        }
        if zero_run {
            i += esc_count;
            if i > end - dpos || i >= src.len() - spos {
                return Err(AVERROR_INVALIDDATA);
            }
            dst[dpos..dpos + i].copy_from_slice(&src[spos..spos + i]);
            dpos += i;
            ctx.zeros_rem = lag_calc_zero_run(src[spos + i] as i8);
            spos += i + 1;
            if ctx.zeros_rem > 0 {
                let count = (ctx.zeros_rem as usize).min(width - dpos);
                if end - dpos < count {
                    return Err(AVERROR_INVALIDDATA);
                }
                dpos += count;
                ctx.zeros_rem = ctx.zeros_rem.wrapping_sub(count as u8);
            }
            continue;
        } else {
            dst[dpos..dpos + i].copy_from_slice(&src[spos..spos + i]);
            spos += i;
            dpos += i;
        }
    }
    Ok(spos)
}

fn lag_decode_arith_plane(
    ctx: &mut LagCtx,
    dst: &mut [u8],
    width: usize,
    height: usize,
    src: &[u8],
    is_yuv422p: bool,
    apply_pred: bool,
) -> Result<(), i32> {
    ctx.zeros = 0;
    if src.len() < 2 {
        return Err(AVERROR_INVALIDDATA);
    }
    let esc_raw = src[0];
    if esc_raw < 4 {
        let esc_count = esc_raw as i32;
        let mut length = (width * height) as u32;
        let mut offset = 1usize;
        if src.len() < 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        if esc_raw != 0 && le32(src, 1) < length {
            length = le32(src, 1);
            offset += 4;
        }
        let mut gb = GetBitContext::init_get_bits(&src[offset..]);
        let (prob, scale) = lag_read_prob_header(&mut gb)?;
        let mut rac = rac_init(&mut gb, prob, scale);
        let mut read = 0usize;
        for i in 0..height {
            if rac.overread > 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            let row = &mut dst[i * width..(i + 1) * width];
            read += lag_decode_line(ctx, &mut rac, row, esc_count);
        }
        let _ = read;
    } else if esc_raw < 8 {
        let esc = (esc_raw - 4) as usize;
        let body = &src[1..];
        if esc > 0 {
            let mut spos = 0usize;
            for i in 0..height {
                let row = &mut dst[i * width..(i + 1) * width];
                let consumed = lag_decode_zero_run_line(ctx, row, &body[spos..], esc)?;
                spos += consumed;
            }
        } else {
            if body.len() < width * height {
                return Err(AVERROR_INVALIDDATA);
            }
            dst[..width * height].copy_from_slice(&body[..width * height]);
        }
    } else if esc_raw == 0xFF {
        for i in 0..height {
            for d in dst[i * width..(i + 1) * width].iter_mut() {
                *d = src[1];
            }
        }
        return Ok(());
    } else {
        return Err(AVERROR_INVALIDDATA);
    }
    if apply_pred {
        if is_yuv422p {
            // handled by caller with is_luma flag per plane
        } else {
            lag_pred_plane(dst, width, height, false);
        }
    }
    Ok(())
}

#[derive(Debug)]
pub struct LagarithDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    bits_per_coded: i32,
}

impl Default for LagarithDecoder {
    fn default() -> Self {
        Self { queue: VecDeque::new(), flushed: false, opened: false, width: 0, height: 0, bits_per_coded: 24 }
    }
}

impl LagarithDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 9 {
            return Err(AVERROR_INVALIDDATA);
        }
        let frametype = data[0];
        let offset_gu = le32(data, 1) as usize;
        let offset_bv = le32(data, 5) as usize;
        let mut offset_ry = 9usize;
        let w = self.width as usize;
        let h = self.height as usize;
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        let mut ctx = LagCtx { zeros: 0, zeros_rem: 0 };
        match frametype {
            9 => {
                frame.format = 111; // GBRAP
                let mut planes: Vec<Vec<u8>> = (0..4).map(|_| vec![data[1]; w * h]).collect();
                // C: plane0<-buf[2], plane1<-buf[1], plane2<-buf[3], plane3<-buf[4]
                for p in planes.iter_mut() {
                    p.fill(data[2]);
                }
                planes[1].fill(data[1]);
                planes[2].fill(data[3]);
                planes[3].fill(data[4]);
                // order already G,B,R,A? C writes data[0]=buf2, data[1]=buf1, data[2]=buf3, data[3]=buf4
                for i in 0..4 {
                    frame.buf[i] = Some(AVBuffer::from_bytes(&planes[i]));
                    frame.linesize[i] = w as i32;
                }
            }
            5 => {
                let (fmt, planes) = if self.bits_per_coded == 24 { (71, 3) } else { (111, 4) };
                frame.format = fmt;
                for i in 0..planes {
                    frame.buf[i] = Some(AVBuffer::from_bytes(&vec![data[1]; w * h]));
                    frame.linesize[i] = w as i32;
                }
            }
            6 => {
                frame.format = if self.bits_per_coded == 24 { 71 } else { 111 };
                let mut planes: Vec<Vec<u8>> = (0..3).map(|_| vec![0u8; w * h]).collect();
                planes[0].fill(data[2]);
                planes[1].fill(data[1]);
                planes[2].fill(data[3]);
                for i in 0..3 {
                    frame.buf[i] = Some(AVBuffer::from_bytes(&planes[i]));
                    frame.linesize[i] = w as i32;
                }
                if frame.format == 111 {
                    frame.buf[3] = Some(AVBuffer::from_bytes(&vec![0xFFu8; w * h]));
                    frame.linesize[3] = w as i32;
                }
            }
            8 | 4 | 2 => {
                let planes = if frametype == 8 { 4 } else { 3 };
                frame.format = if frametype == 8 { 111 } else { 71 };
                if frametype == 8 {
                    offset_ry += 4;
                }
                let off_ba = if frametype == 8 { le32(data, 9) as usize } else { offset_bv };
                let offs: [usize; 4] = [offset_bv, offset_gu, offset_ry, off_ba];
                for i in 0..planes {
                    if data.len() <= offs[i] {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                // C decodes into bottom-up planes (negative stride). Model:
                // decode packed then flip rows at the end.
                let mut pls: Vec<Vec<u8>> = (0..planes).map(|_| vec![0u8; w * h]).collect();
                for i in 0..planes {
                    let src = &data[offs[i]..];
                    lag_decode_arith_plane(&mut ctx, &mut pls[i], w, h, src, false, false)?;
                    lag_pred_plane(&mut pls[i], w, h, false);
                }
                // flip rows (C negative stride means stored row0 = image last row)
                for p in pls.iter_mut() {
                    let mut flipped = vec![0u8; w * h];
                    for y in 0..h {
                        flipped[y * w..(y + 1) * w].copy_from_slice(&p[(h - 1 - y) * w..(h - y) * w]);
                    }
                    *p = flipped;
                }
                // decorrelate: p0 += p1; p2 += p1 (add_bytes), then swaps:
                // swap(data0,data1), swap(data2,data1) => out = [P1+P1'... ] careful:
                // C: add_bytes(d0,d1); add_bytes(d2,d1); swap(d0,d1); swap(d2,d1)
                // d0' = d0+d1; d2' = d2+d1; then out0=d1, out1=d0', out2=d1?? 
                // After swap(d0,d1): d0=old d1, d1=d0'.
                // After swap(d2,d1): d2=d1(=d0'), d1=old d2'.
                // Final: data[0]=G, data[1]=B+G, data[2]=R+G where encoded planes are [B,G,R(,A)]?
                // Encoded offsets: offs = [bv, gu, ry] -> plane0=B(interim), plane1=G, plane2=R
                // decorrelate adds G to B and R: pls0+=pls1; pls2+=pls1; final order [pls1, pls2', pls0']?
                // swap(d0,d1) -> [d1, d0', d2']; swap(d2,d1) -> [d1, d2', d0'].
                for x in 0..w * h {
                    pls[0][x] = pls[0][x].wrapping_add(pls[1][x]);
                    pls[2][x] = pls[2][x].wrapping_add(pls[1][x]);
                }
                let mut out = pls.clone();
                out[0] = pls[1].clone();
                out[1] = pls[2].clone();
                out[2] = pls[0].clone();
                for i in 0..planes {
                    frame.buf[i] = Some(AVBuffer::from_bytes(&out[i]));
                    frame.linesize[i] = w as i32;
                }
            }
            3 => {
                frame.format = 4; // YUV422P
                if offset_ry >= data.len() || offset_gu >= data.len() || offset_bv >= data.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut y = vec![0u8; w * h];
                let cw = (w + 1) / 2;
                let mut u = vec![0u8; cw * h];
                let mut v = vec![0u8; cw * h];
                lag_decode_arith_plane(&mut ctx, &mut y, w, h, &data[offset_ry..], true, false)?;
                lag_pred_plane_yuy2(&mut y, w, h, true, true);
                lag_decode_arith_plane(&mut ctx, &mut u, cw, h, &data[offset_gu..], true, false)?;
                lag_pred_plane_yuy2(&mut u, cw, h, false, true);
                lag_decode_arith_plane(&mut ctx, &mut v, cw, h, &data[offset_bv..], true, false)?;
                lag_pred_plane_yuy2(&mut v, cw, h, false, true);
                frame.buf[0] = Some(AVBuffer::from_bytes(&y));
                frame.linesize[0] = w as i32;
                frame.buf[1] = Some(AVBuffer::from_bytes(&u));
                frame.linesize[1] = cw as i32;
                frame.buf[2] = Some(AVBuffer::from_bytes(&v));
                frame.linesize[2] = cw as i32;
            }
            10 => {
                frame.format = 0; // YUV420P
                if offset_ry >= data.len() || offset_gu >= data.len() || offset_bv >= data.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let cw = (w + 1) / 2;
                let ch = (h + 1) / 2;
                let mut y = vec![0u8; w * h];
                let mut u = vec![0u8; cw * ch];
                let mut v = vec![0u8; cw * ch];
                lag_decode_arith_plane(&mut ctx, &mut y, w, h, &data[offset_ry..], false, false)?;
                lag_pred_plane(&mut y, w, h, true);
                lag_decode_arith_plane(&mut ctx, &mut v, cw, ch, &data[offset_gu..], false, false)?;
                lag_pred_plane(&mut v, cw, ch, true);
                lag_decode_arith_plane(&mut ctx, &mut u, cw, ch, &data[offset_bv..], false, false)?;
                lag_pred_plane(&mut u, cw, ch, true);
                frame.buf[0] = Some(AVBuffer::from_bytes(&y));
                frame.linesize[0] = w as i32;
                frame.buf[1] = Some(AVBuffer::from_bytes(&u));
                frame.linesize[1] = cw as i32;
                frame.buf[2] = Some(AVBuffer::from_bytes(&v));
                frame.linesize[2] = cw as i32;
            }
            _ => return Err(-mktag(b'P', b'A', b'W', b'E')),
        }
        Ok(frame)
    }
}

impl Decoder for LagarithDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        if par.bits_per_coded_sample > 0 {
            self.bits_per_coded = par.bits_per_coded_sample;
        }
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
                let f = self.decode_frame_inner(pkt.data())?;
                self.queue.push_back(f);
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
        AV_CODEC_ID_LAGARITH
    }
    fn name(&self) -> &'static str {
        "lagarith"
    }
}
