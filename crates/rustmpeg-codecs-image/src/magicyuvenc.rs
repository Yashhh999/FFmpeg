//! MagicYUV encoder - port of `libavcodec/magicyuvenc.c`.
//!
//! The encoder predicts each slice/plane (left, gradient or median
//! predictor), builds one canonical Huffman table per plane with the
//! package-merge algorithm, and writes a `MAGY` header followed by one
//! Huffman-coded (or raw) slice per plane and slice row group.
//!
//! `AV_QSORT` from `libavutil/qsort.h` is FFmpeg's own quicksort macro;
//! it is ported literally here so the symbol order among equal
//! probabilities matches the C encoder byte for byte.
//!
//! Threading (`avctx->thread_count`) only changes how many slices are
//! encoded in parallel; the byte stream depends on the slice count
//! ([`MagicYuvEncoder::set_slices`] / [`MagicYuvEncoder::set_thread_count`]).

#![allow(clippy::many_single_char_names)]

use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MAGICYUV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GBRAP, AV_PIX_FMT_GBRP, AV_PIX_FMT_GRAY8, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P,
    AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUVA444P,
};
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const MAGICYUV_EXTRADATA_SIZE: usize = 32;

/// Prediction modes (`enum Prediction`).
pub const LEFT: i32 = 1;
pub const GRADIENT: i32 = 2;
pub const MEDIAN: i32 = 3;

const fn ffalign(x: i32, a: i32) -> i32 {
    (x + a - 1) & !(a - 1)
}

#[derive(Clone, Copy, Default)]
struct HuffEntry {
    len: u8,
    code: u32,
}

#[derive(Clone, Copy)]
struct PTable {
    value: i32,
    prob: i64,
}

struct Slice {
    width: usize,
    height: usize,
    encode_raw: bool,
    pos: usize,
    size: usize,
    slice: Vec<u8>,
    counts: [i64; 256],
}

fn predict_plane(
    pred: i32,
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    width: usize,
    height: usize,
) {
    match pred {
        GRADIENT => gradient_predict(src, dst, stride, width, height),
        MEDIAN => median_predict(src, dst, stride, width, height),
        _ => left_predict(src, dst, stride, width, height),
    }
}

/// `mid_pred` (libavcodec/mathops.h).
#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let mut b = b;
    if a > b {
        if c > b {
            b = if c > a { a } else { c };
        }
    } else if b > c {
        b = if c > a { c } else { a };
    }
    b
}

/// `sub_median_pred_c` (lossless_videoencdsp.c).
fn sub_median_pred(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    w: usize,
    left: &mut i32,
    left_top: &mut i32,
) {
    let mut l = *left as u8;
    let mut lt = *left_top as u8;
    for i in 0..w {
        let s1 = src1.get(i).copied().unwrap_or(0);
        let pred = mid_pred(
            l as i32,
            s1 as i32,
            (l as i32 + s1 as i32 - lt as i32) & 0xFF,
        );
        lt = s1;
        l = src2.get(i).copied().unwrap_or(0);
        if let Some(d) = dst.get_mut(i) {
            *d = l.wrapping_sub(pred as u8);
        }
    }
    *left = l as i32;
    *left_top = lt as i32;
}

/// `diff_bytes_c` (byte-wise subtraction; the C SWAR fast path is
/// mathematically identical to the scalar loop).
fn diff_bytes(dst: &mut [u8], src1: &[u8], src2: &[u8], w: usize) {
    for i in 0..w {
        let a = src1.get(i).copied().unwrap_or(0);
        let b = src2.get(i).copied().unwrap_or(0);
        if let Some(d) = dst.get_mut(i) {
            *d = a.wrapping_sub(b);
        }
    }
}

fn left_predict(src: &[u8], dst: &mut [u8], stride: usize, width: usize, height: usize) {
    let mut prev = 0u8;
    for i in 0..width {
        let s = src.get(i).copied().unwrap_or(0);
        if let Some(d) = dst.get_mut(i) {
            *d = s.wrapping_sub(prev);
        }
        prev = s;
    }
    let mut d = width;
    let mut s = stride;
    for _j in 1..height {
        prev = src.get(s.wrapping_sub(stride)).copied().unwrap_or(0);
        for i in 0..width {
            let v = src.get(s + i).copied().unwrap_or(0);
            if let Some(x) = dst.get_mut(d + i) {
                *x = v.wrapping_sub(prev);
            }
            prev = v;
        }
        d += width;
        s += stride;
    }
}

fn gradient_predict(src: &[u8], dst: &mut [u8], stride: usize, width: usize, height: usize) {
    let mut left: i32 = 0;
    for i in 0..width {
        let s = src.get(i).copied().unwrap_or(0) as i32;
        if let Some(d) = dst.get_mut(i) {
            *d = s.wrapping_sub(left) as u8;
        }
        left = s;
    }
    let mut d = width;
    let mut s = stride;
    for _j in 1..height {
        let mut top = src.get(s - stride).copied().unwrap_or(0) as i32;
        left = src.get(s).copied().unwrap_or(0) as i32 - top;
        if let Some(x) = dst.get_mut(d) {
            *x = left as u8;
        }
        for i in 1..width {
            top = src.get(s + i - stride).copied().unwrap_or(0) as i32;
            let lefttop = src.get(s + i - (stride + 1)).copied().unwrap_or(0) as i32;
            left = src.get(s + i - 1).copied().unwrap_or(0) as i32;
            let v = src.get(s + i).copied().unwrap_or(0) as i32;
            if let Some(x) = dst.get_mut(d + i) {
                *x = (v - top - left + lefttop) as u8;
            }
        }
        d += width;
        s += stride;
    }
}

fn median_predict(src: &[u8], dst: &mut [u8], stride: usize, width: usize, height: usize) {
    let mut left: i32 = 0;
    for i in 0..width {
        let s = src.get(i).copied().unwrap_or(0);
        if let Some(d) = dst.get_mut(i) {
            *d = s.wrapping_sub(left as u8);
        }
        left = s as i32;
    }
    let mut d = width;
    let mut s = stride;
    for _j in 1..height {
        left = src.get(s - stride).copied().unwrap_or(0) as i32;
        let mut lefttop = left;
        let dst_row = dst.get_mut(d..d + width).unwrap_or(&mut []);
        let src_top = src.get(s - stride..).unwrap_or(&[]);
        let src_cur = src.get(s..).unwrap_or(&[]);
        sub_median_pred(dst_row, src_top, src_cur, width, &mut left, &mut lefttop);
        d += width;
        s += stride;
    }
}

/// `AV_QSORT` (libavutil/qsort.h) over indices - FFmpeg's quicksort macro
/// ported literally, including its `checksort` shortcut.
fn av_qsort<T: Copy>(p: &mut [T], cmp: &dyn Fn(&T, &T) -> i32) {
    if p.len() < 2 {
        return;
    }
    let mut stack: [(usize, usize); 64] = [(0, 0); 64];
    let mut sp = 1usize;
    stack[0] = (0, p.len() - 1);
    while sp > 0 {
        sp -= 1;
        let (mut start, mut end) = stack[sp];
        while start < end {
            if start < end - 1 {
                let mut checksort = false;
                let mut right = end - 2;
                let mut left = start + 1;
                let mut mid = start + ((end - start) >> 1);
                if cmp(&p[start], &p[end]) > 0 {
                    if cmp(&p[end], &p[mid]) > 0 {
                        p.swap(start, mid);
                    } else {
                        p.swap(start, end);
                    }
                } else if cmp(&p[start], &p[mid]) > 0 {
                    p.swap(start, mid);
                } else {
                    checksort = true;
                }
                if cmp(&p[mid], &p[end]) > 0 {
                    p.swap(mid, end);
                    checksort = false;
                }
                if start == end - 2 {
                    break;
                }
                p.swap(end - 1, mid);
                while left <= right {
                    while left <= right && cmp(&p[left], &p[end - 1]) < 0 {
                        left += 1;
                    }
                    while left <= right && cmp(&p[right], &p[end - 1]) > 0 {
                        right -= 1;
                    }
                    if left <= right {
                        p.swap(left, right);
                        left += 1;
                        right = right.wrapping_sub(1);
                    }
                }
                p.swap(end - 1, left);
                if checksort && (mid == left.wrapping_sub(1) || mid == left) {
                    mid = start;
                    while mid < end && cmp(&p[mid], &p[mid + 1]) <= 0 {
                        mid += 1;
                    }
                    if mid == end {
                        break;
                    }
                }
                if end - left < left - start {
                    if sp < 64 {
                        stack[sp] = (start, right);
                        sp += 1;
                    }
                    start = left + 1;
                } else {
                    if sp < 64 {
                        stack[sp] = (left + 1, end);
                        sp += 1;
                    }
                    end = right;
                }
            } else {
                if cmp(&p[start], &p[end]) > 0 {
                    p.swap(start, end);
                }
                break;
            }
        }
    }
}

struct PackageMergerList {
    nitems: usize,
    item_idx: [i32; 515],
    probability: [i32; 514],
    items: [i32; 257 * 16],
}

impl PackageMergerList {
    fn new() -> Self {
        Self {
            nitems: 0,
            item_idx: [0; 515],
            probability: [0; 514],
            items: [0; 257 * 16],
        }
    }
}

fn set_i32(a: &mut [i32], i: usize, v: i32) {
    if let Some(x) = a.get_mut(i) {
        *x = v;
    }
}

fn get_i32(a: &[i32], i: usize) -> i32 {
    a.get(i).copied().unwrap_or(0)
}

/// `magy_huffman_compute_bits` - package-merge limited-length Huffman.
fn magy_huffman_compute_bits(
    prob_table: &mut [PTable],
    distincts: &mut [HuffEntry],
    codes_counts: &mut [u16; 33],
    size: usize,
    max_length: i32,
) {
    let mut list_a = PackageMergerList::new();
    let mut list_b = PackageMergerList::new();
    let mut nbits = [0i32; 257];
    let mut i: usize = 0;

    av_qsort(&mut prob_table[..size], &|a: &PTable, b: &PTable| {
        (a.prob - b.prob) as i32
    });

    let mut to = &mut list_a;
    let mut from = &mut list_b;
    to.nitems = 0;
    from.nitems = 0;
    to.item_idx[0] = 0;
    from.item_idx[0] = 0;

    let mut times = 0i32;
    while times <= max_length {
        to.nitems = 0;
        set_i32(&mut to.item_idx, 0, 0);
        let mut j: usize = 0;
        if times < max_length {
            i = 0;
        }
        while i < size || j + 1 < from.nitems {
            to.nitems += 1;
            let ni = to.nitems;
            let prev_idx = get_i32(&to.item_idx, ni - 1);
            set_i32(&mut to.item_idx, ni, prev_idx);
            let from_nitems = from.nitems;
            let take_table = i < size
                && (j + 1 >= from_nitems
                    || prob_table[i].prob
                        < (get_i32(&from.probability, j) as i64
                            + get_i32(&from.probability, j + 1) as i64));
            if take_table {
                let idx = get_i32(&to.item_idx, ni) as usize;
                set_i32(&mut to.items, idx, prob_table[i].value);
                let nv = get_i32(&to.item_idx, ni) + 1;
                set_i32(&mut to.item_idx, ni, nv);
                set_i32(&mut to.probability, ni - 1, prob_table[i].prob as i32);
                i += 1;
            } else {
                let a = get_i32(&from.item_idx, j) as usize;
                let b = get_i32(&from.item_idx, j + 2) as usize;
                for k in a..b {
                    let idx = get_i32(&to.item_idx, ni) as usize;
                    set_i32(&mut to.items, idx, get_i32(&from.items, k));
                    let nv = get_i32(&to.item_idx, ni) + 1;
                    set_i32(&mut to.item_idx, ni, nv);
                }
                let p =
                    get_i32(&from.probability, j).wrapping_add(get_i32(&from.probability, j + 1));
                set_i32(&mut to.probability, ni - 1, p);
                j += 2;
            }
        }
        std::mem::swap(&mut to, &mut from);
        times += 1;
    }

    let min = if size - 1 < from.nitems {
        size - 1
    } else {
        from.nitems
    };
    let lim = from.item_idx.get(min).copied().unwrap_or(0);
    for idx in 0..lim {
        let v = get_i32(&from.items, idx as usize);
        if v >= 0 {
            if let Some(n) = nbits.get_mut(v as usize) {
                *n += 1;
            }
        }
    }

    for idx in 0..size {
        let l = nbits.get(idx).copied().unwrap_or(0) as u8;
        if let Some(d) = distincts.get_mut(idx) {
            d.len = l;
        }
        if let Some(c) = codes_counts.get_mut(l as usize) {
            *c += 1;
        }
    }
}

/// `calculate_codes`.
fn calculate_codes(he: &mut [HuffEntry; 256], codes_count: &mut [u16; 33]) {
    let mut nb_codes: u16 = 0;
    for i in (1..=32).rev() {
        let curr = codes_count[i];
        codes_count[i] = nb_codes / 2;
        nb_codes = codes_count[i] + curr;
    }
    for i in 0..256 {
        let l = he[i].len as usize;
        he[i].code = codes_count.get(l).copied().unwrap_or(0) as u32;
        if let Some(c) = codes_count.get_mut(l) {
            *c = c.wrapping_add(1);
        }
    }
}

#[allow(clippy::many_single_char_names)]
fn count_usage(src: &[u8], width: usize, height: usize, counts: &mut [i64; 256]) {
    for j in 0..height {
        for i in 0..width {
            if let Some(&v) = src.get(j * width + i) {
                counts[v as usize] += 1;
            }
        }
    }
}

/// MagicYUV encoder (`ff_magicyuv_encoder`).
pub struct MagicYuvEncoder {
    pred: i32,
    slices_opt: i32,
    thread_count: i32,
    width: i32,
    height: i32,
    format: i32,
    planes: usize,
    hshift: [i32; 4],
    vshift: [i32; 4],
    correlate: bool,
    mformat: u8,
    slice_height: i32,
    nb_slices: usize,
    he: [[HuffEntry; 256]; 4],
    slices: Vec<Slice>,
    extradata: Vec<u8>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for MagicYuvEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl MagicYuvEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pred: LEFT,
            slices_opt: 0,
            thread_count: 1,
            width: 0,
            height: 0,
            format: -1,
            planes: 0,
            hshift: [0; 4],
            vshift: [0; 4],
            correlate: false,
            mformat: 0,
            slice_height: 0,
            nb_slices: 0,
            he: [[HuffEntry::default(); 256]; 4],
            slices: Vec::new(),
            extradata: Vec::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `pred` option (LEFT / GRADIENT / MEDIAN).
    pub fn set_pred(&mut self, pred: i32) -> Result<(), i32> {
        if !(LEFT..=MEDIAN).contains(&pred) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.pred = pred;
        Ok(())
    }

    /// `avctx->slices` (0 = use `thread_count`).
    pub fn set_slices(&mut self, slices: i32) {
        self.slices_opt = slices;
    }

    /// `avctx->thread_count` (slice count when `slices` is 0).
    pub fn set_thread_count(&mut self, n: i32) {
        self.thread_count = n;
    }

    /// Encoder extradata (32 bytes, written by `magy_encode_init`).
    #[must_use]
    pub fn extradata(&self) -> &[u8] {
        &self.extradata
    }

    fn encode_frame(&mut self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        let planes = self.planes;
        let slice_height = self.slice_height as usize;
        let nb_slices = self.nb_slices;

        // predict_slice for every slice (sequential order is irrelevant).
        let aligned_width = width.max(1);
        let mut decorrelate = if self.correlate {
            vec![0u8; 2 * nb_slices * slice_height * aligned_width]
        } else {
            Vec::new()
        };

        for n in 0..nb_slices {
            let last_height = (slice_height).min(height.saturating_sub(n * slice_height));
            let h = if n < nb_slices - 1 {
                slice_height
            } else {
                last_height
            };
            if self.correlate {
                let base = n * slice_height * aligned_width;
                let (dec0, dec1) =
                    decorrelate.split_at_mut(nb_slices * slice_height * aligned_width);
                let dec0 = &mut dec0[base..];
                let dec1 = &mut dec1[base..];
                let ls0 = frame.linesize[0].max(0) as usize;
                let ls1 = frame.linesize[1].max(0) as usize;
                let ls2 = frame.linesize[2].max(0) as usize;
                let ls3 = frame.linesize[3].max(0) as usize;
                let p0 = frame.plane(0);
                let p1 = frame.plane(1);
                let p2 = frame.plane(2);
                let p3 = frame.plane(3);
                let g_off = n * slice_height * ls0;
                let b_off = n * slice_height * ls1;
                let r_off = n * slice_height * ls2;
                let a_off = n * slice_height * ls3;
                for i in 0..h {
                    let g = g_off + i * ls0;
                    let b = b_off + i * ls1;
                    let r = r_off + i * ls2;
                    let d0 = i * aligned_width;
                    let d1 = i * aligned_width;
                    diff_bytes(
                        &mut dec0[d0..],
                        p1.get(b..).unwrap_or(&[]),
                        p0.get(g..).unwrap_or(&[]),
                        width,
                    );
                    diff_bytes(
                        &mut dec1[d1..],
                        p2.get(r..).unwrap_or(&[]),
                        p0.get(g..).unwrap_or(&[]),
                        width,
                    );
                }
                let linesizes = [aligned_width, ls0, aligned_width, ls3];
                let data_planes: [&[u8]; 4] = [
                    dec0,
                    p0.get(g_off..).unwrap_or(&[]),
                    dec1,
                    p3.get(a_off..).unwrap_or(&[]),
                ];
                for i in 0..planes {
                    let sl = &mut self.slices[n * planes + i];
                    predict_plane(
                        self.pred,
                        data_planes[i],
                        &mut sl.slice,
                        linesizes[i],
                        width,
                        h,
                    );
                }
            } else {
                for i in 0..planes {
                    let sl = &mut self.slices[n * planes + i];
                    let ls = frame.linesize[i].max(0) as usize;
                    let off = n * (slice_height >> self.vshift[i]) * ls;
                    let src = frame.plane(i);
                    predict_plane(
                        self.pred,
                        src.get(off..).unwrap_or(&[]),
                        &mut sl.slice,
                        ls,
                        sl.width,
                        sl.height,
                    );
                }
            }
            for p in 0..planes {
                let sl = &mut self.slices[n * planes + p];
                let mut counts = [0i64; 256];
                count_usage(&sl.slice, sl.width, sl.height, &mut counts);
                sl.counts = counts;
            }
        }

        // generate_codes per plane.
        for i in 0..planes {
            let mut counts = [PTable { value: 0, prob: 1 }; 256];
            for (k, c) in counts.iter_mut().enumerate() {
                c.value = k as i32;
            }
            for n in 0..nb_slices {
                let sc = self.slices[n * planes + i].counts;
                for k in 0..256 {
                    counts[k].prob += sc[k];
                }
            }
            let mut codes_counts = [0u16; 33];
            magy_huffman_compute_bits(&mut counts, &mut self.he[i], &mut codes_counts, 256, 12);
            calculate_codes(&mut self.he[i], &mut codes_counts);
        }

        // Slice sizes/positions.
        let mut pkt_size: usize = 32 + (4 + 1) * (planes * nb_slices + 1) + 256 * planes;
        for n in 0..nb_slices {
            for j in 0..planes {
                let sl = &mut self.slices[n * planes + j];
                let mut size: i64 = 0;
                for k in 0..256 {
                    size += sl.counts[k] * self.he[j][k].len as i64;
                }
                size = (size + 7) >> 3;
                let pixels = (sl.width * sl.height) as i64;
                sl.encode_raw = size >= pixels;
                if sl.encode_raw {
                    size = pixels;
                }
                sl.size = (((size + 2 + 3) & !3) as usize).max(4);
                sl.pos = pkt_size;
                pkt_size += sl.size;
            }
        }

        let header_size = 32 + (4 + 1) * (planes * nb_slices + 1) + 256 * planes;
        let mut out = vec![0u8; pkt_size];
        {
            let mut w = LeWriter {
                buf: &mut out,
                pos: 0,
            };
            w.put_le32(0x5947_414D); // MKTAG('M','A','G','Y')
            w.put_le32(32);
            w.put_u8(7);
            w.put_u8(self.mformat);
            w.put_u8(12);
            w.put_u8(0);
            w.put_u8(0);
            w.put_u8(0);
            w.put_u8(32);
            w.put_u8(0);
            w.put_le32(self.width as u32);
            w.put_le32(self.height as u32);
            w.put_le32(self.width as u32);
            w.put_le32(self.slice_height as u32);
            // Slice position is relative to the current position (i.e. 32).
            w.put_le32((header_size - 32) as u32);
            for i in 0..planes {
                for j in 0..nb_slices {
                    let sl = &self.slices[j * planes + i];
                    w.put_le32((sl.pos as u32).wrapping_sub(32));
                }
            }
            w.put_u8(planes as u8);
            for i in 0..planes {
                for n in 0..nb_slices {
                    w.put_u8((n * planes + i) as u8);
                }
            }
            for i in 0..planes {
                for k in 0..256 {
                    w.put_u8(self.he[i][k].len);
                }
            }
        }

        // encode_slice per slice/plane.
        for n in 0..nb_slices {
            for i in 0..planes {
                let sl = &self.slices[n * planes + i];
                let dst = &mut out[sl.pos..sl.pos + sl.size];
                dst.fill(0);
                if sl.encode_raw {
                    dst[0] = 1;
                    dst[1] = self.pred as u8;
                    let count = (sl.width * sl.height).min(dst.len().saturating_sub(2));
                    dst[2..2 + count].copy_from_slice(&sl.slice[..count]);
                } else {
                    let mut pb = PutBitContext::with_capacity(dst.len());
                    pb.put_bits(8, 0);
                    pb.put_bits(8, self.pred as u64);
                    for j in 0..sl.height {
                        for k in 0..sl.width {
                            let idx = sl.slice[j * sl.width + k] as usize;
                            let e = self.he[i][idx];
                            pb.put_bits(e.len as i32, u64::from(e.code));
                        }
                    }
                    pb.flush_put_bits();
                    let enc = pb.output();
                    if enc.len() > dst.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    dst[..enc.len()].copy_from_slice(enc);
                }
            }
        }

        Ok(out)
    }
}

struct LeWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl LeWriter<'_> {
    fn put_u8(&mut self, v: u8) {
        if let Some(b) = self.buf.get_mut(self.pos) {
            *b = v;
        }
        self.pos += 1;
    }
    fn put_le32(&mut self, v: u32) {
        for b in v.to_le_bytes() {
            self.put_u8(b);
        }
    }
}

impl Encoder for MagicYuvEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.hshift = [0; 4];
        self.vshift = [0; 4];
        self.correlate = false;
        match par.format {
            f if f == AV_PIX_FMT_GBRP => {
                self.correlate = true;
                self.mformat = 0x65;
            }
            f if f == AV_PIX_FMT_GBRAP => {
                self.correlate = true;
                self.mformat = 0x66;
            }
            f if f == AV_PIX_FMT_YUV420P => {
                self.hshift[1] = 1;
                self.vshift[1] = 1;
                self.hshift[2] = 1;
                self.vshift[2] = 1;
                self.mformat = 0x69;
            }
            f if f == AV_PIX_FMT_YUV422P => {
                self.hshift[1] = 1;
                self.hshift[2] = 1;
                self.mformat = 0x68;
            }
            f if f == AV_PIX_FMT_YUV444P => {
                self.mformat = 0x67;
            }
            f if f == AV_PIX_FMT_YUVA444P => {
                self.mformat = 0x6a;
            }
            f if f == AV_PIX_FMT_GRAY8 => {
                self.mformat = 0x6b;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.format = par.format;
        self.planes = match par.format {
            f if f == AV_PIX_FMT_GBRAP || f == AV_PIX_FMT_YUVA444P => 4,
            f if f == AV_PIX_FMT_GRAY8 => 1,
            _ => 3,
        };

        let mut nb_slices = if self.slices_opt > 0 {
            self.slices_opt
        } else {
            self.thread_count
        };
        nb_slices = nb_slices.min(self.height >> self.vshift[1]).max(1);
        self.slice_height = ffalign(
            (self.height + nb_slices - 1) / nb_slices,
            1 << self.vshift[1],
        );
        nb_slices = (self.height + self.slice_height - 1) / self.slice_height;
        nb_slices = nb_slices.min(256 / self.planes as i32).max(1);
        self.nb_slices = nb_slices as usize;

        // Slice buffers for every row group and plane.
        let mut slices = Vec::with_capacity(self.nb_slices * self.planes);
        for n in 0..self.nb_slices {
            for i in 0..self.planes {
                let mut sh = if n == self.nb_slices - 1 {
                    self.height - n as i32 * self.slice_height
                } else {
                    self.slice_height
                };
                sh = (sh + (1 << self.vshift[i]) - 1) >> self.vshift[i];
                let sw = (self.width + (1 << self.hshift[i]) - 1) >> self.hshift[i];
                let cap = self.width as usize * (self.slice_height as usize + 2) + 64;
                slices.push(Slice {
                    width: sw as usize,
                    height: sh as usize,
                    encode_raw: false,
                    pos: 0,
                    size: 0,
                    slice: vec![0u8; cap],
                    counts: [0; 256],
                });
            }
        }
        self.slices = slices;

        // Extradata.
        let mut ex = vec![0u8; MAGICYUV_EXTRADATA_SIZE];
        {
            let mut w = LeWriter {
                buf: &mut ex,
                pos: 0,
            };
            w.put_le32(0x5947_414D);
            w.put_le32(32);
            w.put_u8(7);
            w.put_u8(self.mformat);
            w.put_u8(12);
            w.put_u8(0);
            w.put_u8(0);
            w.put_u8(0);
            w.put_u8(32);
            w.put_u8(0);
            w.put_le32(self.width as u32);
            w.put_le32(self.height as u32);
            w.put_le32(self.width as u32);
            w.put_le32(self.height as u32);
        }
        self.extradata = ex;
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
                if f.format != self.format || f.width != self.width || f.height != self.height {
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
        AV_CODEC_ID_MAGICYUV
    }

    fn name(&self) -> &'static str {
        "magicyuv"
    }
}
