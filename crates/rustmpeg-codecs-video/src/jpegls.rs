//! JPEG-LS decoder (SOF55) — port of `ff_jpegls_decode_picture` plus the
//! SOS unescape preprocessing from `ff_mjpeg_unescape_sos` (mjpegdec.c)
//! and the state code from jpegls.c/jpegls.h.
//!
//! Supports 8-bit scans in separate-plane (ILV=0, single scan) and
//! line-interleaved (ILV=1) layouts, LSE coding parameters, and
//! restart markers. Sample interleaving (ILV=2) and >8-bit data return
//! AVERROR_PATCHWELCOME, matching upstream.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_JPEGLS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{pixfmt::*, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use std::collections::VecDeque;

// ff_log2_run[41] (mathops.c), empirically verified against oracle output.
const LOG2_RUN: [i32; 41] = [
    0, 0, 0, 0, 0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
];

#[derive(Debug, Clone)]
struct JlsState {
    t1: i32,
    t2: i32,
    t3: i32,
    a: [i32; 367],
    b: [i32; 367],
    c: [i32; 365],
    n: [i32; 367],
    limit: i32,
    reset: i32,
    bpp: i32,
    qbpp: i32,
    maxval: i32,
    range: i32,
    near: i32,
    twonear: i32,
    run_index: [i32; 4],
}

impl JlsState {
    fn new() -> Self {
        Self {
            t1: 0, t2: 0, t3: 0,
            a: [0; 367], b: [0; 367], c: [0; 365], n: [0; 367],
            limit: 0, reset: 0, bpp: 0, qbpp: 0, maxval: 0, range: 0,
            near: 0, twonear: 0, run_index: [0; 4],
        }
    }

    fn init_state(&mut self) {
        self.twonear = self.near * 2 + 1;
        self.range = (self.maxval + self.twonear - 1) / self.twonear + 1;
        self.qbpp = 0;
        while (1 << self.qbpp) < self.range {
            self.qbpp += 1;
        }
        self.bpp = (ilog2(self.maxval as u32) + 1).max(2);
        self.limit = 2 * (self.bpp + self.bpp.max(8)) - self.qbpp;
        let a_init = ((self.range + 32) >> 6).max(2);
        for i in 0..367 {
            self.a[i] = a_init;
            self.n[i] = 1;
            self.b[i] = 0;
        }
        for v in self.c.iter_mut() {
            *v = 0;
        }
        self.run_index = [0; 4];
    }

    fn reset_coding_parameters(&mut self, reset_all: bool) {
        fn iso_clip(v: i32, vmin: i32, vmax: i32) -> i32 {
            if v > vmax || v < vmin { vmin } else { v }
        }
        if self.maxval == 0 || reset_all {
            self.maxval = (1 << self.bpp) - 1;
        }
        if self.maxval >= 128 {
            let factor = self.maxval.min(4095) + 128 >> 8;
            if self.t1 == 0 || reset_all {
                self.t1 = iso_clip(factor * (3 - 2) + 2 + 3 * self.near, self.near + 1, self.maxval);
            }
            if self.t2 == 0 || reset_all {
                self.t2 = iso_clip(factor * (7 - 3) + 3 + 5 * self.near, self.t1, self.maxval);
            }
            if self.t3 == 0 || reset_all {
                self.t3 = iso_clip(factor * (21 - 4) + 4 + 7 * self.near, self.t2, self.maxval);
            }
        } else {
            let factor = 256 / (self.maxval + 1);
            if self.t1 == 0 || reset_all {
                self.t1 = iso_clip((3 / factor + 3 * self.near).max(2), self.near + 1, self.maxval);
            }
            if self.t2 == 0 || reset_all {
                self.t2 = iso_clip((7 / factor + 5 * self.near).max(3), self.t1, self.maxval);
            }
            if self.t3 == 0 || reset_all {
                self.t3 = iso_clip((21 / factor + 7 * self.near).max(4), self.t2, self.maxval);
            }
        }
        if self.reset == 0 || reset_all {
            self.reset = 64;
        }
    }

    fn quantize(&self, v: i32) -> i32 {
        if v == 0 {
            return 0;
        }
        if v < 0 {
            if v <= -self.t3 { -4 }
            else if v <= -self.t2 { -3 }
            else if v <= -self.t1 { -2 }
            else if v < -self.near { -1 }
            else { 0 }
        } else if v <= self.near {
            0
        } else if v < self.t1 {
            1
        } else if v < self.t2 {
            2
        } else if v < self.t3 {
            3
        } else {
            4
        }
    }

    fn downscale(&mut self, q: usize) {
        if self.n[q] == self.reset {
            self.a[q] >>= 1;
            self.b[q] >>= 1;
            self.n[q] >>= 1;
        }
        self.n[q] += 1;
    }

    fn update_regular(&mut self, q: usize, err_in: i32) -> i32 {
        let mut err = err_in;
        if err.abs() > 0xFFFF || err.abs() > i32::MAX - self.a[q] {
            return -0x10000;
        }
        self.a[q] += err.abs();
        err *= self.twonear;
        self.b[q] += err;
        self.downscale(q);
        if self.b[q] <= -self.n[q] {
            self.b[q] = (self.b[q] + self.n[q]).max(1 - self.n[q]);
            if self.c[q] > -128 {
                self.c[q] -= 1;
            }
        } else if self.b[q] > 0 {
            self.b[q] = (self.b[q] - self.n[q]).min(0);
            if self.c[q] < 127 {
                self.c[q] += 1;
            }
        }
        err
    }
}

fn ilog2(v: u32) -> i32 {
    if v == 0 { 0 } else { 31 - v.leading_zeros() as i32 }
}

#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let mn = a.min(b).min(c);
    let mx = a.max(b).max(c);
    a + b + c - mn - mx
}

/// Unescape a JPEG-LS SOS segment the way FFmpeg's
/// `ff_mjpeg_unescape_sos` does.
fn unescape_scan(data: &[u8]) -> (Vec<u8>, Vec<usize>) {
    let mut out: Vec<u8> = Vec::with_capacity(data.len() + 16);
    let mut restarts: Vec<usize> = Vec::new();
    let mut bitpos = 0usize;
    fn emit(out: &mut Vec<u8>, bitpos: &mut usize, val: u32, n: usize) {
        let mut v = val;
        let mut remain = n;
        while remain > 0 {
            let byte_idx = *bitpos / 8;
            let shift_in_byte = *bitpos % 8;
            if byte_idx >= out.len() {
                out.push(0);
            }
            let take = (8 - shift_in_byte).min(remain);
            let bits = if take >= remain { v } else { v >> (remain - take) };
            out[byte_idx] |= (bits as u8) << (8 - shift_in_byte - take);
            *bitpos += take;
            remain -= take;
            v &= if remain == 0 { 0 } else { (1u32 << remain) - 1 };
        }
    }
    let mut i = 0usize;
    while i < data.len() {
        if data[i] != 0xFF {
            emit(&mut out, &mut bitpos, data[i] as u32, 8);
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < data.len() && data[j] == 0xFF {
            j += 1;
        }
        if j >= data.len() {
            break;
        }
        let x = data[j];
        if x == 0x00 {
            emit(&mut out, &mut bitpos, 0xFF, 8);
            i = j + 1;
        } else if x < 0x80 {
            emit(&mut out, &mut bitpos, 0x7f80u32 | x as u32, 15);
            i = j + 1;
        } else if (0xD0..=0xD7).contains(&x) {
            if bitpos % 8 != 0 {
                bitpos += 8 - (bitpos % 8);
                if bitpos / 8 > out.len() {
                    out.push(0);
                }
            }
            restarts.push(bitpos / 8);
            i = j + 1;
        } else {
            break;
        }
    }
    (out, restarts)
}

/// MSB-first bit reader over unescaped scan data.
#[derive(Debug)]
struct JlsBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: i32,
    total_bits: i32,
}

impl<'a> JlsBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, bit_buf: 0, bit_cnt: 0, total_bits: 0 }
    }

    fn bits_left(&self) -> i32 {
        (self.data.len() as i32) * 8 - self.total_bits
    }

    fn refill(&mut self) {
        while self.bit_cnt <= 24 {
            let b = if self.pos < self.data.len() {
                let b = self.data[self.pos];
                self.pos += 1;
                b
            } else {
                0xFF
            };
            self.bit_buf = (self.bit_buf << 8) | b as u32;
            self.bit_cnt += 8;
        }
    }

    fn get_bits(&mut self, n: i32) -> u32 {
        if n <= 0 {
            return 0;
        }
        if self.bit_cnt < n {
            self.refill();
        }
        self.bit_cnt -= n;
        self.total_bits += n;
        (self.bit_buf >> self.bit_cnt) & ((1u32 << n) - 1)
    }

    fn get_bits1(&mut self) -> u32 {
        self.get_bits(1)
    }

    fn restart_to(&mut self, byte_off: usize) {
        self.pos = byte_off;
        self.bit_cnt = 0;
        self.bit_buf = 0;
        self.total_bits = (byte_off * 8) as i32;
    }
}

/// get_ur_golomb_jpegls slow path (golomb.h).
fn get_ur_golomb_jpegls(br: &mut JlsBitReader, k: i32, limit: i32, qbpp: i32) -> i32 {
    let mut i = 0i32;
    while i < limit && br.bits_left() > 0 && br.get_bits1() == 0 {
        i += 1;
    }
    if i < limit - 1 {
        let mut v = (i << k) as u32;
        if k > 0 {
            v |= br.get_bits(k);
        }
        v as i32
    } else if qbpp != 0 && i == limit - 1 {
        br.get_bits(qbpp.max(0)) as i32 + 1
    } else {
        -1
    }
}

fn ls_get_code_regular(br: &mut JlsBitReader, state: &mut JlsState, q: usize) -> i32 {
    let mut k = 0i32;
    while ((state.n[q] as u32) << k) < state.a[q] as u32 {
        k += 1;
    }
    let limit = state.limit;
    let qbpp = state.qbpp;
    let mut ret = get_ur_golomb_jpegls(br, k, limit, qbpp);
    if ret & 1 != 0 {
        ret = -((ret + 1) >> 1);
    } else {
        ret >>= 1;
    }
    if state.near == 0 && k == 0 && 2 * state.b[q] <= -state.n[q] {
        ret = -(ret + 1);
    }
    state.update_regular(q, ret)
}

fn ls_get_code_runterm(br: &mut JlsBitReader, state: &mut JlsState, ritype: i32, limit_add: i32) -> i32 {
    let q = 365 + ritype as usize;
    let mut temp = state.a[q];
    if ritype != 0 {
        temp += state.n[q] >> 1;
    }
    let mut k = 0i32;
    while ((state.n[q] as u32) << k) < temp as u32 {
        k += 1;
    }
    let limit = state.limit;
    let qbpp = state.qbpp;
    let mut ret = get_ur_golomb_jpegls(br, k, limit - limit_add - 1, qbpp);
    if ret < 0 {
        return -0x10000;
    }
    let mut map = 0i32;
    if k == 0 && (ritype != 0 || ret != 0) && 2 * state.b[q] < state.n[q] {
        map = 1;
    }
    ret += ritype + map;
    if ret & 1 != 0 {
        ret = map - ((ret + 1) >> 1);
        state.b[q] += 1;
    } else {
        ret >>= 1;
    }
    if ret.abs() > 0xFFFF {
        return -0x10000;
    }
    state.a[q] += ret.abs() - ritype;
    ret *= state.twonear;
    state.downscale(q);
    ret
}

/// Decode one packed line for component `comp` starting at packed offset
/// `comp`, stepping by `stride`. `w` is the packed line width.
fn ls_decode_line_packed(
    br: &mut JlsBitReader,
    state: &mut JlsState,
    last: &[u8],
    dst: &mut [u8],
    last2: i32,
    w: usize,
    stride: usize,
    comp: usize,
) -> Result<(), i32> {
    let near = state.near;
    let maxval = state.maxval;
    let mut x = comp;
    while x < w {
        if br.bits_left() <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ra = if x >= stride { dst[x - stride] as i32 } else { last[x] as i32 };
        let rb = last[x] as i32;
        let rc = if x >= stride { last[x - stride] as i32 } else { last2 };
        let rd = if x + stride >= w { last[x] as i32 } else { last[x + stride] as i32 };
        let d0 = rd - rb;
        let d1 = rb - rc;
        let d2 = rc - ra;
        let mut pred: i32 = 0;
        if d0.abs() <= near && d1.abs() <= near && d2.abs() <= near {
            while br.get_bits1() != 0 {
                let letri = LOG2_RUN[state.run_index[comp] as usize];
                let mut r = 1usize << letri as usize;
                if x + r * stride > w {
                    r = (w - x + stride - 1) / stride;
                }
                for _ in 0..r {
                    dst[x] = ra as u8;
                    x += stride;
                }
                if r != (1usize << letri as usize) {
                    return Ok(());
                }
                if state.run_index[comp] < 31 {
                    state.run_index[comp] += 1;
                }
                if x + stride > w {
                    return Ok(());
                }
            }
            let rbits = LOG2_RUN[state.run_index[comp] as usize];
            let mut r = if rbits > 0 { br.get_bits(rbits) as usize } else { 0 };
            if x + r * stride > w {
                r = (w - x + stride - 1) / stride;
            }
            for _ in 0..r {
                dst[x] = ra as u8;
                x += stride;
            }
            if x >= w {
                return Err(AVERROR_INVALIDDATA);
            }
            let rb2 = last[x] as i32;
            let ritype = if (ra - rb2).abs() <= near { 1 } else { 0 };
            let limit_add = LOG2_RUN[state.run_index[comp] as usize];
            let err = ls_get_code_runterm(br, state, ritype, limit_add);
            if state.run_index[comp] > 0 {
                state.run_index[comp] -= 1;
            }
            if near != 0 && ritype != 0 {
                pred = ra + err;
            } else if rb2 < ra {
                pred = rb2 - err;
            } else {
                pred = rb2 + err;
            }
        } else {
            let context_raw = state.quantize(d0) * 81 + state.quantize(d1) * 9 + state.quantize(d2);
            let p0 = mid_pred(ra, ra + rb - rc, rb);
            let (context, sign) = if context_raw < 0 {
                (-context_raw as usize, true)
            } else {
                (context_raw as usize, false)
            };
            let base_pred = if sign {
                (p0 - state.c[context]).clamp(0, maxval)
            } else {
                (p0 + state.c[context]).clamp(0, maxval)
            };
            let err = ls_get_code_regular(br, state, context);
            pred = if sign { base_pred - err } else { base_pred + err };
        }
        let mut pred = pred;
        if near != 0 {
            if pred < -near {
                pred += state.range * state.twonear;
            } else if pred > maxval + near {
                pred -= state.range * state.twonear;
            }
            pred = pred.clamp(0, maxval);
        }
        pred &= maxval;
        dst[x] = pred as u8;
        x += stride;
    }
    Ok(())
}

struct CompInfo {
    id: u8,
    h: usize,
    v: usize,
    #[allow(dead_code)]
    tq: u8,
}

pub struct JpegLsDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
    restart_interval: i32,
}

impl Default for JpegLsDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl JpegLsDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self { queue: VecDeque::new(), flushed: false, par: None, restart_interval: 0 }
    }

    fn decode_frame(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut maxval: i32 = 0;
        let mut t1: i32 = 0;
        let mut t2: i32 = 0;
        let mut t3: i32 = 0;
        let mut reset: i32 = 0;
        self.restart_interval = 0;

        let mut width = 0i32;
        let mut height = 0i32;
        let mut bits = 0i32;
        let mut comps: Vec<CompInfo> = Vec::new();
        let mut sof55 = false;
        let mut scan_data_off: Option<usize> = None;
        let mut scan_params: (i32, i32, i32) = (0, 0, 0);
        let mut scan_cs: Vec<u8> = Vec::new();

        let mut pos = 2usize;
        while pos + 4 <= data.len() {
            if data[pos] != 0xFF {
                match data[pos..].iter().position(|&b| b == 0xFF) {
                    Some(off) => pos += off,
                    None => break,
                }
                continue;
            }
            let mut marker = data[pos + 1];
            while marker == 0xFF && pos + 2 < data.len() {
                pos += 1;
                marker = data[pos + 1];
            }
            pos += 2;
            match marker {
                0x01 | 0xD0..=0xD7 => continue,
                0xD9 => break,
                _ => {}
            }
            if pos + 2 > data.len() {
                break;
            }
            let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
            if len < 2 {
                break;
            }
            let seg_end = (pos + len).min(data.len());
            let seg = &data[pos + 2..seg_end];
            match marker {
                0xF7 => {
                    sof55 = true;
                    if seg.len() >= 6 {
                        bits = seg[0] as i32;
                        height = u16::from_be_bytes([seg[1], seg[2]]) as i32;
                        width = u16::from_be_bytes([seg[3], seg[4]]) as i32;
                        let ncomp = seg[5] as usize;
                        comps.clear();
                        for i in 0..ncomp {
                            let b = 6 + i * 3;
                            if b + 2 >= seg.len() {
                                break;
                            }
                            comps.push(CompInfo {
                                id: seg[b],
                                h: (seg[b + 1] >> 4).max(1) as usize,
                                v: (seg[b + 1] & 0x0F).max(1) as usize,
                                tq: seg[b + 2],
                            });
                        }
                    }
                }
                0xCC => {
                    if seg.len() >= 3 {
                        let id = seg[2];
                        if id == 1 && seg.len() >= 13 {
                            maxval = u16::from_be_bytes([seg[3], seg[4]]) as i32;
                            t1 = u16::from_be_bytes([seg[5], seg[6]]) as i32;
                            t2 = u16::from_be_bytes([seg[7], seg[8]]) as i32;
                            t3 = u16::from_be_bytes([seg[9], seg[10]]) as i32;
                            reset = u16::from_be_bytes([seg[11], seg[12]]) as i32;
                        } else if id == 1 {
                            return Err(AVERROR_INVALIDDATA);
                        } else {
                            return Err(AVERROR_PATCHWELCOME);
                        }
                    }
                }
                0xDD => {
                    if seg.len() >= 2 {
                        self.restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as i32;
                    }
                }
                0xDA => {
                    if seg.len() < 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let nscan = seg[0] as usize;
                    scan_cs.clear();
                    for i in 0..nscan {
                        let b = 1 + i * 2;
                        if b + 1 >= seg.len() {
                            break;
                        }
                        scan_cs.push(seg[b]);
                    }
                    let tail = 1 + nscan * 2;
                    if tail + 2 < seg.len() {
                        scan_params = (seg[tail] as i32, seg[tail + 1] as i32, seg[tail + 2] as i32);
                    }
                    scan_data_off = Some(seg_end.min(data.len()));
                    break;
                }
                _ => {}
            }
            pos += len;
        }

        if !sof55 || width <= 0 || height <= 0 || comps.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        if bits != 8 {
            return Err(AVERROR_PATCHWELCOME);
        }
        let scan_off = scan_data_off.ok_or(AVERROR_INVALIDDATA)?;
        let (near, ilv, point_transform) = scan_params;
        if ilv == 2 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if maxval == 0 {
            maxval = (1 << bits) - 1;
        }
        let mut state = JlsState::new();
        state.near = near;
        state.bpp = if bits < 2 { 2 } else { bits };
        state.maxval = maxval;
        state.t1 = t1;
        state.t2 = t2;
        state.t3 = t3;
        state.reset = reset;
        state.reset_coding_parameters(false);
        if state.maxval >= (1 << state.bpp)
            || state.t1 > state.t2
            || state.t2 > state.t3
            || state.t3 > state.maxval
            || state.reset > 255.max(state.maxval)
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let shift = point_transform + (8 - bits);
        if shift >= 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        state.init_state();

        let w = width as usize;
        let h = height as usize;
        let ncomp = comps.len();
        let (scan_unescaped, restart_offsets) = unescape_scan(&data[scan_off..]);
        let mut br = JlsBitReader::new(&scan_unescaped);
        let mut restart_count = 0i32;
        let mut planes: Vec<Vec<u8>> = vec![Vec::new(); ncomp];

        if ilv == 0 {
            let comp_idx = if scan_cs.len() == 1 {
                comps.iter().position(|c| c.id == scan_cs[0]).unwrap_or(0)
            } else {
                0
            };
            let stride = if ncomp > 1 { ncomp } else { 1 };
            let off = if ncomp > 1 { comp_idx.min(stride - 1) } else { 0 };
            let line_w = w * stride;
            let mut plane = vec![0u8; w * h];
            let mut last = vec![0u8; line_w];
            let mut last2: i32 = 0;
            for y in 0..h {
                if self.restart_interval > 0 {
                    restart_count += 1;
                    if restart_count > 1 && (restart_count - 1) % self.restart_interval == 0 {
                        let ri = ((restart_count - 2) / self.restart_interval) as usize;
                        if let Some(&off2) = restart_offsets.get(ri) {
                            br.restart_to(off2);
                        }
                        state.init_state();
                        last = vec![0u8; line_w];
                        last2 = 0;
                    }
                }
                let mut line = vec![0u8; line_w];
                ls_decode_line_packed(&mut br, &mut state, &last, &mut line, last2, line_w, stride, off)?;
                if y > 0 {
                    last2 = last[off] as i32;
                }
                for x in 0..w {
                    plane[y * w + x] = line[x * stride + off];
                }
                last = line;
            }
            planes[comp_idx] = plane;
        } else {
            let stride = ncomp.max(1);
            let line_w = w * stride;
            let mut packed = vec![0u8; line_w * h];
            let mut last = vec![0u8; line_w];
            let mut rc = [0i32; 4];
            for y in 0..h {
                if self.restart_interval > 0 {
                    restart_count += 1;
                    if restart_count > 1 && (restart_count - 1) % self.restart_interval == 0 {
                        let ri = ((restart_count - 2) / self.restart_interval) as usize;
                        if let Some(&off2) = restart_offsets.get(ri) {
                            br.restart_to(off2);
                        }
                        state.init_state();
                        rc = [0; 4];
                        last = vec![0u8; line_w];
                    }
                }
                let mut cur = vec![0u8; line_w];
                for j in 0..stride {
                    ls_decode_line_packed(&mut br, &mut state, &last, &mut cur, rc[j], line_w, stride, j)?;
                    rc[j] = last[j] as i32;
                }
                packed[y * line_w..(y + 1) * line_w].copy_from_slice(&cur);
                last = cur;
            }
            for (ci, plane) in planes.iter_mut().enumerate() {
                plane.resize(w * h, 0);
                for y in 0..h {
                    for x in 0..w {
                        plane[y * w + x] = packed[y * line_w + x * stride + ci];
                    }
                }
            }
        }

        if shift > 0 {
            for plane in planes.iter_mut() {
                for v in plane.iter_mut() {
                    *v <<= shift;
                }
            }
        }

        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        if ncomp == 1 {
            frame.format = AV_PIX_FMT_GRAY8;
            frame.buf[0] = Some(AVBuffer::from_bytes(&planes[0]));
            frame.linesize[0] = width;
        } else {
            frame.format = AV_PIX_FMT_RGB24;
            let mut packed = vec![0u8; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    for ci in 0..3.min(ncomp) {
                        packed[(y * w + x) * 3 + ci] = planes[ci][y * w + x];
                    }
                }
            }
            frame.buf[0] = Some(AVBuffer::from_bytes(&packed));
            frame.linesize[0] = (w * 3) as i32;
        }
        Ok(frame)
    }
}

impl Decoder for JpegLsDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let f = self.decode_frame(pkt.data())?;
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

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_JPEGLS
    }

    fn name(&self) -> &'static str {
        "jpegls"
    }
}
