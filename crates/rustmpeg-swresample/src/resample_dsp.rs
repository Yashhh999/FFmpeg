//! Scalar resampling kernels - literal port of `resample_template.c`
//! (release/9.1) for the four internal formats, dispatched like
//! `resample_dsp.c` (`swri_resample_dsp_init`).
//!
//! The C template instantiates `resample_one`, `resample_common` and
//! `resample_linear` for S16P/S32P/FLTP/DBLP. Accumulation structure is
//! preserved exactly: `resample_common` keeps even and odd taps in two
//! accumulators (`val`, `val2`) and combines them once per output; the
//! fixed-point paths use C's wrapping integer arithmetic and final
//! shift/clip; the linear float path performs the `val += (v2 - val) *
//! inv_src_incr * frac` correction in double, like C.

use crate::convert::clipl_i32;
use crate::resample::ResampleContext;
use rustmpeg_util::{
    av_clip_int16, AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32P,
};

#[inline]
fn rd_i16(b: &[u8], i: usize) -> i16 {
    i16::from_le_bytes([b[2 * i], b[2 * i + 1]])
}
#[inline]
fn wr_i16(b: &mut [u8], i: usize, v: i16) {
    b[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn rd_i32(b: &[u8], i: usize) -> i32 {
    i32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}
#[inline]
fn wr_i32(b: &mut [u8], i: usize, v: i32) {
    b[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn rd_f32(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}
#[inline]
fn wr_f32(b: &mut [u8], i: usize, v: f32) {
    b[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn rd_f64(b: &[u8], i: usize) -> f64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[8 * i..8 * i + 8]);
    f64::from_le_bytes(a)
}
#[inline]
fn wr_f64(b: &mut [u8], i: usize, v: f64) {
    b[8 * i..8 * i + 8].copy_from_slice(&v.to_le_bytes());
}

/// `swri_resample_dsp_init`: validate that the format has scalar kernels.
pub fn swri_resample_dsp_init(format: i32) -> bool {
    matches!(
        format,
        AV_SAMPLE_FMT_S16P | AV_SAMPLE_FMT_S32P | AV_SAMPLE_FMT_FLTP | AV_SAMPLE_FMT_DBLP
    )
}

/// `resample_one` (integer fast path for filter_length == 1 && phases == 1).
pub fn resample_one(
    c: &ResampleContext,
    dst: &mut [u8],
    src: &[u8],
    dst_size: i32,
    index2: i64,
    incr: i64,
) {
    let mut index2 = index2;
    for i in 0..dst_size.max(0) as usize {
        let si = (index2 >> 32) as usize;
        match c.format {
            AV_SAMPLE_FMT_S16P => wr_i16(dst, i, rd_i16(src, si)),
            AV_SAMPLE_FMT_S32P => wr_i32(dst, i, rd_i32(src, si)),
            AV_SAMPLE_FMT_FLTP => wr_f32(dst, i, rd_f32(src, si)),
            AV_SAMPLE_FMT_DBLP => wr_f64(dst, i, rd_f64(src, si)),
            _ => {}
        }
        index2 = index2.wrapping_add(incr);
    }
}

/// `resample_common` dispatch.
pub fn resample_common(
    c: &mut ResampleContext,
    dst: &mut [u8],
    src: &[u8],
    n: i32,
    update_ctx: bool,
) -> i32 {
    match c.format {
        AV_SAMPLE_FMT_S16P => resample_common_int16(c, dst, src, n, update_ctx),
        AV_SAMPLE_FMT_S32P => resample_common_int32(c, dst, src, n, update_ctx),
        AV_SAMPLE_FMT_FLTP => resample_common_float(c, dst, src, n, update_ctx),
        AV_SAMPLE_FMT_DBLP => resample_common_double(c, dst, src, n, update_ctx),
        _ => 0,
    }
}

/// `resample_linear` dispatch.
pub fn resample_linear(
    c: &mut ResampleContext,
    dst: &mut [u8],
    src: &[u8],
    n: i32,
    update_ctx: bool,
) -> i32 {
    match c.format {
        AV_SAMPLE_FMT_S16P => resample_linear_int16(c, dst, src, n, update_ctx),
        AV_SAMPLE_FMT_S32P => resample_linear_int32(c, dst, src, n, update_ctx),
        AV_SAMPLE_FMT_FLTP => resample_linear_float(c, dst, src, n, update_ctx),
        AV_SAMPLE_FMT_DBLP => resample_linear_double(c, dst, src, n, update_ctx),
        _ => 0,
    }
}

// ------------------------------- S16 ---------------------------------------

fn resample_common_int16(
    c: &mut ResampleContext,
    dst: &mut [u8],
    src: &[u8],
    n: i32,
    update_ctx: bool,
) -> i32 {
    let filter = match &c.filter_bank {
        crate::resample::FilterBank::S16(f) => f,
        _ => return 0,
    };
    let pc = c.phase_count as i32;
    let mut index = c.index;
    let mut frac = c.frac;
    let mut sample_index: i32 = 0;
    while index >= pc {
        sample_index += 1;
        index -= pc;
    }
    for dst_index in 0..n.max(0) as usize {
        let filt = &filter[c.filter_alloc * index as usize..];
        let mut val: i32 = 1 << 14;
        let mut val2: i32 = 0;
        let mut i = 0usize;
        while i + 1 < c.filter_length {
            val = val.wrapping_add(
                rd_i16(src, sample_index as usize + i) as i32 * filt[i] as i32,
            );
            val2 = val2.wrapping_add(
                rd_i16(src, sample_index as usize + i + 1) as i32 * filt[i + 1] as i32,
            );
            i += 2;
        }
        if i < c.filter_length {
            val = val.wrapping_add(rd_i16(src, sample_index as usize + i) as i32 * filt[i] as i32);
        }
        let v = (val as i64).wrapping_add(val2 as i64) >> 15;
        wr_i16(dst, dst_index, av_clip_int16(v as i32));
        frac += c.dst_incr_mod;
        index += c.dst_incr_div;
        if frac >= c.src_incr {
            frac -= c.src_incr;
            index += 1;
        }
        while index >= pc {
            sample_index += 1;
            index -= pc;
        }
    }
    if update_ctx {
        c.frac = frac;
        c.index = index;
    }
    sample_index
}

fn resample_linear_int16(
    c: &mut ResampleContext,
    dst: &mut [u8],
    src: &[u8],
    n: i32,
    update_ctx: bool,
) -> i32 {
    let filter = match &c.filter_bank {
        crate::resample::FilterBank::S16(f) => f,
        _ => return 0,
    };
    let pc = c.phase_count as i32;
    let src_incr = c.src_incr;
    let mut index = c.index;
    let mut frac = c.frac;
    let mut sample_index: i32 = 0;
    while index >= pc {
        sample_index += 1;
        index -= pc;
    }
    for dst_index in 0..n.max(0) as usize {
        let filt = &filter[c.filter_alloc * index as usize..];
        let mut val: u32 = 1 << 14;
        let mut v2: u32 = 1 << 14;
        for i in 0..c.filter_length {
            val = val.wrapping_add(
                (rd_i16(src, sample_index as usize + i) as i32 * filt[i] as i32) as u32,
            );
            v2 = v2.wrapping_add(
                (rd_i16(src, sample_index as usize + i) as i32
                    * filt[i + c.filter_alloc] as i32) as u32,
            );
        }
        let diff = (v2.wrapping_sub(val)) as i32;
        let rhs = (diff as i64) * (frac as i64) / (src_incr as i64);
        val = (val as i64).wrapping_add(rhs) as u32;
        wr_i16(dst, dst_index, av_clip_int16((val as i32) >> 15));
        frac += c.dst_incr_mod;
        index += c.dst_incr_div;
        if frac >= c.src_incr {
            frac -= c.src_incr;
            index += 1;
        }
        while index >= pc {
            sample_index += 1;
            index -= pc;
        }
    }
    if update_ctx {
        c.frac = frac;
        c.index = index;
    }
    sample_index
}

// ------------------------------- S32 ---------------------------------------

fn resample_common_int32(
    c: &mut ResampleContext,
    dst: &mut [u8],
    src: &[u8],
    n: i32,
    update_ctx: bool,
) -> i32 {
    let filter = match &c.filter_bank {
        crate::resample::FilterBank::S32(f) => f,
        _ => return 0,
    };
    let pc = c.phase_count as i32;
    let mut index = c.index;
    let mut frac = c.frac;
    let mut sample_index: i32 = 0;
    while index >= pc {
        sample_index += 1;
        index -= pc;
    }
    for dst_index in 0..n.max(0) as usize {
        let filt = &filter[c.filter_alloc * index as usize..];
        let mut val: i64 = 1 << 29;
        let mut val2: i64 = 0;
        let mut i = 0usize;
        while i + 1 < c.filter_length {
            val = val.wrapping_add(rd_i32(src, sample_index as usize + i) as i64 * filt[i] as i64);
            val2 = val2
                .wrapping_add(rd_i32(src, sample_index as usize + i + 1) as i64 * filt[i + 1] as i64);
            i += 2;
        }
        if i < c.filter_length {
            val = val.wrapping_add(rd_i32(src, sample_index as usize + i) as i64 * filt[i] as i64);
        }
        wr_i32(dst, dst_index, clipl_i32(val.wrapping_add(val2) >> 30));
        frac += c.dst_incr_mod;
        index += c.dst_incr_div;
        if frac >= c.src_incr {
            frac -= c.src_incr;
            index += 1;
        }
        while index >= pc {
            sample_index += 1;
            index -= pc;
        }
    }
    if update_ctx {
        c.frac = frac;
        c.index = index;
    }
    sample_index
}

fn resample_linear_int32(
    c: &mut ResampleContext,
    dst: &mut [u8],
    src: &[u8],
    n: i32,
    update_ctx: bool,
) -> i32 {
    let filter = match &c.filter_bank {
        crate::resample::FilterBank::S32(f) => f,
        _ => return 0,
    };
    let pc = c.phase_count as i32;
    let src_incr = c.src_incr;
    let mut index = c.index;
    let mut frac = c.frac;
    let mut sample_index: i32 = 0;
    while index >= pc {
        sample_index += 1;
        index -= pc;
    }
    for dst_index in 0..n.max(0) as usize {
        let filt = &filter[c.filter_alloc * index as usize..];
        let mut val: u64 = 1 << 29;
        let mut v2: u64 = 1 << 29;
        for i in 0..c.filter_length {
            val = val.wrapping_add(
                (rd_i32(src, sample_index as usize + i) as i64 * filt[i] as i64) as u64,
            );
            v2 = v2.wrapping_add(
                (rd_i32(src, sample_index as usize + i) as i64
                    * filt[i + c.filter_alloc] as i64) as u64,
            );
        }
        let diff = v2.wrapping_sub(val) as i64;
        let rhs = (diff / src_incr as i64) * frac as i64;
        val = (val as i64).wrapping_add(rhs) as u64;
        wr_i32(dst, dst_index, clipl_i32((val as i64) >> 30));
        frac += c.dst_incr_mod;
        index += c.dst_incr_div;
        if frac >= c.src_incr {
            frac -= c.src_incr;
            index += 1;
        }
        while index >= pc {
            sample_index += 1;
            index -= pc;
        }
    }
    if update_ctx {
        c.frac = frac;
        c.index = index;
    }
    sample_index
}

// ------------------------------- FLT ---------------------------------------

fn resample_common_float(
    c: &mut ResampleContext,
    dst: &mut [u8],
    src: &[u8],
    n: i32,
    update_ctx: bool,
) -> i32 {
    let filter = match &c.filter_bank {
        crate::resample::FilterBank::Flt(f) => f,
        _ => return 0,
    };
    let pc = c.phase_count as i32;
    let mut index = c.index;
    let mut frac = c.frac;
    let mut sample_index: i32 = 0;
    while index >= pc {
        sample_index += 1;
        index -= pc;
    }
    for dst_index in 0..n.max(0) as usize {
        let filt = &filter[c.filter_alloc * index as usize..];
        let mut val: f32 = 0.0;
        let mut val2: f32 = 0.0;
        let mut i = 0usize;
        while i + 1 < c.filter_length {
            val += rd_f32(src, sample_index as usize + i) * filt[i];
            val2 += rd_f32(src, sample_index as usize + i + 1) * filt[i + 1];
            i += 2;
        }
        if i < c.filter_length {
            val += rd_f32(src, sample_index as usize + i) * filt[i];
        }
        wr_f32(dst, dst_index, val + val2);
        frac += c.dst_incr_mod;
        index += c.dst_incr_div;
        if frac >= c.src_incr {
            frac -= c.src_incr;
            index += 1;
        }
        while index >= pc {
            sample_index += 1;
            index -= pc;
        }
    }
    if update_ctx {
        c.frac = frac;
        c.index = index;
    }
    sample_index
}

fn resample_linear_float(
    c: &mut ResampleContext,
    dst: &mut [u8],
    src: &[u8],
    n: i32,
    update_ctx: bool,
) -> i32 {
    let filter = match &c.filter_bank {
        crate::resample::FilterBank::Flt(f) => f,
        _ => return 0,
    };
    let pc = c.phase_count as i32;
    let inv_src_incr = 1.0f64 / c.src_incr as f64;
    let mut index = c.index;
    let mut frac = c.frac;
    let mut sample_index: i32 = 0;
    while index >= pc {
        sample_index += 1;
        index -= pc;
    }
    for dst_index in 0..n.max(0) as usize {
        let filt = &filter[c.filter_alloc * index as usize..];
        let mut val: f32 = 0.0;
        let mut v2: f32 = 0.0;
        for i in 0..c.filter_length {
            val += rd_f32(src, sample_index as usize + i) * filt[i];
            v2 += rd_f32(src, sample_index as usize + i) * filt[i + c.filter_alloc];
        }
        let rhs = ((v2 - val) as f64) * inv_src_incr * frac as f64;
        val = (val as f64 + rhs) as f32;
        wr_f32(dst, dst_index, val);
        frac += c.dst_incr_mod;
        index += c.dst_incr_div;
        if frac >= c.src_incr {
            frac -= c.src_incr;
            index += 1;
        }
        while index >= pc {
            sample_index += 1;
            index -= pc;
        }
    }
    if update_ctx {
        c.frac = frac;
        c.index = index;
    }
    sample_index
}

// ------------------------------- DBL ---------------------------------------

fn resample_common_double(
    c: &mut ResampleContext,
    dst: &mut [u8],
    src: &[u8],
    n: i32,
    update_ctx: bool,
) -> i32 {
    let filter = match &c.filter_bank {
        crate::resample::FilterBank::Dbl(f) => f,
        _ => return 0,
    };
    let pc = c.phase_count as i32;
    let mut index = c.index;
    let mut frac = c.frac;
    let mut sample_index: i32 = 0;
    while index >= pc {
        sample_index += 1;
        index -= pc;
    }
    for dst_index in 0..n.max(0) as usize {
        let filt = &filter[c.filter_alloc * index as usize..];
        let mut val: f64 = 0.0;
        let mut val2: f64 = 0.0;
        let mut i = 0usize;
        while i + 1 < c.filter_length {
            val += rd_f64(src, sample_index as usize + i) * filt[i];
            val2 += rd_f64(src, sample_index as usize + i + 1) * filt[i + 1];
            i += 2;
        }
        if i < c.filter_length {
            val += rd_f64(src, sample_index as usize + i) * filt[i];
        }
        wr_f64(dst, dst_index, val + val2);
        frac += c.dst_incr_mod;
        index += c.dst_incr_div;
        if frac >= c.src_incr {
            frac -= c.src_incr;
            index += 1;
        }
        while index >= pc {
            sample_index += 1;
            index -= pc;
        }
    }
    if update_ctx {
        c.frac = frac;
        c.index = index;
    }
    sample_index
}

fn resample_linear_double(
    c: &mut ResampleContext,
    dst: &mut [u8],
    src: &[u8],
    n: i32,
    update_ctx: bool,
) -> i32 {
    let filter = match &c.filter_bank {
        crate::resample::FilterBank::Dbl(f) => f,
        _ => return 0,
    };
    let pc = c.phase_count as i32;
    let inv_src_incr = 1.0f64 / c.src_incr as f64;
    let mut index = c.index;
    let mut frac = c.frac;
    let mut sample_index: i32 = 0;
    while index >= pc {
        sample_index += 1;
        index -= pc;
    }
    for dst_index in 0..n.max(0) as usize {
        let filt = &filter[c.filter_alloc * index as usize..];
        let mut val: f64 = 0.0;
        let mut v2: f64 = 0.0;
        for i in 0..c.filter_length {
            val += rd_f64(src, sample_index as usize + i) * filt[i];
            v2 += rd_f64(src, sample_index as usize + i) * filt[i + c.filter_alloc];
        }
        val += (v2 - val) * inv_src_incr * frac as f64;
        wr_f64(dst, dst_index, val);
        frac += c.dst_incr_mod;
        index += c.dst_incr_div;
        if frac >= c.src_incr {
            frac -= c.src_incr;
            index += 1;
        }
        while index >= pc {
            sample_index += 1;
            index -= pc;
        }
    }
    if update_ctx {
        c.frac = frac;
        c.index = index;
    }
    sample_index
}
