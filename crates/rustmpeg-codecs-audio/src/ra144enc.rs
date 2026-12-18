//! RealAudio 1.0 (14.4K) encoder - port of ra144enc.c.
//!
//! The helpers from ra144.c that the encoder calls (LPC evaluation, RMS,
//! interpolation, subblock synthesis) are ported here as private functions so
//! the encoder stays self-contained; the shared codebooks live in
//! `ra144_tables.rs`.

use crate::lpc::{
    FfLpcType, LpcContext, MAX_LPC_ORDER, ORDER_METHOD_EST, ff_lpc_calc_coefs, ff_lpc_init,
};
use crate::ra144_tables::*;
use rustmpeg_bitstream::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RA_144;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const LPC_ORDER: usize = 10;
const NBLOCKS: usize = 4;
const BLOCKSIZE: usize = 40;
const BUFFERSIZE: usize = 146;
const FIXED_CB_SIZE: usize = 128;
const FRAME_SIZE: usize = 20;
const AVERROR_EINVAL: i32 = -22;

/// `ff_sqrt` (mathops.h): exact integer square root.
fn ff_sqrt(x: u32) -> u32 {
    let mut r = (x as f64).sqrt() as u32;
    while (r as u64 + 1) * (r as u64 + 1) <= u64::from(x) {
        r += 1;
    }
    while u64::from(r) * u64::from(r) > u64::from(x) {
        r -= 1;
    }
    r
}

/// `ff_t_sqrt` (ra144.c): sqrt(x << 24) for x fitting 20 bits.
fn t_sqrt(mut x: u32) -> i32 {
    let mut s = 2;
    while x > 0xFFF {
        s += 1;
        x >>= 2;
    }
    (ff_sqrt(x << 20) << s) as i32
}

/// `ff_eval_coefs`.
fn eval_coefs(coefs: &mut [i32; LPC_ORDER], refl: &[i32; LPC_ORDER]) {
    let mut buffer = [0i32; LPC_ORDER];
    let mut b1_is_buffer = true;
    for i in 0..LPC_ORDER {
        if b1_is_buffer {
            buffer[i] = refl[i] * 16;
            for j in 0..i {
                buffer[j] = ((refl[i] as u32).wrapping_mul(coefs[i - j - 1] as u32) as i32 >> 12)
                    + coefs[j];
            }
        } else {
            coefs[i] = refl[i] * 16;
            for j in 0..i {
                coefs[j] = ((refl[i] as u32).wrapping_mul(buffer[i - j - 1] as u32) as i32 >> 12)
                    + buffer[j];
            }
        }
        b1_is_buffer = !b1_is_buffer;
    }
    for v in coefs.iter_mut() {
        *v >>= 4;
    }
}

/// `ff_eval_refl`: returns true when a reflection coefficient overflows.
fn eval_refl(refl: &mut [i32; LPC_ORDER], coefs: &[i16; LPC_ORDER]) -> bool {
    let mut buffer1 = [0i32; LPC_ORDER];
    let mut buffer2 = [0i32; LPC_ORDER];
    for i in 0..LPC_ORDER {
        buffer2[i] = coefs[i] as i32;
    }
    refl[LPC_ORDER - 1] = buffer2[LPC_ORDER - 1];
    if (buffer2[LPC_ORDER - 1] as u32).wrapping_add(0x1000) > 0x1FFF {
        return true;
    }
    let mut bp1 = &mut buffer1;
    let mut bp2 = &mut buffer2;
    for i in (0..LPC_ORDER - 1).rev() {
        let mut b = 0x1000 - ((bp2[i + 1] * bp2[i + 1]) >> 12);
        if b == 0 {
            b = -2;
        }
        b = 0x1000000 / b;
        for j in 0..=i {
            bp1[j] = ((bp2[j]
                - (((refl[i + 1] as u32).wrapping_mul(bp2[i - j] as u32) as i32) >> 12))
                * b as u32 as i32)
                >> 12;
        }
        if (bp1[i] as u32).wrapping_add(0x1000) > 0x1FFF {
            return true;
        }
        refl[i] = bp1[i];
        std::mem::swap(&mut bp1, &mut bp2);
    }
    false
}

/// `ff_rms`.
fn rms(data: &[i32; LPC_ORDER]) -> u32 {
    let mut res: u32 = 0x10000;
    let mut b = LPC_ORDER as i32;
    for &d in data {
        let x = 0x1000000i32.wrapping_sub(d.wrapping_mul(d));
        res = (((x >> 12) as u32).wrapping_mul(res)) >> 12;
        if res == 0 {
            return 0;
        }
        while res <= 0x3FFF {
            b += 1;
            res <<= 2;
        }
    }
    (t_sqrt(res) >> b) as u32
}

/// `ff_irms` with the scalar product inlined.
fn irms(data: &[i16]) -> i32 {
    let mut sum: i32 = 0;
    for &v in data.iter().take(BLOCKSIZE) {
        sum = sum.wrapping_add((v as i32).wrapping_mul(v as i32));
    }
    let sum = sum as u32;
    if sum == 0 {
        return 0;
    }
    (0x2000_0000u32 / (t_sqrt(sum) as u32 >> 8)) as i32
}

/// `ff_rescale_rms`.
fn rescale_rms(rms: u32, energy: u32) -> u32 {
    (rms.wrapping_mul(energy)) >> 10
}

/// `ff_copy_and_dup`.
fn copy_and_dup(target: &mut [i16], source: &[i16], offset: usize) {
    let src = &source[BUFFERSIZE - offset..];
    let n = BLOCKSIZE.min(offset);
    target[..n].copy_from_slice(&src[..n]);
    if offset < BLOCKSIZE {
        target[offset..BLOCKSIZE].copy_from_slice(&src[..BLOCKSIZE - offset]);
    }
}

/// `quantize`: nearest element of a sorted table.
fn quantize(value: i32, table: &[i16], size: usize) -> i32 {
    let mut low = 0usize;
    let mut high = size - 1;
    loop {
        let index = (low + high) >> 1;
        let error = table[index] as i32 - value;
        if index == low {
            return if table[high] as i32 + error > value {
                low as i32
            } else {
                high as i32
            };
        }
        if error > 0 {
            high = index;
        } else {
            low = index;
        }
    }
}

/// The ten reflection-coefficient codebooks (`ff_lpc_refl_cb`).
fn lpc_refl_cb(i: usize) -> &'static [i16] {
    match i {
        0 => &RA144_LPC_REFL_CB1,
        1 => &RA144_LPC_REFL_CB2,
        2 => &RA144_LPC_REFL_CB3,
        3 => &RA144_LPC_REFL_CB4,
        4 => &RA144_LPC_REFL_CB5,
        5 => &RA144_LPC_REFL_CB6,
        6 => &RA144_LPC_REFL_CB7,
        7 => &RA144_LPC_REFL_CB8,
        8 => &RA144_LPC_REFL_CB9,
        _ => &RA144_LPC_REFL_CB10,
    }
}

/// `ff_celp_lp_synthesis_filter` (integer variant, celp_filters.c).
#[allow(clippy::too_many_arguments)]
fn celp_lp_synthesis_filter(
    out: &mut [i16],
    out_off: usize,
    filter_coeffs: &[i16],
    input: &[i16],
    buffer_length: usize,
    filter_length: usize,
    stop_on_overflow: bool,
    shift: i32,
    rounder: i32,
) -> bool {
    for n in 0..buffer_length {
        let mut sum = rounder;
        for i in 1..=filter_length {
            let prod = (filter_coeffs[i - 1] as i32).wrapping_mul(out[out_off + n - i] as i32);
            sum = sum.wrapping_sub(prod as u32 as i32);
        }
        let sum1 = ((sum >> 12) + input[n] as i32) >> shift;
        let sum = sum1.clamp(i16::MIN as i32, i16::MAX as i32);
        if stop_on_overflow && sum != sum1 {
            return true;
        }
        out[out_off + n] = sum as i16;
    }
    false
}

/// `ff_celp_lp_synthesis_filterf` (float variant), operating at `off` inside
/// `out` so the filter history is `out[off-i]`.
fn celp_lp_synthesis_filterf(
    out: &mut [f32],
    off: usize,
    filter_coeffs: &[f32],
    input: &[f32],
    buffer_length: usize,
    filter_length: usize,
) {
    let a = filter_coeffs[0];
    let mut b = filter_coeffs[1];
    let mut c = filter_coeffs[2];
    b -= filter_coeffs[0] * filter_coeffs[0];
    c -= filter_coeffs[1] * filter_coeffs[0];
    c -= filter_coeffs[0] * b;

    debug_assert!(filter_length & 1 == 0 && filter_length >= 4);

    let mut old_out0 = out[off - 4];
    let mut old_out1 = out[off - 3];
    let mut old_out2 = out[off - 2];
    let mut old_out3 = out[off - 1];
    let mut n = 0usize;
    while n <= buffer_length - 4 {
        let mut out0 = input[n];
        let mut out1 = input[n + 1];
        let mut out2 = input[n + 2];
        let mut out3 = input[n + 3];

        out0 -= filter_coeffs[2] * old_out1;
        out1 -= filter_coeffs[2] * old_out2;
        out2 -= filter_coeffs[2] * old_out3;

        out0 -= filter_coeffs[1] * old_out2;
        out1 -= filter_coeffs[1] * old_out3;

        out0 -= filter_coeffs[0] * old_out3;

        let mut val = filter_coeffs[3];

        out0 -= val * old_out0;
        out1 -= val * old_out1;
        out2 -= val * old_out2;
        out3 -= val * old_out3;

        let mut i = 5;
        while i < filter_length {
            old_out3 = out[off + n - i];
            val = filter_coeffs[i - 1];

            out0 -= val * old_out3;
            out1 -= val * old_out0;
            out2 -= val * old_out1;
            out3 -= val * old_out2;

            old_out2 = out[off + n - i - 1];

            val = filter_coeffs[i];

            out0 -= val * old_out2;
            out1 -= val * old_out3;
            out2 -= val * old_out0;
            out3 -= val * old_out1;

            std::mem::swap(&mut old_out0, &mut old_out2);
            old_out1 = old_out3;
            i += 2;
        }

        let tmp0 = out0;
        let tmp1 = out1;
        let tmp2 = out2;

        out3 -= a * tmp2;
        out2 -= a * tmp1;
        out1 -= a * tmp0;

        out3 -= b * tmp1;
        out2 -= b * tmp0;

        out3 -= c * tmp0;

        out[off + n] = out0;
        out[off + n + 1] = out1;
        out[off + n + 2] = out2;
        out[off + n + 3] = out3;

        old_out0 = out0;
        old_out1 = out1;
        old_out2 = out2;
        old_out3 = out3;

        n += 4;
    }

    for nn in n..buffer_length {
        let mut v = input[nn];
        for i in 1..=filter_length {
            v -= filter_coeffs[i - 1] * out[off + nn - i];
        }
        out[off + nn] = v;
    }
}

/// `orthogonalize`.
fn orthogonalize(v: &mut [f32], u: &[f32]) {
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for i in 0..BLOCKSIZE {
        num += v[i] * u[i];
        den += u[i] * u[i];
    }
    num /= den;
    for i in 0..BLOCKSIZE {
        v[i] -= num * u[i];
    }
}

/// `get_match_score`; `work` is the full `LPC_ORDER + BLOCKSIZE` buffer.
#[allow(clippy::too_many_arguments)]
fn get_match_score(
    work: &mut [f32],
    coefs: &[f32; LPC_ORDER],
    vect: &[f32],
    ortho1: Option<&[f32]>,
    ortho2: Option<&[f32]>,
    data: &[f32],
    score: &mut f32,
    gain: &mut f32,
) {
    celp_lp_synthesis_filterf(work, LPC_ORDER, coefs, vect, BLOCKSIZE, LPC_ORDER);
    {
        let w = &mut work[LPC_ORDER..LPC_ORDER + BLOCKSIZE];
        if let Some(o) = ortho1 {
            orthogonalize(w, o);
        }
        if let Some(o) = ortho2 {
            orthogonalize(w, o);
        }
    }
    let mut cc = 0.0f32;
    let mut g = 0.0f32;
    for i in 0..BLOCKSIZE {
        g += work[LPC_ORDER + i] * work[LPC_ORDER + i];
        cc += data[i] * work[LPC_ORDER + i];
    }
    if cc <= 0.0 {
        *score = 0.0;
        return;
    }
    *gain = cc / g;
    *score = *gain * cc;
}

/// `create_adapt_vect`.
fn create_adapt_vect(vect: &mut [f32; BLOCKSIZE], cb: &[i16], lag: usize) {
    let cb = &cb[BUFFERSIZE - lag..];
    for i in 0..BLOCKSIZE.min(lag) {
        vect[i] = cb[i] as f32;
    }
    if lag < BLOCKSIZE {
        for i in 0..BLOCKSIZE - lag {
            vect[lag + i] = cb[i] as f32;
        }
    }
}

/// `adaptive_cb_search`.
fn adaptive_cb_search(
    adapt_cb: &[i16],
    work: &mut [f32],
    coefs: &[f32; LPC_ORDER],
    data: &mut [f32; BLOCKSIZE],
) -> i32 {
    let mut best_score = 0.0f32;
    let mut best_vect = 0usize;
    let mut best_gain = 0.0f32;
    let mut exc = [0f32; BLOCKSIZE];

    for i in (BLOCKSIZE / 2)..=BUFFERSIZE {
        create_adapt_vect(&mut exc, adapt_cb, i);
        let mut score = 0.0f32;
        let mut gain = 0.0f32;
        get_match_score(work, coefs, &exc, None, None, data, &mut score, &mut gain);
        if score > best_score {
            best_score = score;
            best_vect = i;
            best_gain = gain;
        }
    }
    if best_score == 0.0 {
        return 0;
    }

    create_adapt_vect(&mut exc, adapt_cb, best_vect);
    celp_lp_synthesis_filterf(work, LPC_ORDER, coefs, &exc, BLOCKSIZE, LPC_ORDER);
    for i in 0..BLOCKSIZE {
        data[i] -= best_gain * work[LPC_ORDER + i];
    }
    best_vect as i32 - (BLOCKSIZE / 2) as i32 + 1
}

/// `find_best_vect`.
fn find_best_vect(
    work: &mut [f32],
    coefs: &[f32; LPC_ORDER],
    cb: &[[i8; BLOCKSIZE]; FIXED_CB_SIZE],
    ortho1: Option<&[f32]>,
    ortho2: Option<&[f32]>,
    data: &[f32],
    idx: &mut i32,
    gain: &mut f32,
) {
    let mut best_score = 0.0f32;
    *idx = 0;
    *gain = 0.0;
    let mut vect = [0f32; BLOCKSIZE];
    for i in 0..FIXED_CB_SIZE {
        for j in 0..BLOCKSIZE {
            vect[j] = cb[i][j] as f32;
        }
        let mut score = 0.0f32;
        let mut g = 0.0f32;
        get_match_score(work, coefs, &vect, ortho1, ortho2, data, &mut score, &mut g);
        if score > best_score {
            best_score = score;
            *idx = i as i32;
            *gain = g;
        }
    }
}

/// `fixed_cb_search`.
fn fixed_cb_search(
    work: &mut [f32],
    coefs: &[f32; LPC_ORDER],
    data: &mut [f32; BLOCKSIZE],
    cba_idx: i32,
    cb1_idx: &mut i32,
    cb2_idx: &mut i32,
) {
    let mut cba_vect = [0f32; BLOCKSIZE];
    let mut cb1_vect = [0f32; BLOCKSIZE];
    let mut vect = [0f32; BLOCKSIZE];

    if cba_idx != 0 {
        cba_vect.copy_from_slice(&work[LPC_ORDER..LPC_ORDER + BLOCKSIZE]);
    }

    let mut gain = 0.0f32;
    find_best_vect(
        work,
        coefs,
        &RA144_CB1_VECTS,
        if cba_idx != 0 { Some(&cba_vect) } else { None },
        None,
        data,
        cb1_idx,
        &mut gain,
    );

    let ortho_cb1;
    if gain != 0.0 {
        for i in 0..BLOCKSIZE {
            vect[i] = RA144_CB1_VECTS[*cb1_idx as usize][i] as f32;
        }
        celp_lp_synthesis_filterf(work, LPC_ORDER, coefs, &vect, BLOCKSIZE, LPC_ORDER);
        if cba_idx != 0 {
            orthogonalize(&mut work[LPC_ORDER..LPC_ORDER + BLOCKSIZE], &cba_vect);
        }
        for i in 0..BLOCKSIZE {
            data[i] -= gain * work[LPC_ORDER + i];
        }
        cb1_vect.copy_from_slice(&work[LPC_ORDER..LPC_ORDER + BLOCKSIZE]);
        ortho_cb1 = true;
    } else {
        ortho_cb1 = false;
    }

    find_best_vect(
        work,
        coefs,
        &RA144_CB2_VECTS,
        if cba_idx != 0 { Some(&cba_vect) } else { None },
        if ortho_cb1 { Some(&cb1_vect) } else { None },
        data,
        cb2_idx,
        &mut gain,
    );
}

/// `RA144Context` subset used by the encoder.
struct Ra144Context {
    old_energy: u32,
    lpc_refl_rms: [u32; 2],
    lpc_coef: [[i32; LPC_ORDER]; 2],
    curr_block: [i16; NBLOCKS * BLOCKSIZE],
    curr_sblock: [i16; LPC_ORDER + BLOCKSIZE],
    adapt_cb: [i16; BUFFERSIZE + 2],
    buffer_a: [i16; 48],
    lpc_ctx: LpcContext,
    last_frame: bool,
}

impl Ra144Context {
    fn new() -> Self {
        Self {
            old_energy: 0,
            lpc_refl_rms: [0; 2],
            lpc_coef: [[0; LPC_ORDER]; 2],
            curr_block: [0; NBLOCKS * BLOCKSIZE],
            curr_sblock: [0; LPC_ORDER + BLOCKSIZE],
            adapt_cb: [0; BUFFERSIZE + 2],
            buffer_a: [0; 48],
            lpc_ctx: LpcContext::new(),
            last_frame: false,
        }
    }

    /// `ff_interp`.
    fn interp(&self, out: &mut [i16; LPC_ORDER], a: i32, copyold: usize, energy: u32) -> u32 {
        let b = NBLOCKS as i32 - a;
        for i in 0..LPC_ORDER {
            let v = (a as u32)
                .wrapping_mul(self.lpc_coef[0][i] as u32)
                .wrapping_add((b as u32).wrapping_mul(self.lpc_coef[1][i] as u32));
            out[i] = (v >> 2) as i16;
        }
        let mut work = [0i32; LPC_ORDER];
        if eval_refl(&mut work, out) {
            for i in 0..LPC_ORDER {
                out[i] = self.lpc_coef[copyold][i] as i16;
            }
            rescale_rms(self.lpc_refl_rms[copyold], energy)
        } else {
            rescale_rms(rms(&work), energy)
        }
    }

    /// `add_wav` + the buffer bookkeeping of `ff_subblock_synthesis`.
    fn add_wav(
        dest: &mut [i16],
        n: usize,
        skip_first: bool,
        m: &[i32; 3],
        s1: Option<&[i16]>,
        s2: &[i8; BLOCKSIZE],
        s3: &[i8; BLOCKSIZE],
    ) {
        let mut v = [0i32; 3];
        for i in (if skip_first { 0 } else { 1 })..3 {
            v[i] = ((RA144_GAIN_VAL_TAB[n][i] as i32 as u32).wrapping_mul(m[i] as u32)
                >> RA144_GAIN_EXP_TAB[n]) as i32;
        }
        if v[0] != 0 {
            let s1 = s1.expect("adaptive vector present when v[0] != 0");
            for i in 0..BLOCKSIZE {
                let sum = (s1[i] as i32 as u32)
                    .wrapping_mul(v[0] as u32)
                    .wrapping_add((s2[i] as i32).wrapping_mul(v[1]) as u32)
                    .wrapping_add((s3[i] as i32).wrapping_mul(v[2]) as u32);
                dest[i] = ((sum as i32) >> 12) as i16;
            }
        } else {
            for i in 0..BLOCKSIZE {
                dest[i] = ((s2[i] as i32 * v[1] + s3[i] as i32 * v[2]) >> 12) as i16;
            }
        }
    }

    /// `ff_subblock_synthesis`.
    #[allow(clippy::too_many_arguments)]
    fn subblock_synthesis(
        &mut self,
        lpc_coefs: &[i16; LPC_ORDER],
        cba_idx_in: i32,
        cb1_idx: usize,
        cb2_idx: usize,
        gval: i32,
        gain: usize,
    ) {
        let mut m = [0i32; 3];
        let mut cba_idx = cba_idx_in;
        if cba_idx != 0 {
            cba_idx += (BLOCKSIZE / 2 - 1) as i32;
            copy_and_dup(&mut self.buffer_a, &self.adapt_cb, cba_idx as usize);
            m[0] = ((irms(&self.buffer_a) as u32).wrapping_mul(gval as u32) >> 12) as i32;
        }
        m[1] = ((RA144_CB1_BASE[cb1_idx] as i32).wrapping_mul(gval)) >> 8;
        m[2] = ((RA144_CB2_BASE[cb2_idx] as i32).wrapping_mul(gval)) >> 8;

        self.adapt_cb
            .copy_within(BLOCKSIZE..BLOCKSIZE + (BUFFERSIZE - BLOCKSIZE), 0);
        let block_off = BUFFERSIZE - BLOCKSIZE;
        let mut block = [0i16; BLOCKSIZE];
        let s1: Option<&[i16]> = if cba_idx != 0 {
            Some(&self.buffer_a)
        } else {
            None
        };
        Self::add_wav(
            &mut block,
            gain,
            cba_idx != 0,
            &m,
            s1,
            &RA144_CB1_VECTS[cb1_idx],
            &RA144_CB2_VECTS[cb2_idx],
        );
        self.adapt_cb[block_off..block_off + BLOCKSIZE].copy_from_slice(&block);

        self.curr_sblock
            .copy_within(BLOCKSIZE..BLOCKSIZE + LPC_ORDER, 0);
        let overflow = celp_lp_synthesis_filter(
            &mut self.curr_sblock,
            LPC_ORDER,
            lpc_coefs,
            &block,
            BLOCKSIZE,
            LPC_ORDER,
            true,
            0,
            0xFFF,
        );
        if overflow {
            self.curr_sblock = [0; LPC_ORDER + BLOCKSIZE];
        }
    }
}

/// One subblock of the current frame (`ra144_encode_subblock`).
fn ra144_encode_subblock(
    ractx: &mut Ra144Context,
    sblock_data: &[i16; BLOCKSIZE],
    lpc_coefs: &[i16; LPC_ORDER],
    rms_v: u32,
    pb: &mut PutBitContext,
) {
    let mut data = [0f32; BLOCKSIZE];
    let mut work = [0f32; LPC_ORDER + BLOCKSIZE];
    let mut coefs = [0f32; LPC_ORDER];
    let mut zero = [0f32; BLOCKSIZE];
    let mut cba = [0f32; BLOCKSIZE];
    let mut cb1 = [0f32; BLOCKSIZE];
    let mut cb2 = [0f32; BLOCKSIZE];

    for i in 0..LPC_ORDER {
        work[i] = ractx.curr_sblock[BLOCKSIZE + i] as f32;
        coefs[i] = lpc_coefs[i] as f32 * (1.0 / 4096.0);
    }

    celp_lp_synthesis_filterf(&mut work, LPC_ORDER, &coefs, &data, BLOCKSIZE, LPC_ORDER);
    for i in 0..BLOCKSIZE {
        zero[i] = work[LPC_ORDER + i];
        data[i] = sblock_data[i] as f32 - zero[i];
    }

    work[..LPC_ORDER].fill(0.0);

    let cba_idx = adaptive_cb_search(&ractx.adapt_cb, &mut work, &coefs, &mut data);
    let mut m = [0i32; 3];
    if cba_idx != 0 {
        cba.copy_from_slice(&work[LPC_ORDER..LPC_ORDER + BLOCKSIZE]);
        copy_and_dup(
            &mut ractx.buffer_a,
            &ractx.adapt_cb,
            (cba_idx + (BLOCKSIZE / 2) as i32 - 1) as usize,
        );
        m[0] = ((irms(&ractx.buffer_a) as u32).wrapping_mul(rms_v) >> 12) as i32;
    }

    let mut cb1_idx = 0i32;
    let mut cb2_idx = 0i32;
    fixed_cb_search(
        &mut work,
        &coefs,
        &mut data,
        cba_idx,
        &mut cb1_idx,
        &mut cb2_idx,
    );

    for i in 0..BLOCKSIZE {
        cb1[i] = RA144_CB1_VECTS[cb1_idx as usize][i] as f32;
        cb2[i] = RA144_CB2_VECTS[cb2_idx as usize][i] as f32;
    }
    celp_lp_synthesis_filterf(&mut work, LPC_ORDER, &coefs, &cb1, BLOCKSIZE, LPC_ORDER);
    cb1.copy_from_slice(&work[LPC_ORDER..LPC_ORDER + BLOCKSIZE]);
    m[1] = ((RA144_CB1_BASE[cb1_idx as usize] as u32).wrapping_mul(rms_v) >> 8) as i32;
    celp_lp_synthesis_filterf(&mut work, LPC_ORDER, &coefs, &cb2, BLOCKSIZE, LPC_ORDER);
    cb2.copy_from_slice(&work[LPC_ORDER..LPC_ORDER + BLOCKSIZE]);
    m[2] = ((RA144_CB2_BASE[cb2_idx as usize] as u32).wrapping_mul(rms_v) >> 8) as i32;

    let mut best_error = f32::MAX;
    let mut gain = 0usize;
    for n in 0..256 {
        let exp = RA144_GAIN_EXP_TAB[n];
        let g1 = (((RA144_GAIN_VAL_TAB[n][1] as i32).wrapping_mul(m[1]) >> exp) as f64
            * (1.0 / 4096.0)) as f32;
        let g2 = (((RA144_GAIN_VAL_TAB[n][2] as i32).wrapping_mul(m[2]) >> exp) as f64
            * (1.0 / 4096.0)) as f32;
        let mut error = 0f32;
        if cba_idx != 0 {
            let g0 = (((RA144_GAIN_VAL_TAB[n][0] as i32).wrapping_mul(m[0]) >> exp) as f64
                * (1.0 / 4096.0)) as f32;
            for i in 0..BLOCKSIZE {
                data[i] = zero[i] + g0 * cba[i] + g1 * cb1[i] + g2 * cb2[i];
                error += (data[i] - sblock_data[i] as f32) * (data[i] - sblock_data[i] as f32);
            }
        } else {
            for i in 0..BLOCKSIZE {
                data[i] = zero[i] + g1 * cb1[i] + g2 * cb2[i];
                error += (data[i] - sblock_data[i] as f32) * (data[i] - sblock_data[i] as f32);
            }
        }
        if error < best_error {
            best_error = error;
            gain = n;
        }
    }

    pb.put_bits(7, cba_idx as u64);
    pb.put_bits(8, gain as u64);
    pb.put_bits(7, cb1_idx as u64);
    pb.put_bits(7, cb2_idx as u64);
    ractx.subblock_synthesis(
        lpc_coefs,
        cba_idx,
        cb1_idx as usize,
        cb2_idx as usize,
        rms_v as i32,
        gain,
    );
}

/// `ra144_encode_frame`: encodes the previous block and stores `frame`.
fn ra144_encode_frame(ractx: &mut Ra144Context, frame: Option<&[i16]>, pb: &mut PutBitContext) {
    if ractx.last_frame {
        return;
    }

    let mut lpc_data = [0i32; NBLOCKS * BLOCKSIZE];
    let mut energy: i32 = 0;
    let mut i = 0usize;
    for _ in 0..(2 * BLOCKSIZE + BLOCKSIZE / 2) {
        lpc_data[i] = ractx.curr_block[BLOCKSIZE + BLOCKSIZE / 2 + i] as i32;
        energy = energy.wrapping_add(lpc_data[i].wrapping_mul(lpc_data[i]) >> 4);
        i += 1;
    }
    if let Some(samples) = frame {
        let mut j = 0usize;
        while j < samples.len() && i < NBLOCKS * BLOCKSIZE {
            lpc_data[i] = samples[j] as i32 >> 2;
            energy = energy.wrapping_add(lpc_data[i].wrapping_mul(lpc_data[i]) >> 4);
            i += 1;
            j += 1;
        }
    }
    while i < NBLOCKS * BLOCKSIZE {
        lpc_data[i] = 0;
        i += 1;
    }
    let energy = RA144_ENERGY_TAB
        [quantize(t_sqrt((energy >> 5) as u32) >> 10, &RA144_ENERGY_TAB, 32) as usize]
        as i32;

    let mut lpc_coefs = [[0i32; MAX_LPC_ORDER]; LPC_ORDER];
    let mut shift = [0i32; LPC_ORDER];
    ff_lpc_calc_coefs(
        &mut ractx.lpc_ctx,
        &lpc_data,
        NBLOCKS * BLOCKSIZE,
        LPC_ORDER,
        LPC_ORDER,
        16,
        &mut lpc_coefs,
        &mut shift,
        FfLpcType::Levinson,
        0,
        ORDER_METHOD_EST,
        0,
        12,
        0,
    );

    let mut block_coefs = [[0i16; LPC_ORDER]; NBLOCKS];
    for i in 0..LPC_ORDER {
        block_coefs[NBLOCKS - 1][i] =
            (-lpc_coefs[LPC_ORDER - 1][i] * (1 << (12 - shift[LPC_ORDER - 1]))) as i16;
    }

    let mut lpc_refl = [0i32; LPC_ORDER];
    if eval_refl(&mut lpc_refl, &block_coefs[NBLOCKS - 1]) {
        for i in 0..LPC_ORDER {
            block_coefs[NBLOCKS - 1][i] = ractx.lpc_coef[1][i] as i16;
        }
        if eval_refl(&mut lpc_refl, &block_coefs[NBLOCKS - 1]) {
            lpc_refl = [0; LPC_ORDER];
        }
    }

    let sizes: [usize; LPC_ORDER] = [64, 32, 32, 16, 16, 8, 8, 8, 8, 4];
    let bit_sizes: [i32; LPC_ORDER] = [6, 5, 5, 4, 4, 3, 3, 3, 3, 2];
    for i in 0..LPC_ORDER {
        let idx = quantize(lpc_refl[i], lpc_refl_cb(i), sizes[i]);
        pb.put_bits(bit_sizes[i], idx as u64);
        lpc_refl[i] = lpc_refl_cb(i)[idx as usize] as i32;
    }
    ractx.lpc_refl_rms[0] = rms(&lpc_refl);
    eval_coefs(&mut ractx.lpc_coef[0], &lpc_refl);

    let mut refl_rms = [0u32; NBLOCKS];
    refl_rms[0] = ractx.interp(&mut block_coefs[0], 1, 1, ractx.old_energy);
    refl_rms[1] = ractx.interp(
        &mut block_coefs[1],
        2,
        usize::from(energy as u32 <= ractx.old_energy),
        (t_sqrt((energy as u32).wrapping_mul(ractx.old_energy)) as u32) >> 12,
    );
    refl_rms[2] = ractx.interp(&mut block_coefs[2], 3, 0, energy as u32);
    refl_rms[3] = rescale_rms(ractx.lpc_refl_rms[0], energy as u32);

    for i in 0..LPC_ORDER {
        block_coefs[NBLOCKS - 1][i] = ractx.lpc_coef[0][i] as i16;
    }
    pb.put_bits(5, quantize(energy, &RA144_ENERGY_TAB, 32) as u64);

    for i in 0..NBLOCKS {
        let mut sblock = [0i16; BLOCKSIZE];
        sblock.copy_from_slice(&ractx.curr_block[i * BLOCKSIZE..(i + 1) * BLOCKSIZE]);
        ra144_encode_subblock(ractx, &sblock, &block_coefs[i], refl_rms[i], pb);
    }

    ractx.old_energy = energy as u32;
    ractx.lpc_refl_rms[1] = ractx.lpc_refl_rms[0];
    ractx.lpc_coef.swap(0, 1);

    let mut i = 0usize;
    if let Some(samples) = frame {
        while i < samples.len() && i < NBLOCKS * BLOCKSIZE {
            ractx.curr_block[i] = samples[i] >> 2;
            i += 1;
        }
    } else {
        ractx.last_frame = true;
    }
    ractx.curr_block[i..].fill(0);
}

/// RealAudio 1.0 (14.4K) encoder.
pub struct Ra144Encoder {
    ctx: Ra144Context,
    fifo: Vec<i16>,
    queue: VecDeque<AVPacket>,
    opened: bool,
    flushed: bool,
}

impl Default for Ra144Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Ra144Encoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ctx: Ra144Context::new(),
            fifo: Vec::new(),
            queue: VecDeque::new(),
            opened: false,
            flushed: false,
        }
    }

    fn encode_step(&mut self, frame: Option<&[i16]>) {
        let mut pb = PutBitContext::with_capacity(FRAME_SIZE);
        ra144_encode_frame(&mut self.ctx, frame, &mut pb);
        pb.flush_put_bits();
        let out = pb.output().to_vec();
        self.queue.push_back(AVPacket::new(&out));
    }
}

impl Encoder for Ra144Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.sample_rate != 8000 {
            return Err(AVERROR_EINVAL);
        }
        if par.ch_layout.nb_channels != 1 {
            return Err(AVERROR_EINVAL);
        }
        if par.format >= 0 && par.format != rustmpeg_util::AV_SAMPLE_FMT_S16 {
            return Err(AVERROR_EINVAL);
        }
        self.ctx = Ra144Context::new();
        ff_lpc_init(
            &mut self.ctx.lpc_ctx,
            NBLOCKS * BLOCKSIZE,
            LPC_ORDER,
            FfLpcType::Levinson,
        );
        self.fifo.clear();
        self.queue.clear();
        self.opened = true;
        self.flushed = false;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        match frame {
            None => {
                if self.flushed {
                    return Err(AVERROR_EOF);
                }
                if !self.fifo.is_empty() {
                    let rest = std::mem::take(&mut self.fifo);
                    self.encode_step(Some(&rest));
                }
                self.encode_step(None);
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if self.flushed {
                    return Err(AVERROR_EOF);
                }
                let plane = f.plane(0);
                let n = (f.nb_samples.max(0) as usize).min(plane.len() / 2);
                for i in 0..n {
                    self.fifo
                        .push(i16::from_le_bytes([plane[2 * i], plane[2 * i + 1]]));
                }
                while self.fifo.len() >= NBLOCKS * BLOCKSIZE {
                    let chunk: Vec<i16> = self.fifo.drain(..NBLOCKS * BLOCKSIZE).collect();
                    self.encode_step(Some(&chunk));
                }
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        if let Some(p) = self.queue.pop_front() {
            return Ok(p);
        }
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_RA_144
    }

    fn name(&self) -> &'static str {
        "real_144"
    }
}
