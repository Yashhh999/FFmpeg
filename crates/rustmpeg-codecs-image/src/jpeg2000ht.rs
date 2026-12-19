//! HTJ2K (Rec. ITU-T T.814) block decoder - literal port of
//! `libavcodec/jpeg2000htdec.c`.
//!
//! The C code works on raw pointers into the code-block buffer, the tier-1
//! sample buffer and a `block_states` byte map. The safe Rust port keeps the
//! exact arithmetic and control flow but bounds every access: an index the C
//! code would only reach with a well-formed stream reads 0 instead of
//! panicking, so arbitrary input can never abort the process.
//!
//! The two 1024-entry CtxVLC tables live in [`crate::jpeg2000ht_tables`].

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::needless_range_loop
)]

use crate::jpeg2000ht_tables::{DEC_CXT_VLC_TABLE0, DEC_CXT_VLC_TABLE1};
use rustmpeg_util::error::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};

const J2K_Q1: usize = 0;
const J2K_Q2: usize = 1;

const HT_SHIFT_SIGMA: i32 = 0;
const HT_SHIFT_SCAN: i32 = 4;
const HT_SHIFT_REF: i32 = 3;
const HT_SHIFT_REF_IND: i32 = 2;

/// `mel_e` - Rec. ITU-T T.800, Table 2.
const MEL_E: [u8; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5];

/// `StateVars`.
#[derive(Clone, Copy, Default)]
struct StateVars {
    pos: i32,
    bits: u32,
    tmp: u32,
    last: u32,
    bits_left: u8,
    bit_buf: u64,
}

/// `MelDecoderState`.
#[derive(Clone, Copy, Default)]
struct MelDecoderState {
    k: u8,
    run: u8,
    one: u8,
}

/// Bounds-checked `array[i]` with C's "unsigned char" result type.
#[inline]
fn at(array: &[u8], i: i32) -> u8 {
    if i < 0 {
        0
    } else {
        array.get(i as usize).copied().unwrap_or(0)
    }
}

/// Bounds-checked signed index into a `u8` scratch array.
#[inline]
fn get_u8(a: &[u8], i: i64) -> u8 {
    if i < 0 {
        0
    } else {
        a.get(i as usize).copied().unwrap_or(0)
    }
}

/// Bounds-checked signed index into a `u32` scratch array.
#[inline]
fn get_u32(a: &[u32], i: i64) -> u32 {
    if i < 0 {
        0
    } else {
        a.get(i as usize).copied().unwrap_or(0)
    }
}

#[inline]
fn is_divisible(n: u32, c: u64) -> u32 {
    // C multiplies in uint64 and wraps; the bound is chosen so the wrapped
    // product only compares small for exact multiples.
    u32::from(u64::from(n).wrapping_mul(c) <= c.wrapping_sub(1))
}

#[inline]
fn precompute_c(d: u32) -> u64 {
    if d == 0 {
        return 1; // C divides by zero; the spec forbids a zero quad width.
    }
    1 + u64::MAX / u64::from(d)
}

fn init_zero(s: &mut StateVars) {
    *s = StateVars::default();
}

fn init_mel(s: &mut StateVars, p_cup: u32) {
    init_zero(s);
    s.pos = p_cup as i32;
}

fn init_mag_ref(s: &mut StateVars, l_ref: u32) {
    s.pos = l_ref as i32 - 1;
    s.bits = 0;
    s.last = 0xFF;
    s.tmp = 0;
    s.bits_left = 0;
    s.bit_buf = 0;
}

fn init_mel_decoder(mel_state: &mut MelDecoderState) {
    mel_state.k = 0;
    mel_state.run = 0;
    mel_state.one = 0;
}

/// `jpeg2000_bitbuf_refill_backwards`.
fn bitbuf_refill_backwards(buffer: &mut StateVars, array: &[u8]) {
    let mut tmp: u64 = 0;
    let mut new_bits: u32 = 32;

    buffer.last = u32::from(at(array, buffer.pos + 1));

    if buffer.bits_left >= 32 {
        return;
    }

    if buffer.pos >= 3 {
        tmp = u64::from(at(array, buffer.pos - 3));
        tmp = (tmp << 8) | u64::from(at(array, buffer.pos - 2));
        tmp = (tmp << 8) | u64::from(at(array, buffer.pos - 1));
        tmp = (tmp << 8) | u64::from(at(array, buffer.pos));
        tmp = (tmp << 8) | u64::from(buffer.last);
        buffer.pos -= 4;
    } else {
        if buffer.pos >= 2 {
            tmp = u64::from(at(array, buffer.pos - 2));
        }
        if buffer.pos >= 1 {
            tmp = (tmp << 8) | u64::from(at(array, buffer.pos - 1));
        }
        if buffer.pos >= 0 {
            tmp = (tmp << 8) | u64::from(at(array, buffer.pos));
        }
        buffer.pos = 0;
        tmp = (tmp << 8) | u64::from(buffer.last);
    }

    if (tmp & 0x7FFF_0000_00) > 0x7F8F_0000_00 {
        tmp &= 0x7F_FFFF_FFFF;
        new_bits -= 1;
    }
    if (tmp & 0x007F_FF00_00) > 0x007F_8F00_00 {
        tmp = (tmp & 0x007F_FFFF_FF) + ((tmp & 0xFF_0000_0000) >> 1);
        new_bits -= 1;
    }
    if (tmp & 0x0000_7FFF_00) > 0x0000_7F8F_00 {
        tmp = (tmp & 0x0000_7FFFFF) + ((tmp & 0xFFFF_0000_00) >> 1);
        new_bits -= 1;
    }
    if (tmp & 0x0000_007F_FF) > 0x0000_007F_8F {
        tmp = (tmp & 0x0000_007F_FF) + ((tmp & 0xFFFF_FF00_00) >> 1);
        new_bits -= 1;
    }
    tmp >>= 8;

    buffer.bit_buf |= tmp.wrapping_shl(u32::from(buffer.bits_left));
    buffer.bits_left = buffer.bits_left.wrapping_add(new_bits as u8);
}

/// `jpeg2000_bitbuf_refill_forward`.
fn bitbuf_refill_forward(buffer: &mut StateVars, array: &[u8], length: u32) {
    while buffer.bits_left < 32 {
        buffer.tmp = 0xFF;
        buffer.bits = if buffer.last == 0xFF { 7 } else { 8 };
        if i64::from(buffer.pos) < i64::from(length) {
            buffer.tmp = u32::from(at(array, buffer.pos));
            buffer.pos += 1;
            buffer.last = buffer.tmp;
        }
        buffer.bit_buf |= u64::from(buffer.tmp).wrapping_shl(u32::from(buffer.bits_left));
        buffer.bits_left = buffer.bits_left.wrapping_add(buffer.bits as u8);
    }
}

/// `jpeg2000_bitbuf_drop_bits_lsb`.
fn bitbuf_drop_bits_lsb(buf: &mut StateVars, nbits: u8) {
    buf.bit_buf = buf.bit_buf.wrapping_shr(u32::from(nbits));
    buf.bits_left = buf.bits_left.wrapping_sub(nbits);
}

/// `jpeg2000_bitbuf_get_bits_lsb`.
fn bitbuf_get_bits_lsb(bit_stream: &mut StateVars, nbits: u8, buf: &[u8]) -> u64 {
    let mask: u64 = if nbits >= 64 {
        u64::MAX
    } else {
        (1u64 << nbits) - 1
    };
    if bit_stream.bits_left < nbits {
        bitbuf_refill_backwards(bit_stream, buf);
    }
    let bits = bit_stream.bit_buf & mask;
    bitbuf_drop_bits_lsb(bit_stream, nbits);
    bits
}

/// `jpeg2000_bitbuf_get_bits_lsb_forward`.
fn bitbuf_get_bits_lsb_forward(
    bit_stream: &mut StateVars,
    nbits: u8,
    buf: &[u8],
    length: u32,
) -> u64 {
    let mask: u64 = if nbits >= 64 {
        u64::MAX
    } else {
        (1u64 << nbits) - 1
    };
    if bit_stream.bits_left <= nbits {
        bitbuf_refill_forward(bit_stream, buf, length);
    }
    let bits = bit_stream.bit_buf & mask;
    bitbuf_drop_bits_lsb(bit_stream, nbits);
    bits
}

/// `jpeg2000_bitbuf_peek_bits_lsb`.
fn bitbuf_peek_bits_lsb(stream: &StateVars, nbits: u8) -> u64 {
    let mask: u64 = if nbits >= 64 {
        u64::MAX
    } else {
        (1u64 << nbits) - 1
    };
    stream.bit_buf & mask
}

/// `jpeg2000_init_vlc`.
fn init_vlc(s: &mut StateVars, l_cup: u32, p_cup: u32, dcup: &[u8]) {
    s.bits_left = 0;
    s.bit_buf = 0;
    s.pos = l_cup as i32 - 2 - p_cup as i32;
    s.last = u32::from(at(dcup, l_cup as i32 - 2));
    s.tmp = s.last >> 4;
    s.bits = if (s.tmp & 7) < 7 { 4 } else { 3 };

    let off = p_cup as usize;
    let vlc_buf = dcup.get(off..).unwrap_or(&[]);
    bitbuf_refill_backwards(s, vlc_buf);
    bitbuf_drop_bits_lsb(s, 4);
}

/// `jpeg2000_decode_ctx_vlc`.
#[allow(clippy::too_many_arguments)]
fn decode_ctx_vlc(
    vlc_stream: &mut StateVars,
    table: &[u16; 1024],
    dcup: &[u8],
    p_cup: u32,
    sig_pat: &mut [u8; 2],
    res_off: &mut [u8; 2],
    emb_pat_k: &mut [u8; 2],
    emb_pat_1: &mut [u8; 2],
    pos: usize,
    context: u16,
) -> i32 {
    let off = p_cup as usize;
    let vlc_buf = dcup.get(off..).unwrap_or(&[]);
    bitbuf_refill_backwards(vlc_stream, vlc_buf);

    let code_word = vlc_stream.bit_buf & 0x7f;
    let index = (code_word + (u64::from(context) << 7)) as usize & 1023;

    let value = table[index];
    let len = ((value & 0x000F) >> 1) as u8;

    res_off[pos] = (value & 1) as u8;
    sig_pat[pos] = ((value & 0x00F0) >> 4) as u8;
    emb_pat_k[pos] = ((value & 0x0F00) >> 8) as u8;
    emb_pat_1[pos] = ((value & 0xF000) >> 12) as u8;

    bitbuf_drop_bits_lsb(vlc_stream, len);
    0
}

/// `vlc_decode_u_prefix`.
fn vlc_decode_u_prefix(vlc_stream: &mut StateVars, refill_array: &[u8]) -> u8 {
    const RETURN_VALUE: [u8; 8] = [5, 1, 2, 1, 3, 1, 2, 1];
    const DROP_BITS: [u8; 8] = [3, 1, 2, 1, 3, 1, 2, 1];

    if vlc_stream.bits_left < 3 {
        bitbuf_refill_backwards(vlc_stream, refill_array);
    }
    let bits = bitbuf_peek_bits_lsb(vlc_stream, 3) as usize & 7;
    bitbuf_drop_bits_lsb(vlc_stream, DROP_BITS[bits]);
    RETURN_VALUE[bits]
}

/// `vlc_decode_u_suffix`.
fn vlc_decode_u_suffix(vlc_stream: &mut StateVars, suffix: u8, refill_array: &[u8]) -> u8 {
    const MASK: [u8; 2] = [1, 31];
    const DROP_BITS: [u8; 2] = [1, 5];

    if suffix < 3 {
        return 0;
    }
    let cond = usize::from(suffix != 3);
    if vlc_stream.bits_left < 5 {
        bitbuf_refill_backwards(vlc_stream, refill_array);
    }
    let bits = bitbuf_peek_bits_lsb(vlc_stream, 5) as u8;
    bitbuf_drop_bits_lsb(vlc_stream, DROP_BITS[cond]);
    bits & MASK[cond]
}

/// `vlc_decode_u_extension`.
fn vlc_decode_u_extension(vlc_stream: &mut StateVars, suffix: u8, refill_array: &[u8]) -> u8 {
    bitbuf_get_bits_lsb(vlc_stream, 4 * u8::from(suffix >= 28), refill_array) as u8
}

/// `jpeg2000_decode_mag_sgn`.
fn decode_mag_sgn(mag_sgn_stream: &mut StateVars, m_n: i32, i_n: i32, buf: &[u8], length: u32) -> i32 {
    let mut val = 0i32;
    if m_n > 0 {
        val = bitbuf_get_bits_lsb_forward(mag_sgn_stream, m_n as u8, buf, length) as i32;
        val += i_n << m_n;
    }
    val
}

/// `recover_mag_sgn`.
#[allow(clippy::too_many_arguments)]
fn recover_mag_sgn(
    mag_sgn: &mut StateVars,
    pos: usize,
    q: i32,
    m_n: &mut [i32; 2],
    known_1: &mut [i32; 2],
    emb_pat_1: &[u8; 2],
    v: &mut [[i32; 4]; 2],
    m: &[[i32; 4]; 2],
    e: &mut [u8],
    mu_n: &mut [u32],
    dcup: &[u8],
    p_cup: u32,
    p_lsb: u8,
) {
    for i in 0..4usize {
        let n = 4 * q + i as i32;
        m_n[pos] = m[pos][i];
        known_1[pos] = i32::from((emb_pat_1[pos] >> i) & 1);
        v[pos][i] = decode_mag_sgn(mag_sgn, m_n[pos], known_1[pos], dcup, p_cup);

        if m_n[pos] != 0 {
            let vi = v[pos][i];
            if let Some(slot) = e.get_mut(n as usize) {
                *slot = (32 - (vi as u32 | 1).leading_zeros()) as u8;
            }
            let mut mu = (vi >> 1) as u32 + 1;
            mu = mu.wrapping_shl(u32::from(p_lsb));
            mu |= 1u32.wrapping_shl(u32::from(p_lsb) - 1); // Add 0.5
            mu |= ((vi & 1) as u32) << 31; // sign bit
            if let Some(slot) = mu_n.get_mut(n as usize) {
                *slot = mu;
            }
        }
    }
}

/// `jpeg2000_import_bit`.
fn import_bit(stream: &mut StateVars, array: &[u8], length: u32) -> i32 {
    let cond = i64::from(stream.pos) < i64::from(length);
    let pos = i64::from(stream.pos).min(i64::from(length) - 1);
    if stream.bits == 0 {
        stream.bits = if stream.tmp == 0xFF { 7 } else { 8 };
        if cond {
            stream.pos += 1;
        }
        stream.tmp = if cond {
            u32::from(array.get(pos.max(0) as usize).copied().unwrap_or(0))
        } else {
            0xFF
        };
    }
    stream.bits -= 1;
    ((stream.tmp >> stream.bits) & 1) as i32
}

/// `jpeg2000_peek_bit`.
fn peek_bit(stream: &mut StateVars, array: &[u8], length: u32) -> i32 {
    if stream.bits == 0 {
        stream.bits = if stream.last == 0xFF { 7 } else { 8 };
        if i64::from(stream.pos) < i64::from(length) {
            stream.tmp = u32::from(at(array, stream.pos));
            stream.pos += 1;
        } else {
            stream.tmp = 0;
        }
        stream.last = stream.tmp;
    }
    let bit = stream.tmp & 1;
    stream.tmp >>= 1;
    stream.bits -= 1;
    bit as i32
}

/// `jpeg2000_decode_mel_sym`.
fn decode_mel_sym(
    mel_state: &mut MelDecoderState,
    mel_stream: &mut StateVars,
    dcup: &[u8],
    l_cup: u32,
) -> i32 {
    if mel_state.run == 0 && mel_state.one == 0 {
        let mut eval = MEL_E.get(mel_state.k as usize).copied().unwrap_or(5);
        let bit = import_bit(mel_stream, dcup, l_cup);
        if bit == 1 {
            mel_state.run = 1u8.wrapping_shl(u32::from(eval));
            mel_state.k = 12.min(mel_state.k + 1);
        } else {
            mel_state.run = 0;
            while eval > 0 {
                let bit = import_bit(mel_stream, dcup, l_cup);
                mel_state.run = mel_state.run.wrapping_mul(2).wrapping_add(bit as u8);
                eval -= 1;
            }
            mel_state.k = mel_state.k.saturating_sub(1);
            mel_state.one = 1;
        }
    }
    if mel_state.run > 0 {
        mel_state.run -= 1;
        0
    } else {
        mel_state.one = 0;
        1
    }
}

/// `jpeg2000_decode_sig_emb`.
#[allow(clippy::too_many_arguments)]
fn decode_sig_emb(
    mel_state: &mut MelDecoderState,
    mel_stream: &mut StateVars,
    vlc_stream: &mut StateVars,
    vlc_table: &[u16; 1024],
    dcup: &[u8],
    sig_pat: &mut [u8; 2],
    res_off: &mut [u8; 2],
    emb_pat_k: &mut [u8; 2],
    emb_pat_1: &mut [u8; 2],
    pos: usize,
    context: u16,
    l_cup: u32,
    p_cup: u32,
) -> i32 {
    if context == 0 {
        let sym = decode_mel_sym(mel_state, mel_stream, dcup, l_cup);
        if sym == 0 {
            sig_pat[pos] = 0;
            res_off[pos] = 0;
            emb_pat_k[pos] = 0;
            emb_pat_1[pos] = 0;
            return 0;
        }
    }
    decode_ctx_vlc(
        vlc_stream, vlc_table, dcup, p_cup, sig_pat, res_off, emb_pat_k, emb_pat_1, pos, context,
    )
}

#[inline]
fn get_state(x1: i32, x2: i32, stride: i32, shift_by: i32, block_states: &[u8]) -> u8 {
    let idx = (x1 + 1) as i64 * i64::from(stride) + i64::from(x2 + 1);
    (get_u8(block_states, idx) >> shift_by) & 1
}

#[inline]
fn modify_state(x1: i32, x2: i32, stride: i32, value: u8, block_states: &mut [u8]) {
    let idx = ((x1 + 1) as i64 * i64::from(stride) + i64::from(x2 + 1)) as usize;
    if let Some(slot) = block_states.get_mut(idx) {
        *slot |= value;
    }
}

/// `jpeg2000_decode_ht_cleanup_segment`.
#[allow(clippy::too_many_arguments)]
fn decode_ht_cleanup_segment(
    cblk_zbp: i32,
    mel_state: &mut MelDecoderState,
    mel_stream: &mut StateVars,
    vlc_stream: &mut StateVars,
    mag_sgn_stream: &mut StateVars,
    dcup: &[u8],
    l_cup: u32,
    p_cup: u32,
    p_lsb: u8,
    width: i32,
    height: i32,
    stride: i32,
    sample_buf: &mut [i32],
    block_states: &mut [u8],
) -> Result<i32, i32> {
    let mut q: i32 = 0;
    let mut q1: i32;
    let mut q2: i32;
    let mut context1: u16;
    let mut context2: u16;
    let mut context: u16 = 0;

    let mut sig_pat: [u8; 2] = [0; 2];
    let mut res_off: [u8; 2] = [0; 2];
    let mut emb_pat_k: [u8; 2] = [0; 2];
    let mut emb_pat_1: [u8; 2] = [0; 2];
    let mut gamma: [u8; 2] = [0; 2];

    let mut e_n: [u8; 2] = [0; 2];
    let mut e_ne: [u8; 2] = [0; 2];
    let mut e_nw: [u8; 2] = [0; 2];
    let mut e_nf: [u8; 2] = [0; 2];

    let mut max_e: [u8; 2] = [0; 2];
    let mut u_pfx: [u8; 2] = [0; 2];
    let mut u_sfx: [u8; 2] = [0; 2];
    let mut u_ext: [u8; 2] = [0; 2];

    let mut u: [i32; 2] = [0; 2];
    let mut uu: [i32; 2] = [0; 2]; // exponent bound
    let mut m_n: [i32; 2] = [0; 2];
    let mut known_1: [i32; 2] = [0; 2];

    let mut m: [[i32; 4]; 2] = [[0; 4]; 2];
    let mut v: [[i32; 4]; 2] = [[0; 4]; 2];

    let mut kappa: [u8; 2] = [1, 1];

    let quad_width = if width <= 0 { 0 } else { (width + 1) >> 1 };
    let quad_height = if height <= 0 { 0 } else { (height + 1) >> 1 };
    let is_border_x = width % 2;
    let is_border_y = height % 2;

    let buf_size = 4 * quad_width as usize * quad_height as usize;

    // Bound on the precision needed to process the codeblock.
    let maxbp = cblk_zbp + 2;
    if maxbp >= 32 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut sigma_n: Vec<u8> = vec![0; buf_size];
    let mut e: Vec<u8> = vec![0; buf_size];
    let mut mu_n: Vec<u32> = vec![0; buf_size];

    // Initial line pair end (first quad row).
    while q < quad_width - 1 {
        q1 = q;
        q2 = q1 + 1;

        decode_sig_emb(
            mel_state, mel_stream, vlc_stream, &DEC_CXT_VLC_TABLE0, dcup, &mut sig_pat,
            &mut res_off, &mut emb_pat_k, &mut emb_pat_1, J2K_Q1, context, l_cup, p_cup,
        );
        for i in 0..4 {
            if let Some(slot) = sigma_n.get_mut(4 * q1 as usize + i) {
                *slot = (sig_pat[J2K_Q1] >> i) & 1;
            }
        }

        // calculate context
        context = u16::from(get_u8(&sigma_n, 4 * q1 as i64));
        context |= u16::from(get_u8(&sigma_n, 4 * q1 as i64 + 1));
        context += u16::from(get_u8(&sigma_n, 4 * q1 as i64 + 2)) << 1;
        context += u16::from(get_u8(&sigma_n, 4 * q1 as i64 + 3)) << 2;

        decode_sig_emb(
            mel_state, mel_stream, vlc_stream, &DEC_CXT_VLC_TABLE0, dcup, &mut sig_pat,
            &mut res_off, &mut emb_pat_k, &mut emb_pat_1, J2K_Q2, context, l_cup, p_cup,
        );
        for i in 0..4 {
            if let Some(slot) = sigma_n.get_mut(4 * q2 as usize + i) {
                *slot = (sig_pat[J2K_Q2] >> i) & 1;
            }
        }

        // calculate context for the next quad
        context = u16::from(get_u8(&sigma_n, 4 * q2 as i64));
        context |= u16::from(get_u8(&sigma_n, 4 * q2 as i64 + 1));
        context += u16::from(get_u8(&sigma_n, 4 * q2 as i64 + 2)) << 1;
        context += u16::from(get_u8(&sigma_n, 4 * q2 as i64 + 3)) << 2;

        u[0] = 0;
        u[1] = 0;

        let vlc_buf = dcup.get(p_cup as usize..).unwrap_or(&[]);
        bitbuf_refill_backwards(vlc_stream, vlc_buf);

        if res_off[J2K_Q1] == 1 && res_off[J2K_Q2] == 1 {
            if decode_mel_sym(mel_state, mel_stream, dcup, l_cup) == 1 {
                u_pfx[J2K_Q1] = vlc_decode_u_prefix(vlc_stream, vlc_buf);
                u_pfx[J2K_Q2] = vlc_decode_u_prefix(vlc_stream, vlc_buf);

                u_sfx[J2K_Q1] = vlc_decode_u_suffix(vlc_stream, u_pfx[J2K_Q1], vlc_buf);
                u_sfx[J2K_Q2] = vlc_decode_u_suffix(vlc_stream, u_pfx[J2K_Q2], vlc_buf);

                u_ext[J2K_Q1] = vlc_decode_u_extension(vlc_stream, u_sfx[J2K_Q1], vlc_buf);
                u_ext[J2K_Q2] = vlc_decode_u_extension(vlc_stream, u_sfx[J2K_Q2], vlc_buf);

                u[J2K_Q1] = 2 + i32::from(u_pfx[J2K_Q1]) + i32::from(u_sfx[J2K_Q1]) + i32::from(u_ext[J2K_Q1]) * 4;
                u[J2K_Q2] = 2 + i32::from(u_pfx[J2K_Q2]) + i32::from(u_sfx[J2K_Q2]) + i32::from(u_ext[J2K_Q2]) * 4;
            } else {
                u_pfx[J2K_Q1] = vlc_decode_u_prefix(vlc_stream, vlc_buf);

                if u_pfx[J2K_Q1] > 2 {
                    u[J2K_Q2] = bitbuf_get_bits_lsb(vlc_stream, 1, vlc_buf) as i32 + 1;
                    u_sfx[J2K_Q1] = vlc_decode_u_suffix(vlc_stream, u_pfx[J2K_Q1], vlc_buf);
                    u_ext[J2K_Q1] = vlc_decode_u_extension(vlc_stream, u_sfx[J2K_Q1], vlc_buf);
                } else {
                    u_pfx[J2K_Q2] = vlc_decode_u_prefix(vlc_stream, vlc_buf);
                    u_sfx[J2K_Q1] = vlc_decode_u_suffix(vlc_stream, u_pfx[J2K_Q1], vlc_buf);
                    u_sfx[J2K_Q2] = vlc_decode_u_suffix(vlc_stream, u_pfx[J2K_Q2], vlc_buf);
                    u_ext[J2K_Q1] = vlc_decode_u_extension(vlc_stream, u_sfx[J2K_Q1], vlc_buf);
                    u_ext[J2K_Q2] = vlc_decode_u_extension(vlc_stream, u_sfx[J2K_Q2], vlc_buf);
                    u[J2K_Q2] =
                        i32::from(u_pfx[J2K_Q2]) + i32::from(u_sfx[J2K_Q2]) + i32::from(u_ext[J2K_Q2]) * 4;
                }
                // See Rec. ITU-T T.814, 7.3.6(3)
                u[J2K_Q1] = i32::from(u_pfx[J2K_Q1]) + i32::from(u_sfx[J2K_Q1]) + i32::from(u_ext[J2K_Q1]) * 4;
            }
        } else if res_off[J2K_Q1] == 1 || res_off[J2K_Q2] == 1 {
            let pos = if res_off[J2K_Q1] == 1 { 0 } else { 1 };
            u_pfx[pos] = vlc_decode_u_prefix(vlc_stream, vlc_buf);
            u_sfx[pos] = vlc_decode_u_suffix(vlc_stream, u_pfx[pos], vlc_buf);
            u_ext[pos] = vlc_decode_u_extension(vlc_stream, u_sfx[pos], vlc_buf);
            u[pos] = i32::from(u_pfx[pos]) + i32::from(u_sfx[pos]) + i32::from(u_ext[pos]) * 4;
        }
        uu[J2K_Q1] = i32::from(kappa[J2K_Q1]) + u[J2K_Q1];
        uu[J2K_Q2] = i32::from(kappa[J2K_Q2]) + u[J2K_Q2];
        if uu[J2K_Q1] > maxbp || uu[J2K_Q2] > maxbp {
            return Err(AVERROR_INVALIDDATA);
        }

        for i in 0..4 {
            m[J2K_Q1][i] = i32::from(get_u8(&sigma_n, 4 * q1 as i64 + i as i64)) * uu[J2K_Q1]
                - i32::from((emb_pat_k[J2K_Q1] >> i) & 1);
            m[J2K_Q2][i] = i32::from(get_u8(&sigma_n, 4 * q2 as i64 + i as i64)) * uu[J2K_Q2]
                - i32::from((emb_pat_k[J2K_Q2] >> i) & 1);
        }

        recover_mag_sgn(
            mag_sgn_stream, J2K_Q1, q1, &mut m_n, &mut known_1, &emb_pat_1, &mut v, &m,
            &mut e, &mut mu_n, dcup, p_cup, p_lsb,
        );
        recover_mag_sgn(
            mag_sgn_stream, J2K_Q2, q2, &mut m_n, &mut known_1, &emb_pat_1, &mut v, &m,
            &mut e, &mut mu_n, dcup, p_cup, p_lsb,
        );

        q += 2; // Move to the next quad pair
    }

    if quad_width % 2 == 1 {
        q1 = q;

        decode_sig_emb(
            mel_state, mel_stream, vlc_stream, &DEC_CXT_VLC_TABLE0, dcup, &mut sig_pat,
            &mut res_off, &mut emb_pat_k, &mut emb_pat_1, J2K_Q1, context, l_cup, p_cup,
        );
        for i in 0..4 {
            if let Some(slot) = sigma_n.get_mut(4 * q1 as usize + i) {
                *slot = (sig_pat[J2K_Q1] >> i) & 1;
            }
        }

        u[J2K_Q1] = 0;

        let vlc_buf = dcup.get(p_cup as usize..).unwrap_or(&[]);
        if res_off[J2K_Q1] == 1 {
            u_pfx[J2K_Q1] = vlc_decode_u_prefix(vlc_stream, vlc_buf);
            u_sfx[J2K_Q1] = vlc_decode_u_suffix(vlc_stream, u_pfx[J2K_Q1], vlc_buf);
            u_ext[J2K_Q1] = vlc_decode_u_extension(vlc_stream, u_sfx[J2K_Q1], vlc_buf);
            u[J2K_Q1] = i32::from(u_pfx[J2K_Q1]) + i32::from(u_sfx[J2K_Q1]) + i32::from(u_ext[J2K_Q1]) * 4;
        }

        uu[J2K_Q1] = i32::from(kappa[J2K_Q1]) + u[J2K_Q1];
        if uu[J2K_Q1] > maxbp {
            return Err(AVERROR_INVALIDDATA);
        }

        for i in 0..4 {
            m[J2K_Q1][i] = i32::from(get_u8(&sigma_n, 4 * q1 as i64 + i as i64)) * uu[J2K_Q1]
                - i32::from((emb_pat_k[J2K_Q1] >> i) & 1);
        }

        recover_mag_sgn(
            mag_sgn_stream, J2K_Q1, q1, &mut m_n, &mut known_1, &emb_pat_1, &mut v, &m,
            &mut e, &mut mu_n, dcup, p_cup, p_lsb,
        );
        q += 1;
    }

    let c = precompute_c(quad_width as u32);

    for row in 1..quad_height {
        while (q - row * quad_width) < quad_width - 1 && q < quad_height * quad_width {
            q1 = q;
            q2 = q + 1;
            context1 = u16::from(get_u8(&sigma_n, 4 * (q1 - quad_width) as i64 + 1));
            context1 += u16::from(get_u8(&sigma_n, 4 * (q1 - quad_width) as i64 + 3)) << 2;

            if is_divisible(q1 as u32, c) == 0 {
                context1 |= u16::from(get_u8(&sigma_n, 4 * (q1 - quad_width) as i64 - 1));
                context1 += (u16::from(get_u8(&sigma_n, 4 * q1 as i64 - 1))
                    | u16::from(get_u8(&sigma_n, 4 * q1 as i64 - 2)))
                    << 1;
            }
            if is_divisible((q1 + 1) as u32, c) == 0 {
                context1 |= u16::from(get_u8(&sigma_n, 4 * (q1 - quad_width) as i64 + 5)) << 2;
            }

            decode_sig_emb(
                mel_state, mel_stream, vlc_stream, &DEC_CXT_VLC_TABLE1, dcup, &mut sig_pat,
                &mut res_off, &mut emb_pat_k, &mut emb_pat_1, J2K_Q1, context1, l_cup, p_cup,
            );

            for i in 0..4 {
                if let Some(slot) = sigma_n.get_mut(4 * q1 as usize + i) {
                    *slot = (sig_pat[J2K_Q1] >> i) & 1;
                }
            }

            context2 = u16::from(get_u8(&sigma_n, 4 * (q2 - quad_width) as i64 + 1));
            context2 += u16::from(get_u8(&sigma_n, 4 * (q2 - quad_width) as i64 + 3)) << 2;

            if is_divisible(q2 as u32, c) == 0 {
                context2 |= u16::from(get_u8(&sigma_n, 4 * (q2 - quad_width) as i64 - 1));
                context2 += (u16::from(get_u8(&sigma_n, 4 * q2 as i64 - 1))
                    | u16::from(get_u8(&sigma_n, 4 * q2 as i64 - 2)))
                    << 1;
            }
            if is_divisible((q2 + 1) as u32, c) == 0 {
                context2 |= u16::from(get_u8(&sigma_n, 4 * (q2 - quad_width) as i64 + 5)) << 2;
            }

            decode_sig_emb(
                mel_state, mel_stream, vlc_stream, &DEC_CXT_VLC_TABLE1, dcup, &mut sig_pat,
                &mut res_off, &mut emb_pat_k, &mut emb_pat_1, J2K_Q2, context2, l_cup, p_cup,
            );

            for i in 0..4 {
                if let Some(slot) = sigma_n.get_mut(4 * q2 as usize + i) {
                    *slot = (sig_pat[J2K_Q2] >> i) & 1;
                }
            }

            u[J2K_Q1] = 0;
            u[J2K_Q2] = 0;

            let vlc_buf = dcup.get(p_cup as usize..).unwrap_or(&[]);
            bitbuf_refill_backwards(vlc_stream, vlc_buf);

            if res_off[J2K_Q1] == 1 && res_off[J2K_Q2] == 1 {
                u_pfx[J2K_Q1] = vlc_decode_u_prefix(vlc_stream, vlc_buf);
                u_pfx[J2K_Q2] = vlc_decode_u_prefix(vlc_stream, vlc_buf);

                u_sfx[J2K_Q1] = vlc_decode_u_suffix(vlc_stream, u_pfx[J2K_Q1], vlc_buf);
                u_sfx[J2K_Q2] = vlc_decode_u_suffix(vlc_stream, u_pfx[J2K_Q2], vlc_buf);

                u_ext[J2K_Q1] = vlc_decode_u_extension(vlc_stream, u_sfx[J2K_Q1], vlc_buf);
                u_ext[J2K_Q2] = vlc_decode_u_extension(vlc_stream, u_sfx[J2K_Q2], vlc_buf);

                u[J2K_Q1] = i32::from(u_pfx[J2K_Q1]) + i32::from(u_sfx[J2K_Q1]) + i32::from(u_ext[J2K_Q1]) * 4;
                u[J2K_Q2] = i32::from(u_pfx[J2K_Q2]) + i32::from(u_sfx[J2K_Q2]) + i32::from(u_ext[J2K_Q2]) * 4;
            } else if res_off[J2K_Q1] == 1 || res_off[J2K_Q2] == 1 {
                let pos = if res_off[J2K_Q1] == 1 { 0 } else { 1 };
                u_pfx[pos] = vlc_decode_u_prefix(vlc_stream, vlc_buf);
                u_sfx[pos] = vlc_decode_u_suffix(vlc_stream, u_pfx[pos], vlc_buf);
                u_ext[pos] = vlc_decode_u_extension(vlc_stream, u_sfx[pos], vlc_buf);
                u[pos] = i32::from(u_pfx[pos]) + i32::from(u_sfx[pos]) + i32::from(u_ext[pos]) * 4;
            }

            let sp = sig_pat[J2K_Q1];
            gamma[J2K_Q1] = 1;
            if sp == 0 || sp == 1 || sp == 2 || sp == 4 || sp == 8 {
                gamma[J2K_Q1] = 0;
            }

            let sp = sig_pat[J2K_Q2];
            gamma[J2K_Q2] = 1;
            if sp == 0 || sp == 1 || sp == 2 || sp == 4 || sp == 8 {
                gamma[J2K_Q2] = 0;
            }

            e_n[J2K_Q1] = get_u8(&e, 4 * (q1 - quad_width) as i64 + 1);
            e_n[J2K_Q2] = get_u8(&e, 4 * (q2 - quad_width) as i64 + 1);

            e_ne[J2K_Q1] = get_u8(&e, 4 * (q1 - quad_width) as i64 + 3);
            e_ne[J2K_Q2] = get_u8(&e, 4 * (q2 - quad_width) as i64 + 3);

            e_nw[J2K_Q1] = (is_divisible(q1 as u32, c) == 0) as u8
                * get_u8(&e, (4 * (q1 - quad_width) - 1).max(0) as i64);
            e_nw[J2K_Q2] = (is_divisible(q2 as u32, c) == 0) as u8
                * get_u8(&e, (4 * (q2 - quad_width) - 1).max(0) as i64);

            e_nf[J2K_Q1] = (is_divisible((q1 + 1) as u32, c) == 0) as u8
                * get_u8(&e, 4 * (q1 - quad_width) as i64 + 5);
            e_nf[J2K_Q2] = (is_divisible((q2 + 1) as u32, c) == 0) as u8
                * get_u8(&e, 4 * (q2 - quad_width) as i64 + 5);

            max_e[J2K_Q1] = e_nw[J2K_Q1].max(e_n[J2K_Q1].max(e_ne[J2K_Q1].max(e_nf[J2K_Q1])));
            max_e[J2K_Q2] = e_nw[J2K_Q2].max(e_n[J2K_Q2].max(e_ne[J2K_Q2].max(e_nf[J2K_Q2])));

            kappa[J2K_Q1] =
                1i32.max(i32::from(gamma[J2K_Q1]) * (i32::from(max_e[J2K_Q1]) - 1)) as u8;
            kappa[J2K_Q2] =
                1i32.max(i32::from(gamma[J2K_Q2]) * (i32::from(max_e[J2K_Q2]) - 1)) as u8;

            uu[J2K_Q1] = i32::from(kappa[J2K_Q1]) + u[J2K_Q1];
            uu[J2K_Q2] = i32::from(kappa[J2K_Q2]) + u[J2K_Q2];
            if uu[J2K_Q1] > maxbp || uu[J2K_Q2] > maxbp {
                return Err(AVERROR_INVALIDDATA);
            }

            for i in 0..4 {
                m[J2K_Q1][i] = i32::from(get_u8(&sigma_n, 4 * q1 as i64 + i as i64)) * uu[J2K_Q1]
                    - i32::from((emb_pat_k[J2K_Q1] >> i) & 1);
                m[J2K_Q2][i] = i32::from(get_u8(&sigma_n, 4 * q2 as i64 + i as i64)) * uu[J2K_Q2]
                    - i32::from((emb_pat_k[J2K_Q2] >> i) & 1);
            }
            recover_mag_sgn(
                mag_sgn_stream, J2K_Q1, q1, &mut m_n, &mut known_1, &emb_pat_1, &mut v, &m,
                &mut e, &mut mu_n, dcup, p_cup, p_lsb,
            );
            recover_mag_sgn(
                mag_sgn_stream, J2K_Q2, q2, &mut m_n, &mut known_1, &emb_pat_1, &mut v, &m,
                &mut e, &mut mu_n, dcup, p_cup, p_lsb,
            );

            q += 2; // Move to the next quad pair
        }

        if quad_width % 2 == 1 {
            q1 = q;

            context1 = u16::from(get_u8(&sigma_n, 4 * (q1 - quad_width) as i64 + 1));
            context1 += u16::from(get_u8(&sigma_n, 4 * (q1 - quad_width) as i64 + 3)) << 2;

            if is_divisible(q1 as u32, c) == 0 {
                context1 |= u16::from(get_u8(&sigma_n, 4 * (q1 - quad_width) as i64 - 1));
                context1 += (u16::from(get_u8(&sigma_n, 4 * q1 as i64 - 1))
                    | u16::from(get_u8(&sigma_n, 4 * q1 as i64 - 2)))
                    << 1;
            }
            if is_divisible((q1 + 1) as u32, c) == 0 {
                context1 |= u16::from(get_u8(&sigma_n, 4 * (q1 - quad_width) as i64 + 5)) << 2;
            }

            decode_sig_emb(
                mel_state, mel_stream, vlc_stream, &DEC_CXT_VLC_TABLE1, dcup, &mut sig_pat,
                &mut res_off, &mut emb_pat_k, &mut emb_pat_1, J2K_Q1, context1, l_cup, p_cup,
            );

            for i in 0..4 {
                if let Some(slot) = sigma_n.get_mut(4 * q1 as usize + i) {
                    *slot = (sig_pat[J2K_Q1] >> i) & 1;
                }
            }

            u[J2K_Q1] = 0;

            let vlc_buf = dcup.get(p_cup as usize..).unwrap_or(&[]);
            if res_off[J2K_Q1] == 1 {
                u_pfx[J2K_Q1] = vlc_decode_u_prefix(vlc_stream, vlc_buf);
                u_sfx[J2K_Q1] = vlc_decode_u_suffix(vlc_stream, u_pfx[J2K_Q1], vlc_buf);
                u_ext[J2K_Q1] = vlc_decode_u_extension(vlc_stream, u_sfx[J2K_Q1], vlc_buf);
                u[J2K_Q1] = i32::from(u_pfx[J2K_Q1]) + i32::from(u_sfx[J2K_Q1]) + i32::from(u_ext[J2K_Q1]) * 4;
            }

            let sp = sig_pat[J2K_Q1];
            gamma[J2K_Q1] = 1;
            if sp == 0 || sp == 1 || sp == 2 || sp == 4 || sp == 8 {
                gamma[J2K_Q1] = 0;
            }

            e_n[J2K_Q1] = get_u8(&e, 4 * (q1 - quad_width) as i64 + 1);
            e_ne[J2K_Q1] = get_u8(&e, 4 * (q1 - quad_width) as i64 + 3);
            e_nw[J2K_Q1] = (is_divisible(q1 as u32, c) == 0) as u8
                * get_u8(&e, (4 * (q1 - quad_width) - 1).max(0) as i64);
            e_nf[J2K_Q1] = (is_divisible((q1 + 1) as u32, c) == 0) as u8
                * get_u8(&e, 4 * (q1 - quad_width) as i64 + 5);

            max_e[J2K_Q1] = e_nw[J2K_Q1].max(e_n[J2K_Q1].max(e_ne[J2K_Q1].max(e_nf[J2K_Q1])));
            kappa[J2K_Q1] =
                1i32.max(i32::from(gamma[J2K_Q1]) * (i32::from(max_e[J2K_Q1]) - 1)) as u8;

            uu[J2K_Q1] = i32::from(kappa[J2K_Q1]) + u[J2K_Q1];
            if uu[J2K_Q1] > maxbp {
                return Err(AVERROR_INVALIDDATA);
            }

            for i in 0..4 {
                m[J2K_Q1][i] = i32::from(get_u8(&sigma_n, 4 * q1 as i64 + i as i64)) * uu[J2K_Q1]
                    - i32::from((emb_pat_k[J2K_Q1] >> i) & 1);
            }

            recover_mag_sgn(
                mag_sgn_stream, J2K_Q1, q1, &mut m_n, &mut known_1, &emb_pat_1, &mut v, &m,
                &mut e, &mut mu_n, dcup, p_cup, p_lsb,
            );
            q += 1;
        }
    }

    // convert to raster-scan
    let mut si = 0usize;
    let mut mi = 0usize;
    for y in 0..quad_height {
        for x in 0..quad_width {
            let j1 = 2 * y;
            let j2 = 2 * x;

            let idx = (j2 + j1 * stride) as usize;
            set_i32(sample_buf, idx, get_u32(&mu_n, mi as i64) as i32);
            modify_state(j1, j2, stride, get_u8(&sigma_n, si as i64), block_states);
            si += 1;
            mi += 1;

            let x1 = i32::from(y != quad_height - 1 || is_border_y == 0);
            let idx = (j2 + (j1 + 1) * stride) as usize;
            set_i32(
                sample_buf,
                idx,
                (get_u32(&mu_n, mi as i64) as i32).wrapping_mul(x1),
            );
            modify_state(j1 + 1, j2, stride, get_u8(&sigma_n, si as i64).wrapping_mul(x1 as u8), block_states);
            si += 1;
            mi += 1;

            let x2 = i32::from(x != quad_width - 1 || is_border_x == 0);
            let idx = ((j2 + 1) + j1 * stride) as usize;
            set_i32(
                sample_buf,
                idx,
                (get_u32(&mu_n, mi as i64) as i32).wrapping_mul(x2),
            );
            modify_state(j1, j2 + 1, stride, get_u8(&sigma_n, si as i64).wrapping_mul(x2 as u8), block_states);
            si += 1;
            mi += 1;

            let x3 = x1 | x2;
            let idx = ((j2 + 1) + (j1 + 1) * stride) as usize;
            set_i32(
                sample_buf,
                idx,
                (get_u32(&mu_n, mi as i64) as i32).wrapping_mul(x3),
            );
            modify_state(j1 + 1, j2 + 1, stride, get_u8(&sigma_n, si as i64).wrapping_mul(x3 as u8), block_states);
            si += 1;
            mi += 1;
        }
    }
    Ok(1)
}

#[inline]
fn set_i32(a: &mut [i32], i: usize, v: i32) {
    if let Some(slot) = a.get_mut(i) {
        *slot = v;
    }
}

/// `jpeg2000_calc_mbr`.
fn calc_mbr(
    mbr_info: u32,
    causal_cond: u8,
    block_states: &[u8],
    stride: i32,
    i: i32,
    j: i32,
) -> u8 {
    let _ = mbr_info;
    let p0 = (i * stride + j) as i64;
    let p1 = ((i + 1) * stride + j) as i64;
    let p2 = ((i + 2) * stride + j) as i64;

    let mbr0 = get_u8(block_states, p0) | get_u8(block_states, p0 + 1) | get_u8(block_states, p0 + 2);
    let mbr1 = get_u8(block_states, p1) | get_u8(block_states, p1 + 2);
    let mbr2 = get_u8(block_states, p2) | get_u8(block_states, p2 + 1) | get_u8(block_states, p2 + 2);
    let mut mbr = mbr0 | mbr1 | (mbr2 & causal_cond);
    mbr |= (mbr0 >> HT_SHIFT_REF) & (mbr0 >> HT_SHIFT_SCAN);
    mbr |= (mbr1 >> HT_SHIFT_REF) & (mbr1 >> HT_SHIFT_SCAN);
    mbr |= (mbr2 >> HT_SHIFT_REF) & (mbr2 >> HT_SHIFT_SCAN) & causal_cond;
    mbr & 1
}

/// `jpeg2000_process_stripes_block`.
#[allow(clippy::too_many_arguments)]
fn process_stripes_block(
    sig_prop: &mut StateVars,
    i_s: i32,
    j_s: i32,
    width: i32,
    height: i32,
    stride: i32,
    p_lsb: i32,
    sample_buf: &mut [i32],
    block_states: &mut [u8],
    magref_segment: &[u8],
    magref_length: u32,
    is_causal: u8,
) {
    for j in j_s..j_s + width {
        let mut mbr_info: u32 = 0;
        for i in i_s..i_s + height {
            let causal_cond = u8::from(is_causal == 0 || i != i_s + height - 1);
            let sp_idx = (j + i * stride) as usize;
            let mut mbr: u8 = 0;

            if get_state(i, j, stride, HT_SHIFT_SIGMA, block_states) == 0 {
                mbr = calc_mbr(mbr_info & 0x1EF, causal_cond, block_states, stride, i, j);
            }
            mbr_info >>= 3;

            let mut modify = get_u8(block_states, (i + 1) as i64 * i64::from(stride) + (j + 1) as i64);
            modify |= 1 << HT_SHIFT_SCAN;
            if mbr != 0 {
                modify |= 1 << HT_SHIFT_REF_IND;
                let bit = peek_bit(sig_prop, magref_segment, magref_length) as u32;
                modify |= (bit << HT_SHIFT_REF) as u8;
                if let Some(sp) = sample_buf.get_mut(sp_idx) {
                    *sp |= (bit << p_lsb) as i32;
                    *sp |= 1 << (p_lsb - 1); // Add 0.5
                }
            }
            modify_state(i, j, stride, modify, block_states);
        }
    }
    // decode sign
    for j in j_s..j_s + width {
        for i in i_s..i_s + height {
            let sp_idx = (j + i * stride) as usize;
            let state_p = get_u8(block_states, (i + 1) as i64 * i64::from(stride) + (j + 1) as i64);
            if (state_p >> HT_SHIFT_REF) & 1 != 0 {
                let bit = peek_bit(sig_prop, magref_segment, magref_length) as u32;
                if let Some(sp) = sample_buf.get_mut(sp_idx) {
                    *sp |= (bit << 31) as i32;
                }
            }
        }
    }
}

/// `jpeg2000_decode_sigprop_segment`.
#[allow(clippy::too_many_arguments)]
fn decode_sigprop_segment(
    modes: u8,
    width: i32,
    height: i32,
    stride: i32,
    magref_segment: &[u8],
    magref_length: u32,
    p_lsb: u8,
    sample_buf: &mut [i32],
    block_states: &mut [u8],
) {
    let mut sp_dec = StateVars::default();
    let num_v_stripe = height / 4;
    let num_h_stripe = width / 4;
    let b_width = 4;
    let mut b_height = 4;
    let mut i: i32 = 0;
    let mut j: i32;
    let is_causal = if modes & 0x08 != 0 { 1 } else { 0 };

    init_zero(&mut sp_dec);

    for _n1 in 0..num_v_stripe {
        j = 0;
        for _n2 in 0..num_h_stripe {
            process_stripes_block(
                &mut sp_dec, i, j, b_width, b_height, stride, i32::from(p_lsb), sample_buf,
                block_states, magref_segment, magref_length, is_causal,
            );
            j += 4;
        }
        let last_width = width % 4;
        if last_width != 0 {
            process_stripes_block(
                &mut sp_dec, i, j, last_width, b_height, stride, i32::from(p_lsb), sample_buf,
                block_states, magref_segment, magref_length, is_causal,
            );
        }
        i += 4;
    }

    // Decode remaining height stripes
    b_height = height % 4;
    j = 0;
    for _n2 in 0..num_h_stripe {
        process_stripes_block(
            &mut sp_dec, i, j, b_width, b_height, stride, i32::from(p_lsb), sample_buf,
            block_states, magref_segment, magref_length, is_causal,
        );
        j += 4;
    }
    let last_width = width % 4;
    if last_width != 0 {
        process_stripes_block(
            &mut sp_dec, i, j, last_width, b_height, stride, i32::from(p_lsb), sample_buf,
            block_states, magref_segment, magref_length, is_causal,
        );
    }
}

/// `jpeg2000_decode_magref_segment`.
#[allow(clippy::too_many_arguments)]
fn decode_magref_segment(
    width: i32,
    block_height: i32,
    stride: i32,
    magref_segment: &[u8],
    magref_length: u32,
    p_lsb: u8,
    sample_buf: &mut [i32],
    block_states: &mut [u8],
) {
    let mut mag_ref = StateVars::default();
    let num_v_stripe = block_height / 4;
    let mut height = 4;
    let mut i_start = 0;
    init_mag_ref(&mut mag_ref, magref_length);

    for _n1 in 0..num_v_stripe {
        for j in 0..width {
            for i in i_start..i_start + height {
                let sp_idx = (j + i * stride) as usize;
                if get_state(i, j, stride, HT_SHIFT_SIGMA, block_states) != 0 {
                    modify_state(i, j, stride, 1 << HT_SHIFT_REF_IND, block_states);
                    let bit = bitbuf_get_bits_lsb(&mut mag_ref, 1, magref_segment) as i32;
                    let mut tmp: i32 = 0xFFFF_FFFEu32 as i32 | bit;
                    tmp = (tmp as u32).wrapping_shl(u32::from(p_lsb)) as i32;
                    if let Some(sp) = sample_buf.get_mut(sp_idx) {
                        *sp &= tmp;
                        *sp |= 1 << (p_lsb - 1); // Add 0.5
                    }
                }
            }
        }
        i_start += 4;
    }

    height = block_height % 4;
    for j in 0..width {
        for i in i_start..i_start + height {
            let sp_idx = (j + i * stride) as usize;
            if get_state(i, j, stride, HT_SHIFT_SIGMA, block_states) != 0 {
                modify_state(i, j, stride, 1 << HT_SHIFT_REF_IND, block_states);
                let bit = bitbuf_get_bits_lsb(&mut mag_ref, 1, magref_segment) as i32;
                let mut tmp: i32 = 0xFFFF_FFFEu32 as i32 | bit;
                tmp = (tmp as u32).wrapping_shl(u32::from(p_lsb)) as i32;
                if let Some(sp) = sample_buf.get_mut(sp_idx) {
                    *sp &= tmp;
                    *sp |= 1 << (p_lsb - 1); // Add 0.5
                }
            }
        }
    }
}

/// Parameters for [`ff_jpeg2000_decode_htj2k`] - the subset of
/// `Jpeg2000DecoderContext`, `Jpeg2000CodingStyle` and `Jpeg2000Cblk` the
/// HT block decoder reads.
pub(crate) struct HtParams<'a> {
    /// `t1->data` (samples, C `int32_t`).
    pub data: &'a mut [u32],
    /// `t1->flags`.
    pub flags: &'a mut [i32],
    /// `t1->stride`.
    pub stride: i32,
    /// `cblk->data` (the compressed code-block bytes).
    pub cblk_data: &'a mut Vec<u8>,
    /// `cblk->length`.
    pub cblk_length: usize,
    /// `cblk->npasses`.
    pub npasses: u8,
    /// `cblk->zbp` (raw tag-tree zero bit planes).
    pub zbp: i32,
    /// `cblk->pass_lengths` (HT cleanup and refinement segment lengths).
    pub pass_lengths: [u32; 2],
    /// `cblk->modes` (copy of the coding style byte; VSC bit for sigprop).
    pub modes: u8,
    pub width: i32,
    pub height: i32,
    /// `M_b` from the quantization style.
    pub m_b: i32,
    pub roi_shift: u8,
}

/// `ff_jpeg2000_decode_htj2k`.
pub(crate) fn ff_jpeg2000_decode_htj2k(p: &mut HtParams<'_>) -> Result<i32, i32> {
    let width = p.width;
    let height = p.height;
    let m_b = p.m_b;
    let roi_shift = p.roi_shift;

    if width <= 0 || height <= 0 || width > 1024 || height > 1024 || (width as i64 * height as i64) > 4096 {
        return Err(AVERROR_INVALIDDATA);
    }

    let stride = p.stride as usize;
    let dlen = stride.saturating_mul(height as usize);
    let flen = stride.saturating_mul(height as usize + 2);
    if p.data.len() < dlen || p.flags.len() < flen {
        return Err(AVERROR_INVALIDDATA);
    }
    p.data[..dlen].fill(0);
    p.flags[..flen].fill(0);

    if p.npasses == 0 {
        return Ok(0);
    }

    let num_rempass = p.npasses % 3;
    let num_plhd_passes = if num_rempass != 0 {
        p.npasses - num_rempass
    } else {
        p.npasses - 3
    };
    let p0 = num_plhd_passes / 3;
    let z_blk = p.npasses - num_plhd_passes;
    if z_blk <= 0 {
        return Ok(0);
    }

    let l_cup = p.pass_lengths[0];
    let l_ref = p.pass_lengths[1];

    if l_cup < 2 {
        return Err(AVERROR_INVALIDDATA);
    }
    // Multiple HT Sets (Rec. ITU-T T.814, Annex B.1) are not supported.
    if l_cup as usize + l_ref as usize != p.cblk_length {
        return Err(AVERROR_INVALIDDATA);
    }

    // Private copy: the C decoder mutates Dcup in place; the caller's code
    // block data is not needed afterwards.
    let mut dbuf = p.cblk_data.clone();
    if dbuf.len() < p.cblk_length + 1 {
        dbuf.resize(p.cblk_length + 1, 0);
    }
    dbuf[p.cblk_length] = 0xFF; // extra byte for the refinement segment

    let s_blk = p0 as i32 + p.zbp;
    let p_lsb = 30 - s_blk;
    if !(2..=30).contains(&p_lsb) {
        return Err(AVERROR_PATCHWELCOME);
    }

    let lcup_i = l_cup as i32;
    let scup =
        (u32::from(at(&dbuf, lcup_i - 1)) << 4) + u32::from(at(&dbuf, lcup_i - 2) & 0x0F);
    if scup < 2 || scup > l_cup || scup > 4079 {
        return Err(AVERROR_INVALIDDATA);
    }
    let p_cup = l_cup - scup;

    // modDcup, before creating the vlc instance
    if let Some(slot) = dbuf.get_mut(l_cup as usize - 1) {
        *slot = 0xFF;
    }
    if let Some(slot) = dbuf.get_mut(l_cup as usize - 2) {
        *slot |= 0x0F;
    }

    let dcup = &dbuf[..];
    let dref_off = l_cup as usize;
    let dref: &[u8] = dbuf.get(dref_off..).unwrap_or(&[]);

    // Magnitude and refinement
    let mut mag_sgn = StateVars::default();
    init_zero(&mut mag_sgn);
    bitbuf_refill_forward(&mut mag_sgn, dcup, p_cup);

    // Significance propagation
    let mut sig_prop = StateVars::default();
    init_zero(&mut sig_prop);

    // Adaptive run length
    let mut mel = StateVars::default();
    init_mel(&mut mel, p_cup);

    // Variable Length coding
    let mut vlc = StateVars::default();
    init_vlc(&mut vlc, l_cup, p_cup, dcup);

    let mut mel_state = MelDecoderState::default();
    init_mel_decoder(&mut mel_state);

    let quad_buf_width = width + 4;
    let quad_buf_height = height + 4;
    let mut sample_buf: Vec<i32> = vec![0; (quad_buf_width * quad_buf_height) as usize];
    let mut block_states: Vec<u8> = vec![0; (quad_buf_width * quad_buf_height) as usize];

    let ret = decode_ht_cleanup_segment(
        // C: cblk->zbp = S_blk - 1 before the cleanup segment.
        s_blk - 1,
        &mut mel_state,
        &mut mel,
        &mut vlc,
        &mut mag_sgn,
        dcup,
        l_cup,
        p_cup,
        p_lsb as u8,
        width,
        height,
        quad_buf_width,
        &mut sample_buf,
        &mut block_states,
    )?;
    let _ = ret;

    if z_blk > 1 {
        decode_sigprop_segment(
            p.modes,
            width,
            height,
            quad_buf_width,
            dref,
            l_ref,
            (p_lsb - 1) as u8,
            &mut sample_buf,
            &mut block_states,
        );
    }

    if z_blk > 2 {
        decode_magref_segment(
            width,
            height,
            quad_buf_width,
            dref,
            l_ref,
            (p_lsb - 1) as u8,
            &mut sample_buf,
            &mut block_states,
        );
    }

    // Reconstruct the sample values
    let mask: u32 = ((u32::MAX as i64) >> (m_b + 1)) as u32;
    for y in 0..height {
        for x in 0..width {
            let n = (x + y * p.stride) as usize;
            let mut val = sample_buf[(x + y * quad_buf_width) as usize];
            let sign = val & i32::MIN;
            val &= i32::MAX;
            if roi_shift != 0 && ((val as u32) & !mask) == 0 {
                if (32 - (val as u32 | 1).leading_zeros()) < u32::from(roi_shift)
                    && val <= i32::MAX.wrapping_shr(u32::from(roi_shift))
                {
                    val = val.wrapping_shl(u32::from(roi_shift));
                } else {
                    return Err(AVERROR_PATCHWELCOME);
                }
            }
            if let Some(slot) = p.data.get_mut(n) {
                *slot = (val | sign) as u32;
            }
        }
    }

    Ok(1)
}
