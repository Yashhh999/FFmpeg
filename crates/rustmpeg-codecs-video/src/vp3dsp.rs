//! VP3/VP5/VP6 pixel DSP - port of `libavcodec/vp3dsp.c` (C paths) and the
//! `put_no_rnd_pixels_l2` helper. Used by the VP5/VP6 decoder.
//!
//! All arithmetic mirrors the C source including its unsigned wrapping:
//! `M(a, b)` is `((int)((SUINT)(a) * (b)) >> 16)` and the IDCT butterflies
//! accumulate in `unsigned int`.

#![allow(clippy::all)]

const IDCT_ADJUST_BEFORE_SHIFT: i32 = 8;
const XC1S7: i32 = 64277;
const XC2S6: i32 = 60547;
const XC3S5: i32 = 54491;
const XC4S4: i32 = 46341;
const XC5S3: i32 = 36410;
const XC6S2: i32 = 25080;
const XC7S1: i32 = 12785;

/// `M(a, b)` = `((int)((SUINT)(a) * (b)) >> 16)`.
#[inline]
fn m(a: i32, b: i32) -> i32 {
    (a.wrapping_mul(b) as u32 as i32) >> 16
}

#[inline]
fn clip_u8(a: i32) -> u8 {
    a.clamp(0, 255) as u8
}

#[inline]
fn ld(buf: &[u8], i: isize) -> u8 {
    if i < 0 {
        return 0;
    }
    buf.get(i as usize).copied().unwrap_or(0)
}

#[inline]
fn st(buf: &mut [u8], i: isize, v: u8) {
    if i >= 0 {
        if let Some(p) = buf.get_mut(i as usize) {
            *p = v;
        }
    }
}

/// `idct()` from vp3dsp.c; `ty` 1 = put, 2 = add.
fn idct(dst: &mut [u8], base: isize, stride: isize, input: &mut [i16; 64], ty: i32) {
    {
        let ip: &mut [i16] = input;
        for i in 0..8 {
            let ip = &mut ip[i..];
            if ip[0] | ip[8] | ip[16] | ip[24] | ip[32] | ip[40] | ip[48] | ip[56] != 0 {
                let a = m(XC1S7, i32::from(ip[8])) + m(XC7S1, i32::from(ip[56]));
                let b = m(XC7S1, i32::from(ip[8])) - m(XC1S7, i32::from(ip[56]));
                let c = m(XC3S5, i32::from(ip[24])) + m(XC5S3, i32::from(ip[40]));
                let d = m(XC3S5, i32::from(ip[40])) - m(XC5S3, i32::from(ip[24]));

                let ad = m(XC4S4, a.wrapping_sub(c));
                let bd = m(XC4S4, b.wrapping_sub(d));

                let cd = a.wrapping_add(c);
                let dd = b.wrapping_add(d);

                let e = m(XC4S4, i32::from(ip[0]) + i32::from(ip[32]));
                let f = m(XC4S4, i32::from(ip[0]) - i32::from(ip[32]));

                let g = m(XC2S6, i32::from(ip[16])) + m(XC6S2, i32::from(ip[48]));
                let h = m(XC6S2, i32::from(ip[16])) - m(XC2S6, i32::from(ip[48]));

                let ed = e - g;
                let gd = e + g;

                let add = f + ad;
                let bdd = bd - h;

                let fd = f - ad;
                let hd = bd + h;

                ip[0] = gd.wrapping_add(cd) as i16;
                ip[56] = gd.wrapping_sub(cd) as i16;

                ip[8] = add.wrapping_add(hd) as i16;
                ip[16] = add.wrapping_sub(hd) as i16;

                ip[24] = ed.wrapping_add(dd) as i16;
                ip[32] = ed.wrapping_sub(dd) as i16;

                ip[40] = fd.wrapping_add(bdd) as i16;
                ip[48] = fd.wrapping_sub(bdd) as i16;
            }
        }
    }

    {
        let ip: &mut [i16] = input;
        for i in 0..8 {
            let ip = &mut ip[8 * i..];
            let o = base + i as isize;
            if ip[1] | ip[2] | ip[3] | ip[4] | ip[5] | ip[6] | ip[7] != 0 {
                let a = m(XC1S7, i32::from(ip[1])) + m(XC7S1, i32::from(ip[7]));
                let b = m(XC7S1, i32::from(ip[1])) - m(XC1S7, i32::from(ip[7]));
                let c = m(XC3S5, i32::from(ip[3])) + m(XC5S3, i32::from(ip[5]));
                let d = m(XC3S5, i32::from(ip[5])) - m(XC5S3, i32::from(ip[3]));

                let ad = m(XC4S4, a.wrapping_sub(c));
                let bd = m(XC4S4, b.wrapping_sub(d));

                let cd = a.wrapping_add(c);
                let dd = b.wrapping_add(d);

                let mut e = m(XC4S4, i32::from(ip[0]) + i32::from(ip[4])) + 8;
                let mut f = m(XC4S4, i32::from(ip[0]) - i32::from(ip[4])) + 8;

                if ty == 1 {
                    e += 16 * 128;
                    f += 16 * 128;
                }

                let g = m(XC2S6, i32::from(ip[2])) + m(XC6S2, i32::from(ip[6]));
                let h = m(XC6S2, i32::from(ip[2])) - m(XC2S6, i32::from(ip[6]));

                let ed = e - g;
                let gd = e + g;

                let add = f + ad;
                let bdd = bd - h;

                let fd = f - ad;
                let hd = bd + h;

                if ty == 1 {
                    st(dst, o, clip_u8((gd + cd) >> 4));
                    st(dst, o + 7 * stride, clip_u8((gd - cd) >> 4));
                    st(dst, o + stride, clip_u8((add + hd) >> 4));
                    st(dst, o + 2 * stride, clip_u8((add - hd) >> 4));
                    st(dst, o + 3 * stride, clip_u8((ed + dd) >> 4));
                    st(dst, o + 4 * stride, clip_u8((ed - dd) >> 4));
                    st(dst, o + 5 * stride, clip_u8((fd + bdd) >> 4));
                    st(dst, o + 6 * stride, clip_u8((fd - bdd) >> 4));
                } else {
                    st(dst, o, clip_u8(i32::from(ld(dst, o)) + ((gd + cd) >> 4)));
                    st(dst, o + 7 * stride, clip_u8(i32::from(ld(dst, o + 7 * stride)) + ((gd - cd) >> 4)));
                    st(dst, o + stride, clip_u8(i32::from(ld(dst, o + stride)) + ((add + hd) >> 4)));
                    st(dst, o + 2 * stride, clip_u8(i32::from(ld(dst, o + 2 * stride)) + ((add - hd) >> 4)));
                    st(dst, o + 3 * stride, clip_u8(i32::from(ld(dst, o + 3 * stride)) + ((ed + dd) >> 4)));
                    st(dst, o + 4 * stride, clip_u8(i32::from(ld(dst, o + 4 * stride)) + ((ed - dd) >> 4)));
                    st(dst, o + 5 * stride, clip_u8(i32::from(ld(dst, o + 5 * stride)) + ((fd + bdd) >> 4)));
                    st(dst, o + 6 * stride, clip_u8(i32::from(ld(dst, o + 6 * stride)) + ((fd - bdd) >> 4)));
                }
            } else if ty == 1 {
                let v = clip_u8(128 + ((XC4S4.wrapping_mul(i32::from(ip[0])) + (IDCT_ADJUST_BEFORE_SHIFT << 16)) >> 20));
                for k in 0..8isize {
                    st(dst, o + k * stride, v);
                }
            } else if ip[0] != 0 {
                let v = (XC4S4.wrapping_mul(i32::from(ip[0])) + (IDCT_ADJUST_BEFORE_SHIFT << 16)) >> 20;
                for k in 0..8isize {
                    let p = o + k * stride;
                    st(dst, p, clip_u8(i32::from(ld(dst, p)) + v));
                }
            }
        }
    }
}

/// `idct10()` from vp3dsp.c (10-bit coefficient path, 8-bit output).
fn idct10(dst: &mut [u8], base: isize, stride: isize, input: &mut [i16; 64], ty: i32) {
    {
        let ip: &mut [i16] = input;
        for i in 0..4 {
            let ip = &mut ip[i..];
            if ip[0] | ip[8] | ip[16] | ip[24] != 0 {
                let a = m(XC1S7, i32::from(ip[8]));
                let b = m(XC7S1, i32::from(ip[8]));
                let c = m(XC3S5, i32::from(ip[24]));
                let d = -m(XC5S3, i32::from(ip[24]));

                let ad = m(XC4S4, a.wrapping_sub(c));
                let bd = m(XC4S4, b.wrapping_sub(d));

                let cd = a.wrapping_add(c);
                let dd = b.wrapping_add(d);

                let e = m(XC4S4, i32::from(ip[0]));
                let f = e;

                let g = m(XC2S6, i32::from(ip[16]));
                let h = m(XC6S2, i32::from(ip[16]));

                let ed = e - g;
                let gd = e + g;

                let add = f + ad;
                let bdd = bd - h;

                let fd = f - ad;
                let hd = bd + h;

                ip[0] = gd.wrapping_add(cd) as i16;
                ip[56] = gd.wrapping_sub(cd) as i16;
                ip[8] = add.wrapping_add(hd) as i16;
                ip[16] = add.wrapping_sub(hd) as i16;
                ip[24] = ed.wrapping_add(dd) as i16;
                ip[32] = ed.wrapping_sub(dd) as i16;
                ip[40] = fd.wrapping_add(bdd) as i16;
                ip[48] = fd.wrapping_sub(bdd) as i16;
            }
        }
    }

    {
        let ip: &mut [i16] = input;
        for i in 0..8 {
            let ip = &mut ip[8 * i..];
            let o = base + i as isize;
            if ip[0] | ip[1] | ip[2] | ip[3] != 0 {
                let a = m(XC1S7, i32::from(ip[1]));
                let b = m(XC7S1, i32::from(ip[1]));
                let c = m(XC3S5, i32::from(ip[3]));
                let d = -m(XC5S3, i32::from(ip[3]));

                let ad = m(XC4S4, a.wrapping_sub(c));
                let bd = m(XC4S4, b.wrapping_sub(d));

                let cd = a.wrapping_add(c);
                let dd = b.wrapping_add(d);

                let mut e = m(XC4S4, i32::from(ip[0]));
                if ty == 1 {
                    e += 16 * 128;
                }
                let f = e;

                let g = m(XC2S6, i32::from(ip[2]));
                let h = m(XC6S2, i32::from(ip[2]));

                let ed = e - g;
                let mut gd = e + g;

                let mut add = f + ad;
                let bdd = bd - h;

                let mut fd = f - ad;
                let hd = bd + h;

                gd += 8;
                add += 8;
                let ed = ed + 8;
                fd += 8;

                if ty == 1 {
                    st(dst, o, clip_u8((gd + cd) >> 4));
                    st(dst, o + 7 * stride, clip_u8((gd - cd) >> 4));
                    st(dst, o + stride, clip_u8((add + hd) >> 4));
                    st(dst, o + 2 * stride, clip_u8((add - hd) >> 4));
                    st(dst, o + 3 * stride, clip_u8((ed + dd) >> 4));
                    st(dst, o + 4 * stride, clip_u8((ed - dd) >> 4));
                    st(dst, o + 5 * stride, clip_u8((fd + bdd) >> 4));
                    st(dst, o + 6 * stride, clip_u8((fd - bdd) >> 4));
                } else {
                    st(dst, o, clip_u8(i32::from(ld(dst, o)) + ((gd + cd) >> 4)));
                    st(dst, o + 7 * stride, clip_u8(i32::from(ld(dst, o + 7 * stride)) + ((gd - cd) >> 4)));
                    st(dst, o + stride, clip_u8(i32::from(ld(dst, o + stride)) + ((add + hd) >> 4)));
                    st(dst, o + 2 * stride, clip_u8(i32::from(ld(dst, o + 2 * stride)) + ((add - hd) >> 4)));
                    st(dst, o + 3 * stride, clip_u8(i32::from(ld(dst, o + 3 * stride)) + ((ed + dd) >> 4)));
                    st(dst, o + 4 * stride, clip_u8(i32::from(ld(dst, o + 4 * stride)) + ((ed - dd) >> 4)));
                    st(dst, o + 5 * stride, clip_u8(i32::from(ld(dst, o + 5 * stride)) + ((fd + bdd) >> 4)));
                    st(dst, o + 6 * stride, clip_u8(i32::from(ld(dst, o + 6 * stride)) + ((fd - bdd) >> 4)));
                }
            } else if ty == 1 {
                for k in 0..8isize {
                    st(dst, o + k * stride, 128);
                }
            }
        }
    }
}

/// `ff_vp3dsp_idct10_put`.
pub fn idct10_put(dst: &mut [u8], base: isize, stride: isize, block: &mut [i16; 64]) {
    idct10(dst, base, stride, block, 1);
    block.fill(0);
}

/// `ff_vp3dsp_idct10_add`.
pub fn idct10_add(dst: &mut [u8], base: isize, stride: isize, block: &mut [i16; 64]) {
    idct10(dst, base, stride, block, 2);
    block.fill(0);
}

/// `vp3_idct_put_c`.
pub fn idct_put(dst: &mut [u8], base: isize, stride: isize, block: &mut [i16; 64]) {
    idct(dst, base, stride, block, 1);
    block.fill(0);
}

/// `vp3_idct_add_c`.
pub fn idct_add(dst: &mut [u8], base: isize, stride: isize, block: &mut [i16; 64]) {
    idct(dst, base, stride, block, 2);
    block.fill(0);
}

/// `vp3_idct_dc_add_c`.
pub fn idct_dc_add(dst: &mut [u8], base: isize, stride: isize, block: &mut [i16; 64]) {
    let dc = (i32::from(block[0]) + 15) >> 5;
    for y in 0..8isize {
        for x in 0..8isize {
            let p = base + y * stride + x;
            st(dst, p, clip_u8(i32::from(ld(dst, p)) + dc));
        }
    }
    block[0] = 0;
}

/// `vp3_v_loop_filter_c` with count 12.
pub fn v_loop_filter_12(first: &mut [u8], base: isize, stride: isize, bv: &[i32; 256]) {
    let nstride = -stride;
    for i in 0..12isize {
        let p = base + i;
        let fv = i32::from(ld(first, p + 2 * nstride)) - i32::from(ld(first, p + stride))
            + (i32::from(ld(first, p)) - i32::from(ld(first, p + nstride))) * 3;
        let fv = bv[(127 + ((fv + 4) >> 3)).clamp(0, 255) as usize];
        st(first, p + nstride, clip_u8(i32::from(ld(first, p + nstride)) + fv));
        st(first, p, clip_u8(i32::from(ld(first, p)) - fv));
    }
}

/// `vp3_h_loop_filter_c` with count 12.
pub fn h_loop_filter_12(first: &mut [u8], base: isize, stride: isize, bv: &[i32; 256]) {
    for i in 0..12isize {
        let p = base + i * stride;
        let fv = i32::from(ld(first, p - 2)) - i32::from(ld(first, p + 1))
            + (i32::from(ld(first, p)) - i32::from(ld(first, p - 1))) * 3;
        let fv = bv[(127 + ((fv + 4) >> 3)).clamp(0, 255) as usize];
        st(first, p - 1, clip_u8(i32::from(ld(first, p - 1)) + fv));
        st(first, p, clip_u8(i32::from(ld(first, p)) - fv));
    }
}

/// `put_no_rnd_pixels_l2` from vp3dsp.c.
pub fn put_no_rnd_pixels_l2(
    dst: &mut [u8],
    dbase: isize,
    s1: &[u8],
    b1: isize,
    s2: &[u8],
    b2: isize,
    stride: isize,
    h: i32,
) {
    for i in 0..h as isize {
        for j in 0..8isize {
            let a = u32::from(ld(s1, b1 + i * stride + j));
            let b = u32::from(ld(s2, b2 + i * stride + j));
            let v = (a & b).wrapping_add(((a ^ b) & 0xFE_FE_FE_FE) >> 1);
            st(dst, dbase + i * stride + j, (v & 0xFF) as u8);
        }
    }
}

/// `ff_vp3dsp_set_bounding_values` (C path, no x86 table extension).
pub fn set_bounding_values(bounding_values_array: &mut [i32; 256], filter_limit: i32) {
    const OFF: isize = 127;
    for v in bounding_values_array.iter_mut() {
        *v = 0;
    }
    for x in 0..filter_limit {
        bounding_values_array[(OFF - x as isize) as usize] = -x;
        bounding_values_array[(OFF + x as isize) as usize] = x;
    }
    let mut value = filter_limit;
    let mut x = filter_limit;
    while x < 128 && value != 0 {
        bounding_values_array[(OFF + x as isize) as usize] = value;
        bounding_values_array[(OFF - x as isize) as usize] = -value;
        x += 1;
        value -= 1;
    }
    if value != 0 {
        bounding_values_array[(OFF + 128) as usize] = value;
    }
    // Upstream's x86-only `bounding_values[129..=132]` writes land past the
    // 256-entry array and are read exclusively by the x86 SIMD loop filters
    // (`ARCH_X86` branch); the C loop filters only use [-127, 128], so they
    // are deliberately not written here.
}


