//! DXT1/DXT5 block compressors - literal port of the encoding subset of
//! `libavcodec/texturedspenc.c` (`ff_texturedspenc_init`'s `dxt1_block`/
//! `dxt5_block` and their helpers), used by the VBN encoder.
//!
//! The C code walks blocks with a negative stride (bottom-up rows); the
//! [`Block`] view reproduces that pointer arithmetic with bounds checks, so
//! malformed frames read zeros instead of out-of-bounds memory.

// Identifier names intentionally mirror the C source (`dirr`, `dirg`, ...).
#![allow(clippy::similar_names)]

const EXPAND5: [u8; 32] = [
    0, 8, 16, 24, 33, 41, 49, 57, 66, 74, 82, 90,
    99, 107, 115, 123, 132, 140, 148, 156, 165, 173, 181, 189,
    198, 206, 214, 222, 231, 239, 247, 255,
];

const EXPAND6: [u8; 64] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44,
    48, 52, 56, 60, 65, 69, 73, 77, 81, 85, 89, 93,
    97, 101, 105, 109, 113, 117, 121, 125, 130, 134, 138, 142,
    146, 150, 154, 158, 162, 166, 170, 174, 178, 182, 186, 190,
    195, 199, 203, 207, 211, 215, 219, 223, 227, 231, 235, 239,
    243, 247, 251, 255,
];

const MATCH5: [[u8; 2]; 256] = [
    [0, 0], [0, 0], [0, 1], [0, 1], [1, 0], [1, 0], [1, 0], [1, 1],
    [1, 1], [2, 0], [2, 0], [0, 4], [2, 1], [2, 1], [2, 1], [3, 0],
    [3, 0], [3, 0], [3, 1], [1, 5], [3, 2], [3, 2], [4, 0], [4, 0],
    [4, 1], [4, 1], [4, 2], [4, 2], [4, 2], [3, 5], [5, 1], [5, 1],
    [5, 2], [4, 4], [5, 3], [5, 3], [5, 3], [6, 2], [6, 2], [6, 2],
    [6, 3], [5, 5], [6, 4], [6, 4], [4, 8], [7, 3], [7, 3], [7, 3],
    [7, 4], [7, 4], [7, 4], [7, 5], [5, 9], [7, 6], [7, 6], [8, 4],
    [8, 4], [8, 5], [8, 5], [8, 6], [8, 6], [8, 6], [7, 9], [9, 5],
    [9, 5], [9, 6], [8, 8], [9, 7], [9, 7], [9, 7], [10, 6], [10, 6],
    [10, 6], [10, 7], [9, 9], [10, 8], [10, 8], [8, 12], [11, 7], [11, 7],
    [11, 7], [11, 8], [11, 8], [11, 8], [11, 9], [9, 13], [11, 10], [11, 10],
    [12, 8], [12, 8], [12, 9], [12, 9], [12, 10], [12, 10], [12, 10], [11, 13],
    [13, 9], [13, 9], [13, 10], [12, 12], [13, 11], [13, 11], [13, 11], [14, 10],
    [14, 10], [14, 10], [14, 11], [13, 13], [14, 12], [14, 12], [12, 16], [15, 11],
    [15, 11], [15, 11], [15, 12], [15, 12], [15, 12], [15, 13], [13, 17], [15, 14],
    [15, 14], [16, 12], [16, 12], [16, 13], [16, 13], [16, 14], [16, 14], [16, 14],
    [15, 17], [17, 13], [17, 13], [17, 14], [16, 16], [17, 15], [17, 15], [17, 15],
    [18, 14], [18, 14], [18, 14], [18, 15], [17, 17], [18, 16], [18, 16], [16, 20],
    [19, 15], [19, 15], [19, 15], [19, 16], [19, 16], [19, 16], [19, 17], [17, 21],
    [19, 18], [19, 18], [20, 16], [20, 16], [20, 17], [20, 17], [20, 18], [20, 18],
    [20, 18], [19, 21], [21, 17], [21, 17], [21, 18], [20, 20], [21, 19], [21, 19],
    [21, 19], [22, 18], [22, 18], [22, 18], [22, 19], [21, 21], [22, 20], [22, 20],
    [20, 24], [23, 19], [23, 19], [23, 19], [23, 20], [23, 20], [23, 20], [23, 21],
    [21, 25], [23, 22], [23, 22], [24, 20], [24, 20], [24, 21], [24, 21], [24, 22],
    [24, 22], [24, 22], [23, 25], [25, 21], [25, 21], [25, 22], [24, 24], [25, 23],
    [25, 23], [25, 23], [26, 22], [26, 22], [26, 22], [26, 23], [25, 25], [26, 24],
    [26, 24], [24, 28], [27, 23], [27, 23], [27, 23], [27, 24], [27, 24], [27, 24],
    [27, 25], [25, 29], [27, 26], [27, 26], [28, 24], [28, 24], [28, 25], [28, 25],
    [28, 26], [28, 26], [28, 26], [27, 29], [29, 25], [29, 25], [29, 26], [28, 28],
    [29, 27], [29, 27], [29, 27], [30, 26], [30, 26], [30, 26], [30, 27], [29, 29],
    [30, 28], [30, 28], [30, 28], [31, 27], [31, 27], [31, 27], [31, 28], [31, 28],
    [31, 28], [31, 29], [31, 29], [31, 30], [31, 30], [31, 30], [31, 31], [31, 31],
];

const MATCH6: [[u8; 2]; 256] = [
    [0, 0], [0, 1], [1, 0], [1, 0], [1, 1], [2, 0], [2, 1], [3, 0],
    [3, 0], [3, 1], [4, 0], [4, 0], [4, 1], [5, 0], [5, 1], [6, 0],
    [6, 0], [6, 1], [7, 0], [7, 0], [7, 1], [8, 0], [8, 1], [8, 1],
    [8, 2], [9, 1], [9, 2], [9, 2], [9, 3], [10, 2], [10, 3], [10, 3],
    [10, 4], [11, 3], [11, 4], [11, 4], [11, 5], [12, 4], [12, 5], [12, 5],
    [12, 6], [13, 5], [13, 6], [8, 16], [13, 7], [14, 6], [14, 7], [9, 17],
    [14, 8], [15, 7], [15, 8], [11, 16], [15, 9], [15, 10], [16, 8], [16, 9],
    [16, 10], [15, 13], [17, 9], [17, 10], [17, 11], [15, 16], [18, 10], [18, 11],
    [18, 12], [16, 16], [19, 11], [19, 12], [19, 13], [17, 17], [20, 12], [20, 13],
    [20, 14], [19, 16], [21, 13], [21, 14], [21, 15], [20, 17], [22, 14], [22, 15],
    [25, 10], [22, 16], [23, 15], [23, 16], [26, 11], [23, 17], [24, 16], [24, 17],
    [27, 12], [24, 18], [25, 17], [25, 18], [28, 13], [25, 19], [26, 18], [26, 19],
    [29, 14], [26, 20], [27, 19], [27, 20], [30, 15], [27, 21], [28, 20], [28, 21],
    [28, 21], [28, 22], [29, 21], [29, 22], [24, 32], [29, 23], [30, 22], [30, 23],
    [25, 33], [30, 24], [31, 23], [31, 24], [27, 32], [31, 25], [31, 26], [32, 24],
    [32, 25], [32, 26], [31, 29], [33, 25], [33, 26], [33, 27], [31, 32], [34, 26],
    [34, 27], [34, 28], [32, 32], [35, 27], [35, 28], [35, 29], [33, 33], [36, 28],
    [36, 29], [36, 30], [35, 32], [37, 29], [37, 30], [37, 31], [36, 33], [38, 30],
    [38, 31], [41, 26], [38, 32], [39, 31], [39, 32], [42, 27], [39, 33], [40, 32],
    [40, 33], [43, 28], [40, 34], [41, 33], [41, 34], [44, 29], [41, 35], [42, 34],
    [42, 35], [45, 30], [42, 36], [43, 35], [43, 36], [46, 31], [43, 37], [44, 36],
    [44, 37], [44, 37], [44, 38], [45, 37], [45, 38], [40, 48], [45, 39], [46, 38],
    [46, 39], [41, 49], [46, 40], [47, 39], [47, 40], [43, 48], [47, 41], [47, 42],
    [48, 40], [48, 41], [48, 42], [47, 45], [49, 41], [49, 42], [49, 43], [47, 48],
    [50, 42], [50, 43], [50, 44], [48, 48], [51, 43], [51, 44], [51, 45], [49, 49],
    [52, 44], [52, 45], [52, 46], [51, 48], [53, 45], [53, 46], [53, 47], [52, 49],
    [54, 46], [54, 47], [57, 42], [54, 48], [55, 47], [55, 48], [58, 43], [55, 49],
    [56, 48], [56, 49], [59, 44], [56, 50], [57, 49], [57, 50], [60, 45], [57, 51],
    [58, 50], [58, 51], [61, 46], [58, 52], [59, 51], [59, 52], [62, 47], [59, 53],
    [60, 52], [60, 53], [60, 53], [60, 54], [61, 53], [61, 54], [61, 54], [61, 55],
    [62, 54], [62, 55], [62, 55], [62, 56], [63, 55], [63, 56], [63, 56], [63, 57],
    [63, 58], [63, 59], [63, 59], [63, 60], [63, 61], [63, 62], [63, 62], [63, 63],
];

fn mul8(a: i32, b: i32) -> i32 {
    let t = a * b + 128;
    (t + (t >> 8)) >> 8
}

fn rgb2rgb565(r: i32, g: i32, b: i32) -> u16 {
    ((mul8(r, 31) << 11) | (mul8(g, 63) << 5) | mul8(b, 31)) as u16
}

fn lerp13(a: i32, b: i32) -> i32 {
    (2 * a + b) / 3
}

fn lerp13rgb(out: &mut [u8], p1: &[u8], p2: &[u8]) {
    out[0] = lerp13(p1[0] as i32, p2[0] as i32) as u8;
    out[1] = lerp13(p1[1] as i32, p2[1] as i32) as u8;
    out[2] = lerp13(p1[2] as i32, p2[2] as i32) as u8;
}

fn rgb5652rgb(out: &mut [u8], v: u16) {
    let rv = ((v & 0xf800) >> 11) as usize;
    let gv = ((v & 0x07e0) >> 5) as usize;
    let bv = (v & 0x001f) as usize;
    out[0] = EXPAND5[rv];
    out[1] = EXPAND6[gv];
    out[2] = EXPAND5[bv];
    out[3] = 0;
}

/// Bounds-checked view of a 4x4 block addressed with the C pointer/stride
/// arithmetic (`block[i + x*4 + y*stride]`, stride = -linesize).
#[derive(Clone, Copy)]
pub struct Block<'a> {
    data: &'a [u8],
    base: isize,
    stride: isize,
}

impl<'a> Block<'a> {
    pub fn new(data: &'a [u8], base: isize, stride: isize) -> Self {
        Self { data, base, stride }
    }

    fn at(&self, off: isize) -> u8 {
        let o = self.base + off;
        if o >= 0 {
            self.data.get(o as usize).copied().unwrap_or(0)
        } else {
            0
        }
    }

    fn px(&self, x: usize, y: usize, comp: usize) -> u8 {
        self.at((x * 4 + comp.min(3)) as isize + y as isize * self.stride)
    }
}

const INDEX_MAP: [u32; 8] = [
    0u32 << 30,
    2u32 << 30,
    0u32 << 30,
    2u32 << 30,
    3u32 << 30,
    3u32 << 30,
    1u32 << 30,
    1u32 << 30,
];

fn match_colors(block: &Block, c0: u16, c1: u16) -> u32 {
    let mut mask: u32 = 0;
    let mut dots = [0i32; 16];
    let mut stops = [0i32; 4];
    let mut color = [0u8; 16];
    let mut k = 0usize;

    rgb5652rgb(&mut color[0..4], c0);
    rgb5652rgb(&mut color[4..8], c1);
    {
        let (a, b) = color.split_at_mut(8);
        lerp13rgb(&mut b[0..4], &a[0..4], &a[4..8]);
    }
    {
        let (a, b) = color.split_at_mut(8);
        lerp13rgb(&mut b[4..8], &a[4..8], &a[0..4]);
    }

    let dirr = color[0] as i32 - color[4] as i32;
    let dirg = color[1] as i32 - color[5] as i32;
    let dirb = color[2] as i32 - color[6] as i32;

    for y in 0..4usize {
        for x in 0..4usize {
            dots[k] = block.px(x, y, 0) as i32 * dirr
                + block.px(x, y, 1) as i32 * dirg
                + block.px(x, y, 2) as i32 * dirb;
            k += 1;
        }
        stops[y] = color[y * 4] as i32 * dirr
            + color[y * 4 + 1] as i32 * dirg
            + color[y * 4 + 2] as i32 * dirb;
    }

    let c0_point = (stops[1] + stops[3]) >> 1;
    let half_point = (stops[3] + stops[2]) >> 1;
    let c3_point = (stops[2] + stops[0]) >> 1;

    for dot in dots {
        let bits = (if dot < half_point { 4 } else { 0 })
            | (if dot < c0_point { 2 } else { 0 })
            | (if dot < c3_point { 1 } else { 0 });
        mask >>= 2;
        mask |= INDEX_MAP[bits];
    }

    mask
}

fn optimize_colors(block: &Block, pmax16: &mut u16, pmin16: &mut u16) {
    const ITER_POWER: i32 = 4;
    let mut cov = [0i32; 6];
    let mut mu = [0i32; 3];
    let mut min = [0i32; 3];
    let mut max = [0i32; 3];
    let mut covf = [0f32; 6];

    for ch in 0..3usize {
        let mut muv = block.px(0, 0, ch) as i32;
        let mut minv = muv;
        let mut maxv = muv;
        for y in 0..4usize {
            for x in 0..4usize {
                let v = block.px(x, y, ch) as i32;
                muv += v;
                if v < minv {
                    minv = v;
                } else if v > maxv {
                    maxv = v;
                }
            }
        }
        mu[ch] = (muv + 8) >> 4;
        min[ch] = minv;
        max[ch] = maxv;
    }

    for y in 0..4usize {
        for x in 0..4usize {
            let r = block.px(x, y, 0) as i32 - mu[0];
            let g = block.px(x, y, 1) as i32 - mu[1];
            let b = block.px(x, y, 2) as i32 - mu[2];
            cov[0] += r * r;
            cov[1] += r * g;
            cov[2] += r * b;
            cov[3] += g * g;
            cov[4] += g * b;
            cov[5] += b * b;
        }
    }

    for x in 0..6 {
        covf[x] = cov[x] as f32 / 255.0f32;
    }

    let mut vfr = (max[0] - min[0]) as f32;
    let mut vfg = (max[1] - min[1]) as f32;
    let mut vfb = (max[2] - min[2]) as f32;

    for _ in 0..ITER_POWER {
        let r = vfr * covf[0] + vfg * covf[1] + vfb * covf[2];
        let g = vfr * covf[1] + vfg * covf[3] + vfb * covf[4];
        let b = vfr * covf[2] + vfg * covf[4] + vfb * covf[5];
        vfr = r;
        vfg = g;
        vfb = b;
    }

    let mut magn = f64::from(vfr.abs());
    if f64::from(vfg.abs()) > magn {
        magn = f64::from(vfg.abs());
    }
    if f64::from(vfb.abs()) > magn {
        magn = f64::from(vfb.abs());
    }

    let (v_r, v_g, v_b) = if magn < 4.0f64 {
        (299i32, 587i32, 114i32)
    } else {
        magn = 512.0f64 / magn;
        (
            (f64::from(vfr) * magn) as i32,
            (f64::from(vfg) * magn) as i32,
            (f64::from(vfb) * magn) as i32,
        )
    };

    let mut mind = block.px(0, 0, 0) as i32 * v_r
        + block.px(0, 0, 1) as i32 * v_g
        + block.px(0, 0, 2) as i32 * v_b;
    let mut maxd = mind;
    let (mut minx, mut miny) = (0usize, 0usize);
    let (mut maxx, mut maxy) = (0usize, 0usize);
    for y in 0..4usize {
        for x in 0..4usize {
            let dot = block.px(x, y, 0) as i32 * v_r
                + block.px(x, y, 1) as i32 * v_g
                + block.px(x, y, 2) as i32 * v_b;
            if dot < mind {
                mind = dot;
                minx = x;
                miny = y;
            } else if dot > maxd {
                maxd = dot;
                maxx = x;
                maxy = y;
            }
        }
    }

    *pmax16 = rgb2rgb565(
        block.px(maxx, maxy, 0) as i32,
        block.px(maxx, maxy, 1) as i32,
        block.px(maxx, maxy, 2) as i32,
    );
    *pmin16 = rgb2rgb565(
        block.px(minx, miny, 0) as i32,
        block.px(minx, miny, 1) as i32,
        block.px(minx, miny, 2) as i32,
    );
}

fn av_clip_uint8(a: i32) -> u8 {
    if a < 0 {
        0
    } else if a > 255 {
        255
    } else {
        a as u8
    }
}

fn av_clip_uintp2(a: i32, p: u32) -> i32 {
    if a & !((1i32 << p) - 1) != 0 {
        (!a >> 31) & ((1i32 << p) - 1)
    } else {
        a
    }
}

/// x86 `cvttss2si` semantics for the C float-to-int conversions: NaN and
/// out-of-range values become `INT_MIN` (Rust's `as` would saturate).
fn f2i_c(v: f32) -> i32 {
    if v.is_nan() || v >= 2_147_483_648.0f32 || v < -2_147_483_648.0f32 {
        i32::MIN
    } else {
        v as i32
    }
}

fn refine_colors(block: &Block, pmax16: &mut u16, pmin16: &mut u16, mask: u32) -> bool {
    const W1TAB: [i32; 4] = [3, 0, 2, 1];
    const PRODS: [i32; 4] = [0x0009_0000, 0x0000_0900, 0x0004_0102, 0x0001_0402];

    let mut cm = mask;
    let old_min = *pmin16;
    let old_max = *pmax16;
    let (min16, max16);

    if (mask ^ (mask << 2)) < 4 {
        let (mut r, mut g, mut b) = (8i32, 8i32, 8i32);
        for y in 0..4usize {
            for x in 0..4usize {
                r += block.px(x, y, 0) as i32;
                g += block.px(x, y, 1) as i32;
                b += block.px(x, y, 2) as i32;
            }
        }
        r >>= 4;
        g >>= 4;
        b >>= 4;
        max16 = ((MATCH5[r as usize][0] as u16) << 11)
            | ((MATCH6[g as usize][0] as u16) << 5)
            | MATCH5[b as usize][0] as u16;
        min16 = ((MATCH5[r as usize][1] as u16) << 11)
            | ((MATCH6[g as usize][1] as u16) << 5)
            | MATCH5[b as usize][1] as u16;
    } else {
        let mut at1_r = 0i32;
        let mut at1_g = 0i32;
        let mut at1_b = 0i32;
        let mut at2_r = 0i32;
        let mut at2_g = 0i32;
        let mut at2_b = 0i32;
        let mut akku = 0i32;

        for y in 0..4usize {
            for x in 0..4usize {
                let step = (cm & 3) as usize;
                let w1 = W1TAB[step];
                let r = block.px(x, y, 0) as i32;
                let g = block.px(x, y, 1) as i32;
                let b = block.px(x, y, 2) as i32;
                akku = akku.wrapping_add(PRODS[step]);
                at1_r += w1 * r;
                at1_g += w1 * g;
                at1_b += w1 * b;
                at2_r += r;
                at2_g += g;
                at2_b += b;
                cm >>= 2;
            }
        }

        at2_r = 3 * at2_r - at1_r;
        at2_g = 3 * at2_g - at1_g;
        at2_b = 3 * at2_b - at1_b;

        let xx = akku >> 16;
        let yy = (akku >> 8) & 0xFF;
        let xy = akku & 0xFF;

        let fr = 3.0f32 * 31.0f32 / 255.0f32 / ((xx * yy - xy * xy) as f32);
        let fg = fr * 63.0f32 / 31.0f32;
        let fb = fr;

        let max = (av_clip_uintp2(f2i_c(((at1_r * yy - at2_r * xy) as f32) * fr + 0.5f32), 5) << 11)
            | (av_clip_uintp2(f2i_c(((at1_g * yy - at2_g * xy) as f32) * fg + 0.5f32), 6) << 5)
            | av_clip_uintp2(f2i_c(((at1_b * yy - at2_b * xy) as f32) * fb + 0.5f32), 5);
        let min = (av_clip_uintp2(f2i_c(((at2_r * xx - at1_r * xy) as f32) * fr + 0.5f32), 5) << 11)
            | (av_clip_uintp2(f2i_c(((at2_g * xx - at1_g * xy) as f32) * fg + 0.5f32), 6) << 5)
            | av_clip_uintp2(f2i_c(((at2_b * xx - at1_b * xy) as f32) * fb + 0.5f32), 5);
        max16 = max as u16;
        min16 = min as u16;
    }

    *pmin16 = min16;
    *pmax16 = max16;
    old_min != min16 || old_max != max16
}

fn constant_color(block: &Block) -> bool {
    let first = [block.px(0, 0, 0), block.px(0, 0, 1), block.px(0, 0, 2), block.px(0, 0, 3)];
    for y in 0..4usize {
        for x in 0..4usize {
            for c in 0..4 {
                if first[c] != block.px(x, y, c) {
                    return false;
                }
            }
        }
    }
    true
}

fn compress_color(dst: &mut [u8], block: &Block) {
    let mut max16: u16;
    let mut min16: u16;
    let mut mask: u32;
    let constant = constant_color(block);

    if constant {
        let r = block.px(0, 0, 0) as usize;
        let g = block.px(0, 0, 1) as usize;
        let b = block.px(0, 0, 2) as usize;
        mask = 0xAAAA_AAAA;
        max16 = ((MATCH5[r][0] as u16) << 11)
            | ((MATCH6[g][0] as u16) << 5)
            | MATCH5[b][0] as u16;
        min16 = ((MATCH5[r][1] as u16) << 11)
            | ((MATCH6[g][1] as u16) << 5)
            | MATCH5[b][1] as u16;
    } else {
        max16 = 0;
        min16 = 0;
        optimize_colors(block, &mut max16, &mut min16);
        mask = if max16 != min16 {
            match_colors(block, max16, min16)
        } else {
            0
        };
        let refine = refine_colors(block, &mut max16, &mut min16, mask);
        if refine {
            mask = if max16 != min16 {
                match_colors(block, max16, min16)
            } else {
                0
            };
        }
    }

    if max16 < min16 {
        std::mem::swap(&mut min16, &mut max16);
        mask ^= 0x5555_5555;
    }

    dst[0..2].copy_from_slice(&max16.to_le_bytes());
    dst[2..4].copy_from_slice(&min16.to_le_bytes());
    dst[4..8].copy_from_slice(&mask.to_le_bytes());
}

fn compress_alpha(dst: &mut [u8], block: &Block) {
    let mut bits = 0i32;
    let mut mask = 0i32;

    for b in dst.iter_mut().take(8) {
        *b = 0;
    }

    let mut mn = block.px(0, 0, 3) as i32;
    let mut mx = mn;
    for y in 0..4usize {
        for x in 0..4usize {
            let val = block.px(x, y, 3) as i32;
            if val < mn {
                mn = val;
            } else if val > mx {
                mx = val;
            }
        }
    }

    dst[0] = mx as u8;
    dst[1] = mn as u8;
    let dstart = 2usize;

    if mn == mx {
        return;
    }

    let dist = mx - mn;
    let dist4 = dist * 4;
    let dist2 = dist * 2;
    let bias = if dist < 8 {
        dist - 1 - mn * 7
    } else {
        dist / 2 + 2 - mn * 7
    };

    let mut di = dstart;
    for y in 0..4usize {
        for x in 0..4usize {
            let mut alp = block.px(x, y, 3) as i32 * 7 + bias;
            let mut ind: i32;

            let mut tmp = if alp >= dist4 { -1 } else { 0 };
            ind = tmp & 4;
            alp -= dist4 & tmp;
            tmp = if alp >= dist2 { -1 } else { 0 };
            ind += tmp & 2;
            alp -= dist2 & tmp;
            ind += if alp >= dist { 1 } else { 0 };

            ind = -ind & 7;
            ind ^= if 2 > ind { 1 } else { 0 };

            mask |= ind << bits;
            bits += 3;
            if bits >= 8 {
                dst[di] = mask as u8;
                di += 1;
                mask >>= 8;
                bits -= 8;
            }
        }
    }
}

/// `dxt1_block()`: compress a 4x4 RGBA block to 8 bytes.
pub fn dxt1_block(dst: &mut [u8], block: &Block) {
    compress_color(dst, block);
}

/// `dxt5_block()`: compress a 4x4 RGBA block to 16 bytes.
pub fn dxt5_block(dst: &mut [u8], block: &Block) {
    let (alpha, color) = dst.split_at_mut(8);
    compress_alpha(alpha, block);
    compress_color(color, block);
}

/// `rgba2ycocg()`: convert one RGBA pixel to unscaled YCoCg.
fn rgba2ycocg(dst: &mut [u8], pixel: &[u8]) {
    let r = pixel[0] as i32;
    let g = (pixel[1] as i32 + 1) >> 1;
    let b = pixel[2] as i32;
    let t = (2 + r + b) >> 2;

    dst[0] = av_clip_uint8(128 + ((r - b + 1) >> 1)); /* Co */
    dst[1] = av_clip_uint8(128 + g - t); /* Cg */
    dst[2] = 0;
    dst[3] = av_clip_uint8(g + t); /* Y */
}

/// `dxt5ys_block()`: DXT5-YCoCg compression (reorder to YCoCg, then run the
/// ordinary DXT5 alpha + color compressors).
pub fn dxt5ys_block(dst: &mut [u8], block: &Block) {
    let mut reorder = [0u8; 64];
    for y in 0..4 {
        for x in 0..4 {
            let src = [
                block.px(x, y, 0),
                block.px(x, y, 1),
                block.px(x, y, 2),
                block.px(x, y, 3),
            ];
            rgba2ycocg(&mut reorder[x * 4 + y * 16..x * 4 + y * 16 + 4], &src);
        }
    }
    let reordered = Block::new(&reorder, 0, 16);
    let (alpha, color) = dst.split_at_mut(8);
    compress_alpha(alpha, &reordered);
    compress_color(color, &reordered);
}
