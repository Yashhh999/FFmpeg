//! Colorspace utilities — literal port of `libavutil/csp.c` (release/9.1,
//! upstream @ 6f15ff6) together with the `AVCOL_*` enum values it indexes
//! from `libavutil/pixfmt.h`.
//!
//! All lookup tables keep the C designated-initializer layout: unset slots
//! are zero (`AVRational { num: 0, den: 0 }` / `0.0` / `None`) exactly like
//! the C static arrays, and the accessors keep the C range checks (including
//! the signed `trc < AVCOL_TRC_NB` comparison in `av_csp_approximate_trc_gamma`,
//! where C indexes out of bounds for negative input).
//!
//! The `AVR(d)` macro `{ (int)(d * 100000 + 0.5), 100000 }` is folded to its
//! integer value at each use site; the C expression is shown in the comment.

use crate::rational::{av_add_q, av_cmp_q, av_sub_q, AVRational};

// ------------------------------------------------------------------ pixfmt.h

pub const AVCOL_SPC_RGB: i32 = 0;
pub const AVCOL_SPC_BT709: i32 = 1;
pub const AVCOL_SPC_UNSPECIFIED: i32 = 2;
pub const AVCOL_SPC_RESERVED: i32 = 3;
pub const AVCOL_SPC_FCC: i32 = 4;
pub const AVCOL_SPC_BT470BG: i32 = 5;
pub const AVCOL_SPC_SMPTE170M: i32 = 6;
pub const AVCOL_SPC_SMPTE240M: i32 = 7;
pub const AVCOL_SPC_YCGCO: i32 = 8;
pub const AVCOL_SPC_YCOCG: i32 = AVCOL_SPC_YCGCO;
pub const AVCOL_SPC_BT2020_NCL: i32 = 9;
pub const AVCOL_SPC_BT2020_CL: i32 = 10;
pub const AVCOL_SPC_SMPTE2085: i32 = 11;
pub const AVCOL_SPC_CHROMA_DERIVED_NCL: i32 = 12;
pub const AVCOL_SPC_CHROMA_DERIVED_CL: i32 = 13;
pub const AVCOL_SPC_ICTCP: i32 = 14;
pub const AVCOL_SPC_IPT_C2: i32 = 15;
pub const AVCOL_SPC_YCGCO_RE: i32 = 16;
pub const AVCOL_SPC_YCGCO_RO: i32 = 17;
pub const AVCOL_SPC_NB: i32 = 18;

pub const AVCOL_PRI_RESERVED0: i32 = 0;
pub const AVCOL_PRI_BT709: i32 = 1;
pub const AVCOL_PRI_UNSPECIFIED: i32 = 2;
pub const AVCOL_PRI_RESERVED: i32 = 3;
pub const AVCOL_PRI_BT470M: i32 = 4;
pub const AVCOL_PRI_BT470BG: i32 = 5;
pub const AVCOL_PRI_SMPTE170M: i32 = 6;
pub const AVCOL_PRI_SMPTE240M: i32 = 7;
pub const AVCOL_PRI_FILM: i32 = 8;
pub const AVCOL_PRI_BT2020: i32 = 9;
pub const AVCOL_PRI_SMPTE428: i32 = 10;
pub const AVCOL_PRI_SMPTE431: i32 = 11;
pub const AVCOL_PRI_SMPTE432: i32 = 12;
pub const AVCOL_PRI_EBU3213: i32 = 22;
pub const AVCOL_PRI_JEDEC_P22: i32 = AVCOL_PRI_EBU3213;
pub const AVCOL_PRI_NB: i32 = 23;
pub const AVCOL_PRI_EXT_BASE: i32 = 256;
pub const AVCOL_PRI_V_GAMUT: i32 = AVCOL_PRI_EXT_BASE;
pub const AVCOL_PRI_EXT_NB: i32 = 257;

pub const AVCOL_TRC_RESERVED0: i32 = 0;
pub const AVCOL_TRC_BT709: i32 = 1;
pub const AVCOL_TRC_UNSPECIFIED: i32 = 2;
pub const AVCOL_TRC_RESERVED: i32 = 3;
pub const AVCOL_TRC_GAMMA22: i32 = 4;
pub const AVCOL_TRC_GAMMA28: i32 = 5;
pub const AVCOL_TRC_SMPTE170M: i32 = 6;
pub const AVCOL_TRC_SMPTE240M: i32 = 7;
pub const AVCOL_TRC_LINEAR: i32 = 8;
pub const AVCOL_TRC_LOG: i32 = 9;
pub const AVCOL_TRC_LOG_SQRT: i32 = 10;
pub const AVCOL_TRC_IEC61966_2_4: i32 = 11;
pub const AVCOL_TRC_BT1361_ECG: i32 = 12;
pub const AVCOL_TRC_IEC61966_2_1: i32 = 13;
pub const AVCOL_TRC_BT2020_10: i32 = 14;
pub const AVCOL_TRC_BT2020_12: i32 = 15;
pub const AVCOL_TRC_SMPTE2084: i32 = 16;
pub const AVCOL_TRC_SMPTE428: i32 = 17;
pub const AVCOL_TRC_ARIB_STD_B67: i32 = 18;
pub const AVCOL_TRC_NB: i32 = 19;
pub const AVCOL_TRC_EXT_BASE: i32 = 256;
pub const AVCOL_TRC_V_LOG: i32 = AVCOL_TRC_EXT_BASE;
pub const AVCOL_TRC_EXT_NB: i32 = 257;

// ------------------------------------------------------------- structs & types

/// Struct containing luma coefficients to be used for RGB to YUV/YCoCg, or
/// similar calculations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AVLumaCoefficients {
    pub cr: AVRational,
    pub cg: AVRational,
    pub cb: AVRational,
}

/// Chromaticity x and y values for the CIE 1931 definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AVCIExy {
    pub x: AVRational,
    pub y: AVRational,
}

/// Red, green and blue primary locations as CIE 1931 x/y.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AVPrimaryCoefficients {
    pub r: AVCIExy,
    pub g: AVCIExy,
    pub b: AVCIExy,
}

/// White point location as CIE 1931 x/y (`typedef AVCIExy`).
pub type AVWhitepointCoefficients = AVCIExy;

/// Complete description of a color gamut (white point + primaries).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AVColorPrimariesDesc {
    pub wp: AVWhitepointCoefficients,
    pub prim: AVPrimaryCoefficients,
}

/// `av_csp_trc_function`: double -> double transfer function.
pub type CspTrcFn = fn(f64) -> f64;

/// `av_csp_eotf_function`: (Lw, Lb, c[3]) -> (), in place on `c`.
pub type CspEotfFn = fn(f64, f64, &mut [f64; 3]);

const fn q(num: i32, den: i32) -> AVRational {
    AVRational::new(num, den)
}

const fn xy(xn: i32, xd: i32, yn: i32, yd: i32) -> AVCIExy {
    AVCIExy {
        x: q(xn, xd),
        y: q(yn, yd),
    }
}

const ZERO_XY: AVCIExy = xy(0, 0, 0, 0);

// -------------------------------------------------------------- luma table

const ZERO_LUMA: AVLumaCoefficients = AVLumaCoefficients {
    cr: q(0, 0),
    cg: q(0, 0),
    cb: q(0, 0),
};

const fn luma(cr: i32, cg: i32, cb: i32) -> AVLumaCoefficients {
    AVLumaCoefficients {
        cr: q(cr, 100000),
        cg: q(cg, 100000),
        cb: q(cb, 100000),
    }
}

/// `luma_coefficients[AVCOL_SPC_NB]`; unset entries are `{0}`.
static LUMA_COEFFICIENTS: [AVLumaCoefficients; AVCOL_SPC_NB as usize] = [
    luma(100000, 100000, 100000), // AVCOL_SPC_RGB: AVR(1), AVR(1), AVR(1)
    luma(21260, 71520, 7220),     // AVCOL_SPC_BT709: AVR(0.2126), AVR(0.7152), AVR(0.0722)
    ZERO_LUMA,                    // AVCOL_SPC_UNSPECIFIED
    ZERO_LUMA,                    // AVCOL_SPC_RESERVED
    luma(30000, 59000, 11000),    // AVCOL_SPC_FCC: AVR(0.30), AVR(0.59), AVR(0.11)
    luma(29900, 58700, 11400),    // AVCOL_SPC_BT470BG: AVR(0.299), AVR(0.587), AVR(0.114)
    luma(29900, 58700, 11400),    // AVCOL_SPC_SMPTE170M: AVR(0.299), AVR(0.587), AVR(0.114)
    luma(21200, 70100, 8700),     // AVCOL_SPC_SMPTE240M: AVR(0.212), AVR(0.701), AVR(0.087)
    luma(25000, 50000, 25000),    // AVCOL_SPC_YCGCO: AVR(0.25), AVR(0.5), AVR(0.25)
    luma(26270, 67800, 5930),     // AVCOL_SPC_BT2020_NCL: AVR(0.2627), AVR(0.6780), AVR(0.0593)
    luma(26270, 67800, 5930),     // AVCOL_SPC_BT2020_CL: AVR(0.2627), AVR(0.6780), AVR(0.0593)
    ZERO_LUMA,                    // AVCOL_SPC_SMPTE2085
    ZERO_LUMA,                    // AVCOL_SPC_CHROMA_DERIVED_NCL
    ZERO_LUMA,                    // AVCOL_SPC_CHROMA_DERIVED_CL
    ZERO_LUMA,                    // AVCOL_SPC_ICTCP
    ZERO_LUMA,                    // AVCOL_SPC_IPT_C2
    ZERO_LUMA,                    // AVCOL_SPC_YCGCO_RE
    ZERO_LUMA,                    // AVCOL_SPC_YCGCO_RO
];

/// `av_csp_luma_coeffs_from_avcsp()`.
#[must_use]
pub fn av_csp_luma_coeffs_from_avcsp(csp: i32) -> Option<&'static AVLumaCoefficients> {
    if (csp as u32) >= AVCOL_SPC_NB as u32 {
        return None;
    }
    let coeffs = &LUMA_COEFFICIENTS[csp as usize];
    if coeffs.cr.num == 0 {
        return None;
    }
    Some(coeffs)
}

// --------------------------------------------------------- primaries tables

const ZERO_PRI: AVColorPrimariesDesc = AVColorPrimariesDesc {
    wp: ZERO_XY,
    prim: AVPrimaryCoefficients {
        r: ZERO_XY,
        g: ZERO_XY,
        b: ZERO_XY,
    },
};

const fn pri(
    wpx: i32,
    wpy: i32,
    rx: i32,
    ry: i32,
    gx: i32,
    gy: i32,
    bx: i32,
    by: i32,
) -> AVColorPrimariesDesc {
    AVColorPrimariesDesc {
        wp: xy(wpx, 100000, wpy, 100000),
        prim: AVPrimaryCoefficients {
            r: xy(rx, 100000, ry, 100000),
            g: xy(gx, 100000, gy, 100000),
            b: xy(bx, 100000, by, 100000),
        },
    }
}

// WP_D65 = { AVR(0.3127), AVR(0.3290) }
// WP_C   = { AVR(0.3100), AVR(0.3160) }
// WP_DCI = { AVR(0.3140), AVR(0.3510) }
// WP_E   = { {1, 3}, {1, 3} }
const WP_D65_X: i32 = 31270;
const WP_D65_Y: i32 = 32900;
const WP_C_X: i32 = 31000;
const WP_C_Y: i32 = 31600;
const WP_DCI_X: i32 = 31400;
const WP_DCI_Y: i32 = 35100;

/// `color_primaries[AVCOL_PRI_NB]`; unset entries are `{0}`.
static COLOR_PRIMARIES: [AVColorPrimariesDesc; AVCOL_PRI_NB as usize] = [
    ZERO_PRI,                                                         // AVCOL_PRI_RESERVED0
    pri(WP_D65_X, WP_D65_Y, 64000, 33000, 30000, 60000, 15000, 6000), // BT709
    ZERO_PRI,                                                         // AVCOL_PRI_UNSPECIFIED
    ZERO_PRI,                                                         // AVCOL_PRI_RESERVED
    pri(WP_C_X, WP_C_Y, 67000, 33000, 21000, 71000, 14000, 8000),     // BT470M
    pri(WP_D65_X, WP_D65_Y, 64000, 33000, 29000, 60000, 15000, 6000), // BT470BG
    pri(WP_D65_X, WP_D65_Y, 63000, 34000, 31000, 59500, 15500, 7000), // SMPTE170M
    pri(WP_D65_X, WP_D65_Y, 63000, 34000, 31000, 59500, 15500, 7000), // SMPTE240M
    pri(WP_C_X, WP_C_Y, 68100, 31900, 24300, 69200, 14500, 4900),     // FILM
    pri(WP_D65_X, WP_D65_Y, 70800, 29200, 17000, 79700, 13100, 4600), // BT2020
    // SMPTE428 uses WP_E = { {1,3}, {1,3} } (raw rationals, not AVR)
    AVColorPrimariesDesc {
        wp: AVCIExy {
            x: q(1, 3),
            y: q(1, 3),
        },
        prim: AVPrimaryCoefficients {
            r: xy(73500, 100000, 26500, 100000),
            g: xy(27400, 100000, 71800, 100000),
            b: xy(16700, 100000, 900, 100000),
        },
    },
    pri(WP_DCI_X, WP_DCI_Y, 68000, 32000, 26500, 69000, 15000, 6000), // SMPTE431
    pri(WP_D65_X, WP_D65_Y, 68000, 32000, 26500, 69000, 15000, 6000), // SMPTE432
    ZERO_PRI,                                                         // 13
    ZERO_PRI,                                                         // 14
    ZERO_PRI,                                                         // 15
    ZERO_PRI,                                                         // 16
    ZERO_PRI,                                                         // 17
    ZERO_PRI,                                                         // 18
    ZERO_PRI,                                                         // 19
    ZERO_PRI,                                                         // 20
    ZERO_PRI,                                                         // 21
    pri(WP_D65_X, WP_D65_Y, 63000, 34000, 29500, 60500, 15500, 7700), // JEDEC_P22 (22)
];

/// `color_primaries_ext[AVCOL_PRI_EXT_NB - AVCOL_PRI_EXT_BASE]`.
static COLOR_PRIMARIES_EXT: [AVColorPrimariesDesc;
    (AVCOL_PRI_EXT_NB - AVCOL_PRI_EXT_BASE) as usize] = [
    pri(WP_D65_X, WP_D65_Y, 73000, 28000, 16500, 84000, 10000, -2999), // AVCOL_PRI_V_GAMUT: AVR(-0.030)
];

/// `av_csp_primaries_desc_from_id()`.
#[must_use]
pub fn av_csp_primaries_desc_from_id(prm: i32) -> Option<&'static AVColorPrimariesDesc> {
    let p: Option<&AVColorPrimariesDesc> = if (prm as u32) < AVCOL_PRI_NB as u32 {
        Some(&COLOR_PRIMARIES[prm as usize])
    } else if (prm as u32) >= AVCOL_PRI_EXT_BASE as u32 && (prm as u32) < AVCOL_PRI_EXT_NB as u32 {
        Some(&COLOR_PRIMARIES_EXT[(prm - AVCOL_PRI_EXT_BASE) as usize])
    } else {
        None
    };
    match p {
        Some(p) if p.prim.r.x.num != 0 => Some(p),
        _ => None,
    }
}

/// `abs_sub_q()`: `av_make_q(abs(diff.num), diff.den)` after `av_sub_q`
/// (denominator assumed positive).
fn abs_sub_q(r1: AVRational, r2: AVRational) -> AVRational {
    let diff = av_sub_q(r1, r2);
    AVRational::make_q(diff.num.abs(), diff.den)
}

/// `av_csp_primaries_id_from_desc()`: canonical first match within
/// `[0, AVCOL_PRI_NB)`, else `AVCOL_PRI_UNSPECIFIED`.
#[must_use]
pub fn av_csp_primaries_id_from_desc(prm: &AVColorPrimariesDesc) -> i32 {
    for (p, r) in COLOR_PRIMARIES.iter().enumerate() {
        if r.prim.r.x.num == 0 {
            continue;
        }

        let mut delta = abs_sub_q(prm.prim.r.x, r.prim.r.x);
        delta = av_add_q(delta, abs_sub_q(prm.prim.r.y, r.prim.r.y));
        delta = av_add_q(delta, abs_sub_q(prm.prim.g.x, r.prim.g.x));
        delta = av_add_q(delta, abs_sub_q(prm.prim.g.y, r.prim.g.y));
        delta = av_add_q(delta, abs_sub_q(prm.prim.b.x, r.prim.b.x));
        delta = av_add_q(delta, abs_sub_q(prm.prim.b.y, r.prim.b.y));
        delta = av_add_q(delta, abs_sub_q(prm.wp.x, r.wp.x));
        delta = av_add_q(delta, abs_sub_q(prm.wp.y, r.wp.y));

        if av_cmp_q(delta, AVRational::make_q(1, 1000)) < 0 {
            return p as i32;
        }
    }

    AVCOL_PRI_UNSPECIFIED
}

// ----------------------------------------------------------- gamma tables

/// `approximate_gamma[AVCOL_TRC_NB]`.
static APPROXIMATE_GAMMA: [f64; AVCOL_TRC_NB as usize] = [
    0.0,   // RESERVED0
    1.961, // BT709
    0.0,   // UNSPECIFIED
    0.0,   // RESERVED
    2.2,   // GAMMA22
    2.8,   // GAMMA28
    1.961, // SMPTE170M
    1.961, // SMPTE240M
    1.0,   // LINEAR
    0.0,   // LOG
    0.0,   // LOG_SQRT
    0.0,   // IEC61966_2_4
    1.961, // BT1361_ECG
    2.2,   // IEC61966_2_1
    1.961, // BT2020_10
    1.961, // BT2020_12
    0.0,   // SMPTE2084
    2.6,   // SMPTE428
    0.0,   // ARIB_STD_B67
];

static APPROXIMATE_GAMMA_EXT: [f64; (AVCOL_TRC_EXT_NB - AVCOL_TRC_EXT_BASE) as usize] = [
    2.2, // AVCOL_TRC_V_LOG
];

/// `approximate_eotf_gamma[AVCOL_TRC_NB]`.
static APPROXIMATE_EOTF_GAMMA: [f64; AVCOL_TRC_NB as usize] = [
    0.0, // RESERVED0
    2.2, // BT709
    0.0, // UNSPECIFIED
    0.0, // RESERVED
    2.2, // GAMMA22
    2.8, // GAMMA28
    2.2, // SMPTE170M
    2.2, // SMPTE240M
    1.0, // LINEAR
    0.0, // LOG
    0.0, // LOG_SQRT
    0.0, // IEC61966_2_4
    2.2, // BT1361_ECG
    2.2, // IEC61966_2_1
    2.2, // BT2020_10
    2.2, // BT2020_12
    0.0, // SMPTE2084
    2.6, // SMPTE428
    0.0, // ARIB_STD_B67
];

static APPROXIMATE_EOTF_GAMMA_EXT: [f64; (AVCOL_TRC_EXT_NB - AVCOL_TRC_EXT_BASE) as usize] = [
    2.2, // AVCOL_TRC_V_LOG
];

/// `av_csp_approximate_trc_gamma()`.
///
/// The C code tests `trc < AVCOL_TRC_NB` with a *signed* enum, so negative
/// values index the table out of bounds (undefined behaviour upstream).
/// The Rust port clamps that case to 0.0.
#[must_use]
pub fn av_csp_approximate_trc_gamma(trc: i32) -> f64 {
    if trc >= 0 && trc < AVCOL_TRC_NB {
        APPROXIMATE_GAMMA[trc as usize]
    } else if trc >= AVCOL_TRC_EXT_BASE && trc < AVCOL_TRC_EXT_NB {
        APPROXIMATE_GAMMA_EXT[(trc - AVCOL_TRC_EXT_BASE) as usize]
    } else {
        0.0
    }
}

/// `av_csp_approximate_eotf_gamma()`.
#[must_use]
pub fn av_csp_approximate_eotf_gamma(trc: i32) -> f64 {
    if (trc as u32) < AVCOL_TRC_NB as u32 {
        APPROXIMATE_EOTF_GAMMA[trc as usize]
    } else if (trc as u32) >= AVCOL_TRC_EXT_BASE as u32 && (trc as u32) < AVCOL_TRC_EXT_NB as u32 {
        APPROXIMATE_EOTF_GAMMA_EXT[(trc - AVCOL_TRC_EXT_BASE) as usize]
    } else {
        0.0
    }
}

// ------------------------------------------------------------ TRC functions

const BT709_ALPHA: f64 = 1.099296826809442;
const BT709_BETA: f64 = 0.018053968510807;

fn trc_bt709(lc: f64) -> f64 {
    let a = BT709_ALPHA;
    let b = BT709_BETA;

    if 0.0 > lc {
        0.0
    } else if b > lc {
        4.500 * lc
    } else {
        a * lc.powf(0.45) - (a - 1.0)
    }
}

fn trc_bt709_inv(e: f64) -> f64 {
    let a = BT709_ALPHA;
    let b = 4.500 * BT709_BETA;

    if 0.0 > e {
        0.0
    } else if b > e {
        e / 4.500
    } else {
        ((e + (a - 1.0)) / a).powf(1.0 / 0.45)
    }
}

fn trc_gamma22(lc: f64) -> f64 {
    if 0.0 > lc {
        0.0
    } else {
        lc.powf(1.0 / 2.2)
    }
}

fn trc_gamma22_inv(e: f64) -> f64 {
    if 0.0 > e {
        0.0
    } else {
        e.powf(2.2)
    }
}

fn trc_gamma28(lc: f64) -> f64 {
    if 0.0 > lc {
        0.0
    } else {
        lc.powf(1.0 / 2.8)
    }
}

fn trc_gamma28_inv(e: f64) -> f64 {
    if 0.0 > e {
        0.0
    } else {
        e.powf(2.8)
    }
}

fn trc_smpte240m(lc: f64) -> f64 {
    let a = 1.1115;
    let b = 0.0228;

    if 0.0 > lc {
        0.0
    } else if b > lc {
        4.000 * lc
    } else {
        a * lc.powf(0.45) - (a - 1.0)
    }
}

fn trc_smpte240m_inv(e: f64) -> f64 {
    let a = 1.1115;
    let b = 4.000 * 0.0228;

    if 0.0 > e {
        0.0
    } else if b > e {
        e / 4.000
    } else {
        ((e + (a - 1.0)) / a).powf(1.0 / 0.45)
    }
}

fn trc_linear(lc: f64) -> f64 {
    lc
}

fn trc_log(lc: f64) -> f64 {
    if 0.01 > lc {
        0.0
    } else {
        1.0 + lc.log10() / 2.0
    }
}

fn trc_log_inv(e: f64) -> f64 {
    if 0.0 > e {
        0.01
    } else {
        10.0_f64.powf(2.0 * (e - 1.0))
    }
}

fn trc_log_sqrt(lc: f64) -> f64 {
    // sqrt(10) / 1000
    if 0.00316227766 > lc {
        0.0
    } else {
        1.0 + lc.log10() / 2.5
    }
}

fn trc_log_sqrt_inv(e: f64) -> f64 {
    if 0.0 > e {
        0.00316227766
    } else {
        10.0_f64.powf(2.5 * (e - 1.0))
    }
}

fn trc_iec61966_2_4(lc: f64) -> f64 {
    let a = BT709_ALPHA;
    let b = BT709_BETA;

    if -b >= lc {
        -a * (-lc).powf(0.45) + (a - 1.0)
    } else if b > lc {
        4.500 * lc
    } else {
        a * lc.powf(0.45) - (a - 1.0)
    }
}

fn trc_iec61966_2_4_inv(e: f64) -> f64 {
    let a = BT709_ALPHA;
    let b = 4.500 * BT709_BETA;

    if -b >= e {
        -((-e + (a - 1.0)) / a).powf(1.0 / 0.45)
    } else if b > e {
        e / 4.500
    } else {
        ((e + (a - 1.0)) / a).powf(1.0 / 0.45)
    }
}

fn trc_bt1361(lc: f64) -> f64 {
    let a = BT709_ALPHA;
    let b = BT709_BETA;

    if -0.0045 >= lc {
        -(a * (-4.0 * lc).powf(0.45) + (a - 1.0)) / 4.0
    } else if b > lc {
        4.500 * lc
    } else {
        a * lc.powf(0.45) - (a - 1.0)
    }
}

fn trc_bt1361_inv(e: f64) -> f64 {
    let a = BT709_ALPHA;
    let b = 4.500 * BT709_BETA;

    if -0.02025 >= e {
        -((-4.0 * e - (a - 1.0)) / a).powf(1.0 / 0.45) / 4.0
    } else if b > e {
        e / 4.500
    } else {
        ((e + (a - 1.0)) / a).powf(1.0 / 0.45)
    }
}

fn trc_iec61966_2_1(lc: f64) -> f64 {
    let a = 1.055;
    let b = 0.0031308;

    if 0.0 > lc {
        0.0
    } else if b > lc {
        12.92 * lc
    } else {
        a * lc.powf(1.0 / 2.4) - (a - 1.0)
    }
}

fn trc_iec61966_2_1_inv(e: f64) -> f64 {
    let a = 1.055;
    let b = 12.92 * 0.0031308;

    if 0.0 > e {
        0.0
    } else if b > e {
        e / 12.92
    } else {
        ((e + (a - 1.0)) / a).powf(2.4)
    }
}

// PQ constants: c1 = 3424/4096, c2 = 32*2413/4096, c3 = 32*2392/4096,
// m = 128*2523/4096, n = 0.25*2610/4096.
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = 32.0 * 2413.0 / 4096.0;
const PQ_C3: f64 = 32.0 * 2392.0 / 4096.0;
const PQ_M: f64 = 128.0 * 2523.0 / 4096.0;
const PQ_N: f64 = 0.25 * 2610.0 / 4096.0;

fn trc_smpte_st2084(lc: f64) -> f64 {
    let c1 = PQ_C1;
    let c2 = PQ_C2;
    let c3 = PQ_C3;
    let m = PQ_M;
    let n = PQ_N;
    let l = lc / 10000.0;
    let ln = l.powf(n);

    if 0.0 > lc {
        0.0
    } else {
        ((c1 + c2 * ln) / (1.0 + c3 * ln)).powf(m)
    }
}

fn trc_smpte_st2084_inv(e: f64) -> f64 {
    let c1 = PQ_C1;
    let c2 = PQ_C2;
    let c3 = PQ_C3;
    let m = PQ_M;
    let n = PQ_N;
    let em = e.powf(1.0 / m);

    if c1 > em {
        0.0
    } else {
        10000.0 * ((em - c1) / (c2 - c3 * em)).powf(1.0 / n)
    }
}

const DCI_L: f64 = 48.00;
const DCI_P: f64 = 52.37;

fn trc_smpte_st428_1(lc: f64) -> f64 {
    if 0.0 > lc {
        0.0
    } else {
        (DCI_L / DCI_P * lc).powf(1.0 / 2.6)
    }
}

fn trc_smpte_st428_1_inv(e: f64) -> f64 {
    if 0.0 > e {
        0.0
    } else {
        DCI_P / DCI_L * e.powf(2.6)
    }
}

const HLG_A: f64 = 0.17883277;
const HLG_B: f64 = 0.28466892;
const HLG_C: f64 = 0.55991073;

fn trc_arib_std_b67(lc: f64) -> f64 {
    // HEVC definition, assuming peak white is input level 1.
    let a = HLG_A;
    let b = HLG_B;
    let c = HLG_C;
    if 0.0 > lc {
        0.0
    } else if lc <= 1.0 / 12.0 {
        (3.0 * lc).sqrt()
    } else {
        a * (12.0 * lc - b).ln() + c
    }
}

fn trc_arib_std_b67_inv(e: f64) -> f64 {
    let a = HLG_A;
    let b = HLG_B;
    let c = HLG_C;
    if 0.0 > e {
        0.0
    } else if e <= 0.5 {
        e * e / 3.0
    } else {
        (((e - c) / a).exp() + b) / 12.0
    }
}

const VLOG_C1: f64 = 0.01;
const VLOG_C2: f64 = 0.181;
const VLOG_B: f64 = 0.00873;
const VLOG_C: f64 = 0.241514;
const VLOG_D: f64 = 0.598206;

fn trc_v_log(e: f64) -> f64 {
    let c1 = VLOG_C1;
    let b = VLOG_B;
    let c = VLOG_C;
    let d = VLOG_D;
    if e < c1 {
        5.6 * e + 0.125
    } else {
        c * (e + b).log10() + d
    }
}

fn trc_v_log_inv(e: f64) -> f64 {
    let c2 = VLOG_C2;
    let b = VLOG_B;
    let c = VLOG_C;
    let d = VLOG_D;
    if e < c2 {
        (e - 0.125) / 5.6
    } else {
        10.0_f64.powf((e - d) / c) - b
    }
}

/// `trc_funcs[AVCOL_TRC_NB]`.
static TRC_FUNCS: [Option<CspTrcFn>; AVCOL_TRC_NB as usize] = [
    None,                    // RESERVED0
    Some(trc_bt709),         // BT709
    None,                    // UNSPECIFIED
    None,                    // RESERVED
    Some(trc_gamma22),       // GAMMA22
    Some(trc_gamma28),       // GAMMA28
    Some(trc_bt709),         // SMPTE170M
    Some(trc_smpte240m),     // SMPTE240M
    Some(trc_linear),        // LINEAR
    Some(trc_log),           // LOG
    Some(trc_log_sqrt),      // LOG_SQRT
    Some(trc_iec61966_2_4),  // IEC61966_2_4
    Some(trc_bt1361),        // BT1361_ECG
    Some(trc_iec61966_2_1),  // IEC61966_2_1
    Some(trc_bt709),         // BT2020_10
    Some(trc_bt709),         // BT2020_12
    Some(trc_smpte_st2084),  // SMPTE2084
    Some(trc_smpte_st428_1), // SMPTE428
    Some(trc_arib_std_b67),  // ARIB_STD_B67
];

static TRC_FUNCS_EXT: [Option<CspTrcFn>; (AVCOL_TRC_EXT_NB - AVCOL_TRC_EXT_BASE) as usize] =
    [Some(trc_v_log)]; // AVCOL_TRC_V_LOG

/// `av_csp_trc_func_from_id()`.
#[must_use]
pub fn av_csp_trc_func_from_id(trc: i32) -> Option<CspTrcFn> {
    if (trc as u32) < AVCOL_TRC_NB as u32 {
        TRC_FUNCS[trc as usize]
    } else if (trc as u32) >= AVCOL_TRC_EXT_BASE as u32 && (trc as u32) < AVCOL_TRC_EXT_NB as u32 {
        TRC_FUNCS_EXT[(trc - AVCOL_TRC_EXT_BASE) as usize]
    } else {
        None
    }
}

/// `trc_inv_funcs[AVCOL_TRC_NB]`.
static TRC_INV_FUNCS: [Option<CspTrcFn>; AVCOL_TRC_NB as usize] = [
    None,                        // RESERVED0
    Some(trc_bt709_inv),         // BT709
    None,                        // UNSPECIFIED
    None,                        // RESERVED
    Some(trc_gamma22_inv),       // GAMMA22
    Some(trc_gamma28_inv),       // GAMMA28
    Some(trc_bt709_inv),         // SMPTE170M
    Some(trc_smpte240m_inv),     // SMPTE240M
    Some(trc_linear),            // LINEAR
    Some(trc_log_inv),           // LOG
    Some(trc_log_sqrt_inv),      // LOG_SQRT
    Some(trc_iec61966_2_4_inv),  // IEC61966_2_4
    Some(trc_bt1361_inv),        // BT1361_ECG
    Some(trc_iec61966_2_1_inv),  // IEC61966_2_1
    Some(trc_bt709_inv),         // BT2020_10
    Some(trc_bt709_inv),         // BT2020_12
    Some(trc_smpte_st2084_inv),  // SMPTE2084
    Some(trc_smpte_st428_1_inv), // SMPTE428
    Some(trc_arib_std_b67_inv),  // ARIB_STD_B67
];

static TRC_INV_FUNCS_EXT: [Option<CspTrcFn>; (AVCOL_TRC_EXT_NB - AVCOL_TRC_EXT_BASE) as usize] =
    [Some(trc_v_log_inv)]; // AVCOL_TRC_V_LOG

/// `av_csp_trc_func_inv_from_id()`.
#[must_use]
pub fn av_csp_trc_func_inv_from_id(trc: i32) -> Option<CspTrcFn> {
    if (trc as u32) < AVCOL_TRC_NB as u32 {
        TRC_INV_FUNCS[trc as usize]
    } else if (trc as u32) >= AVCOL_TRC_EXT_BASE as u32 && (trc as u32) < AVCOL_TRC_EXT_NB as u32 {
        TRC_INV_FUNCS_EXT[(trc - AVCOL_TRC_EXT_BASE) as usize]
    } else {
        None
    }
}

// ------------------------------------------------------------ EOTF functions

fn eotf_linear(lw: f64, lb: f64, e: &mut [f64; 3]) {
    for v in e.iter_mut() {
        *v = (lw - lb) * *v + lb;
    }
}

fn eotf_linear_inv(lw: f64, lb: f64, l: &mut [f64; 3]) {
    for v in l.iter_mut() {
        *v = (*v - lb) / (lw - lb);
    }
}

fn oetf_gamma22(l: &mut [f64; 3]) {
    for v in l.iter_mut() {
        *v = trc_gamma22(*v);
    }
}

fn oetf_gamma22_inv(e: &mut [f64; 3]) {
    for v in e.iter_mut() {
        *v = trc_gamma22_inv(*v);
    }
}

fn oetf_gamma28(l: &mut [f64; 3]) {
    for v in l.iter_mut() {
        *v = trc_gamma28(*v);
    }
}

fn oetf_gamma28_inv(e: &mut [f64; 3]) {
    for v in e.iter_mut() {
        *v = trc_gamma28_inv(*v);
    }
}

fn oetf_iec61966_2_1(l: &mut [f64; 3]) {
    for v in l.iter_mut() {
        *v = trc_iec61966_2_1(*v);
    }
}

fn oetf_iec61966_2_1_inv(e: &mut [f64; 3]) {
    for v in e.iter_mut() {
        *v = trc_iec61966_2_1_inv(*v);
    }
}

fn eotf_gamma22(lw: f64, lb: f64, e: &mut [f64; 3]) {
    oetf_gamma22_inv(e);
    eotf_linear(lw, lb, e);
}

fn eotf_gamma22_inv(lw: f64, lb: f64, l: &mut [f64; 3]) {
    eotf_linear_inv(lw, lb, l);
    oetf_gamma22(l);
}

fn eotf_gamma28(lw: f64, lb: f64, e: &mut [f64; 3]) {
    oetf_gamma28_inv(e);
    eotf_linear(lw, lb, e);
}

fn eotf_gamma28_inv(lw: f64, lb: f64, l: &mut [f64; 3]) {
    eotf_linear_inv(lw, lb, l);
    oetf_gamma28(l);
}

fn eotf_iec61966_2_1(lw: f64, lb: f64, e: &mut [f64; 3]) {
    oetf_iec61966_2_1_inv(e);
    eotf_linear(lw, lb, e);
}

fn eotf_iec61966_2_1_inv(lw: f64, lb: f64, l: &mut [f64; 3]) {
    eotf_linear_inv(lw, lb, l);
    oetf_iec61966_2_1(l);
}

fn eotf_bt1886(lw: f64, lb: f64, e: &mut [f64; 3]) {
    let lw_inv = lw.powf(1.0 / 2.4);
    let lb_inv = lb.powf(1.0 / 2.4);
    let a = (lw_inv - lb_inv).powf(2.4);
    let b = lb_inv / (lw_inv - lb_inv);

    for v in e.iter_mut() {
        *v = if -b > *v { 0.0 } else { a * (*v + b).powf(2.4) };
    }
}

fn eotf_bt1886_inv(lw: f64, lb: f64, l: &mut [f64; 3]) {
    let lw_inv = lw.powf(1.0 / 2.4);
    let lb_inv = lb.powf(1.0 / 2.4);
    let a = (lw_inv - lb_inv).powf(2.4);
    let b = lb_inv / (lw_inv - lb_inv);

    for v in l.iter_mut() {
        *v = if 0.0 > *v {
            0.0
        } else {
            (*v / a).powf(1.0 / 2.4) - b
        };
    }
}

fn eotf_smpte_st2084(_lw: f64, _lb: f64, e: &mut [f64; 3]) {
    for v in e.iter_mut() {
        *v = trc_smpte_st2084_inv(*v);
    }
}

fn eotf_smpte_st2084_inv(_lw: f64, _lb: f64, l: &mut [f64; 3]) {
    for v in l.iter_mut() {
        *v = trc_smpte_st2084(*v);
    }
}

// SMPTE RP 431-2 reference projector (DCI)
const DCI_X: f64 = 42.94 / DCI_L;
const DCI_Z: f64 = 45.82 / DCI_L;

fn eotf_smpte_st428_1(lw_y: f64, lb_y: f64, e: &mut [f64; 3]) {
    let lw = [DCI_X * lw_y, lw_y, DCI_Z * lw_y];
    let lb = [DCI_X * lb_y, lb_y, DCI_Z * lb_y];

    for i in 0..3 {
        e[i] = if 0.0 > e[i] {
            0.0
        } else {
            e[i].powf(2.6) * DCI_P / DCI_L
        };
        e[i] = e[i] * (lw[i] - lb[i]) + lb[i];
    }
}

fn eotf_smpte_st428_1_inv(lw_y: f64, lb_y: f64, l: &mut [f64; 3]) {
    let lw = [DCI_X * lw_y, lw_y, DCI_Z * lw_y];
    let lb = [DCI_X * lb_y, lb_y, DCI_Z * lb_y];

    for i in 0..3 {
        l[i] = (l[i] - lb[i]) / (lw[i] - lb[i]);
        l[i] = if 0.0 > l[i] {
            0.0
        } else {
            (l[i] * DCI_L / DCI_P).powf(1.0 / 2.6)
        };
    }
}

fn eotf_arib_std_b67(lw: f64, lb: f64, e: &mut [f64; 3]) {
    let gamma = f64::max(1.2 + 0.42 * (lw / 1000.0).log10(), 1.0);
    let beta = (3.0 * (lb / lw).powf(1.0 / gamma)).sqrt();

    for v in e.iter_mut() {
        *v = trc_arib_std_b67_inv((1.0 - beta) * *v + beta);
    }

    let mut luma = 0.2627 * e[0] + 0.6780 * e[1] + 0.0593 * e[2];
    luma = f64::max(luma, 0.0).powf(gamma - 1.0);
    for v in e.iter_mut() {
        *v *= lw * luma;
    }
}

fn eotf_arib_std_b67_inv(lw: f64, lb: f64, l: &mut [f64; 3]) {
    let gamma = f64::max(1.2 + 0.42 * (lw / 1000.0).log10(), 1.0);
    let beta = (3.0 * (lb / lw).powf(1.0 / gamma)).sqrt();
    let mut luma = 0.2627 * l[0] + 0.6780 * l[1] + 0.0593 * l[2];

    if luma > 0.0 {
        luma = (luma / lw).powf((1.0 - gamma) / gamma);
        for v in l.iter_mut() {
            *v *= luma / lw;
        }
    } else {
        l[0] = 0.0;
        l[1] = 0.0;
        l[2] = 0.0;
    }

    for v in l.iter_mut() {
        *v = (trc_arib_std_b67(*v) - beta) / (1.0 - beta);
    }
}

/// `eotf_funcs[AVCOL_TRC_NB]`.
static EOTF_FUNCS: [Option<CspEotfFn>; AVCOL_TRC_NB as usize] = [
    None,                     // RESERVED0
    Some(eotf_bt1886),        // BT709
    None,                     // UNSPECIFIED
    None,                     // RESERVED
    Some(eotf_gamma22),       // GAMMA22
    Some(eotf_gamma28),       // GAMMA28
    Some(eotf_bt1886),        // SMPTE170M
    Some(eotf_bt1886),        // SMPTE240M
    Some(eotf_linear),        // LINEAR
    None,                     // LOG
    None,                     // LOG_SQRT
    Some(eotf_bt1886),        // IEC61966_2_4
    Some(eotf_bt1886),        // BT1361_ECG
    Some(eotf_iec61966_2_1),  // IEC61966_2_1
    Some(eotf_bt1886),        // BT2020_10
    Some(eotf_bt1886),        // BT2020_12
    Some(eotf_smpte_st2084),  // SMPTE2084
    Some(eotf_smpte_st428_1), // SMPTE428
    Some(eotf_arib_std_b67),  // ARIB_STD_B67
];

/// `av_csp_itu_eotf()`.
#[must_use]
pub fn av_csp_itu_eotf(trc: i32) -> Option<CspEotfFn> {
    if (trc as u32) >= AVCOL_TRC_NB as u32 {
        return None;
    }
    EOTF_FUNCS[trc as usize]
}

/// `eotf_inv_funcs[AVCOL_TRC_NB]`.
static EOTF_INV_FUNCS: [Option<CspEotfFn>; AVCOL_TRC_NB as usize] = [
    None,                         // RESERVED0
    Some(eotf_bt1886_inv),        // BT709
    None,                         // UNSPECIFIED
    None,                         // RESERVED
    Some(eotf_gamma22_inv),       // GAMMA22
    Some(eotf_gamma28_inv),       // GAMMA28
    Some(eotf_bt1886_inv),        // SMPTE170M
    Some(eotf_bt1886_inv),        // SMPTE240M
    Some(eotf_linear_inv),        // LINEAR
    None,                         // LOG
    None,                         // LOG_SQRT
    Some(eotf_bt1886_inv),        // IEC61966_2_4
    Some(eotf_bt1886_inv),        // BT1361_ECG
    Some(eotf_iec61966_2_1_inv),  // IEC61966_2_1
    Some(eotf_bt1886_inv),        // BT2020_10
    Some(eotf_bt1886_inv),        // BT2020_12
    Some(eotf_smpte_st2084_inv),  // SMPTE2084
    Some(eotf_smpte_st428_1_inv), // SMPTE428
    Some(eotf_arib_std_b67_inv),  // ARIB_STD_B67
];

/// `av_csp_itu_eotf_inv()`.
#[must_use]
pub fn av_csp_itu_eotf_inv(trc: i32) -> Option<CspEotfFn> {
    if (trc as u32) >= AVCOL_TRC_NB as u32 {
        return None;
    }
    EOTF_INV_FUNCS[trc as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn luma_table() {
        let c = av_csp_luma_coeffs_from_avcsp(AVCOL_SPC_BT709).unwrap();
        assert_eq!(c.cr, AVRational::new(21260, 100000));
        assert_eq!(c.cg, AVRational::new(71520, 100000));
        assert_eq!(c.cb, AVRational::new(7220, 100000));
        assert!(av_csp_luma_coeffs_from_avcsp(AVCOL_SPC_UNSPECIFIED).is_none());
        assert!(av_csp_luma_coeffs_from_avcsp(AVCOL_SPC_NB).is_none());
        assert!(av_csp_luma_coeffs_from_avcsp(-1).is_none());
        // rgb is 1,1,1
        let c = av_csp_luma_coeffs_from_avcsp(AVCOL_SPC_RGB).unwrap();
        assert_eq!(c.cr, AVRational::new(100000, 100000));
    }

    #[test]
    fn primaries_round_trip() {
        for p in 0..AVCOL_PRI_NB {
            if let Some(d) = av_csp_primaries_desc_from_id(p) {
                let back = av_csp_primaries_id_from_desc(d);
                let d2 = av_csp_primaries_desc_from_id(back).unwrap();
                assert_eq!(d, d2, "prm {p} back {back}");
            }
        }
        assert!(av_csp_primaries_desc_from_id(AVCOL_PRI_UNSPECIFIED).is_none());
        assert!(av_csp_primaries_desc_from_id(AVCOL_PRI_NB).is_none());
        assert!(av_csp_primaries_desc_from_id(-1).is_none());
        assert!(av_csp_primaries_desc_from_id(AVCOL_PRI_V_GAMUT).is_some());
        let garbage = AVColorPrimariesDesc {
            wp: AVCIExy {
                x: AVRational::new(0, 1),
                y: AVRational::new(0, 1),
            },
            prim: AVPrimaryCoefficients {
                r: AVCIExy {
                    x: AVRational::new(0, 1),
                    y: AVRational::new(0, 1),
                },
                g: AVCIExy {
                    x: AVRational::new(0, 1),
                    y: AVRational::new(0, 1),
                },
                b: AVCIExy {
                    x: AVRational::new(0, 1),
                    y: AVRational::new(0, 1),
                },
            },
        };
        assert_eq!(
            av_csp_primaries_id_from_desc(&garbage),
            AVCOL_PRI_UNSPECIFIED
        );
        // Trap: an all-zero desc (0/0 denominators) makes av_cmp_q return
        // INT_MIN, which is < 1/1000, so C reports BT709.
        assert_eq!(
            av_csp_primaries_id_from_desc(&AVColorPrimariesDesc::default()),
            AVCOL_PRI_BT709
        );
    }

    #[test]
    fn gamma_tables() {
        assert_eq!(av_csp_approximate_trc_gamma(AVCOL_TRC_BT709), 1.961);
        assert_eq!(av_csp_approximate_eotf_gamma(AVCOL_TRC_BT709), 2.2);
        assert_eq!(av_csp_approximate_trc_gamma(AVCOL_TRC_GAMMA22), 2.2);
        assert_eq!(av_csp_approximate_eotf_gamma(AVCOL_TRC_GAMMA28), 2.8);
        assert_eq!(av_csp_approximate_trc_gamma(AVCOL_TRC_LINEAR), 1.0);
        assert_eq!(av_csp_approximate_trc_gamma(AVCOL_TRC_SMPTE428), 2.6);
        assert_eq!(av_csp_approximate_trc_gamma(AVCOL_TRC_SMPTE2084), 0.0);
        assert_eq!(av_csp_approximate_trc_gamma(AVCOL_TRC_NB), 0.0);
        assert_eq!(av_csp_approximate_eotf_gamma(AVCOL_TRC_NB), 0.0);
        assert_eq!(av_csp_approximate_trc_gamma(AVCOL_TRC_V_LOG), 2.2);
        assert_eq!(av_csp_approximate_eotf_gamma(AVCOL_TRC_V_LOG), 2.2);
        // C: negative trc indexes out of bounds (UB); the port returns 0.0.
        assert_eq!(av_csp_approximate_trc_gamma(-1), 0.0);
        assert_eq!(av_csp_approximate_eotf_gamma(-1), 0.0);
    }

    #[test]
    fn trc_and_eotf_lookup() {
        assert!(av_csp_trc_func_from_id(AVCOL_TRC_UNSPECIFIED).is_none());
        assert!(av_csp_trc_func_from_id(AVCOL_TRC_NB).is_none());
        assert!(av_csp_trc_func_from_id(-1).is_none());
        assert!(av_csp_trc_func_from_id(AVCOL_TRC_V_LOG).is_some());
        assert!(av_csp_trc_func_inv_from_id(AVCOL_TRC_V_LOG).is_some());
        assert!(av_csp_itu_eotf(AVCOL_TRC_V_LOG).is_none());
        assert!(av_csp_itu_eotf_inv(AVCOL_TRC_V_LOG).is_none());
        assert!(av_csp_itu_eotf(AVCOL_TRC_LOG).is_none());
        assert!(av_csp_itu_eotf(AVCOL_TRC_NB).is_none());
        assert!(av_csp_itu_eotf_inv(-5).is_none());
        let f = av_csp_trc_func_from_id(AVCOL_TRC_BT709).unwrap();
        assert_eq!(f(0.5), trc_bt709(0.5));
    }
}
