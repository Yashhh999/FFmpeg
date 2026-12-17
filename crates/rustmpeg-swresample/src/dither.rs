//! Dither and noise shaping - literal port of `libswresample/dither.c`,
//! `dither_template.c` and `noise_shaping_data.c` (release/9.1).
//!
//! The dither noise is a deterministic 32-bit LCG (`seed = seed*1664525 +
//! 1013904223`), so the whole dither path is reproducible sample-exactly.

use crate::convert::{AudioData, SWR_CH_MAX};
use rustmpeg_util::{
    av_get_bytes_per_sample, av_get_packed_sample_fmt, AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBLP,
    AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P,
    AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S32P, AV_SAMPLE_FMT_U8,
};

pub const NS_TAPS: usize = 20;

/// `enum SwrDitherType` (swresample.h).
pub const SWR_DITHER_NONE: i32 = 0;
pub const SWR_DITHER_RECTANGULAR: i32 = 1;
pub const SWR_DITHER_TRIANGULAR: i32 = 2;
pub const SWR_DITHER_TRIANGULAR_HIGHPASS: i32 = 3;
pub const SWR_DITHER_NS: i32 = 64;
pub const SWR_DITHER_NS_LIPSHITZ: i32 = 65;
pub const SWR_DITHER_NS_F_WEIGHTED: i32 = 66;
pub const SWR_DITHER_NS_MODIFIED_E_WEIGHTED: i32 = 67;
pub const SWR_DITHER_NS_IMPROVED_E_WEIGHTED: i32 = 68;
pub const SWR_DITHER_NS_SHIBATA: i32 = 69;
pub const SWR_DITHER_NS_LOW_SHIBATA: i32 = 70;
pub const SWR_DITHER_NS_HIGH_SHIBATA: i32 = 71;
pub const SWR_DITHER_NB: i32 = 72;

// noise_shaping_data.c coefficient tables
pub const LIP44: [f64; 5] = [2.033, -2.165, 1.959, -1.590, 0.6149];
pub const FWE44: [f64; 9] = [2.412, -3.370, 3.937, -4.174, 3.353, -2.205, 1.281, -0.569, 0.0847];
pub const MEW44: [f64; 9] = [1.662, -1.263, 0.4827, -0.2913, 0.1268, -0.1124, 0.03252, -0.01265, -0.03524];
pub const IEW44: [f64; 9] = [2.847, -4.685, 6.214, -7.184, 6.639, -5.032, 3.263, -1.632, 0.4191];
pub const SHI48: [f64; 16] = [
    2.8720729351043701172, -5.0413231849670410156, 6.2442994117736816406,
    -5.8483986854553222656, 3.7067542076110839844, -1.0495119094848632812,
    -1.1830236911773681641, 2.1126792430877685547, -1.9094531536102294922,
    0.99913084506988525391, -0.17090806365013122559, -0.32615602016448974609,
    0.39127644896507263184, -0.26876461505889892578, 0.097676105797290802002,
    -0.023473845794796943665,
];
pub const SHI44: [f64; 20] = [
    2.6773197650909423828, -4.8308925628662109375, 6.570110321044921875,
    -7.4572014808654785156, 6.7263274192810058594, -4.8481650352478027344,
    2.0412089824676513672, 0.7006359100341796875, -2.9537565708160400391,
    4.0800385475158691406, -4.1845216751098632812, 3.3311812877655029297,
    -2.1179926395416259766, 0.879302978515625, -0.031759146600961685181,
    -0.42382788658142089844, 0.47882103919982910156, -0.35490813851356506348,
    0.17496839165687561035, -0.060908168554306030273,
];
pub const SHI38: [f64; 16] = [
    1.6335992813110351562, -2.2615492343902587891, 2.4077029228210449219,
    -2.6341717243194580078, 2.1440362930297851562, -1.8153258562088012695,
    1.0816224813461303711, -0.70302653312683105469, 0.15991993248462677002,
    0.041549518704414367676, -0.29416576027870178223, 0.2518316805362701416,
    -0.27766478061676025391, 0.15785403549671173096, -0.10165894031524658203,
    0.016833892092108726501,
];
pub const SHI32: [f64; 20] = [
    0.82118552923202515, -1.0063692331314087, 0.62341964244842529,
    -1.0447187423706055, 0.64532512426376343, -0.87615132331848145,
    0.52219754457473755, -0.67434263229370117, 0.44954317808151245,
    -0.52557498216629028, 0.34567299485206604, -0.39618203043937683,
    0.26791760325431824, -0.28936097025871277, 0.1883765310049057,
    -0.19097308814525604, 0.10431359708309174, -0.10633844882249832,
    0.046832218766212463, -0.039653312414884567,
];
pub const SHI22: [f64; 20] = [
    0.056581053882837296, -0.56956905126571655, -0.40727734565734863,
    -0.33870288729667664, -0.29810553789138794, -0.19039161503314972,
    -0.16510021686553955, -0.13468159735202789, -0.096633769571781158,
    -0.081049129366874695, -0.064953058958053589, -0.054459091275930405,
    -0.043378707021474838, -0.03660014271736145, -0.026256965473294258,
    -0.018786206841468811, -0.013387725688517094, -0.0090983230620622635,
    -0.0026585909072309732, -0.00042083300650119781,
];
pub const SHI16: [f64; 20] = [
    -0.37251132726669312, -0.81423574686050415, -0.55010956525802612,
    -0.47405767440795898, -0.32624706625938416, -0.3161766529083252,
    -0.2286367267370224, -0.22916607558727264, -0.19565616548061371,
    -0.18160104751586914, -0.15423151850700378, -0.14104481041431427,
    -0.11844276636838913, -0.097583092749118805, -0.076493598520755768,
    -0.068106919527053833, -0.041881654411554337, -0.036922425031661987,
    -0.019364040344953537, -0.014994367957115173,
];
pub const SHI11: [f64; 20] = [
    -0.9264228343963623, -0.98695987462997437, -0.631156325340271,
    -0.51966935396194458, -0.39738872647285461, -0.35679301619529724,
    -0.29720726609230042, -0.26310476660728455, -0.21719355881214142,
    -0.18561814725399017, -0.15404847264289856, -0.12687471508979797,
    -0.10339745879173279, -0.083688631653785706, -0.05875682458281517,
    -0.046893671154975891, -0.027950936928391457, -0.020740609616041183,
    -0.009366452693939209, -0.0060260160826146603,
];
pub const SHI08: [f64; 20] = [
    -1.202863335609436, -0.94103097915649414, -0.67878556251525879,
    -0.57650017738342285, -0.50004476308822632, -0.44349345564842224,
    -0.37833768129348755, -0.34028723835945129, -0.29413089156150818,
    -0.24994957447052002, -0.21715600788593292, -0.18792112171649933,
    -0.15268312394618988, -0.12135542929172516, -0.099610626697540283,
    -0.075273610651493073, -0.048787496984004974, -0.042586319148540497,
    -0.028991291299462318, -0.011869125068187714,
];
pub const SHL48: [f64; 16] = [
    2.3925774097442626953, -3.4350297451019287109, 3.1853709220886230469,
    -1.8117271661758422852, -0.20124770700931549072, 1.4759907722473144531,
    -1.7210904359817504883, 0.97746700048446655273, -0.13790138065814971924,
    -0.38185903429985046387, 0.27421241998672485352, 0.066584214568138122559,
    -0.35223302245140075684, 0.37672343850135803223, -0.23964276909828186035,
    0.068674825131893157959,
];
pub const SHL44: [f64; 16] = [
    2.0833916664123535156, -3.0418450832366943359, 3.2047898769378662109,
    -2.7571926116943359375, 1.4978630542755126953, -0.3427594602108001709,
    -0.71733748912811279297, 1.0737057924270629883, -1.0225815773010253906,
    0.56649994850158691406, -0.20968692004680633545, -0.065378531813621520996,
    0.10322438180446624756, -0.067442022264003753662, -0.00495197344571352005,
    0.0,
];
pub const SHH44: [f64; 20] = [
    3.0259189605712890625, -6.0268716812133789062, 9.195003509521484375,
    -11.824929237365722656, 12.767142295837402344, -11.917946815490722656,
    9.1739168167114257812, -5.3712320327758789062, 1.1393624544143676758,
    2.4484779834747314453, -4.9719839096069335938, 6.0392003059387207031,
    -5.9359521865844726562, 4.903278350830078125, -3.5527443885803222656,
    2.1909697055816650391, -1.1672389507293701172, 0.4903914332389831543,
    -0.16519790887832641602, 0.023217858746647834778,
];

/// One `filter_t` entry.
pub struct FilterEntry {
    pub rate: i32,
    pub len: usize,
    pub gain_cb: i32,
    pub coefs: &'static [f64],
    pub name: i32,
}

/// `filters[]` table (order preserved; first match wins).
pub const FILTERS: &[FilterEntry] = &[
    FilterEntry { rate: 44100, len: 5, gain_cb: 210, coefs: &LIP44, name: SWR_DITHER_NS_LIPSHITZ },
    FilterEntry { rate: 46000, len: 9, gain_cb: 276, coefs: &FWE44, name: SWR_DITHER_NS_F_WEIGHTED },
    FilterEntry { rate: 46000, len: 9, gain_cb: 160, coefs: &MEW44, name: SWR_DITHER_NS_MODIFIED_E_WEIGHTED },
    FilterEntry { rate: 46000, len: 9, gain_cb: 321, coefs: &IEW44, name: SWR_DITHER_NS_IMPROVED_E_WEIGHTED },
    FilterEntry { rate: 48000, len: 16, gain_cb: 301, coefs: &SHI48, name: SWR_DITHER_NS_SHIBATA },
    FilterEntry { rate: 44100, len: 20, gain_cb: 333, coefs: &SHI44, name: SWR_DITHER_NS_SHIBATA },
    FilterEntry { rate: 37800, len: 16, gain_cb: 240, coefs: &SHI38, name: SWR_DITHER_NS_SHIBATA },
    FilterEntry { rate: 32000, len: 20, gain_cb: 240, coefs: &SHI32, name: SWR_DITHER_NS_SHIBATA },
    FilterEntry { rate: 22050, len: 20, gain_cb: 240, coefs: &SHI22, name: SWR_DITHER_NS_SHIBATA },
    FilterEntry { rate: 16000, len: 20, gain_cb: 240, coefs: &SHI16, name: SWR_DITHER_NS_SHIBATA },
    FilterEntry { rate: 11025, len: 20, coefs: &SHI11, gain_cb: 240, name: SWR_DITHER_NS_SHIBATA },
    FilterEntry { rate: 8000, len: 20, gain_cb: 240, coefs: &SHI08, name: SWR_DITHER_NS_SHIBATA },
    FilterEntry { rate: 48000, len: 16, gain_cb: 250, coefs: &SHL48, name: SWR_DITHER_NS_LOW_SHIBATA },
    FilterEntry { rate: 44100, len: 15, gain_cb: 250, coefs: &SHL44, name: SWR_DITHER_NS_LOW_SHIBATA },
    FilterEntry { rate: 44100, len: 20, gain_cb: 383, coefs: &SHH44, name: SWR_DITHER_NS_HIGH_SHIBATA },
];

/// `DitherContext`.
#[derive(Clone, Debug)]
pub struct DitherContext {
    pub method: i32,
    pub noise_pos: i32,
    pub scale: f32,
    pub noise_scale: f32,
    pub ns_taps: i32,
    pub ns_scale: f32,
    pub ns_scale_1: f32,
    pub ns_pos: i32,
    pub ns_coeffs: [f32; NS_TAPS],
    pub ns_errors: [[f32; 2 * NS_TAPS]; SWR_CH_MAX],
    pub noise: AudioData,
    pub temp: AudioData,
    pub output_sample_bits: i32,
}

impl Default for DitherContext {
    fn default() -> Self {
        Self {
            method: 0,
            noise_pos: 0,
            scale: 1.0,
            noise_scale: 0.0,
            ns_taps: 0,
            ns_scale: 0.0,
            ns_scale_1: 0.0,
            ns_pos: 0,
            ns_coeffs: [0.0; NS_TAPS],
            ns_errors: [[0.0; 2 * NS_TAPS]; SWR_CH_MAX],
            noise: AudioData::default(),
            temp: AudioData::default(),
            output_sample_bits: 0,
        }
    }
}

/// `swri_get_dither(s, dst, len, seed, noise_fmt)`.
pub fn swri_get_dither(
    method: i32,
    noise_scale: f32,
    dst: &mut AudioData,
    len: i32,
    seed_in: u32,
    noise_fmt: i32,
) -> Result<(), i32> {
    let scale = noise_scale as f64;
    let len = len.max(0) as usize;
    let mut seed = seed_in;
    let mut tmp = vec![0.0f64; len + 2];
    let umax = u32::MAX as f64;

    for t in tmp.iter_mut() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let v;
        match method {
            SWR_DITHER_RECTANGULAR => v = seed as f64 / umax - 0.5,
            _ => {
                let mut vv = seed as f64 / umax;
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                vv -= seed as f64 / umax;
                v = vv;
            }
        }
        *t = v;
    }

    for i in 0..len {
        let mut v;
        match method {
            SWR_DITHER_TRIANGULAR_HIGHPASS => {
                v = (-tmp[i] + 2.0 * tmp[i + 1] - tmp[i + 2]) / 6.0f64.sqrt();
            }
            _ => v = tmp[i],
        }
        v *= scale;
        match noise_fmt {
            AV_SAMPLE_FMT_S16P => {
                let q = (v.trunc() as i64) as i16;
                dst.ch[0][2 * i..2 * i + 2].copy_from_slice(&q.to_le_bytes());
            }
            AV_SAMPLE_FMT_S32P => {
                let q = (v.trunc() as i64) as i32;
                dst.ch[0][4 * i..4 * i + 4].copy_from_slice(&q.to_le_bytes());
            }
            AV_SAMPLE_FMT_FLTP => {
                let q = v as f32;
                dst.ch[0][4 * i..4 * i + 4].copy_from_slice(&q.to_le_bytes());
            }
            AV_SAMPLE_FMT_DBLP => {
                dst.ch[0][8 * i..8 * i + 8].copy_from_slice(&v.to_le_bytes());
            }
            _ => return Err(-22),
        }
    }
    Ok(())
}

/// `swri_dither_init(s, out_fmt, in_fmt)`.
pub fn swri_dither_init(
    d: &mut DitherContext,
    out_fmt_in: i32,
    in_fmt_in: i32,
    out_sample_rate: i32,
) -> Result<(), i32> {
    if d.method > SWR_DITHER_TRIANGULAR_HIGHPASS && d.method <= SWR_DITHER_NS {
        return Err(-22);
    }
    let out_fmt = av_get_packed_sample_fmt(out_fmt_in);
    let in_fmt = av_get_packed_sample_fmt(in_fmt_in);
    let mut scale: f64 = 0.0;
    if in_fmt == AV_SAMPLE_FMT_FLT || in_fmt == AV_SAMPLE_FMT_DBL {
        if out_fmt == AV_SAMPLE_FMT_S32 {
            scale = 1.0 / (1i64 << 31) as f64;
        }
        if out_fmt == AV_SAMPLE_FMT_S16 {
            scale = 1.0 / (1i64 << 15) as f64;
        }
        if out_fmt == AV_SAMPLE_FMT_U8 {
            scale = 1.0 / (1i64 << 7) as f64;
        }
    }
    if in_fmt == AV_SAMPLE_FMT_S32 && out_fmt == AV_SAMPLE_FMT_S32 && (d.output_sample_bits & 31) != 0
    {
        scale = 1.0;
    }
    if in_fmt == AV_SAMPLE_FMT_S32 && out_fmt == AV_SAMPLE_FMT_S16 {
        scale = (1 << 16) as f64;
    }
    if in_fmt == AV_SAMPLE_FMT_S32 && out_fmt == AV_SAMPLE_FMT_U8 {
        scale = (1 << 24) as f64;
    }
    if in_fmt == AV_SAMPLE_FMT_S16 && out_fmt == AV_SAMPLE_FMT_U8 {
        scale = (1 << 8) as f64;
    }
    scale *= d.scale as f64;
    if out_fmt == AV_SAMPLE_FMT_S32 && d.output_sample_bits != 0 {
        scale *= (1u64 << (32 - d.output_sample_bits)) as f64;
    }
    if scale == 0.0 {
        d.method = 0;
        return Ok(());
    }

    d.ns_pos = 0;
    d.noise_scale = scale as f32;
    d.ns_scale = scale as f32;
    d.ns_scale_1 = if scale != 0.0 { (1.0 / scale) as f32 } else { 0.0 };
    d.ns_errors = [[0.0; 2 * NS_TAPS]; SWR_CH_MAX];
    let mut matched = false;
    for f in FILTERS {
        if ((out_sample_rate - f.rate).abs() * 20 <= f.rate) && f.name == d.method {
            d.ns_taps = f.len as i32;
            for (j, &c) in f.coefs.iter().enumerate() {
                d.ns_coeffs[j] = c as f32;
            }
            let bps = av_get_bytes_per_sample(out_fmt) as u32;
            let g = (f.gain_cb as f64 * std::f64::consts::LN_10 * 0.005).exp();
            let mult = 1.0 - g * 2.0 / ((1u64 << (8 * bps)) as f64);
            d.ns_scale_1 = (d.ns_scale_1 as f64 * mult) as f32;
            matched = true;
            break;
        }
    }
    if !matched && d.method > SWR_DITHER_NS {
        d.method = SWR_DITHER_TRIANGULAR_HIGHPASS;
    }
    Ok(())
}

/// `sum2_float`-style 2:1 mix used by the dither path. `index1`/`index2`
/// select coefficients from `coeffp`.
#[allow(clippy::too_many_arguments)]
pub fn mix_2_1(
    int_fmt: i32,
    out: &mut [u8],
    in1: &[u8],
    in2: &[u8],
    coeffp: &MixCoeffs,
    index1: usize,
    index2: usize,
    len: usize,
) {
    match (int_fmt, coeffp) {
        (AV_SAMPLE_FMT_FLTP, MixCoeffs::Float(c)) => {
            let (c1, c2) = (c[index1], c[index2]);
            for i in 0..len {
                let a = f32::from_le_bytes(in1[4 * i..4 * i + 4].try_into().unwrap());
                let b = f32::from_le_bytes(in2[4 * i..4 * i + 4].try_into().unwrap());
                out[4 * i..4 * i + 4].copy_from_slice(&(c1 * a + c2 * b).to_le_bytes());
            }
        }
        (AV_SAMPLE_FMT_DBLP, MixCoeffs::Double(c)) => {
            let (c1, c2) = (c[index1], c[index2]);
            for i in 0..len {
                let a = f64::from_le_bytes(in1[8 * i..8 * i + 8].try_into().unwrap());
                let b = f64::from_le_bytes(in2[8 * i..8 * i + 8].try_into().unwrap());
                out[8 * i..8 * i + 8].copy_from_slice(&(c1 * a + c2 * b).to_le_bytes());
            }
        }
        (AV_SAMPLE_FMT_S16P, MixCoeffs::Int(c)) => {
            let (c1, c2) = (c[index1], c[index2]);
            for i in 0..len {
                let a = i16::from_le_bytes(in1[2 * i..2 * i + 2].try_into().unwrap()) as i32;
                let b = i16::from_le_bytes(in2[2 * i..2 * i + 2].try_into().unwrap()) as i32;
                let v = c1.wrapping_mul(a).wrapping_add(c2.wrapping_mul(b));
                out[2 * i..2 * i + 2].copy_from_slice(&((v + 16384) >> 15).to_le_bytes()[..2]);
            }
        }
        (AV_SAMPLE_FMT_S32P, MixCoeffs::Int(c)) => {
            let (c1, c2) = (c[index1] as i64, c[index2] as i64);
            for i in 0..len {
                let a = i32::from_le_bytes(in1[4 * i..4 * i + 4].try_into().unwrap()) as i64;
                let b = i32::from_le_bytes(in2[4 * i..4 * i + 4].try_into().unwrap()) as i64;
                let v = c1.wrapping_mul(a).wrapping_add(c2.wrapping_mul(b));
                out[4 * i..4 * i + 4].copy_from_slice(&(((v + 16384) >> 15) as i32).to_le_bytes());
            }
        }
        _ => {}
    }
}

/// Coefficient storage per internal format.
#[derive(Clone, Debug)]
pub enum MixCoeffs {
    Int(Vec<i32>),
    Float(Vec<f32>),
    Double(Vec<f64>),
}

// ---------------------------------------------------------------------------
// noise shaping (dither_template.c)
// ---------------------------------------------------------------------------

/// `swri_noise_shaping_*`: `int_fmt` selects the template instantiation.
pub fn noise_shaping(
    d: &mut DitherContext,
    int_fmt: i32,
    dst: &mut AudioData,
    src: &AudioData,
    noises: &AudioData,
    count: i32,
) {
    match int_fmt {
        AV_SAMPLE_FMT_S16P => noise_shaping_int16(d, dst, src, noises, count),
        AV_SAMPLE_FMT_S32P => noise_shaping_int32(d, dst, src, noises, count),
        AV_SAMPLE_FMT_FLTP => noise_shaping_float(d, dst, src, noises, count),
        AV_SAMPLE_FMT_DBLP => noise_shaping_double(d, dst, src, noises, count),
        _ => {}
    }
}

fn noise_shaping_int16(d: &mut DitherContext, dst: &mut AudioData, src: &AudioData, noises: &AudioData, count: i32) {
    let taps = d.ns_taps as usize;
    let s_scale = d.ns_scale;
    let s_1 = d.ns_scale_1;
    for ch in 0..src.ch_count as usize {
        let noise = &noises.ch[ch][noises.bps * d.noise_pos as usize..];
        let src_p = &src.ch[ch];
        let dst_p = &mut dst.ch[ch];
        let ns_errors = &mut d.ns_errors[ch];
        let ns_coeffs = d.ns_coeffs;
        let mut pos = d.ns_pos as usize;
        for i in 0..count.max(0) as usize {
            let s = i16::from_le_bytes(src_p[2 * i..2 * i + 2].try_into().unwrap());
            let mut dd: f64 = (s as f32 * s_1) as f64;
            let mut j = 0usize;
            while j + 2 < taps {
                let sub = ns_coeffs[j] * ns_errors[pos + j]
                    + ns_coeffs[j + 1] * ns_errors[pos + j + 1]
                    + ns_coeffs[j + 2] * ns_errors[pos + j + 2]
                    + ns_coeffs[j + 3] * ns_errors[pos + j + 3];
                dd -= sub as f64;
                j += 4;
            }
            if j < taps {
                dd -= (ns_coeffs[j] * ns_errors[pos + j]) as f64;
            }
            pos = if pos != 0 { pos - 1 } else { taps - 1 };
            let n = f32::from_le_bytes(noise[4 * i..4 * i + 4].try_into().unwrap()) as f64;
            let d1 = (dd + n).round_ties_even();
            let err = (d1 - dd) as f32;
            ns_errors[pos + taps] = err;
            ns_errors[pos] = err;
            let mut v = d1 * s_scale as f64;
            v = v.clamp(i16::MIN as f64, i16::MAX as f64);
            let q = (v.trunc() as i64) as i16;
            dst_p[2 * i..2 * i + 2].copy_from_slice(&q.to_le_bytes());
        }
        d.ns_pos = pos as i32;
    }
}

fn noise_shaping_int32(d: &mut DitherContext, dst: &mut AudioData, src: &AudioData, noises: &AudioData, count: i32) {
    let taps = d.ns_taps as usize;
    let s_scale = d.ns_scale;
    let s_1 = d.ns_scale_1;
    for ch in 0..src.ch_count as usize {
        let noise = &noises.ch[ch][noises.bps * d.noise_pos as usize..];
        let src_p = &src.ch[ch];
        let dst_p = &mut dst.ch[ch];
        let ns_errors = &mut d.ns_errors[ch];
        let ns_coeffs = d.ns_coeffs;
        let mut pos = d.ns_pos as usize;
        for i in 0..count.max(0) as usize {
            let s = i32::from_le_bytes(src_p[4 * i..4 * i + 4].try_into().unwrap());
            let mut dd: f64 = (s as f32 * s_1) as f64;
            let mut j = 0usize;
            while j + 2 < taps {
                let sub = ns_coeffs[j] * ns_errors[pos + j]
                    + ns_coeffs[j + 1] * ns_errors[pos + j + 1]
                    + ns_coeffs[j + 2] * ns_errors[pos + j + 2]
                    + ns_coeffs[j + 3] * ns_errors[pos + j + 3];
                dd -= sub as f64;
                j += 4;
            }
            if j < taps {
                dd -= (ns_coeffs[j] * ns_errors[pos + j]) as f64;
            }
            pos = if pos != 0 { pos - 1 } else { taps - 1 };
            let n = f32::from_le_bytes(noise[4 * i..4 * i + 4].try_into().unwrap()) as f64;
            let d1 = (dd + n).round_ties_even();
            let err = (d1 - dd) as f32;
            ns_errors[pos + taps] = err;
            ns_errors[pos] = err;
            let mut v = d1 * s_scale as f64;
            v = v.clamp(i32::MIN as f64, i32::MAX as f64);
            let q = (v.trunc() as i64) as i32;
            dst_p[4 * i..4 * i + 4].copy_from_slice(&q.to_le_bytes());
        }
        d.ns_pos = pos as i32;
    }
}

fn noise_shaping_float(d: &mut DitherContext, dst: &mut AudioData, src: &AudioData, noises: &AudioData, count: i32) {
    let taps = d.ns_taps as usize;
    let s_scale = d.ns_scale;
    let s_1 = d.ns_scale_1;
    for ch in 0..src.ch_count as usize {
        let noise = &noises.ch[ch][noises.bps * d.noise_pos as usize..];
        let src_p = &src.ch[ch];
        let dst_p = &mut dst.ch[ch];
        let ns_errors = &mut d.ns_errors[ch];
        let ns_coeffs = d.ns_coeffs;
        let mut pos = d.ns_pos as usize;
        for i in 0..count.max(0) as usize {
            let s = f32::from_le_bytes(src_p[4 * i..4 * i + 4].try_into().unwrap());
            let mut dd: f64 = (s * s_1) as f64;            let mut j = 0usize;
            while j + 2 < taps {
                let sub = ns_coeffs[j] * ns_errors[pos + j]
                    + ns_coeffs[j + 1] * ns_errors[pos + j + 1]
                    + ns_coeffs[j + 2] * ns_errors[pos + j + 2]
                    + ns_coeffs[j + 3] * ns_errors[pos + j + 3];
                dd -= sub as f64;
                j += 4;
            }
            if j < taps {
                dd -= (ns_coeffs[j] * ns_errors[pos + j]) as f64;
            }
            pos = if pos != 0 { pos - 1 } else { taps - 1 };
            let n = f32::from_le_bytes(noise[4 * i..4 * i + 4].try_into().unwrap()) as f64;
            let d1 = (dd + n).round_ties_even();
            let err = (d1 - dd) as f32;
            ns_errors[pos + taps] = err;
            ns_errors[pos] = err;
            let v = (d1 * s_scale as f64) as f32;
            dst_p[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        d.ns_pos = pos as i32;
    }
}

fn noise_shaping_double(d: &mut DitherContext, dst: &mut AudioData, src: &AudioData, noises: &AudioData, count: i32) {
    let taps = d.ns_taps as usize;
    let s_scale = d.ns_scale;
    let s_1 = d.ns_scale_1;
    for ch in 0..src.ch_count as usize {
        let noise = &noises.ch[ch][noises.bps * d.noise_pos as usize..];
        let src_p = &src.ch[ch];
        let dst_p = &mut dst.ch[ch];
        let ns_errors = &mut d.ns_errors[ch];
        let ns_coeffs = d.ns_coeffs;
        let mut pos = d.ns_pos as usize;
        for i in 0..count.max(0) as usize {
            let s = f64::from_le_bytes(src_p[8 * i..8 * i + 8].try_into().unwrap());
            let mut dd: f64 = s * s_1 as f64;
            let mut j = 0usize;
            while j + 2 < taps {
                let sub = ns_coeffs[j] * ns_errors[pos + j]
                    + ns_coeffs[j + 1] * ns_errors[pos + j + 1]
                    + ns_coeffs[j + 2] * ns_errors[pos + j + 2]
                    + ns_coeffs[j + 3] * ns_errors[pos + j + 3];
                dd -= sub as f64;
                j += 4;
            }
            if j < taps {
                dd -= (ns_coeffs[j] * ns_errors[pos + j]) as f64;
            }
            pos = if pos != 0 { pos - 1 } else { taps - 1 };
            let n = f32::from_le_bytes(noise[4 * i..4 * i + 4].try_into().unwrap()) as f64;
            let d1 = (dd + n).round_ties_even();
            let err = (d1 - dd) as f32;
            ns_errors[pos + taps] = err;
            ns_errors[pos] = err;
            let v = d1 * s_scale as f64;
            dst_p[8 * i..8 * i + 8].copy_from_slice(&v.to_le_bytes());
        }
        d.ns_pos = pos as i32;
    }
}
