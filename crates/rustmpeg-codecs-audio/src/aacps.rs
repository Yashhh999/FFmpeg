//! AAC Parametric Stereo (PS) decoder - literal port of FFmpeg release/9.1
//! `libavcodec/aacps.c`, `aacps_common.c`, `aacpsdata.c`, `aacps_float.c`,
//! `aacpsdsp_float.c` and the runtime tables of `aacps_tablegen.h`,
//! floating-point path.

use crate::aac_tables::{PS_HUFFMAN_TAB, PS_HUFF_OFFSETS, PS_HUFF_SIZES, PS_K_TO_I_20, PS_K_TO_I_34};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_util::AVERROR_INVALIDDATA;
use std::sync::OnceLock;

pub const PS_MAX_NUM_ENV: usize = 5;
pub const PS_MAX_NR_IIDICC: usize = 34;
pub const PS_MAX_NR_IPDOPD: usize = 17;
pub const PS_MAX_SSB: usize = 91;
pub const PS_MAX_AP_BANDS: usize = 50;
pub const PS_QMF_TIME_SLOTS: usize = 32;
pub const PS_MAX_DELAY: usize = 14;
pub const PS_AP_LINKS: usize = 3;
pub const PS_MAX_AP_DELAY: usize = 5;
pub const PS_NUM_QMF_SLOTS: usize = 32;

/* ------------------------------------------------------------------ */
/* Huffman                                                             */
/* ------------------------------------------------------------------ */

struct PsHuff {
    maxbits: u32,
    map: std::collections::HashMap<(u32, u32), i32>,
}

impl PsHuff {
    fn new(lens: &[u8], syms: &[i32]) -> Self {
        let mut map = std::collections::HashMap::new();
        let mut code: u32 = 0;
        let mut maxbits = 0u32;
        for (i, &len) in lens.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let len = len as u32;
            map.insert((len, code >> (32 - len)), syms[i]);
            code = code.wrapping_add(1u32 << (32 - len));
            maxbits = maxbits.max(len);
        }
        Self { maxbits, map }
    }

    fn decode(&self, gb: &mut GetBitContext) -> i32 {
        let mut code: u32 = 0;
        for len in 1..=self.maxbits {
            code = (code << 1) | gb.get_bits(1);
            if let Some(&sym) = self.map.get(&(len, code)) {
                return sym;
            }
        }
        0
    }
}

struct PsVlcs {
    tab: Vec<PsHuff>,
}

static PS_VLCS: OnceLock<PsVlcs> = OnceLock::new();

fn ps_vlcs() -> &'static PsVlcs {
    PS_VLCS.get_or_init(|| {
        let mut tabs = Vec::new();
        let mut off = 0usize;
        for i in 0..10 {
            let n = PS_HUFF_SIZES[i];
            let mut lens = Vec::with_capacity(n);
            let mut syms = Vec::with_capacity(n);
            for &(sym, len) in &PS_HUFFMAN_TAB[off..off + n] {
                lens.push(len);
                syms.push(sym + PS_HUFF_OFFSETS[i]);
            }
            tabs.push(PsHuff::new(&lens, &syms));
            off += n;
        }
        PsVlcs { tab: tabs }
    })
}

const HUFF_IID_DF1: usize = 0;
const HUFF_IID_DT1: usize = 1;
const HUFF_IID_DF0: usize = 2;
const HUFF_IID_DT0: usize = 3;
const HUFF_ICC_DF: usize = 4;
const HUFF_ICC_DT: usize = 5;
const HUFF_IPD_DF: usize = 6;
const HUFF_IPD_DT: usize = 7;
const HUFF_OPD_DF: usize = 8;
const HUFF_OPD_DT: usize = 9;

/* ------------------------------------------------------------------ */
/* Common context and bitstream parsing                                */
/* ------------------------------------------------------------------ */

#[derive(Debug, Clone)]
pub struct PsCommonContext {
    pub start: bool,
    pub enable_iid: i32,
    pub iid_quant: i32,
    pub nr_iid_par: i32,
    pub nr_ipdopd_par: i32,
    pub enable_icc: i32,
    pub icc_mode: i32,
    pub nr_icc_par: i32,
    pub enable_ext: i32,
    pub frame_class: i32,
    pub num_env_old: i32,
    pub num_env: i32,
    pub enable_ipdopd: i32,
    pub border_position: [i32; PS_MAX_NUM_ENV + 1],
    pub iid_par: [[i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
    pub icc_par: [[i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
    pub ipd_par: [[i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
    pub opd_par: [[i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
    pub is34bands: i32,
    pub is34bands_old: i32,
}

impl Default for PsCommonContext {
    fn default() -> Self {
        Self {
            start: false,
            enable_iid: 0,
            iid_quant: 0,
            nr_iid_par: 0,
            nr_ipdopd_par: 0,
            enable_icc: 0,
            icc_mode: 0,
            nr_icc_par: 0,
            enable_ext: 0,
            frame_class: 0,
            num_env_old: 0,
            num_env: 0,
            enable_ipdopd: 0,
            border_position: [0; PS_MAX_NUM_ENV + 1],
            iid_par: [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
            icc_par: [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
            ipd_par: [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
            opd_par: [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
            is34bands: 0,
            is34bands_old: 0,
        }
    }
}

const NUM_ENV_TAB: [[i8; 4]; 2] = [[0, 1, 2, 4], [1, 2, 3, 4]];
const NR_IIDIC_PAR_TAB: [i8; 6] = [10, 20, 34, 10, 20, 34];
const NR_IIDOPD_PAR_TAB: [i8; 6] = [5, 11, 17, 5, 11, 17];

const HUFF_IID: [usize; 4] = [HUFF_IID_DF0, HUFF_IID_DF1, HUFF_IID_DT0, HUFF_IID_DT1];

fn read_iid_data(gb: &mut GetBitContext, ps: &mut PsCommonContext, e: usize, dt: i32) -> Result<(), i32> {
    let vlcs = ps_vlcs();
    let num = ps.nr_iid_par as usize;
    let vlc = &vlcs.tab[HUFF_IID[(2 * dt + ps.iid_quant) as usize]];
    if dt != 0 {
        let e_prev = if e != 0 { e - 1 } else { (ps.num_env_old - 1).max(0) as usize };
        for b in 0..num {
            let val = ps.iid_par[e_prev][b] as i32 + vlc.decode(gb);
            ps.iid_par[e][b] = val as i8;
            if (ps.iid_par[e][b] as i32).abs() > 7 + 8 * ps.iid_quant {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    } else {
        let mut val = 0i32;
        for b in 0..num {
            val += vlc.decode(gb);
            ps.iid_par[e][b] = val as i8;
            if (ps.iid_par[e][b] as i32).abs() > 7 + 8 * ps.iid_quant {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    }
    Ok(())
}

fn read_icc_data(gb: &mut GetBitContext, ps: &mut PsCommonContext, e: usize, dt: i32) -> Result<(), i32> {
    let vlcs = ps_vlcs();
    let num = ps.nr_icc_par as usize;
    let vlc = &vlcs.tab[if dt != 0 { HUFF_ICC_DT } else { HUFF_ICC_DF }];
    if dt != 0 {
        let e_prev = if e != 0 { e - 1 } else { (ps.num_env_old - 1).max(0) as usize };
        for b in 0..num {
            let val = ps.icc_par[e_prev][b] as i32 + vlc.decode(gb);
            ps.icc_par[e][b] = val as i8;
            if ps.icc_par[e][b] as i32 as u32 > 7 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    } else {
        let mut val = 0i32;
        for b in 0..num {
            val += vlc.decode(gb);
            ps.icc_par[e][b] = val as i8;
            if ps.icc_par[e][b] as i32 as u32 > 7 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    }
    Ok(())
}

fn read_ipdopd_data(
    gb: &mut GetBitContext,
    ps: &mut PsCommonContext,
    ipd: bool,
    e: usize,
    dt: i32,
) -> Result<(), i32> {
    let vlcs = ps_vlcs();
    let num = ps.nr_ipdopd_par as usize;
    let vlc = &vlcs.tab[match (ipd, dt) {
        (true, 0) => HUFF_IPD_DF,
        (true, _) => HUFF_IPD_DT,
        (false, 0) => HUFF_OPD_DF,
        (false, _) => HUFF_OPD_DT,
    }];
    let par: &mut [[i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV] = if ipd {
        &mut ps.ipd_par
    } else {
        &mut ps.opd_par
    };
    if dt != 0 {
        let e_prev = if e != 0 { e - 1 } else { (ps.num_env_old - 1).max(0) as usize };
        for b in 0..num {
            let val = par[e_prev][b] as i32 + vlc.decode(gb);
            par[e][b] = (val & 0x07) as i8;
        }
    } else {
        let mut val = 0i32;
        for b in 0..num {
            val += vlc.decode(gb);
            par[e][b] = (val & 0x07) as i8;
        }
    }
    Ok(())
}

fn ps_read_extension_data(gb: &mut GetBitContext, ps: &mut PsCommonContext, ps_extension_id: u32) -> i32 {
    let count = gb.buffer().len() as i32 * 8 - gb.bits_left();
    if ps_extension_id != 0 {
        return 0;
    }
    ps.enable_ipdopd = gb.get_bits1() as i32;
    if ps.enable_ipdopd != 0 {
        for e in 0..ps.num_env as usize {
            let dt = gb.get_bits1() as i32;
            let _ = read_ipdopd_data(gb, ps, true, e, dt);
            let dt = gb.get_bits1() as i32;
            let _ = read_ipdopd_data(gb, ps, false, e, dt);
        }
    }
    gb.skip_bits1(); // reserved_ps
    (gb.buffer().len() as i32 * 8 - gb.bits_left()) - count
}

/// `ff_ps_read_data()` - returns the number of bits consumed from `gb_host`.
pub fn ps_read_data(gb_host: &mut GetBitContext, ps: &mut PsContext, bits_left: i32) -> i32 {
    let bit_count_start = gb_host.buffer().len() as i32 * 8 - gb_host.bits_left();
    let mut gbc = gb_host.clone_ctx();
    let gb = &mut gbc;
    let common = &mut ps.common;

    let header = gb.get_bits1();
    let mut ok = true;
    if header != 0 {
        common.enable_iid = gb.get_bits1() as i32;
        if common.enable_iid != 0 {
            let iid_mode = gb.get_bits(3) as i32;
            if iid_mode > 5 {
                ok = false;
            } else {
                common.nr_iid_par = NR_IIDIC_PAR_TAB[iid_mode as usize] as i32;
                common.iid_quant = (iid_mode > 2) as i32;
                common.nr_ipdopd_par = NR_IIDOPD_PAR_TAB[iid_mode as usize] as i32;
            }
        }
        if ok {
            common.enable_icc = gb.get_bits1() as i32;
            if common.enable_icc != 0 {
                common.icc_mode = gb.get_bits(3) as i32;
                if common.icc_mode > 5 {
                    ok = false;
                } else {
                    common.nr_icc_par = NR_IIDIC_PAR_TAB[common.icc_mode as usize] as i32;
                }
            }
        }
        if ok {
            common.enable_ext = gb.get_bits1() as i32;
        }
    }
    if ok {
        common.frame_class = gb.get_bits1() as i32;
        common.num_env_old = common.num_env;
        common.num_env = NUM_ENV_TAB[common.frame_class as usize][gb.get_bits(2) as usize] as i32;
        common.border_position[0] = -1;
        if common.frame_class != 0 {
            for e in 1..=common.num_env as usize {
                common.border_position[e] = gb.get_bits(5) as i32;
                if common.border_position[e] < common.border_position[e - 1] {
                    ok = false;
                    break;
                }
            }
        } else {
            let lg = if common.num_env == 0 {
                0
            } else {
                31 - (common.num_env as u32).leading_zeros()
            };
            for e in 1..=common.num_env as usize {
                common.border_position[e] = ((e * PS_NUM_QMF_SLOTS) as i32 >> lg) - 1;
            }
        }
    }
    if ok {
        if common.enable_iid != 0 {
            for e in 0..common.num_env as usize {
                let dt = gb.get_bits1() as i32;
                if read_iid_data(gb, common, e, dt).is_err() {
                    ok = false;
                    break;
                }
            }
        } else {
            common.iid_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
        }
    }
    if ok {
        if common.enable_icc != 0 {
            for e in 0..common.num_env as usize {
                let dt = gb.get_bits1() as i32;
                if read_icc_data(gb, common, e, dt).is_err() {
                    ok = false;
                    break;
                }
            }
        } else {
            common.icc_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
        }
    }
    if ok && common.enable_ext != 0 {
        let mut cnt = gb.get_bits(4) as i32;
        if cnt == 15 {
            cnt += gb.get_bits(8) as i32;
        }
        cnt *= 8;
        while cnt > 7 {
            let ps_extension_id = gb.get_bits(2);
            cnt -= 2 + ps_read_extension_data(gb, common, ps_extension_id);
        }
        if cnt < 0 {
            ok = false;
        } else {
            gb.skip_bits(cnt);
        }
    }

    if ok {
        common.enable_ipdopd &= !(0); // PS_BASELINE == 0
        // Fix up envelopes
        if common.num_env == 0 || common.border_position[common.num_env as usize] < PS_NUM_QMF_SLOTS as i32 - 1 {
            let source = if common.num_env != 0 {
                common.num_env - 1
            } else {
                common.num_env_old - 1
            };
            if source >= 0 && source != common.num_env {
                if common.enable_iid != 0 {
                    common.iid_par[common.num_env as usize] = common.iid_par[source as usize];
                }
                if common.enable_icc != 0 {
                    common.icc_par[common.num_env as usize] = common.icc_par[source as usize];
                }
                if common.enable_ipdopd != 0 {
                    common.ipd_par[common.num_env as usize] = common.ipd_par[source as usize];
                    common.opd_par[common.num_env as usize] = common.opd_par[source as usize];
                }
            }
            if common.enable_iid != 0 {
                for b in 0..common.nr_iid_par as usize {
                    if (common.iid_par[common.num_env as usize][b] as i32).abs() > 7 + 8 * common.iid_quant {
                        ok = false;
                    }
                }
            }
            if ok && common.enable_icc != 0 {
                for b in 0..common.nr_iid_par as usize {
                    if common.icc_par[common.num_env as usize][b] as i32 as u32 > 7 {
                        ok = false;
                    }
                }
            }
            if ok {
                common.num_env += 1;
                common.border_position[common.num_env as usize] = PS_NUM_QMF_SLOTS as i32 - 1;
            }
        }
    }

    if ok {
        common.is34bands_old = common.is34bands;
        if common.enable_iid != 0 || common.enable_icc != 0 {
            common.is34bands = ((common.enable_iid != 0 && common.nr_iid_par == 34)
                || (common.enable_icc != 0 && common.nr_icc_par == 34)) as i32;
        }
        if common.enable_ipdopd == 0 {
            common.ipd_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
            common.opd_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
        }
        if header != 0 {
            common.start = true;
        }
        let bits_consumed = gb.buffer().len() as i32 * 8 - gb.bits_left() - bit_count_start;
        if bits_consumed <= bits_left {
            gb_host.skip_bits_long(bits_consumed);
            return bits_consumed;
        }
    }
    // err:
    common.start = false;
    gb_host.skip_bits_long(bits_left);
    common.iid_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
    common.icc_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
    common.ipd_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
    common.opd_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
    bits_left
}

/* ------------------------------------------------------------------ */
/* Runtime tables (aacps_tablegen.h)                                   */
/* ------------------------------------------------------------------ */

struct PsTables {
    pd_re_smooth: [f32; 512],
    pd_im_smooth: [f32; 512],
    ha: [[[f32; 4]; 8]; 46],
    hb: [[[f32; 4]; 8]; 46],
    f20_0_8: [[[f32; 2]; 8]; 8],
    f34_0_12: [[[f32; 2]; 8]; 12],
    f34_1_8: [[[f32; 2]; 8]; 8],
    f34_2_4: [[[f32; 2]; 8]; 4],
    q_fract_allpass: [[[[f32; 2]; 3]; 50]; 2],
    phi_fract: [[[f32; 2]; 50]; 2],
}

static PS_TABLES: OnceLock<PsTables> = OnceLock::new();

fn ps_tables() -> &'static PsTables {
    PS_TABLES.get_or_init(|| {
        let mut t = PsTables {
            pd_re_smooth: [0.0; 512],
            pd_im_smooth: [0.0; 512],
            ha: [[[0.0; 4]; 8]; 46],
            hb: [[[0.0; 4]; 8]; 46],
            f20_0_8: [[[0.0; 2]; 8]; 8],
            f34_0_12: [[[0.0; 2]; 8]; 12],
            f34_1_8: [[[0.0; 2]; 8]; 8],
            f34_2_4: [[[0.0; 2]; 8]; 4],
            q_fract_allpass: [[[[0.0; 2]; 3]; 50]; 2],
            phi_fract: [[[0.0; 2]; 50]; 2],
        };
        let ipdopd_sin: [f32; 8] = [
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
            1.0,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            -std::f32::consts::FRAC_1_SQRT_2,
            -1.0,
            -std::f32::consts::FRAC_1_SQRT_2,
        ];
        let ipdopd_cos: [f32; 8] = [
            1.0,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            -std::f32::consts::FRAC_1_SQRT_2,
            -1.0,
            -std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
        ];
        let iid_par_dequant: [f32; 46] = [
            0.05623413251903, 0.12589254117942, 0.19952623149689, 0.31622776601684,
            0.44668359215096, 0.63095734448019, 0.79432823472428, 1.,
            1.25892541179417, 1.58489319246111, 2.23872113856834, 3.16227766016838,
            5.01187233627272, 7.94328234724282, 17.7827941003892,
            0.00316227766017, 0.00562341325190, 0.01, 0.01778279410039,
            0.03162277660168, 0.05623413251903, 0.07943282347243, 0.11220184543020,
            0.15848931924611, 0.22387211385683, 0.31622776601684, 0.39810717055350,
            0.50118723362727, 0.63095734448019, 0.79432823472428, 1.,
            1.25892541179417, 1.58489319246111, 1.99526231496888, 2.51188643150958,
            3.16227766016838, 4.46683592150963, 6.30957344480193, 8.91250938133745,
            12.5892541179417, 17.7827941003892, 31.6227766016838, 56.2341325190349,
            100., 177.827941003892, 316.227766016837,
        ];
        let icc_invq: [f32; 8] = [1.0, 0.937, 0.84118, 0.60092, 0.36764, 0.0, -0.589, -1.0];
        let acos_icc_invq: [f32; 8] = [
            0.0,
            0.35685527,
            0.57133466,
            0.92614472,
            1.1943263,
            std::f32::consts::FRAC_PI_2,
            2.2006171,
            std::f32::consts::PI,
        ];
        for pd0 in 0..8 {
            let pd0_re = ipdopd_cos[pd0];
            let pd0_im = ipdopd_sin[pd0];
            for pd1 in 0..8 {
                let pd1_re = ipdopd_cos[pd1];
                let pd1_im = ipdopd_sin[pd1];
                for pd2 in 0..8 {
                    let pd2_re = ipdopd_cos[pd2];
                    let pd2_im = ipdopd_sin[pd2];
                    let re_smooth = 0.25f32 * pd0_re + 0.5f32 * pd1_re + pd2_re;
                    let im_smooth = 0.25f32 * pd0_im + 0.5f32 * pd1_im + pd2_im;
                    let pd_mag = (1.0 / (im_smooth as f64).hypot(re_smooth as f64)) as f32;
                    t.pd_re_smooth[pd0 * 64 + pd1 * 8 + pd2] = re_smooth * pd_mag;
                    t.pd_im_smooth[pd0 * 64 + pd1 * 8 + pd2] = im_smooth * pd_mag;
                }
            }
        }
        let sqrt2 = std::f32::consts::SQRT_2;
        let sqrt1_2 = std::f32::consts::FRAC_1_SQRT_2;
        for iid in 0..46 {
            let c = iid_par_dequant[iid];
            let c1 = sqrt2 / (1.0f32 + c * c).sqrt();
            let c2 = c * c1;
            for icc in 0..8 {
                let alpha = 0.5f32 * acos_icc_invq[icc];
                let beta = alpha * (c1 - c2) * sqrt1_2;
                t.ha[iid][icc][0] = c2 * (beta + alpha).cos();
                t.ha[iid][icc][1] = c1 * (beta - alpha).cos();
                t.ha[iid][icc][2] = c2 * (beta + alpha).sin();
                t.ha[iid][icc][3] = c1 * (beta - alpha).sin();
                let mut alpha2;
                let mut gamma;
                let mu;
                let rho = icc_invq[icc].max(0.05f32);
                alpha2 = 0.5f32 * (2.0f32 * c * rho).atan2(c * c - 1.0f32);
                let mut mu_t = c + 1.0f32 / c;
                mu_t = (1.0f32 + (4.0 * (rho as f64) * (rho as f64) - 4.0) as f32 / (mu_t * mu_t)).sqrt();
                mu = mu_t;
                gamma = ((1.0f32 - mu) / (1.0f32 + mu)).sqrt().atan();
                if alpha2 < 0.0 {
                    alpha2 += std::f32::consts::FRAC_PI_2;
                }
                let alpha_c = alpha2.cos();
                let alpha_s = alpha2.sin();
                let gamma_c = gamma.cos();
                let gamma_s = gamma.sin();
                t.hb[iid][icc][0] = sqrt2 * alpha_c * gamma_c;
                t.hb[iid][icc][1] = sqrt2 * alpha_s * gamma_c;
                t.hb[iid][icc][2] = -sqrt2 * alpha_s * gamma_s;
                t.hb[iid][icc][3] = sqrt2 * alpha_c * gamma_s;
            }
        }
        let f_center_20: [i8; 10] = [-3, -1, 1, 3, 5, 7, 10, 14, 18, 22];
        let f_center_34: [i8; 32] = [
            2, 6, 10, 14, 18, 22, 26, 30, 34, -10, -6, -2, 51, 57, 15, 21,
            27, 33, 39, 45, 54, 66, 78, 42, 102, 66, 78, 90, 102, 114, 126, 90,
        ];
        let fractional_delay_links: [f32; 3] = [0.43, 0.75, 0.347];
        let fractional_delay_gain = 0.39f32;
        for k in 0..30 {
            let f_center: f64 = if k < f_center_20.len() {
                f_center_20[k] as f64 * 0.125
            } else {
                k as f64 - 6.5
            };
            for m in 0..PS_AP_LINKS {
                let theta = -std::f64::consts::PI * fractional_delay_links[m] as f64 * f_center;
                t.q_fract_allpass[0][k][m][0] = theta.cos() as f32;
                t.q_fract_allpass[0][k][m][1] = theta.sin() as f32;
            }
            let theta = -std::f64::consts::PI * fractional_delay_gain as f64 * f_center;
            t.phi_fract[0][k][0] = theta.cos() as f32;
            t.phi_fract[0][k][1] = theta.sin() as f32;
        }
        for k in 0..50 {
            let f_center: f64 = if k < f_center_34.len() {
                f_center_34[k] as f64 / 24.0
            } else {
                k as f64 - 26.5
            };
            for m in 0..PS_AP_LINKS {
                let theta = -std::f64::consts::PI * fractional_delay_links[m] as f64 * f_center;
                t.q_fract_allpass[1][k][m][0] = theta.cos() as f32;
                t.q_fract_allpass[1][k][m][1] = theta.sin() as f32;
            }
            let theta = -std::f64::consts::PI * fractional_delay_gain as f64 * f_center;
            t.phi_fract[1][k][0] = theta.cos() as f32;
            t.phi_fract[1][k][1] = theta.sin() as f32;
        }
        let g0_q8: [f32; 7] = [
            0.00746082949812, 0.02270420949825, 0.04546865930473, 0.07266113929591,
            0.09885108575264, 0.11793710567217, 0.125,
        ];
        let g0_q12: [f32; 7] = [
            0.04081179924692, 0.03812810994926, 0.05144908135699, 0.06399831151592,
            0.07428313801106, 0.08100347892914, 0.08333333333333,
        ];
        let g1_q8: [f32; 7] = [
            0.01565675600122, 0.03752716391991, 0.05417891378782, 0.08417044116767,
            0.10307344158036, 0.12222452249753, 0.125,
        ];
        let g2_q4: [f32; 7] = [
            -0.05908211155639, -0.04871498374946, 0.0, 0.07778723915851,
            0.16486303567403, 0.23279856662996, 0.25,
        ];
        make_filters_from_proto(&mut t.f20_0_8, &g0_q8, 8);
        make_filters_from_proto(&mut t.f34_0_12, &g0_q12, 12);
        make_filters_from_proto(&mut t.f34_1_8, &g1_q8, 8);
        make_filters_from_proto(&mut t.f34_2_4, &g2_q4, 4);
        t
    })
}

fn make_filters_from_proto<const B: usize>(filter: &mut [[[f32; 2]; 8]; B], proto: &[f32; 7], bands: usize) {
    for q in 0..bands {
        for n in 0..7 {
            let theta = 2.0 * std::f64::consts::PI * (q as f64 + 0.5) * (n as f64 - 6.0) / bands as f64;
            filter[q][n][0] = (proto[n] as f64 * theta.cos()) as f32;
            filter[q][n][1] = (proto[n] as f64 * -theta.sin()) as f32;
        }
    }
}


const NR_PAR_BANDS: [usize; 2] = [20, 34];
const NR_IPDOPD_BANDS: [usize; 2] = [11, 17];
const NR_BANDS: [usize; 2] = [71, 91];
const DECAY_CUTOFF: [i32; 2] = [10, 32];
const NR_ALLPASS_BANDS: [usize; 2] = [30, 50];
const SHORT_DELAY_BAND: [usize; 2] = [42, 62];
const DECAY_SLOPE: f32 = 0.05;

/* ------------------------------------------------------------------ */
/* DSP context (aacpsdsp_template.c)                                   */
/* ------------------------------------------------------------------ */

fn ps_add_squares(dst: &mut [f32], src: &[[f32; 2]], n: usize) {
    for i in 0..n {
        dst[i] += src[i][0] * src[i][0] + src[i][1] * src[i][1];
    }
}

fn ps_mul_pair_single(dst: &mut [[f32; 2]], src0: &[[f32; 2]], src1: &[f32], n: usize) {
    for i in 0..n {
        dst[i][0] = src0[i][0] * src1[i];
        dst[i][1] = src0[i][1] * src1[i];
    }
}

fn ps_hybrid_analysis(out: &mut [[f32; 2]], in_: &[[f32; 2]], filter: &[[[f32; 2]; 8]], stride: usize, n: usize) {
    let mut inre0 = [0f32; 6];
    let mut inre1 = [0f32; 6];
    let mut inim0 = [0f32; 6];
    let mut inim1 = [0f32; 6];
    for j in 0..6 {
        inre0[j] = in_[j][0] + in_[12 - j][0];
        inre1[j] = in_[j][1] - in_[12 - j][1];
        inim0[j] = in_[j][1] + in_[12 - j][1];
        inim1[j] = in_[j][0] - in_[12 - j][0];
    }
    for i in 0..n {
        let mut sum_re = filter[i][6][0] * in_[6][0];
        let mut sum_im = filter[i][6][0] * in_[6][1];
        for j in 0..6 {
            sum_re += filter[i][j][0] * inre0[j] - filter[i][j][1] * inre1[j];
            sum_im += filter[i][j][0] * inim0[j] + filter[i][j][1] * inim1[j];
        }
        out[i * stride][0] = sum_re;
        out[i * stride][1] = sum_im;
    }
}

fn ps_hybrid_analysis_ileave(out: &mut [[f32; 2]], l: &[[[f32; 64]; 38]; 2], base: usize, i0: usize, len: usize) {
    for i in i0..64 {
        for j in 0..len {
            out[(base + i) * 32 + j][0] = l[0][j][i];
            out[(base + i) * 32 + j][1] = l[1][j][i];
        }
    }
}

fn ps_hybrid_synthesis_deint(out: &mut [[[f32; 64]; 38]; 2], in_: &[[f32; 2]], base: usize, i0: usize, len: usize) {
    for i in i0..64 {
        for n in 0..len {
            out[0][n][i] = in_[(base + i) * 32 + n][0];
            out[1][n][i] = in_[(base + i) * 32 + n][1];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ps_decorrelate(
    out: &mut [[f32; 2]],
    delay: &mut [[f32; 2]],
    ap_delay: &mut [[[f32; 2]; PS_QMF_TIME_SLOTS + PS_MAX_AP_DELAY]; PS_AP_LINKS],
    phi_fract: [f32; 2],
    q_fract: &[[f32; 2]; PS_AP_LINKS],
    transient_gain: &[f32],
    g_decay_slope: f32,
    len: usize,
) {
    const A: [f32; PS_AP_LINKS] = [0.65143905753106, 0.56471812200776, 0.48954165955695];
    let mut ag = [0f32; PS_AP_LINKS];
    for m in 0..PS_AP_LINKS {
        ag[m] = A[m] * g_decay_slope;
    }
    for n in 0..len {
        let mut in_re = delay[n][0] * phi_fract[0] - delay[n][1] * phi_fract[1];
        let mut in_im = delay[n][0] * phi_fract[1] + delay[n][1] * phi_fract[0];
        for m in 0..PS_AP_LINKS {
            let a_re = ag[m] * in_re;
            let a_im = ag[m] * in_im;
            let link_delay_re = ap_delay[m][n + 2 - m][0];
            let link_delay_im = ap_delay[m][n + 2 - m][1];
            let fractional_delay_re = q_fract[m][0];
            let fractional_delay_im = q_fract[m][1];
            let apd_re = in_re;
            let apd_im = in_im;
            in_re = link_delay_re * fractional_delay_re - link_delay_im * fractional_delay_im;
            in_re -= a_re;
            in_im = link_delay_re * fractional_delay_im + link_delay_im * fractional_delay_re;
            in_im -= a_im;
            ap_delay[m][n + 5][0] = apd_re + ag[m] * in_re;
            ap_delay[m][n + 5][1] = apd_im + ag[m] * in_im;
        }
        out[n][0] = transient_gain[n] * in_re;
        out[n][1] = transient_gain[n] * in_im;
    }
}

fn ps_stereo_interpolate(l: &mut [[f32; 2]], r: &mut [[f32; 2]], h: &mut [[f32; 4]; 2], h_step: &[[f32; 4]; 2], len: usize) {
    let mut h0 = h[0][0];
    let mut h1 = h[0][1];
    let mut h2 = h[0][2];
    let mut h3 = h[0][3];
    let hs0 = h_step[0][0];
    let hs1 = h_step[0][1];
    let hs2 = h_step[0][2];
    let hs3 = h_step[0][3];
    for n in 0..len {
        let l_re = l[n][0];
        let l_im = l[n][1];
        let r_re = r[n][0];
        let r_im = r[n][1];
        h0 += hs0;
        h1 += hs1;
        h2 += hs2;
        h3 += hs3;
        l[n][0] = h0 * l_re + h2 * r_re;
        l[n][1] = h0 * l_im + h2 * r_im;
        r[n][0] = h1 * l_re + h3 * r_re;
        r[n][1] = h1 * l_im + h3 * r_im;
    }
}

fn ps_stereo_interpolate_ipdopd(
    l: &mut [[f32; 2]],
    r: &mut [[f32; 2]],
    h: &mut [[f32; 4]; 2],
    h_step: &[[f32; 4]; 2],
    len: usize,
) {
    let mut h00 = h[0][0];
    let mut h10 = h[1][0];
    let mut h01 = h[0][1];
    let mut h11 = h[1][1];
    let mut h02 = h[0][2];
    let mut h12 = h[1][2];
    let mut h03 = h[0][3];
    let mut h13 = h[1][3];
    let hs00 = h_step[0][0];
    let hs10 = h_step[1][0];
    let hs01 = h_step[0][1];
    let hs11 = h_step[1][1];
    let hs02 = h_step[0][2];
    let hs12 = h_step[1][2];
    let hs03 = h_step[0][3];
    let hs13 = h_step[1][3];
    for n in 0..len {
        let l_re = l[n][0];
        let l_im = l[n][1];
        let r_re = r[n][0];
        let r_im = r[n][1];
        h00 += hs00;
        h01 += hs01;
        h02 += hs02;
        h03 += hs03;
        h10 += hs10;
        h11 += hs11;
        h12 += hs12;
        h13 += hs13;
        l[n][0] = h00 * l_re + h02 * r_re - h10 * l_im - h12 * r_im;
        l[n][1] = h00 * l_im + h02 * r_im + h10 * l_re + h12 * r_re;
        r[n][0] = h01 * l_re + h03 * r_re - h11 * l_im - h13 * r_im;
        r[n][1] = h01 * l_im + h03 * r_im + h11 * l_re + h13 * r_re;
    }
}

/* ------------------------------------------------------------------ */
/* PS context                                                          */
/* ------------------------------------------------------------------ */

pub struct PsContext {
    pub common: PsCommonContext,
    in_buf: [[[f32; 2]; 44]; 5],
    delay: [[[f32; 2]; PS_QMF_TIME_SLOTS + PS_MAX_DELAY]; PS_MAX_SSB],
    ap_delay: [[[[f32; 2]; PS_QMF_TIME_SLOTS + PS_MAX_AP_DELAY]; PS_AP_LINKS]; PS_MAX_AP_BANDS],
    peak_decay_nrg: [f32; 34],
    power_smooth: [f32; 34],
    peak_decay_diff_smooth: [f32; 34],
    h11: [[[f32; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
    h12: [[[f32; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
    h21: [[[f32; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
    h22: [[[f32; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
    lbuf: [[f32; 2]; PS_MAX_SSB * 32],
    rbuf: [[f32; 2]; PS_MAX_SSB * 32],
    opd_hist: [i8; PS_MAX_NR_IIDICC],
    ipd_hist: [i8; PS_MAX_NR_IIDICC],
}

impl Clone for PsContext {
    fn clone(&self) -> Self {
        Self {
            common: self.common.clone(),
            in_buf: self.in_buf,
            delay: self.delay,
            ap_delay: self.ap_delay,
            peak_decay_nrg: self.peak_decay_nrg,
            power_smooth: self.power_smooth,
            peak_decay_diff_smooth: self.peak_decay_diff_smooth,
            h11: self.h11,
            h12: self.h12,
            h21: self.h21,
            h22: self.h22,
            lbuf: self.lbuf,
            rbuf: self.rbuf,
            opd_hist: self.opd_hist,
            ipd_hist: self.ipd_hist,
        }
    }
}

impl Default for PsContext {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for PsContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PsContext").field("start", &self.common.start).finish()
    }
}

impl PsContext {
    pub fn new() -> Self {
        Self {
            common: PsCommonContext::default(),
            in_buf: [[[0.0; 2]; 44]; 5],
            delay: [[[0.0; 2]; PS_QMF_TIME_SLOTS + PS_MAX_DELAY]; PS_MAX_SSB],
            ap_delay: [[[[0.0; 2]; PS_QMF_TIME_SLOTS + PS_MAX_AP_DELAY]; PS_AP_LINKS]; PS_MAX_AP_BANDS],
            peak_decay_nrg: [0.0; 34],
            power_smooth: [0.0; 34],
            peak_decay_diff_smooth: [0.0; 34],
            h11: [[[0.0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
            h12: [[[0.0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
            h21: [[[0.0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
            h22: [[[0.0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
            lbuf: [[0.0; 2]; PS_MAX_SSB * 32],
            rbuf: [[0.0; 2]; PS_MAX_SSB * 32],
            opd_hist: [0; PS_MAX_NR_IIDICC],
            ipd_hist: [0; PS_MAX_NR_IIDICC],
        }
    }
}

fn ipdopd_reset(ipd_hist: &mut [i8; PS_MAX_NR_IIDICC], opd_hist: &mut [i8; PS_MAX_NR_IIDICC]) {
    for i in 0..PS_MAX_NR_IPDOPD {
        opd_hist[i] = 0;
        ipd_hist[i] = 0;
    }
}

/* ------------------------------------------------------------------ */
/* Hybrid filterbank                                                   */
/* ------------------------------------------------------------------ */

fn hybrid2_re(in_: &[[f32; 2]], out: &mut [[f32; 2]], out_row: usize, filter: &[f32; 7], len: usize, reverse: usize) {
    for i in 0..len {
        let inp = &in_[i..];
        let mut re_in = filter[6] * inp[6][0];
        let mut re_op = 0.0f32;
        let mut im_in = filter[6] * inp[6][1];
        let mut im_op = 0.0f32;
        let mut j = 0;
        while j < 6 {
            re_op += filter[j + 1] * (inp[j + 1][0] + inp[12 - j - 1][0]);
            im_op += filter[j + 1] * (inp[j + 1][1] + inp[12 - j - 1][1]);
            j += 2;
        }
        out[(out_row + reverse) * 32 + i][0] = re_in + re_op;
        out[(out_row + reverse) * 32 + i][1] = im_in + im_op;
        out[(out_row + 1 - reverse) * 32 + i][0] = re_in - re_op;
        out[(out_row + 1 - reverse) * 32 + i][1] = im_in - im_op;
    }
}

fn hybrid6_cx(in_: &[[f32; 2]], out: &mut [[f32; 2]], out_row: usize, filter: &[[[f32; 2]; 8]], len: usize) {
    let mut temp = [[0f32; 2]; 8];
    for i in 0..len {
        ps_hybrid_analysis(&mut temp, &in_[i..], filter, 1, 8);
        out[(out_row + 0) * 32 + i] = temp[6];
        out[(out_row + 1) * 32 + i] = temp[7];
        out[(out_row + 2) * 32 + i] = temp[0];
        out[(out_row + 3) * 32 + i] = temp[1];
        out[(out_row + 4) * 32 + i][0] = temp[2][0] + temp[5][0];
        out[(out_row + 4) * 32 + i][1] = temp[2][1] + temp[5][1];
        out[(out_row + 5) * 32 + i][0] = temp[3][0] + temp[4][0];
        out[(out_row + 5) * 32 + i][1] = temp[3][1] + temp[4][1];
    }
}

fn hybrid4_8_12_cx(in_: &[[f32; 2]], out: &mut [[f32; 2]], out_row: usize, filter: &[[[f32; 2]; 8]], n: usize, len: usize) {
    for i in 0..len {
        ps_hybrid_analysis(&mut out[(out_row) * 32 + i..], &in_[i..], filter, 32, n);
    }
}

fn hybrid_analysis(
    out: &mut [[f32; 2]; PS_MAX_SSB * 32],
    in_buf: &mut [[[f32; 2]; 44]; 5],
    l: &[[[f32; 64]; 38]; 2],
    is34: bool,
    len: usize,
) {
    for i in 0..5 {
        for j in 0..38 {
            in_buf[i][j + 6][0] = l[0][j][i];
            in_buf[i][j + 6][1] = l[1][j][i];
        }
    }
    let t = ps_tables();
    if is34 {
        hybrid4_8_12_cx(&in_buf[0], out, 0, &t.f34_0_12, 12, len);
        hybrid4_8_12_cx(&in_buf[1], out, 12, &t.f34_1_8, 8, len);
        hybrid4_8_12_cx(&in_buf[2], out, 20, &t.f34_2_4, 4, len);
        hybrid4_8_12_cx(&in_buf[3], out, 24, &t.f34_2_4, 4, len);
        hybrid4_8_12_cx(&in_buf[4], out, 28, &t.f34_2_4, 4, len);
        ps_hybrid_analysis_ileave(out, l, 27, 5, len);
    } else {
        hybrid6_cx(&in_buf[0], out, 0, &t.f20_0_8, len);
        hybrid2_re(&in_buf[1], out, 6, &G1_Q2, len, 1);
        hybrid2_re(&in_buf[2], out, 8, &G1_Q2, len, 0);
        ps_hybrid_analysis_ileave(out, l, 7, 3, len);
    }
    for i in 0..5 {
        let tail = [in_buf[i][32], in_buf[i][33], in_buf[i][34], in_buf[i][35], in_buf[i][36], in_buf[i][37]];
        in_buf[i][0..6].copy_from_slice(&tail);
    }
}

const G1_Q2: [f32; 7] = [0.0, 0.01899487526049, 0.0, -0.07293139167538, 0.0, 0.30596630545168, 0.5];

fn hybrid_synthesis(out: &mut [[[f32; 64]; 38]; 2], in_: &[[f32; 2]; PS_MAX_SSB * 32], is34: bool, len: usize) {
    if is34 {
        for n in 0..len {
            out[0][n][0..5].fill(0.0);
            out[1][n][0..5].fill(0.0);
            for i in 0..12 {
                out[0][n][0] += in_[i * 32 + n][0];
                out[1][n][0] += in_[i * 32 + n][1];
            }
            for i in 0..8 {
                out[0][n][1] += in_[(12 + i) * 32 + n][0];
                out[1][n][1] += in_[(12 + i) * 32 + n][1];
            }
            for i in 0..4 {
                out[0][n][2] += in_[(20 + i) * 32 + n][0];
                out[1][n][2] += in_[(20 + i) * 32 + n][1];
                out[0][n][3] += in_[(24 + i) * 32 + n][0];
                out[1][n][3] += in_[(24 + i) * 32 + n][1];
                out[0][n][4] += in_[(28 + i) * 32 + n][0];
                out[1][n][4] += in_[(28 + i) * 32 + n][1];
            }
        }
        ps_hybrid_synthesis_deint(out, in_, 27, 5, len);
    } else {
        for n in 0..len {
            out[0][n][0] = in_[0 * 32 + n][0] + in_[1 * 32 + n][0] + in_[2 * 32 + n][0]
                + in_[3 * 32 + n][0] + in_[4 * 32 + n][0] + in_[5 * 32 + n][0];
            out[1][n][0] = in_[0 * 32 + n][1] + in_[1 * 32 + n][1] + in_[2 * 32 + n][1]
                + in_[3 * 32 + n][1] + in_[4 * 32 + n][1] + in_[5 * 32 + n][1];
            out[0][n][1] = in_[6 * 32 + n][0] + in_[7 * 32 + n][0];
            out[1][n][1] = in_[6 * 32 + n][1] + in_[7 * 32 + n][1];
            out[0][n][2] = in_[8 * 32 + n][0] + in_[9 * 32 + n][0];
            out[1][n][2] = in_[8 * 32 + n][1] + in_[9 * 32 + n][1];
        }
        ps_hybrid_synthesis_deint(out, in_, 7, 3, len);
    }
}

/* ------------------------------------------------------------------ */
/* Parameter remapping                                                 */
/* ------------------------------------------------------------------ */

fn map_idx_10_to_20(par_mapped: &mut [i8; PS_MAX_NR_IIDICC], par: &[i8; PS_MAX_NR_IIDICC], full: bool) {
    let mut b: i32;
    if full {
        b = 9;
    } else {
        b = 4;
        par_mapped[10] = 0;
    }
    while b >= 0 {
        par_mapped[2 * b as usize + 1] = par[b as usize];
        par_mapped[2 * b as usize] = par[b as usize];
        b -= 1;
    }
}

fn map_idx_34_to_20(par_mapped: &mut [i8; PS_MAX_NR_IIDICC], par: &[i8; PS_MAX_NR_IIDICC], full: bool) {
    par_mapped[0] = ((2 * par[0] as i32 + par[1] as i32) / 3) as i8;
    par_mapped[1] = ((par[1] as i32 + 2 * par[2] as i32) / 3) as i8;
    par_mapped[2] = ((2 * par[3] as i32 + par[4] as i32) / 3) as i8;
    par_mapped[3] = ((par[4] as i32 + 2 * par[5] as i32) / 3) as i8;
    par_mapped[4] = ((par[6] as i32 + par[7] as i32) / 2) as i8;
    par_mapped[5] = ((par[8] as i32 + par[9] as i32) / 2) as i8;
    par_mapped[6] = par[10];
    par_mapped[7] = par[11];
    par_mapped[8] = ((par[12] as i32 + par[13] as i32) / 2) as i8;
    par_mapped[9] = ((par[14] as i32 + par[15] as i32) / 2) as i8;
    par_mapped[10] = par[16];
    if full {
        par_mapped[11] = par[17];
        par_mapped[12] = par[18];
        par_mapped[13] = par[19];
        par_mapped[14] = ((par[20] as i32 + par[21] as i32) / 2) as i8;
        par_mapped[15] = ((par[22] as i32 + par[23] as i32) / 2) as i8;
        par_mapped[16] = ((par[24] as i32 + par[25] as i32) / 2) as i8;
        par_mapped[17] = ((par[26] as i32 + par[27] as i32) / 2) as i8;
        par_mapped[18] = ((par[28] as i32 + par[29] as i32 + par[30] as i32 + par[31] as i32) / 4) as i8;
        par_mapped[19] = ((par[32] as i32 + par[33] as i32) / 2) as i8;
    }
}

fn map_val_34_to_20(par: &mut [f32; PS_MAX_NR_IIDICC]) {
    par[0] = (2.0 * par[0] + par[1]) * 0.33333333f32;
    par[1] = (par[1] + 2.0 * par[2]) * 0.33333333f32;
    par[2] = (2.0 * par[3] + par[4]) * 0.33333333f32;
    par[3] = (par[4] + 2.0 * par[5]) * 0.33333333f32;
    par[4] = half_sum(par[6], par[7]);
    par[5] = half_sum(par[8], par[9]);
    par[6] = par[10];
    par[7] = par[11];
    par[8] = half_sum(par[12], par[13]);
    par[9] = half_sum(par[14], par[15]);
    par[10] = par[16];
    par[11] = par[17];
    par[12] = par[18];
    par[13] = par[19];
    par[14] = half_sum(par[20], par[21]);
    par[15] = half_sum(par[22], par[23]);
    par[16] = half_sum(par[24], par[25]);
    par[17] = half_sum(par[26], par[27]);
    par[18] = (par[28] + par[29] + par[30] + par[31]) * 0.25f32;
    par[19] = half_sum(par[32], par[33]);
}

#[inline]
fn half_sum(x: f32, y: f32) -> f32 {
    (x + y) * 0.5f32
}

fn map_idx_10_to_34(par_mapped: &mut [i8; PS_MAX_NR_IIDICC], par: &[i8; PS_MAX_NR_IIDICC], full: bool) {
    if full {
        par_mapped[33] = par[9];
        par_mapped[32] = par[9];
        par_mapped[31] = par[9];
        par_mapped[30] = par[9];
        par_mapped[29] = par[9];
        par_mapped[28] = par[9];
        par_mapped[27] = par[8];
        par_mapped[26] = par[8];
        par_mapped[25] = par[8];
        par_mapped[24] = par[8];
        par_mapped[23] = par[7];
        par_mapped[22] = par[7];
        par_mapped[21] = par[7];
        par_mapped[20] = par[7];
        par_mapped[19] = par[6];
        par_mapped[18] = par[6];
        par_mapped[17] = par[5];
        par_mapped[16] = par[5];
    } else {
        par_mapped[16] = 0;
    }
    par_mapped[15] = par[4];
    par_mapped[14] = par[4];
    par_mapped[13] = par[4];
    par_mapped[12] = par[4];
    par_mapped[11] = par[3];
    par_mapped[10] = par[3];
    par_mapped[9] = par[2];
    par_mapped[8] = par[2];
    par_mapped[7] = par[2];
    par_mapped[6] = par[2];
    par_mapped[5] = par[1];
    par_mapped[4] = par[1];
    par_mapped[3] = par[1];
    par_mapped[2] = par[0];
    par_mapped[1] = par[0];
    par_mapped[0] = par[0];
}

fn map_idx_20_to_34(par_mapped: &mut [i8; PS_MAX_NR_IIDICC], par: &[i8; PS_MAX_NR_IIDICC], full: bool) {
    if full {
        par_mapped[33] = par[19];
        par_mapped[32] = par[19];
        par_mapped[31] = par[18];
        par_mapped[30] = par[18];
        par_mapped[29] = par[18];
        par_mapped[28] = par[18];
        par_mapped[27] = par[17];
        par_mapped[26] = par[17];
        par_mapped[25] = par[16];
        par_mapped[24] = par[16];
        par_mapped[23] = par[15];
        par_mapped[22] = par[15];
        par_mapped[21] = par[14];
        par_mapped[20] = par[14];
        par_mapped[19] = par[13];
        par_mapped[18] = par[12];
        par_mapped[17] = par[11];
    }
    par_mapped[16] = par[10];
    par_mapped[15] = par[9];
    par_mapped[14] = par[9];
    par_mapped[13] = par[8];
    par_mapped[12] = par[8];
    par_mapped[11] = par[7];
    par_mapped[10] = par[6];
    par_mapped[9] = par[5];
    par_mapped[8] = par[5];
    par_mapped[7] = par[4];
    par_mapped[6] = par[4];
    par_mapped[5] = par[3];
    par_mapped[4] = ((par[2] as i32 + par[3] as i32) / 2) as i8;
    par_mapped[3] = par[2];
    par_mapped[2] = par[1];
    par_mapped[1] = ((par[0] as i32 + par[1] as i32) / 2) as i8;
    par_mapped[0] = par[0];
}

fn map_val_20_to_34(par: &mut [f32; PS_MAX_NR_IIDICC]) {
    par[33] = par[19];
    par[32] = par[19];
    par[31] = par[18];
    par[30] = par[18];
    par[29] = par[18];
    par[28] = par[18];
    par[27] = par[17];
    par[26] = par[17];
    par[25] = par[16];
    par[24] = par[16];
    par[23] = par[15];
    par[22] = par[15];
    par[21] = par[14];
    par[20] = par[14];
    par[19] = par[13];
    par[18] = par[12];
    par[17] = par[11];
    par[16] = par[10];
    par[15] = par[9];
    par[14] = par[9];
    par[13] = par[8];
    par[12] = par[8];
    par[11] = par[7];
    par[10] = par[6];
    par[9] = par[5];
    par[8] = par[5];
    par[7] = par[4];
    par[6] = par[4];
    par[5] = par[3];
    par[4] = half_sum(par[2], par[3]);
    par[3] = par[2];
    par[2] = par[1];
    par[1] = half_sum(par[0], par[1]);
}

/* ------------------------------------------------------------------ */
/* Decorrelation                                                       */
/* ------------------------------------------------------------------ */

fn decorrelation(ps: &mut PsContext, out: &mut [[f32; 2]; PS_MAX_SSB * 32], s: &[[f32; 2]; PS_MAX_SSB * 32], is34: bool) {
    let mut power = [[0f32; PS_QMF_TIME_SLOTS]; 34];
    let mut transient_gain = [[0f32; PS_QMF_TIME_SLOTS]; 34];
    const TRANSIENT_IMPACT: f32 = 1.5;
    const A_SMOOTH: f32 = 0.25;
    let k_to_i: &[i8] = if is34 { &PS_K_TO_I_34 } else { &PS_K_TO_I_20 };
    let n0 = 0usize;
    let nl = 32usize;
    let peak_decay_factor = 0.76592833836465f32;
    let idx = is34 as usize;

    if (is34 as i32) != ps.common.is34bands_old {
        ps.peak_decay_nrg = [0.0; 34];
        ps.power_smooth = [0.0; 34];
        ps.peak_decay_diff_smooth = [0.0; 34];
        ps.delay = [[[0.0; 2]; PS_QMF_TIME_SLOTS + PS_MAX_DELAY]; PS_MAX_SSB];
        ps.ap_delay = [[[[0.0; 2]; PS_QMF_TIME_SLOTS + PS_MAX_AP_DELAY]; PS_AP_LINKS]; PS_MAX_AP_BANDS];
    }

    for k in 0..NR_BANDS[idx] {
        let i = k_to_i[k] as usize;
        ps_add_squares(&mut power[i], &s[k * 32..], nl - n0);
    }

    for i in 0..NR_PAR_BANDS[idx] {
        for n in n0..nl {
            let decayed_peak = peak_decay_factor * ps.peak_decay_nrg[i];
            ps.peak_decay_nrg[i] = decayed_peak.max(power[i][n]);
            ps.power_smooth[i] += A_SMOOTH * (power[i][n] - ps.power_smooth[i]);
            ps.peak_decay_diff_smooth[i] +=
                A_SMOOTH * (ps.peak_decay_nrg[i] - power[i][n] - ps.peak_decay_diff_smooth[i]);
            let denom = TRANSIENT_IMPACT * ps.peak_decay_diff_smooth[i];
            transient_gain[i][n] = if denom > ps.power_smooth[i] {
                ps.power_smooth[i] / denom
            } else {
                1.0
            };
        }
    }

    let t = ps_tables();
    for k in 0..NR_ALLPASS_BANDS[idx] {
        let b = k_to_i[k] as usize;
        let mut g_decay_slope = 1.0f32 - DECAY_SLOPE * (k as i32 - DECAY_CUTOFF[idx]) as f32;
        g_decay_slope = g_decay_slope.clamp(0.0, 1.0);
        ps.delay[k].copy_within(nl..nl + PS_MAX_DELAY, 0);
        for n in 0..PS_NUM_QMF_SLOTS {
            ps.delay[k][PS_MAX_DELAY + n] = s[k * 32 + n];
        }
        for m in 0..PS_AP_LINKS {
            let row = ps.ap_delay[k][m];
            ps.ap_delay[k][m][..5].copy_from_slice(&row[PS_NUM_QMF_SLOTS..PS_NUM_QMF_SLOTS + 5]);
        }
        let mut delay_row = ps.delay[k];
        let mut ap_row = ps.ap_delay[k];
        {
            let mut out_seg: Vec<[f32; 2]> = out[k * 32..k * 32 + 32].to_vec();
            ps_decorrelate(
                &mut out_seg,
                &mut delay_row[PS_MAX_DELAY - 2..],
                &mut ap_row,
                t.phi_fract[idx][k],
                &t.q_fract_allpass[idx][k],
                &transient_gain[b],
                g_decay_slope,
                nl - n0,
            );
            out[k * 32..k * 32 + 32].copy_from_slice(&out_seg);
        }
        ps.delay[k] = delay_row;
        ps.ap_delay[k] = ap_row;
    }
    for k in NR_ALLPASS_BANDS[idx]..SHORT_DELAY_BAND[idx] {
        let i = k_to_i[k] as usize;
        ps.delay[k].copy_within(nl..nl + PS_MAX_DELAY, 0);
        for n in 0..PS_NUM_QMF_SLOTS {
            ps.delay[k][PS_MAX_DELAY + n] = s[k * 32 + n];
        }
        let row = ps.delay[k];
        let mut dest: Vec<[f32; 2]> = out[k * 32..k * 32 + 32].to_vec();
        let src: Vec<[f32; 2]> = (0..32).map(|n| row[PS_MAX_DELAY - 14 + n]).collect();
        ps_mul_pair_single(&mut dest, &src, &transient_gain[i], 32);
        out[k * 32..k * 32 + 32].copy_from_slice(&dest);
    }
    for k in SHORT_DELAY_BAND[idx]..NR_BANDS[idx] {
        let i = k_to_i[k] as usize;
        ps.delay[k].copy_within(nl..nl + PS_MAX_DELAY, 0);
        for n in 0..PS_NUM_QMF_SLOTS {
            ps.delay[k][PS_MAX_DELAY + n] = s[k * 32 + n];
        }
        let row = ps.delay[k];
        let mut dest: Vec<[f32; 2]> = out[k * 32..k * 32 + 32].to_vec();
        let src: Vec<[f32; 2]> = (0..32).map(|n| row[PS_MAX_DELAY - 1 + n]).collect();
        ps_mul_pair_single(&mut dest, &src, &transient_gain[i], 32);
        out[k * 32..k * 32 + 32].copy_from_slice(&dest);
    }
}

/* ------------------------------------------------------------------ */
/* Stereo processing                                                   */
/* ------------------------------------------------------------------ */

fn remap34(par_mapped: &mut [[i8; PS_MAX_NR_IIDICC]], par: &[[i8; PS_MAX_NR_IIDICC]], num_par: i32, num_env: usize, full: bool) -> bool {
    if num_par == 20 || num_par == 11 {
        for e in 0..num_env {
            map_idx_20_to_34(&mut par_mapped[e], &par[e], full);
        }
        true
    } else if num_par == 10 || num_par == 5 {
        for e in 0..num_env {
            map_idx_10_to_34(&mut par_mapped[e], &par[e], full);
        }
        true
    } else {
        false
    }
}

fn remap20(par_mapped: &mut [[i8; PS_MAX_NR_IIDICC]], par: &[[i8; PS_MAX_NR_IIDICC]], num_par: i32, num_env: usize, full: bool) -> bool {
    if num_par == 34 || num_par == 17 {
        for e in 0..num_env {
            map_idx_34_to_20(&mut par_mapped[e], &par[e], full);
        }
        true
    } else if num_par == 10 || num_par == 5 {
        for e in 0..num_env {
            map_idx_10_to_20(&mut par_mapped[e], &par[e], full);
        }
        true
    } else {
        false
    }
}

fn stereo_processing(ps: &mut PsContext, l: &mut [[f32; 2]], r: &mut [[f32; 2]], is34: bool) {
    let idx = is34 as usize;
    let k_to_i: &[i8] = if is34 { &PS_K_TO_I_34 } else { &PS_K_TO_I_20 };
    let t = ps_tables();
    let h_lut: &[[[f32; 4]; 8]; 46] = if ps.common.icc_mode < 3 { &t.ha } else { &t.hb };

    // Remapping
    if ps.common.num_env_old != 0 {
        let oe = ps.common.num_env_old as usize;
        for q in 0..2 {
            ps.h11[q][0] = ps.h11[q][oe];
            ps.h12[q][0] = ps.h12[q][oe];
            ps.h21[q][0] = ps.h21[q][oe];
            ps.h22[q][0] = ps.h22[q][oe];
        }
    }

    let mut iid_mapped = [[0i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
    let mut icc_mapped = [[0i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
    let mut ipd_mapped = [[0i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
    let mut opd_mapped = [[0i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
    let num_env = ps.common.num_env as usize;

    if is34 {
        if !remap34(&mut iid_mapped, &ps.common.iid_par, ps.common.nr_iid_par, num_env, true) {
            iid_mapped = ps.common.iid_par;
        }
        if !remap34(&mut icc_mapped, &ps.common.icc_par, ps.common.nr_icc_par, num_env, true) {
            icc_mapped = ps.common.icc_par;
        }
        if ps.common.enable_ipdopd != 0 {
            if !remap34(&mut ipd_mapped, &ps.common.ipd_par, ps.common.nr_ipdopd_par, num_env, false) {
                ipd_mapped = ps.common.ipd_par;
            }
            if !remap34(&mut opd_mapped, &ps.common.opd_par, ps.common.nr_ipdopd_par, num_env, false) {
                opd_mapped = ps.common.opd_par;
            }
        }
        if ps.common.is34bands_old == 0 {
            for q in 0..2 {
                map_val_20_to_34(&mut ps.h11[q][0]);
                map_val_20_to_34(&mut ps.h12[q][0]);
                map_val_20_to_34(&mut ps.h21[q][0]);
                map_val_20_to_34(&mut ps.h22[q][0]);
            }
            ipdopd_reset(&mut ps.ipd_hist, &mut ps.opd_hist);
        }
    } else {
        if !remap20(&mut iid_mapped, &ps.common.iid_par, ps.common.nr_iid_par, num_env, true) {
            iid_mapped = ps.common.iid_par;
        }
        if !remap20(&mut icc_mapped, &ps.common.icc_par, ps.common.nr_icc_par, num_env, true) {
            icc_mapped = ps.common.icc_par;
        }
        if ps.common.enable_ipdopd != 0 {
            if !remap20(&mut ipd_mapped, &ps.common.ipd_par, ps.common.nr_ipdopd_par, num_env, false) {
                ipd_mapped = ps.common.ipd_par;
            }
            if !remap20(&mut opd_mapped, &ps.common.opd_par, ps.common.nr_ipdopd_par, num_env, false) {
                opd_mapped = ps.common.opd_par;
            }
        }
        if ps.common.is34bands_old != 0 {
            for q in 0..2 {
                map_val_34_to_20(&mut ps.h11[q][0]);
                map_val_34_to_20(&mut ps.h12[q][0]);
                map_val_34_to_20(&mut ps.h21[q][0]);
                map_val_34_to_20(&mut ps.h22[q][0]);
            }
            ipdopd_reset(&mut ps.ipd_hist, &mut ps.opd_hist);
        }
    }

    // Mixing
    for e in 0..num_env {
        for b in 0..NR_PAR_BANDS[idx] {
            let pi = iid_mapped[e][b] as i32 + 7 + 23 * ps.common.iid_quant;
            let ci = icc_mapped[e][b] as usize;
            let mut h11 = h_lut[pi as usize][ci][0];
            let mut h12 = h_lut[pi as usize][ci][1];
            let mut h21 = h_lut[pi as usize][ci][2];
            let mut h22 = h_lut[pi as usize][ci][3];
            let mut h11i = 0f32;
            let mut h12i = 0f32;
            let mut h21i = 0f32;
            let mut h22i = 0f32;
            if ps.common.enable_ipdopd != 0 && b < NR_IPDOPD_BANDS[idx] {
                let opd_idx = ps.opd_hist[b] as i32 * 8 + opd_mapped[e][b] as i32;
                let ipd_idx = ps.ipd_hist[b] as i32 * 8 + ipd_mapped[e][b] as i32;
                let opd_re = t.pd_re_smooth[opd_idx as usize];
                let opd_im = t.pd_im_smooth[opd_idx as usize];
                let ipd_re = t.pd_re_smooth[ipd_idx as usize];
                let ipd_im = t.pd_im_smooth[ipd_idx as usize];
                ps.opd_hist[b] = (opd_idx & 0x3F) as i8;
                ps.ipd_hist[b] = (ipd_idx & 0x3F) as i8;
                let ipd_adj_re = opd_re * ipd_re + opd_im * ipd_im;
                let ipd_adj_im = opd_im * ipd_re - opd_re * ipd_im;
                h11i = h11 * opd_im;
                h11 *= opd_re;
                h12i = h12 * ipd_adj_im;
                h12 *= ipd_adj_re;
                h21i = h21 * opd_im;
                h21 *= opd_re;
                h22i = h22 * ipd_adj_im;
                h22 *= ipd_adj_re;
                ps.h11[1][e + 1][b] = h11i;
                ps.h12[1][e + 1][b] = h12i;
                ps.h21[1][e + 1][b] = h21i;
                ps.h22[1][e + 1][b] = h22i;
            }
            ps.h11[0][e + 1][b] = h11;
            ps.h12[0][e + 1][b] = h12;
            ps.h21[0][e + 1][b] = h21;
            ps.h22[0][e + 1][b] = h22;
        }
        for k in 0..NR_BANDS[idx] {
            let start = ps.common.border_position[e];
            let stop = ps.common.border_position[e + 1];
            let width = 1.0f32 / if stop - start != 0 { (stop - start) as f32 } else { 1.0 };
            let b = k_to_i[k] as usize;
            let mut h = [[0f32; 4]; 2];
            let mut h_step = [[0f32; 4]; 2];
            h[0][0] = ps.h11[0][e][b];
            h[0][1] = ps.h12[0][e][b];
            h[0][2] = ps.h21[0][e][b];
            h[0][3] = ps.h22[0][e][b];
            if ps.common.enable_ipdopd != 0 {
                if (is34 && k <= 13 && k >= 9) || (!is34 && k <= 1) {
                    h[1][0] = -ps.h11[1][e][b];
                    h[1][1] = -ps.h12[1][e][b];
                    h[1][2] = -ps.h21[1][e][b];
                    h[1][3] = -ps.h22[1][e][b];
                } else {
                    h[1][0] = ps.h11[1][e][b];
                    h[1][1] = ps.h12[1][e][b];
                    h[1][2] = ps.h21[1][e][b];
                    h[1][3] = ps.h22[1][e][b];
                }
            }
            h_step[0][0] = (ps.h11[0][e + 1][b] - h[0][0]) * width;
            h_step[0][1] = (ps.h12[0][e + 1][b] - h[0][1]) * width;
            h_step[0][2] = (ps.h21[0][e + 1][b] - h[0][2]) * width;
            h_step[0][3] = (ps.h22[0][e + 1][b] - h[0][3]) * width;
            if ps.common.enable_ipdopd != 0 {
                h_step[1][0] = (ps.h11[1][e + 1][b] - h[1][0]) * width;
                h_step[1][1] = (ps.h12[1][e + 1][b] - h[1][1]) * width;
                h_step[1][2] = (ps.h21[1][e + 1][b] - h[1][2]) * width;
                h_step[1][3] = (ps.h22[1][e + 1][b] - h[1][3]) * width;
            }
            if stop - start != 0 {
                let base = (k * 32) as i32 + 1 + start;
                let n = (stop - start) as usize;
                let lo = base as usize;
                let mut hmut = h;
                let mut lv: Vec<[f32; 2]> = l[lo..lo + n].to_vec();
                let mut rv: Vec<[f32; 2]> = r[lo..lo + n].to_vec();
                if ps.common.enable_ipdopd != 0 {
                    ps_stereo_interpolate_ipdopd(&mut lv, &mut rv, &mut hmut, &h_step, n);
                } else {
                    ps_stereo_interpolate(&mut lv, &mut rv, &mut hmut, &h_step, n);
                }
                l[lo..lo + n].copy_from_slice(&lv);
                r[lo..lo + n].copy_from_slice(&rv);
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* Apply                                                               */
/* ------------------------------------------------------------------ */

/// `ff_ps_apply()`.
pub fn ps_apply(ps: &mut PsContext, l: &mut [[[f32; 64]; 38]; 2], r: &mut [[[f32; 64]; 38]; 2], top_in: usize) {
    let len = 32usize;
    let is34 = ps.common.is34bands != 0;
    let idx = is34 as usize;
    let mut top = top_in as i32 + NR_BANDS[idx] as i32 - 64;
    if top < 0 {
        top = 0;
    }
    let topu = top as usize;
    for q in topu.min(PS_MAX_SSB)..PS_MAX_SSB {
        ps.delay[q] = [[0.0; 2]; PS_QMF_TIME_SLOTS + PS_MAX_DELAY];
    }
    if topu < NR_ALLPASS_BANDS[idx] {
        for q in topu..NR_ALLPASS_BANDS[idx] {
            ps.ap_delay[q] = [[[0.0; 2]; PS_QMF_TIME_SLOTS + PS_MAX_AP_DELAY]; PS_AP_LINKS];
        }
    }

    let mut lbuf = ps.lbuf;
    let mut rbuf = ps.rbuf;
    hybrid_analysis(&mut lbuf, &mut ps.in_buf, l, is34, len);
    decorrelation(ps, &mut rbuf, &lbuf, is34);
    stereo_processing(ps, &mut lbuf, &mut rbuf, is34);
    hybrid_synthesis(l, &lbuf, is34, len);
    hybrid_synthesis(r, &rbuf, is34, len);
    ps.lbuf = lbuf;
    ps.rbuf = rbuf;
}

/// Repeat PS data for the SBR drain path (`sbr_repeat`).
pub fn ps_repeat(ps: &mut PsContext, num_time_slots: i32) {
    if ps.common.start && ps.common.num_env > 0 {
        let last = ps.common.num_env - 1;
        if last != 0 {
            let l = last as usize;
            ps.common.iid_par[0] = ps.common.iid_par[l];
            ps.common.icc_par[0] = ps.common.icc_par[l];
            ps.common.ipd_par[0] = ps.common.ipd_par[l];
            ps.common.opd_par[0] = ps.common.opd_par[l];
        }
        ps.common.num_env_old = ps.common.num_env;
        ps.common.is34bands_old = ps.common.is34bands;
        ps.common.num_env = 1;
        ps.common.border_position[0] = -1;
        ps.common.border_position[1] = 2 * num_time_slots - 1;
    }
}
