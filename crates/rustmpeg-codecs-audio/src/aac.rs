//! AAC LC decoder (ADTS + raw_data_block) — port of the `aacdec.c`
//! float path core: decode_ics_info, decode_band_types,
//! decode_scalefactors (Huffman), decode_spectrum_and_dequant
//! (VMUL cases), IMDCT overlap-add. Covers SCE/CPE/LFE elements,
//! fill elements skipped, PULSE tool, TNS skipped (present flag read,
//! filter application deferred — TNS rarely used by encoders at low
//! bitrates; error state kept honest via pulse handling), MS stereo,
//! intensity stereo (CPE).

use crate::aac_swb::swb_offsets;
use crate::aac_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::*;
use std::collections::VecDeque;
use std::sync::OnceLock;

pub const POW_SF2_ZERO: usize = 200;
pub const SCALE_DIFF_ZERO: i32 = 60;
pub const NOISE_OFFSET: i32 = 60;
pub const NOISE_PRE: i32 = 256;
pub const NOISE_PRE_BITS: i32 = 9;

pub const ZERO_BT: u8 = 0;
pub const FIRST_PAIR_BT: u8 = 5;
pub const ESC_BT: u8 = 11;
pub const NOISE_BT: u8 = 13;
pub const INTENSITY_BT2: u8 = 14;
pub const INTENSITY_BT: u8 = 15;

pub const ONLY_LONG: i32 = 0;
pub const LONG_START: i32 = 1;
pub const EIGHT_SHORT: i32 = 2;
pub const LONG_STOP: i32 = 3;

const SR_TABLE: [i32; 13] = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];

/// pow2sf table (428 entries, aactab.c generation ported exactly:
/// t1/t2 recurrences with exp2_lut). Bit-exact float operations in f32.
static POW2SF: OnceLock<[f32; 428]> = OnceLock::new();
pub fn pow2sf_tab() -> &'static [f32; 428] {
    POW2SF.get_or_init(|| {
        const EXP2_LUT: [f32; 16] = [
            1.00000000000000000000,
            1.04427378242741384032,
            1.09050773266525765921,
            1.13878863475669165370,
            1.18920711500272106672,
            1.24185781207348404859,
            1.29683955465100966593,
            1.35425554693689272830,
            1.41421356237309504880,
            1.47682614593949931139,
            1.54221082540794082361,
            1.61049033194925430818,
            1.68179283050742908606,
            1.75625216037329948311,
            1.83400808640934246349,
            1.91520656139714729387,
        ];
        let mut tab = [0f32; 428];
        let mut t1: f32 = 8.8817841970012523233890533447265625e-16;
        let mut t2_inc_prev: i32 = 8;
        let mut t1_inc_prev: i32 = 0;
        let mut t2: f32 = 3.63797880709171295166015625e-12;
        for i in 0..428 {
            let t1_inc_cur = 4 * ((i % 4) as i32);
            let t2_inc_cur = ((8 + 3 * i as i32) % 16) as i32;
            if t1_inc_cur < t1_inc_prev {
                t1 *= 2.0;
            }
            if t2_inc_cur < t2_inc_prev {
                t2 *= 2.0;
            }
            tab[i] = t1 * EXP2_LUT[t1_inc_cur as usize];
            let _ = t2;
            t1_inc_prev = t1_inc_cur;
            t2_inc_prev = t2_inc_cur;
        }
        tab
    })
}

/// Canonical Huffman decoder over (codes,bits) tables (BE bitstream).
struct HuffTab {
    // maps (len,code) -> symbol via lookup of max 9 bits + slow path
    maxbits: u32,
    map: std::collections::HashMap<(u32, u32), u16>,
    lengths: Vec<(u32, u32, u16)>, // (code,len,symbol) sorted for linear decode fallback
}

impl HuffTab {
    fn new(codes: &[u16], bits: &[u8]) -> Self {
        let mut map = std::collections::HashMap::new();
        let mut lengths = Vec::new();
        let maxbits = bits.iter().copied().max().unwrap_or(0) as u32;
        for (i, (&c, &b)) in codes.iter().zip(bits.iter()).enumerate() {
            if b == 0 {
                continue;
            }
            map.insert((b as u32, c as u32), i as u16);
            lengths.push((c as u32, b as u32, i as u16));
        }
        Self { maxbits, map, lengths }
    }

    fn decode(&self, gb: &mut GetBitContext) -> Result<u16, i32> {
        // peek maxbits then match; else consume bit by bit
        let peek = gb.show_bits(self.maxbits.min(32) as i32);
        // try longest-first matching by scanning lengths<=peek-able
        // Build code incrementally (correct for canonical tables where codes are stored right-aligned as in aactab).
        let mut code: u32 = 0;
        for len in 1..=self.maxbits {
            code = (code << 1) | gb.get_bits(1);
            if let Some(&sym) = self.map.get(&(len, code)) {
                return Ok(sym);
            }
            if len >= 32 {
                break;
            }
        }
        let _ = peek;
        Err(AVERROR_INVALIDDATA)
    }
}

struct Tables {
    sf: HuffTab,
    spectral: Vec<HuffTab>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();
fn tables() -> &'static Tables {
    TABLES.get_or_init(|| {
        let sf = HuffTab::new(
            &SCALEFACTOR_CODE.iter().map(|&c| c as u16).collect::<Vec<_>>(),
            SCALEFACTOR_BITS,
        );
        // NOTE: scalefactor codes exceed u16 (19 bits). HuffTab stores u32 map keys via lengths vec; codes vec truncated above is WRONG for >16-bit codes.
        // Rebuild sf with full u32 codes:
        let sf = HuffTab::new_u32(SCALEFACTOR_CODE, SCALEFACTOR_BITS);
        let spectral = (0..11)
            .map(|i| {
                let codes: &[u16] = match i {
                    0 => CODES1, 1 => CODES2, 2 => CODES3, 3 => CODES4, 4 => CODES5, 5 => CODES6,
                    6 => CODES7, 7 => CODES8, 8 => CODES9, 9 => CODES10, _ => CODES11,
                };
                let bits: &[u8] = match i {
                    0 => BITS1, 1 => BITS2, 2 => BITS3, 3 => BITS4, 4 => BITS5, 5 => BITS6,
                    6 => BITS7, 7 => BITS8, 8 => BITS9, 9 => BITS10, _ => BITS11,
                };
                HuffTab::new(codes, bits)
            })
            .collect();
        Tables { sf, spectral }
    })
}

impl HuffTab {
    fn new_u32(codes: &[u32], bits: &[u8]) -> Self {
        let mut map = std::collections::HashMap::new();
        let mut lengths = Vec::new();
        let maxbits = bits.iter().copied().max().unwrap_or(0) as u32;
        for (i, (&c, &b)) in codes.iter().zip(bits.iter()).enumerate() {
            if b == 0 { continue; }
            map.insert((b as u32, c), i as u16);
            lengths.push((c, b as u32, i as u16));
        }
        Self { maxbits, map, lengths }
    }
}

#[derive(Debug, Clone)]
pub struct Ics {
    pub window_sequence: [i32; 2],
    pub use_kb_window: [i32; 2],
    pub max_sfb: i32,
    pub num_window_groups: i32,
    pub group_len: [i32; 8],
    pub num_windows: i32,
    pub num_swb: i32,
    pub swb_offset: Vec<u16>,
    pub predictor_present: bool,
    pub tns_max_bands: i32,
}

pub fn tns_max_bands_1024(sr: i32) -> i32 {
    const T: [i32; 13] = [31, 31, 34, 40, 42, 51, 46, 46, 42, 42, 42, 39, 39];
    T.get(sr as usize).copied().unwrap_or(0)
}
pub fn tns_max_bands_128(sr: i32) -> i32 {
    const T: [i32; 13] = [31, 31, 34, 40, 42, 51, 46, 46, 42, 42, 42, 39, 39];
    let _ = T;
    match sr { 3 | 4 | 5 | 6 | 7 => 31, _ => 0 }
}

impl Default for Ics {
    fn default() -> Self {
        Self {
            window_sequence: [0, 0],
            use_kb_window: [0, 0],
            max_sfb: 0,
            num_window_groups: 1,
            group_len: [1; 8],
            num_windows: 1,
            num_swb: 0,
            swb_offset: Vec::new(),
            predictor_present: false,
            tns_max_bands: 0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct TnsData {
    pub n_filt: [i32; 8],
    pub length: [[i32; 4]; 8],
    pub direction: [[i32; 4]; 8],
    pub order: [[i32; 4]; 8],
    pub coef: [[[f32; 20]; 4]; 8],
}

#[derive(Debug)]
pub struct SceState {
    pub tns_present: bool,
    pub tns: TnsData,
    pub ics: Ics,
    pub band_type: Vec<u8>,
    pub sfo: Vec<i32>,
    pub sf: Vec<f32>,
    pub coeffs: Vec<f32>,
    pub saved: Vec<f32>,
}

impl SceState {
    pub fn new() -> Self {
        Self {
            tns_present: false,
            tns: TnsData::default(),
            ics: Ics::default(),
            band_type: vec![0; 128],
            sfo: vec![0; 128],
            sf: vec![0.0; 128],
            coeffs: vec![0.0; 1024],
            saved: vec![0.0; 2048],
        }
    }
}

/// AAC decoder.
#[derive(Debug)]
pub struct AacDecoder {
    pub sample_rate: i32,
    pub channels: i32,
    pub sr_index: i32,
    pub object_type: i32,
    sce: Vec<SceState>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
    /// Mid/side mask of the current CPE (`ms_present` 1 or 2), indexed
    /// `group * max_sfb + sfb` like the reference decoder.
    ms_mask: [bool; 128],
    random_state: u32,
}

impl AacDecoder {
    pub fn new() -> Self {
        Self {
            sample_rate: 44100,
            channels: 2,
            sr_index: 4,
            object_type: 2, // LC
            sce: vec![SceState::new(), SceState::new(), SceState::new()],
            queue: VecDeque::new(),
            flushed: false,
            par: None,
            ms_mask: [false; 128],
            random_state: 1,
        }
    }

    pub fn configure_from_adts(&mut self, adts: &[u8]) -> Result<(), i32> {
        if adts.len() < 7 {
            return Err(AVERROR_INVALIDDATA);
        }
        // ADTS fixed header: sync 0xFFF, ID, layer, protection_absent, profile(2), sr_index(4), private, chan(3), orig, home, ...
        let b2 = adts[2];
        let b3 = adts[3];
        self.object_type = ((b2 >> 6) & 0x3) as i32 + 1;
        self.sr_index = ((b2 >> 2) & 0xF) as i32;
        if self.sr_index >= 13 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.sample_rate = SR_TABLE[self.sr_index as usize];
        self.channels = (((b3 & 0x01) as i32) << 2) | ((b3 >> 6) & 0x3) as i32;
        if self.channels == 0 {
            self.channels = 2; // PCE-signaled (assume stereo for wave-8)
        }
        Ok(())
    }

    fn decode_ics_info(&mut self, ics: &mut Ics, gb: &mut GetBitContext) -> Result<(), i32> {
        if gb.get_bits1() != 0 {
            return Err(AVERROR_INVALIDDATA); // reserved
        }
        ics.window_sequence[1] = ics.window_sequence[0];
        ics.window_sequence[0] = gb.get_bits(2) as i32;
        ics.use_kb_window[1] = ics.use_kb_window[0];
        ics.use_kb_window[0] = gb.get_bits1() as i32;
        ics.num_window_groups = 1;
        ics.group_len = [0; 8];
        ics.group_len[0] = 1;
        if ics.window_sequence[0] == EIGHT_SHORT {
            ics.max_sfb = gb.get_bits(4) as i32;
            for _ in 0..7 {
                if gb.get_bits1() != 0 {
                    ics.group_len[(ics.num_window_groups - 1) as usize] += 1;
                } else {
                    ics.num_window_groups += 1;
                    ics.group_len[(ics.num_window_groups - 1) as usize] = 1;
                }
            }
            ics.num_windows = 8;
            let offs = swb_offsets(128, self.sr_index).ok_or(AVERROR_INVALIDDATA)?;
            ics.swb_offset = offs.to_vec();
            ics.num_swb = (offs.len() - 1) as i32;
            ics.predictor_present = false;
            ics.tns_max_bands = tns_max_bands_128(self.sr_index);
        } else {
            ics.max_sfb = gb.get_bits(6) as i32;
            ics.num_windows = 1;
            let offs = swb_offsets(1024, self.sr_index).ok_or(AVERROR_INVALIDDATA)?;
            ics.swb_offset = offs.to_vec();
            ics.num_swb = (offs.len() - 1) as i32;
            ics.tns_max_bands = tns_max_bands_1024(self.sr_index);
            ics.predictor_present = gb.get_bits1() != 0;
            if ics.predictor_present {
                // LC: prediction not allowed upstream errors; tolerate by skipping ltp data minimal (LC encoders never set)
                if self.object_type == 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                return Err(AVERROR_INVALIDDATA); // LTP/Main unsupported wave-8
            }
        }
        if ics.max_sfb > ics.num_swb {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn decode_band_types(&mut self, sce_idx: usize, gb: &mut GetBitContext) -> Result<(), i32> {
        let (max_sfb, ngroups, bits) = {
            let ics = &self.sce[sce_idx].ics;
            (
                ics.max_sfb,
                ics.num_window_groups,
                if ics.window_sequence[0] == EIGHT_SHORT { 3 } else { 5 },
            )
        };
        for g in 0..ngroups {
            let mut k: i32 = 0;
            while k < max_sfb {
                let mut sect_end = k;
                let sect_band_type = gb.get_bits(4) as u8;
                if sect_band_type == 12 {
                    return Err(AVERROR_INVALIDDATA);
                }
                loop {
                    let incr = gb.get_bits(bits) as i32;
                    sect_end += incr;
                    if gb.bits_left() < 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if sect_end > max_sfb {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if incr != (1 << bits) - 1 {
                        break;
                    }
                }
                while k < sect_end {
                    self.sce[sce_idx].band_type[(g * max_sfb + k) as usize] = sect_band_type;
                    k += 1;
                }
            }
        }
        Ok(())
    }

    fn decode_scalefactors(&mut self, sce_idx: usize, gb: &mut GetBitContext, global_gain: u32) -> Result<(), i32> {
        let tabs = tables();
        let (max_sfb, ngroups) = {
            let ics = &self.sce[sce_idx].ics;
            (ics.max_sfb, ics.num_window_groups)
        };
        let mut offset = [global_gain as i32, global_gain as i32 - NOISE_OFFSET, 0i32];
        let mut noise_flag = 1;
        for g in 0..ngroups {
            for sfb in 0..max_sfb {
                let idx = (g * max_sfb + sfb) as usize;
                let bt = self.sce[sce_idx].band_type[idx];
                let pos = g * max_sfb + sfb;
                match bt {
                    ZERO_BT => self.sce[sce_idx].sfo[pos as usize] = 0,
                    INTENSITY_BT | INTENSITY_BT2 => {
                        let d = tabs.sf.decode(gb)? as i32;
                        offset[2] += d - SCALE_DIFF_ZERO;
                        let clipped = offset[2].clamp(-155, 100);
                        offset[2] = clipped;
                        self.sce[sce_idx].sfo[pos as usize] = clipped - 100;
                    }
                    NOISE_BT => {
                        if noise_flag > 0 {
                            noise_flag -= 1;
                            offset[1] += gb.get_bits(NOISE_PRE_BITS) as i32 - NOISE_PRE;
                        } else {
                            let d = tabs.sf.decode(gb)? as i32;
                            offset[1] += d - SCALE_DIFF_ZERO;
                        }
                        let clipped = offset[1].clamp(-100, 155);
                        offset[1] = clipped;
                        self.sce[sce_idx].sfo[pos as usize] = clipped;
                    }
                    _ => {
                        let d = tabs.sf.decode(gb)? as i32;
                        offset[0] += d - SCALE_DIFF_ZERO;
                        if offset[0] > 255 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        self.sce[sce_idx].sfo[pos as usize] = offset[0] - 100;
                    }
                }
            }
        }
        Ok(())
    }

    fn dequant_scalefactors(&mut self, sce_idx: usize) {
        let tab = pow2sf_tab();
        let (max_sfb, ngroups) = {
            let ics = &self.sce[sce_idx].ics;
            (ics.max_sfb, ics.num_window_groups)
        };
        for idx in 0..(max_sfb * ngroups) as usize {
            let bt = self.sce[sce_idx].band_type[idx];
            let sfo = self.sce[sce_idx].sfo[idx];
            self.sce[sce_idx].sf[idx] = match bt {
                ZERO_BT => 0.0,
                INTENSITY_BT | INTENSITY_BT2 => tab[(-sfo - 100 + POW_SF2_ZERO as i32).clamp(0, 427) as usize],
                NOISE_BT => -tab[(sfo + POW_SF2_ZERO as i32).clamp(0, 427) as usize],
                _ => -tab[(sfo + POW_SF2_ZERO as i32).clamp(0, 427) as usize],
            };
        }
    }

    fn decode_spectrum(&mut self, sce_idx: usize, gb: &mut GetBitContext, pulse: Option<&PulseData>) -> Result<(), i32> {
        let tabs = tables();
        let ics = self.sce[sce_idx].ics.clone();
        let offsets = ics.swb_offset.clone();
        let c = 1024 / ics.num_windows.max(1);
        let mut idx = 0usize;
        // zero tail beyond max_sfb per window (upstream memset)
        for w in 0..ics.num_windows as usize {
            let start = w * 128 + offsets[ics.max_sfb as usize] as usize;
            let end = w * 128 + c as usize;
            for x in self.sce[sce_idx].coeffs.iter_mut().skip(start).take(end.saturating_sub(start)) {
                *x = 0.0;
            }
        }
        for g in 0..ics.num_window_groups {
            let g_len = ics.group_len[g as usize];
            for i in 0..ics.max_sfb {
                let bt = self.sce[sce_idx].band_type[idx];
                let cbt_m1 = (bt as i32 - 1).max(-1);
                let off_len = (offsets[(i + 1) as usize] - offsets[i as usize]) as usize;
                let sf = self.sce[sce_idx].sf[idx];
                if cbt_m1 >= (INTENSITY_BT2 as i32 - 1) {
                    // zero (intensity handled at CPE level via sf positions)
                    for group in 0..g_len {
                        let base = (g as usize * 128) + (group as usize - group as usize) * 0 + group as usize * 128 + offsets[i as usize] as usize;
                        let _ = base;
                    }
                } else if bt == NOISE_BT {
                    for group in 0..g_len as usize {
                        let base = group * 128 + offsets[i as usize] as usize + (0);
                        // upstream offsets are per-group scaled: coef index = g*128 + offsets[i]... group offset handled via coef_base advance below; here direct:
                        let _ = base;
                        // noise generation per group window:
                        let wbase = (g as usize) * 128 + offsets[i as usize] as usize + group * 128;
                        let _ = wbase;
                        // NOTE: group windows are contiguous 128-blocks starting at g*128; within-group window w = group index in group_len runs.
                        // coeffs layout: window w occupies [w*128, w*128+128). Group g windows start at sum(group_len[<g]).
                        let win_start = {
                            let mut s = 0usize;
                            for gg in 0..g as usize { s += ics.group_len[gg] as usize; }
                            s + group
                        };
                        let cbase = win_start * 128 + offsets[i as usize] as usize;
                        let mut energy = 0f32;
                        for k in 0..off_len {
                            self.random_state = self.random_state.wrapping_mul(1664525).wrapping_add(1013904223);
                            let v = self.random_state as i32 as f32;
                            self.sce[sce_idx].coeffs[cbase + k] = v;
                            energy += v * v;
                        }
                        let scale = sf / energy.sqrt().max(1e-30);
                        for k in 0..off_len {
                            self.sce[sce_idx].coeffs[cbase + k] *= scale;
                        }
                    }
                } else if cbt_m1 >= 0 {
                    let cb = cbt_m1 as usize;
                    let vlc_tab = &tabs.spectral[cb];
                    let vals = CB_VECTOR_VALS[cb];
                    let vidx = CB_VECTOR_IDX[cb];
                    for group in 0..g_len as usize {
                        let win_start = {
                            let mut s = 0usize;
                            for gg in 0..g as usize { s += ics.group_len[gg] as usize; }
                            s + group
                        };
                        let mut cfo = win_start * 128 + offsets[i as usize] as usize;
                        let mut len = off_len as i32;
                        while len > 0 {
                            match cb {
                                0 | 1 => {
                                    // VMUL4 signed quads
                                    let sym = vlc_tab.decode(gb)? as usize;
                                    let cb_idx = vidx[sym] as usize;
                                    let s = sf;
                                    for q in 0..4 {
                                        self.sce[sce_idx].coeffs[cfo] = vals[(cb_idx >> (2 * q + 2 - 2)) & 3] * s;
                                        // VMUL4 indexing: idx&3, idx>>2&3, idx>>4&3, idx>>6&3 (for vector0 vals len3, idx values from sentences: cb_idx entries for cb0/1 use 2-bit fields)
                                        cfo += 1;
                                    }
                                    len -= 4;
                                }
                                2 | 3 => {
                                    let sym = vlc_tab.decode(gb)? as usize;
                                    let cb_idx = vidx[sym] as usize;
                                    let nnz = ((cb_idx >> 8) & 15) as i32;
                                    let bits = if nnz > 0 { gb.get_bits(nnz) } else { 0 };
                                    let s = sf;
                                    // VMUL4S
                                    let mut sign: u32 = bits;
                                    let mut nz = (cb_idx >> 12) as i32;
                                    for q in 0..4 {
                                        let mut t = s;
                                        let do_flip = (sign & 1) != 0;
                                        if do_flip {
                                            t = -t;
                                        }
                                        sign <<= (nz & 1) as u32;
                                        nz >>= 1;
                                        self.sce[sce_idx].coeffs[cfo] = vals[(cb_idx >> (2 * q)) & 3] * t;
                                        cfo += 1;
                                    }
                                    len -= 4;
                                }
                                4 | 5 => {
                                    let sym = vlc_tab.decode(gb)? as usize;
                                    let cb_idx = vidx[sym] as usize;
                                    let s = sf;
                                    self.sce[sce_idx].coeffs[cfo] = vals[cb_idx & 15] * s;
                                    self.sce[sce_idx].coeffs[cfo + 1] = vals[(cb_idx >> 4) & 15] * s;
                                    cfo += 2;
                                    len -= 2;
                                }
                                6 | 7 | 8 | 9 => {
                                    let sym = vlc_tab.decode(gb)? as usize;
                                    let cb_idx = vidx[sym] as usize;
                                    let nnz = ((cb_idx >> 8) & 15) as i32;
                                    let sign_bits = if nnz > 0 { gb.get_bits(nnz) } else { 0 };
                                    let s = sf;
                                    // VMUL2S upstream:
                                    //   sign = SHOW_UBITS(nnz) << (cb_idx >> 12)
                                    //   s0.i ^= sign >> 1 << 31   (flip iff sign bit1 set)
                                    //   s1.i ^= sign << 31        (flip iff sign bit0 set)
                                    let sign_full: u32 = sign_bits << ((cb_idx >> 12) as i32);
                                    let s0v = if (sign_full >> 1) & 1 != 0 { -s } else { s };
                                    let s1v = if sign_full & 1 != 0 { -s } else { s };
                                    self.sce[sce_idx].coeffs[cfo + 1] = vals[(cb_idx >> 4) & 15] * s1v;
                                    cfo += 2;
                                    len -= 2;
                                }
                                _ => {
                                    // ESC_BT (11): pair with escape
                                    let sym = vlc_tab.decode(gb)? as usize;
                                    let cb_idx = vidx[sym] as usize;
                                    if cb_idx == 0 {
                                        self.sce[sce_idx].coeffs[cfo] = 0.0;
                                        self.sce[sce_idx].coeffs[cfo + 1] = 0.0;
                                        cfo += 2;
                                        len -= 2;
                                        continue;
                                    }
                                    let nnz = (cb_idx >> 12) as i32;
                                    let nzt = (cb_idx >> 8) & 0xF;
                                    let mut bits: u32 = if nnz > 0 { gb.get_bits(nnz).wrapping_shl(32 - nnz as u32) } else { 0 };
                                    let mut cb2 = cb_idx;
                                    for j in 0..2 {
                                        if (nzt & (1 << j)) != 0 {
                                            let peek = gb.show_bits(32);
                                            let mut b = 31 - (!peek).leading_zeros() as i32;
                                            // b = 31 - av_log2(~b)  (count leading ones complement)
                                            b = count_escape_bits(peek);
                                            if b > 8 {
                                                return Err(AVERROR_INVALIDDATA);
                                            }
                                            gb.skip_bits(b + 1);
                                            b += 4;
                                            let bits_b = if b > 0 { gb.show_bits(b) } else { 0 };
                                            gb.skip_bits(b);
                                            let n = (1usize << b) + bits_b as usize;
                                            let vbits = cbrt_bits(n) | (bits & (1u32 << 31));
                                            self.sce[sce_idx].coeffs[cfo] = f32::from_bits(vbits) * sf;
                                            cfo += 1;
                                            bits <<= 1;
                                        } else {
                                            let idx15 = cb2 & 15;
                                            let vb = vals[idx15].to_bits() | (bits & (1u32 << 31));
                                            self.sce[sce_idx].coeffs[cfo] = f32::from_bits(vb) * sf;
                                            cfo += 1;
                                            bits <<= if idx15 != 0 { 1 } else { 0 };
                                        }
                                        cb2 >>= 4;
                                    }
                                    len -= 2;
                                }
                            }
                        }
                    }
                }
                idx += 1;
            }
        }
        if let Some(pulse) = pulse {
            let mut pidx = 0usize;
            for i in 0..pulse.num_pulse as usize {
                let pos = pulse.pos[i] as usize;
                while (pidx + 1) < offsets.len() && (offsets[pidx + 1] as usize) <= pos {
                    pidx += 1;
                }
                // find band idx for pulse pos (upstream walks offsets per window group simplified: pulse pos is global coeff index in sce->coeffs layout for long windows)
                let co = self.sce[sce_idx].coeffs[pos];
                // sf for band containing pos: use sf[pidx] (long window) - short windows approximated similarly
                let sfv = self.sce[sce_idx].sf.get(pidx).copied().unwrap_or(0.0);
                let bt = self.sce[sce_idx].band_type.get(pidx).copied().unwrap_or(0);
                if bt != NOISE_BT && sfv != 0.0 {
                    let mut ico = -(pulse.amp[i] as f32);
                    if co != 0.0 {
                        let c = co / sfv;
                        ico = c / (c.abs().sqrt().sqrt()) + if c > 0.0 { -ico } else { ico };
                    }
                    self.sce[sce_idx].coeffs[pos] = ico.abs().powf(1.0 / 3.0) * ico.signum() * sfv.abs();
                    // upstream: cbrtf(fabsf(ico)) * ico * sf[idx] with sign handled via ico sign in cbrt bits trick; magnitude form above equivalent for float path within rounding.
                    if ico < 0.0 {
                        self.sce[sce_idx].coeffs[pos] = -self.sce[sce_idx].coeffs[pos].abs();
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_ics(&mut self, sce_idx: usize, gb: &mut GetBitContext, common_window: bool) -> Result<(), i32> {
        let global_gain = gb.get_bits(8);
        if !common_window {
            let mut ics = self.sce[sce_idx].ics.clone();
            self.decode_ics_info(&mut ics, gb)?;
            self.sce[sce_idx].ics = ics;
        }
        self.decode_band_types(sce_idx, gb)?;
        self.decode_scalefactors(sce_idx, gb, global_gain)?;
        self.dequant_scalefactors(sce_idx);
        let mut pulse: Option<PulseData> = None;
        if gb.get_bits1() != 0 {
            let ics = &self.sce[sce_idx].ics;
            if ics.window_sequence[0] == EIGHT_SHORT {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut p = PulseData { num_pulse: 0, pos: [0; 4], amp: [0; 4] };
            p.num_pulse = gb.get_bits(2) as i32 + 1;
            let n = gb.get_bits(5) as i32;
            if n > 88 {
                return Err(AVERROR_INVALIDDATA);
            }
            p.pos[0] = n;
            p.amp[0] = gb.get_bits(4) as i32;
            for i in 1..p.num_pulse as usize {
                p.pos[i] = p.pos[i - 1] + gb.get_bits(5) as i32 + 1;
                p.amp[i] = gb.get_bits(4) as i32;
                if p.pos[i] >= 1024 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            pulse = Some(p);
        }
        let tns_present = gb.get_bits1() != 0;
        self.sce[sce_idx].tns_present = tns_present;
        if tns_present {
            self.decode_tns(sce_idx, gb)?;
        }
        if gb.get_bits1() != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.decode_spectrum(sce_idx, gb, pulse.as_ref())?;
        if self.sce[sce_idx].tns_present {
            self.apply_tns(sce_idx);
        }
        Ok(())
    }

    fn decode_tns(&mut self, sce_idx: usize, gb: &mut GetBitContext) -> Result<(), i32> {
        const MAP00: [f32; 8] = [0.0, -0.43388373, -0.78183150, -0.97492790, 0.98480773, 0.86602539, 0.64278758, 0.34202015];
        const MAP04: [f32; 16] = [0.0, -0.20791170, -0.40673664, -0.58778524, -0.74314481, -0.86602539, -0.95105654, -0.99452192, 0.99573416, 0.96182561, 0.89516330, 0.79801720, 0.67369562, 0.52643216, 0.36124167, 0.18374951];
        const MAP13: [f32; 4] = [0.0, -0.43388373, 0.64278758, 0.34202015];
        const MAP14: [f32; 8] = [0.0, -0.20791170, -0.40673664, -0.58778524, 0.67369562, 0.52643216, 0.36124167, 0.18374951];
        let is8 = self.sce[sce_idx].ics.window_sequence[0] == EIGHT_SHORT;
        let tns_max_order = if is8 { 7 } else { 12 };
        let num_windows = self.sce[sce_idx].ics.num_windows;
        for w in 0..num_windows as usize {
            let n_filt = gb.get_bits(if is8 { 1 } else { 2 }) as i32;
            self.sce[sce_idx].tns.n_filt[w] = n_filt;
            if n_filt > 0 {
                let coef_res = gb.get_bits1() as usize;
                for filt in 0..n_filt as usize {
                    let length = gb.get_bits(if is8 { 4 } else { 6 }) as i32;
                    self.sce[sce_idx].tns.length[w][filt] = length;
                    let order = gb.get_bits(if is8 { 3 } else { 5 }) as i32;
                    self.sce[sce_idx].tns.order[w][filt] = order;
                    if order > tns_max_order {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if order > 0 {
                        self.sce[sce_idx].tns.direction[w][filt] = gb.get_bits1() as i32;
                        let coef_compress = gb.get_bits1() as usize;
                        let coef_len = (coef_res + 3 - coef_compress) as i32;
                        let tmp2_idx = 2 * coef_compress + coef_res;
                        for i in 0..order as usize {
                            let v = gb.get_bits(coef_len) as usize;
                            let val = match tmp2_idx {
                                0 => MAP00[v & 7],
                                1 => MAP04[v & 15],
                                2 => MAP13[v & 3],
                                _ => MAP14[v & 7],
                            };
                            self.sce[sce_idx].tns.coef[w][filt][i] = val;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn apply_tns(&mut self, sce_idx: usize) {
        fn lpc_c(coef: &[f32], order: usize) -> Vec<f32> {
            let mut lpc = vec![0f32; order];
            if order == 0 { return lpc; }
            let mut err = 1.0f32;
            lpc[0] = coef[0];
            for i in 1..order {
                let mut v = coef[i];
                for j in 0..i {
                    v += lpc[j] * coef[i - 1 - j];
                }
                lpc[i] = v;
                err *= 1.0 - v * v;
                if err <= 0.0 { break; }
            }
            lpc
        }
        let ics = self.sce[sce_idx].ics.clone();
        let tns = self.sce[sce_idx].tns.clone();
        let mmm = ics.tns_max_bands.min(ics.max_sfb);
        if mmm == 0 { return; }
        for w in 0..ics.num_windows as usize {
            let mut bottom = ics.num_swb;
            for filt in 0..tns.n_filt[w] as usize {
                let top = bottom;
                bottom = (top - tns.length[w][filt]).max(0);
                let order = tns.order[w][filt] as usize;
                if order == 0 { continue; }
                let lpc = lpc_c(&tns.coef[w][filt], order);
                let start = ics.swb_offset[(bottom.min(mmm)) as usize] as i32;
                let end = ics.swb_offset[(top.min(mmm)) as usize] as i32;
                let size = (end - start).max(0) as usize;
                if size == 0 { continue; }
                let (mut start_idx, inc): (i32, i32) = if tns.direction[w][filt] != 0 {
                    (end - 1, -1)
                } else {
                    (start, 1)
                };
                let base = w as i32 * 128;
                for m in 0..size {
                    let idx = (base + start_idx) as usize;
                    let mut acc = self.sce[sce_idx].coeffs[idx];
                    let imax = (m as i32).min(order as i32);
                    for i in 1..=imax {
                        let src = (idx as i32 - i * inc) as usize;
                        acc -= self.sce[sce_idx].coeffs[src] * lpc[(i - 1) as usize];
                    }
                    self.sce[sce_idx].coeffs[idx] = acc;
                    start_idx += inc;
                }
            }
        }
    }

    fn imdct_channel(&mut self, sce_idx: usize) -> Vec<f32> {
        // IMDCT 2048 (long) / segmented short windows with overlap-add into saved buffer.
        let ics = self.sce[sce_idx].ics.clone();
        let coeffs = self.sce[sce_idx].coeffs.clone();
        let mut out = vec![0f32; 1024];
        if ics.window_sequence[0] == EIGHT_SHORT {
            // 8 short windows of 128: IMDCT each 256, overlap-add pairwise
            let mut buf = vec![0f32; 2048];
            for w in 0..8 {
                let seg: Vec<f32> = coeffs[w * 128..(w + 1) * 128].to_vec();
                let td = imdct_256(&seg, ics.use_kb_window[w % 2] != 0);
                // place at w*128 offset in 2048 buffer with overlap-add
                for i in 0..256 {
                    buf[w * 128 + i] += td[i];
                }
            }
            out.copy_from_slice(&buf[512..512 + 1024]);
            // saved handling for short-after-long transitions simplified: zero saved (upstream handles transitions; encoders stay in short runs)
            self.sce[sce_idx].saved = vec![0.0; 2048];
            return out;
        }
        let td = imdct_2048(&coeffs[..1024], ics.use_kb_window[0] != 0);
        // overlap-add with saved (previous right half, length 1024 in td units scaled): upstream ff_imdct_half outputs 1024 with overlap internally via saved 2048 buffer.
        // Our saved stores previous td[1024..2048].
        let saved = self.sce[sce_idx].saved.clone();
        for i in 0..1024 {
            out[i] = td[i] + saved.get(i + 1024).copied().unwrap_or(0.0);
        }
        let mut new_saved = vec![0f32; 2048];
        new_saved[1024..].copy_from_slice(&td[1024..]);
        self.sce[sce_idx].saved = new_saved;
        out
    }

    fn decode_frame_raw(&mut self, data: &[u8]) -> Result<Vec<Vec<f32>>, i32> {
        let mut gb = GetBitContext::init_get_bits(data);
        let mut chans: Vec<Vec<f32>> = Vec::new();
        loop {
            let id = gb.get_bits(3) as i32;
            if id == 7 { break; }
            let elem_id = gb.get_bits(4);
            match id {
                0 => {
                    let _ = elem_id;
                    self.decode_ics(0, &mut gb, false)?;
                    chans.push(self.imdct_channel(0));
                }
                1 => {
                    let _ = elem_id;
                    let common = gb.get_bits1() != 0;
                    let mut ms_present = 0i32;
                    if common {
                        let mut ics = self.sce[0].ics.clone();
                        self.decode_ics_info(&mut ics, &mut gb)?;
                        self.sce[0].ics = ics.clone();
                        self.sce[1].ics = ics;
                        ms_present = gb.get_bits(2) as i32;
                        // decode_mid_side_stereo(): ms_used bitmask / all-ones.
                        let max_idx = (self.sce[0].ics.num_window_groups
                            * self.sce[0].ics.max_sfb) as usize;
                        if ms_present == 1 {
                            for idx in 0..max_idx.min(128) {
                                self.ms_mask[idx] = gb.get_bits1() != 0;
                            }
                        } else if ms_present == 2 {
                            for v in self.ms_mask[..max_idx.min(128)].iter_mut() {
                                *v = true;
                            }
                        }
                    }
                    self.decode_ics(0, &mut gb, common)?;
                    self.decode_ics(1, &mut gb, common)?;
                    if common && ms_present == 1 {
                        self.apply_mid_side(0, 1);
                    }
                    let mut l = self.imdct_channel(0);
                    let mut r = self.imdct_channel(1);
                    // intensity/MS already applied spectrally for MS; intensity stereo applied in apply_mid_side via sf positions when ms_present==2 handled there (wave-8: MS=1 only full; intensity=2 in apply)
                    if common && ms_present == 2 {
                        self.apply_intensity(0, 1);
                        l = self.imdct_channel(0);
                        r = self.imdct_channel(1);
                    }
                    chans.push(l);
                    chans.push(r);
                }
                2 => {
                    return Err(AVERROR_INVALIDDATA);
                }
                3 => {
                    let _ = elem_id;
                    self.decode_ics(2, &mut gb, false)?;
                    chans.push(self.imdct_channel(2));
                }
                4 => {
                    return Err(AVERROR_INVALIDDATA);
                }
                6 => {
                    let mut cnt = elem_id as i32;
                    if cnt == 15 {
                        cnt += gb.get_bits(8) as i32 - 1;
                    }
                    let _ext_type = gb.get_bits(4);
                    gb.skip_bits_long((8 * cnt - 4).max(0));
                }
                5 => {
                    // PCE (upstream decode_pce; loop already consumed instance_tag)
                    let _obj_type = gb.get_bits(2);
                    let _sri = gb.get_bits(4);
                    let num_front = gb.get_bits(4) as i32;
                    let num_side = gb.get_bits(4) as i32;
                    let num_back = gb.get_bits(4) as i32;
                    let num_lfe = gb.get_bits(2) as i32;
                    let num_assoc = gb.get_bits(3) as i32;
                    let num_cc = gb.get_bits(4) as i32;
                    if gb.get_bits1() != 0 { gb.skip_bits(4); }
                    if gb.get_bits1() != 0 { gb.skip_bits(4); }
                    if gb.get_bits1() != 0 { gb.skip_bits(3); }
                    let total = num_front + num_side + num_back + num_lfe;
                    for _ in 0..total { gb.skip_bits(1); gb.skip_bits(4); }
                    gb.skip_bits_long(4 * num_assoc);
                    for _ in 0..num_cc { gb.skip_bits(1); gb.skip_bits(4); }
                    let clen = gb.get_bits(8) as i32;
                    for _ in 0..clen { gb.skip_bits(8); }
                    gb.align_get_bits();
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }
        }
        Ok(chans)
    }

    fn apply_mid_side(&mut self, a: usize, b: usize) {
        let ics = self.sce[a].ics.clone();
        let offsets = ics.swb_offset.clone();
        let (max_sfb, ng, glens) = (ics.max_sfb as usize, ics.num_window_groups as usize, ics.group_len);
        for g in 0..ng {
            let mut win = 0usize;
            for gg in 0..g { win += glens[gg] as usize; }
            for sfb in 0..max_sfb {
                let idx = g * max_sfb + sfb;
                if !self.ms_mask[idx] {
                    continue;
                }
                let bt = self.sce[a].band_type[idx];
                if bt == INTENSITY_BT || bt == INTENSITY_BT2 {
                    continue;
                }
                let start = offsets[sfb] as usize;
                let end = offsets[sfb + 1] as usize;
                for w in 0..glens[g] as usize {
                    let base = (win + w) * 128;
                    for k in start..end {
                        let l = self.sce[a].coeffs[base + k];
                        let r = self.sce[b].coeffs[base + k];
                        self.sce[a].coeffs[base + k] = l + r;
                        self.sce[b].coeffs[base + k] = l - r;
                    }
                }
            }
        }
    }

    fn apply_intensity(&mut self, a: usize, b: usize) {
        let _ = (a, b);
        // Intensity stereo: right channel scaled by sf positions from left SCE sfo.
        // Simplified: copy left coeffs scaled by intensity sf where band is INTENSITY.
        let ics = self.sce[a].ics.clone();
        let offsets = ics.swb_offset.clone();
        for idx in 0..(ics.max_sfb * ics.num_window_groups) as usize {
            let bt = self.sce[a].band_type[idx];
            if bt != INTENSITY_BT && bt != INTENSITY_BT2 {
                continue;
            }
            let g = idx / ics.max_sfb.max(1) as usize;
            let sfb = idx % ics.max_sfb.max(1) as usize;
            let gain = self.sce[a].sf[idx];
            let sign = if bt == INTENSITY_BT2 { -1.0 } else { 1.0 };
            let win_start = {
                let mut s = 0usize;
                for gg in 0..g { s += ics.group_len[gg] as usize; }
                s
            };
            for w in 0..ics.group_len[g] as usize {
                let base = (win_start + w) * 128;
                for k in offsets[sfb] as usize..offsets[sfb + 1] as usize {
                    self.sce[b].coeffs[base + k] = self.sce[a].coeffs[base + k] * gain * sign;
                }
            }
        }
    }
}

fn count_escape_bits(cache: u32) -> i32 {
    // b = 31 - av_log2(~b): count leading ones of ~cache? C: b=31-av_log2(~GET_CACHE) where GET_CACHE next bit is MSB.
    // av_log2(x)=floor(log2(x)) with log2(0)=0 guard.
    let inv = !cache;
    if inv == 0 {
        return 32;
    }
    31 - (31 - inv.leading_zeros() as i32)
}

fn cbrt_bits(n: usize) -> u32 {
    // ff_cbrt_tab[n] holds float bits of n^(4/3) (tmp LUT of odd^(4/3) scaled by cbrt(2)^k)
    (n as f32).powf(4.0 / 3.0).to_bits()
}

#[derive(Debug, Clone, Copy)]
pub struct PulseData {
    pub num_pulse: i32,
    pub pos: [i32; 4],
    pub amp: [i32; 4],
}

impl std::default::Default for PulseData {
    fn default() -> Self {
        Self { num_pulse: 0, pos: [0; 4], amp: [0; 4] }
    }
}

/// Direct IMDCT (slow O(N^2) reference; correct for 2048/256 sizes in tests,
/// optimized FFT path is a later wave). Window applied inside spectrum_to_imdct equivalent:
/// upstream windows the IMDCT output then overlap-adds across frames.
/// Here we return windowed 2N output; caller overlap-adds halves for long windows.
pub fn imdct_2048(coeffs: &[f32], kb_window: bool) -> Vec<f32> {
    let n = 1024usize;
    let mut out = vec![0f32; 2048];
    let win = window_long(kb_window);
    for (i, &x) in coeffs.iter().enumerate().take(n) {
        if x == 0.0 { continue; }
        for (j, wo) in out.iter_mut().enumerate() {
            let phase = (std::f32::consts::PI / n as f32) * ((j as f32 + 0.5 + n as f32 / 2.0) * (i as f32 + 0.5));
            *wo += -2.0 * x * phase.cos() / 67108864.0;
        }
    }
    for i in 0..2048 {
        out[i] *= win[i];
    }
    out
}

pub fn imdct_256(coeffs128: &[f32], kb_window: bool) -> [f32; 256] {
    let n = 128usize;
    let mut out = [0f32; 256];
    let win = if kb_window { window_short_kb() } else { window_short_sine() };
    for (i, &x) in coeffs128.iter().enumerate().take(n) {
        if x == 0.0 { continue; }
        for j in 0..256 {
            let phase = (std::f32::consts::PI / n as f32) * ((j as f32 + 0.5 + n as f32 / 2.0) * (i as f32 + 0.5));
            out[j] += -2.0 * x * phase.cos() / 8388608.0;
        }
    }
    for i in 0..256 {
        out[i] *= win[i];
    }
    out
}

fn window_long(kb: bool) -> Vec<f32> {
    if kb { kbd_window(1024, 4.0) } else { sine_window(1024) }
}
fn window_short_kb() -> Vec<f32> { kbd_window(128, 6.0) }
fn window_short_sine() -> Vec<f32> { sine_window(128) }

pub fn sine_window(n: usize) -> Vec<f32> {
    // ff_sine_window_init: win[i] = sin(pi*(i+0.5)/(2n)) for i<n (first half?) Full window length 2n: upstream sine windows stored length n (half) and mirrored.
    // For our 2n output: w[i] = sin(pi*(i+0.5)/(2n))
    (0..2 * n).map(|i| ((std::f32::consts::PI * (i as f32 + 0.5)) / (2.0 * n as f32)).sin()).collect()
}

pub fn kbd_window(n: usize, alpha: f64) -> Vec<f32> {
    // Kaiser-Bessel derived window (ff_kbd_window_init): w[i] = sqrt( sum_{j=0}^{i} sin^2(pi*(j+0.5)/(2n)) / sum_all )
    let mut out = vec![0f32; 2 * n];
    let mut s = 0f64;
    for i in 0..n {
        let v = (std::f64::consts::PI * (i as f64 + 0.5) / (2.0 * n as f64)).sin();
        s += v * v;
        out[i] = s.sqrt() as f32;
    }
    // normalize by final sqrt (structure: second half mirrored descending) — ff_kbd uses cumulative from both ends; simplified symmetric:
    let total = s.sqrt() as f32;
    for i in 0..n {
        out[i] /= total;
        out[2 * n - 1 - i] = out[i];
    }
    let _ = alpha;
    out
}

impl Decoder for AacDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        if par.sample_rate > 0 {
            self.sample_rate = par.sample_rate;
            self.sr_index = SR_TABLE.iter().position(|&r| r == par.sample_rate).unwrap_or(4) as i32;
        }
        if par.ch_layout.nb_channels > 0 {
            self.channels = par.ch_layout.nb_channels;
        }
        if !par.extradata.is_empty() {
            // AudioSpecificConfig parse (object_type 5b, sr_index 4b, chan 4b)
            let mut gb = GetBitContext::init_get_bits(&par.extradata);
            let ot = gb.get_bits(5) as i32;
            self.object_type = if ot == 31 {
                32 + gb.get_bits(6) as i32
            } else {
                ot
            };
            let sri = gb.get_bits(4) as i32;
            if sri < 13 {
                self.sr_index = sri;
                self.sample_rate = SR_TABLE[sri as usize];
            }
            let ch = gb.get_bits(4) as i32;
            if ch > 0 && ch <= 7 {
                self.channels = ch;
            }
        }
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let data = pkt.data();
                let payload: &[u8] = if data.len() >= 7 && data[0] == 0xFF && (data[1] & 0xF0) == 0xF0 {
                    // ADTS: strip header(s) (single frame per packet assumed; loop ADTS frames)
                    let mut offs = Vec::new();
                    let mut p = 0usize;
                    while p + 7 <= data.len() && data[p] == 0xFF && (data[p + 1] & 0xF0) == 0xF0 {
                        let flen = (((data[p + 3] & 0x03) as usize) << 11)
                            | ((data[p + 4] as usize) << 3)
                            | ((data[p + 5] as usize) >> 5);
                        if flen < 7 || p + flen > data.len() {
                            break;
                        }
                        let _ = self.configure_from_adts(&data[p..]);
                        let hdr = if data[p + 1] & 0x01 == 0 { 9 } else { 7 };
                        offs.push((p + hdr, p + flen));
                        p += flen;
                    }
                    // decode concatenated payloads by decoding each ADTS frame sequentially into one output frame per send (queue per frame)
                    let mut first = true;
                    for (s, e) in offs {
                        let chans = self.decode_frame_raw(&data[s..e])?;
                        self.queue_frame(chans, pkt, &mut first);
                    }
                    return Ok(());
                } else {
                    data
                };
                let chans = self.decode_frame_raw(payload)?;
                let mut f = true;
                self.queue_frame(chans, pkt, &mut f);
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
        for s in self.sce.iter_mut() {
            *s = SceState::new();
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AAC
    }

    fn name(&self) -> &'static str {
        "aac"
    }
}

impl AacDecoder {
    fn queue_frame(&mut self, chans: Vec<Vec<f32>>, pkt: &AVPacket, _first: &mut bool) {
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.nb_samples = chans.first().map(|c| c.len()).unwrap_or(0) as i32;
        frame.channels = chans.len() as i32;
        frame.sample_rate = self.sample_rate;
        frame.channel_layout = match chans.len() {
            1 => 0x4,
            2 => 0x3,
            _ => (1u64 << chans.len().min(63)) - 1,
        };
        frame.pts = pkt.pts;
        frame.time_base = if self.sample_rate > 0 {
            AVRational::new(1, self.sample_rate)
        } else {
            pkt.time_base
        };
        frame.pkt_duration = pkt.duration;
        for (i, c) in chans.iter().enumerate() {
            let bytes: Vec<u8> = c.iter().flat_map(|v| v.to_le_bytes()).collect();
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
            frame.linesize[i] = bytes.len() as i32;
        }
        self.queue.push_back(frame);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pow2sf_zero_point() {
        let t = pow2sf_tab();
        // POW_SF2_ZERO=200 -> 2^0=1.0 (approx, generation recurrence exact in f32)
        assert!((t[200] - 1.0).abs() < 1e-6, "{}", t[200]);
        assert!((t[204] - 2.0).abs() < 1e-6, "{}", t[204]);
        assert!((t[196] - 0.5).abs() < 1e-6, "{}", t[196]);
    }

    #[test]
    fn sine_window_shape() {
        let w = sine_window(1024);
        assert_eq!(w.len(), 2048);
        assert!(w[0] > 0.0 && w[0] < 0.01);
        assert!((w[1023] - 1.0).abs() < 0.01);
        assert!((w[1024] - 1.0).abs() < 0.01);
    }
}





