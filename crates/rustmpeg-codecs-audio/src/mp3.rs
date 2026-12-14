//! MPEG Audio Layer I/II/III decoder — port of
//! `libavcodec/mpegaudiodec_template.c` (float build, `mpegaudiodec_float.c`)
//! with tables from `mpegaudiodec_common.c` / `mpegaudiodata.c` /
//! `mpegaudiotabs.h` (see `mp3_tables.rs`), IMDCT/synth from
//! `mpegaudiodsp_template.c` + `dct32_template.c`.
//!
//! The bit reservoir follows upstream's buffer model simplified to a
//! combined-buffer formulation: granule data starts
//! `main_data_begin` bytes before the end of the carried reservoir.

use crate::mp3_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::*;
use std::collections::VecDeque;
use std::sync::OnceLock;

pub const SBLIMIT: usize = 32;
const HEADER_SIZE: usize = 4;
const BACKSTEP_SIZE: usize = 512;
const MDCT_BUF_SIZE: usize = 40;
const IMDCT_SCALAR: f64 = 1.759;

// mode values
const MPA_STEREO: i32 = 0;
const MPA_JSTEREO: i32 = 1;
const MPA_MONO: i32 = 3;
const MODE_EXT_MS_STEREO: i32 = 2;
const MODE_EXT_I_STEREO: i32 = 1;

#[derive(Debug, Clone, Copy, Default)]
pub struct MpaHeader {
    pub layer: i32,
    pub lsf: i32,
    pub sample_rate_index: i32,
    pub error_protection: i32,
    pub sample_rate: i32,
    pub bitrate_index: i32,
    pub padding: i32,
    pub private_bit: i32,
    pub mode: i32,
    pub mode_ext: i32,
    pub copyright: i32,
    pub original: i32,
    pub emphasis: i32,
    pub nb_channels: i32,
    pub bit_rate: i32,
    pub frame_size: i32,
}

fn check_header(header: u32) -> bool {
    if header & 0xFFE0_0000 != 0xFFE0_0000 {
        return false;
    }
    if header & (3 << 19) == 1 << 19 {
        return false;
    }
    if header & (3 << 17) == 0 {
        return false;
    }
    if header & (0xF << 12) == 0xF << 12 {
        return false;
    }
    if header & (3 << 10) == 3 << 10 {
        return false;
    }
    true
}

pub fn decode_header(hdr: &mut MpaHeader, header: u32) -> Result<(), i32> {
    if !check_header(header) {
        return Err(AVERROR_INVALIDDATA);
    }
    *hdr = MpaHeader::default();
    let (lsf, mpeg25) = if header & (1 << 20) != 0 {
        (if header & (1 << 19) != 0 { 0 } else { 1 }, 0)
    } else {
        (1, 1)
    };
    hdr.lsf = lsf;
    hdr.layer = 4 - ((header >> 17) & 3) as i32;
    let mut sri = ((header >> 10) & 3) as i32;
    if sri >= 3 {
        sri = 0;
    }
    let sample_rate = FREQ_TAB[sri as usize] >> (lsf + mpeg25);
    hdr.sample_rate_index = sri + 3 * (lsf + mpeg25);
    hdr.error_protection = (((header >> 16) & 1) ^ 1) as i32;
    hdr.sample_rate = sample_rate;
    let bitrate_index = ((header >> 12) & 0xF) as i32;
    hdr.bitrate_index = bitrate_index;
    hdr.padding = ((header >> 9) & 1) as i32;
    hdr.private_bit = ((header >> 8) & 1) as i32;
    hdr.mode = ((header >> 6) & 3) as i32;
    hdr.mode_ext = ((header >> 4) & 3) as i32;
    hdr.copyright = ((header >> 3) & 1) as i32;
    hdr.original = ((header >> 2) & 1) as i32;
    hdr.emphasis = (header & 3) as i32;
    hdr.nb_channels = if hdr.mode == MPA_MONO { 1 } else { 2 };
    if bitrate_index != 0 {
        let mut frame_size = BITRATE_TAB[lsf as usize][(hdr.layer - 1) as usize][bitrate_index as usize] as i32;
        hdr.bit_rate = frame_size * 1000;
        match hdr.layer {
            1 => {
                frame_size = (frame_size * 12000) / sample_rate;
                frame_size = (frame_size + hdr.padding) * 4;
            }
            2 => {
                frame_size = (frame_size * 144000) / sample_rate;
                frame_size += hdr.padding;
            }
            _ => {
                frame_size = (frame_size * 144000) / (sample_rate << lsf);
                frame_size += hdr.padding;
            }
        }
        hdr.frame_size = frame_size;
        Ok(())
    } else {
        Err(1) // free format: frame size unknown (upstream returns 1)
    }
}

impl Default for Granule {
    fn default() -> Self {
        Self {
            part2_3_length: 0, big_values: 0, global_gain: 0, scalefac_compress: 0,
            block_type: 0, switch_point: 0, table_select: [0; 3], region_size: [0; 3],
            subblock_gain: [0; 3], preflag: 0, scalefac_scale: 0, count1table_select: 0,
            scfsi: 0, long_end: 0, short_start: 0, scale_factors: [0; 40], is_illegal: 0,
            sb_hybrid: [0.0; 576],
        }
    }
}

#[derive(Debug, Clone)]
struct Granule {
    part2_3_length: i32,
    big_values: i32,
    global_gain: i32,
    scalefac_compress: i32,
    block_type: i32,
    switch_point: i32,
    table_select: [i32; 3],
    region_size: [i32; 3],
    subblock_gain: [i32; 3],
    preflag: i32,
    scalefac_scale: i32,
    count1table_select: i32,
    scfsi: i32,
    long_end: i32,
    short_start: i32,
    scale_factors: [u8; 40],
    is_illegal: u64,
    sb_hybrid: [f32; 576],
}

struct StaticTables {
    exp_table: [f32; 512],
    expval_table: [[f32; 16]; 512],
    huff_vlc: Vec<Option<VlcTable>>,
    huff_quad: [VlcTable; 2],
    scale_factor_mult: [[i32; 3]; 15],
    scale_factor_modshift: [i32; 64],
    division_tabs: Vec<Vec<i32>>,
    mdct_win: [[f32; MDCT_BUF_SIZE]; 8],
    synth_window: [f32; 512 + 256],
    band_index_long: [[u16; 23]; 9],
    is_table_lsf: [[[f32; 32]; 2]; 2],
}

static TABLES: OnceLock<StaticTables> = OnceLock::new();

fn tables() -> &'static StaticTables {
    TABLES.get_or_init(init_tables)
}

fn init_tables() -> StaticTables {
    // exp tables (mpegaudio_tablegen.h float formulas)
    let mut exp_table = [0f32; 512];
    let mut expval_table = [[0f32; 16]; 512];
    let exp2_lut = [
        1.00000000000000000000f64,
        1.18920711500272106672,
        core::f64::consts::SQRT_2,
        1.68179283050742908606,
    ];
    let pow43: Vec<f64> = (0..16).map(|i| i as f64 * (i as f64).cbrt()).collect();
    let mut exp2_base = 2.11758236813575084767080625169910490512847900390625e-22f64;
    for (exponent, slot) in expval_table.iter_mut().enumerate() {
        if exponent != 0 && (exponent & 3) == 0 {
            exp2_base *= 2.0;
        }
        let exp2_val = exp2_base * exp2_lut[exponent & 3] / IMDCT_SCALAR;
        for (value, v) in slot.iter_mut().enumerate() {
            *v = (pow43[value] * exp2_val) as f32;
        }
        exp_table[exponent] = slot[1];
    }
    // huffman tables from lengths
    let mut huff_vlc: Vec<Option<VlcTable>> = vec![None; 16];
    {
        let mut lens_off = 0usize;
        let mut sym_off = 0usize;
        for i in 0..15 {
            let nb = HUFF_SIZES_MINUS_ONE[i] as usize + 1;
            let lens: Vec<i8> = HUFFLENS[lens_off..lens_off + nb].iter().map(|&v| v as i8).collect();
            let syms: Vec<i32> = HUFFSYMBOLS[sym_off..sym_off + nb]
                .iter()
                .map(|&s| {
                    let high = (s & 0xF0) as i32;
                    let low = (s & 0xF) as i32;
                    (high << 1) | (((high != 0 && low != 0) as i32) << 4) | low
                })
                .collect();
            if let Ok(t) = VlcTable::init_from_lengths(7, &lens, Some(&syms), 0) {
                huff_vlc[i + 1] = Some(t);
            }
            lens_off += nb;
            sym_off += nb;
        }
    }
    let huff_quad = [
        VlcTable::init_sparse(6, &QUAD_BITS[0], &QUAD_CODES[0].iter().map(|&c| c as u32).collect::<Vec<_>>(), None)
            .unwrap_or_else(|_| VlcTable::empty(6).unwrap()),
        VlcTable::init_sparse(4, &QUAD_BITS[1], &QUAD_CODES[1].iter().map(|&c| c as u32).collect::<Vec<_>>(), None)
            .unwrap_or_else(|_| VlcTable::empty(4).unwrap()),
    ];
    // scale factor tables
    let mut scale_factor_mult = [[0i32; 3]; 15];
    let frac_one: i64 = 1 << 23;
    for i in 0..15i64 {
        let n = i + 2;
        let norm = ((1i64 << n) * frac_one) / ((1i64 << n) - 1);
        scale_factor_mult[i as usize][0] = (norm as f32 * (1.0f32 * 2.0)) as i32;
        scale_factor_mult[i as usize][1] = (norm as f32 * (0.7937005259f32 * 2.0)) as i32;
        scale_factor_mult[i as usize][2] = (norm as f32 * (0.6299605249f32 * 2.0)) as i32;
    }
    let mut scale_factor_modshift = [0i32; 64];
    for i in 0..64 {
        let shift = i / 3;
        let md = i % 3;
        scale_factor_modshift[i] = (md as i32) | ((shift as i32) << 2);
    }
    // division tabs (layer2 grouped)
    let mut division_tabs: Vec<Vec<i32>> = vec![Vec::new(); 17];
    for i in 0..4 {
        if QUANT_BITS[i] < 0 {
            let cnt = 1usize << (-QUANT_BITS[i] + 1);
            division_tabs[i] = vec![0; cnt];
            let steps = QUANT_STEPS[i];
            for j in 0..cnt {
                let mut val = j as i32;
                let v1 = val % steps;
                val /= steps;
                let v2 = val % steps;
                let v3 = val / steps;
                division_tabs[i][j] = v1 + (v2 << 4) + (v3 << 8);
            }
        }
    }
    // mdct windows (float, from mpadsp_init_tabs)
    let mut mdct_win = [[0f32; MDCT_BUF_SIZE]; 8];
    {
        let alpha2 = 4.0 * (5.0 * core::f64::consts::PI / 36.0).powi(2);
        let _ = alpha2;
        for i in 0..36 {
            for j in 0..4 {
                if j == 2 && i % 3 != 1 {
                    continue;
                }
                let mut d = (core::f64::consts::PI * (i as f64 + 0.5) / 36.0).sin();
                if j == 1 {
                    if i >= 30 {
                        d = 0.0;
                    } else if i >= 24 {
                        d = (core::f64::consts::PI * (i as f64 - 18.0 + 0.5) / 12.0).sin();
                    } else if i >= 18 {
                        d = 1.0;
                    }
                } else if j == 3 {
                    if i < 6 {
                        d = 0.0;
                    } else if i < 12 {
                        d = (core::f64::consts::PI * (i as f64 - 6.0 + 0.5) / 12.0).sin();
                    } else if i < 18 {
                        d = 1.0;
                    }
                }
                d *= 0.5 * IMDCT_SCALAR / (core::f64::consts::PI * (2.0 * i as f64 + 19.0) / 72.0).cos();
                if j == 2 {
                    mdct_win[j][i / 3] = (d / 32.0) as f32;
                } else {
                    let idx = if i < 18 { i } else { i + (MDCT_BUF_SIZE / 2 - 18) };
                    mdct_win[j][idx] = (d / 32.0) as f32;
                }
            }
        }
        for j in 0..4 {
            for i in (0..MDCT_BUF_SIZE).step_by(2) {
                mdct_win[j + 4][i] = mdct_win[j][i];
                mdct_win[j + 4][i + 1] = -mdct_win[j][i + 1];
            }
        }
    }
    // synth window (float path: enwindow[i] * 1/(1<<(16+23)))
    let mut synth_window = [0f32; 512 + 256];
    {
        let scale = 1.0f32 / (1u64 << (16 + 23)) as f32;
        for i in 0..257 {
            let mut v = ENWINDOW[i] as f32 * scale;
            synth_window[i] = v;
            if (i & 63) != 0 {
                v = -v;
            }
            if i != 0 {
                synth_window[512 - i] = v;
            }
        }
        for i in 0..8 {
            for j in 0..16 {
                synth_window[512 + 16 * i + j] = synth_window[64 * i + 32 - j];
            }
        }
        for i in 0..8 {
            for j in 0..16 {
                synth_window[512 + 128 + 16 * i + j] = synth_window[64 * i + 48 - j];
            }
        }
    }
    // band indexes
    let mut band_index_long = [[0u16; 23]; 9];
    for i in 0..9 {
        let mut k = 0u16;
        for j in 0..22 {
            band_index_long[i][j] = k;
            k += BAND_SIZE_LONG[i][j] as u16 >> 1;
        }
        band_index_long[i][22] = k;
    }
    // is_table_lsf (float: FIXR(f)=f as float)
    let mut is_table_lsf = [[[0f32; 32]; 2]; 2];
    for i in 0..32 {
        for j in 0..2 {
            let e = (-(((j + 1) * ((i + 1) >> 1)) as i32) as f64) / 4.0;
            let f = e.exp2();
            let k = i & 1;
            is_table_lsf[j][k ^ 1][i] = f as f32;
            is_table_lsf[j][k][i] = 1.0;
        }
    }
    StaticTables {
        exp_table,
        expval_table,
        huff_vlc,
        huff_quad,
        scale_factor_mult,
        scale_factor_modshift,
        division_tabs,
        mdct_win,
        synth_window,
        band_index_long,
        is_table_lsf,
    }
}

fn l1_unscale(t: &StaticTables, n: i32, mant: i32, scale_factor: i32) -> i32 {
    let shift_all = t.scale_factor_modshift[scale_factor as usize];
    let md = shift_all & 3;
    let mut shift = shift_all >> 2;
    let val: i64 = (mant as i64 + ((-1i64) << n) + 1) * t.scale_factor_mult[(n - 1) as usize][md as usize] as i64;
    shift += n;
    ((val + (1i64 << (shift - 1))) >> shift) as i32
}

const SCALE_FACTOR_MULT2: [[i32; 3]; 3] = [
    [11184811, 8877390, 7045989],
    [6710886, 5326434, 4227594],
    [3728270, 2959130, 2348663],
];

fn l2_unscale_group(t: &StaticTables, steps: i32, mant: i32, scale_factor: i32) -> i32 {
    let shift_all = t.scale_factor_modshift[scale_factor as usize];
    let md = shift_all & 3;
    let mut shift = shift_all >> 2;
    let mut val = (mant - (steps >> 1)) * SCALE_FACTOR_MULT2[(steps >> 2) as usize][md as usize];
    if shift > 0 {
        val = (val + (1 << (shift - 1))) >> shift;
    }
    let _ = &mut shift;
    val
}

fn expval_f(t: &StaticTables, exponent: i32, value: i32) -> f32 {
    if value < 16 && (0..512).contains(&exponent) {
        t.expval_table[exponent as usize][value as usize]
    } else {
        // float formula (mpegaudio_tablegen): value^(4/3) * 2^(exp/4) / IMDCT_SCALAR
        let e = exponent as f64;
        let q = (e / 4.0).floor();
        let r = (e - 4.0 * q) as i32;
        let lut = [
            1.00000000000000000000f64,
            1.18920711500272106672,
            core::f64::consts::SQRT_2,
            1.68179283050742908606,
        ];
        let base = 2.11758236813575084767080625169910490512847900390625e-22f64
            * (2.0f64).powi(q as i32)
            * lut[r as usize]
            / IMDCT_SCALAR;
        (value as f64 * (value as f64).cbrt() * base) as f32
    }
}

pub struct Mp3State {
    hdr: MpaHeader,
    granules: [[Granule; 2]; 2],
    sb_samples: [[f32; 32 * 576]; 2],
    synth_buf: [[f32; 512 * 2]; 2],
    synth_buf_offset: [i32; 2],
    dither_state: [i32; 2],
    mdct_buf: [[f32; 576]; 2],
    reservoir: Vec<u8>,
    granule_start_bits: [i32; 2],
    t: &'static StaticTables,
}

impl Mp3State {
    fn new() -> Self {
        Self {
            hdr: MpaHeader::default(),
            granules: [[Granule::default(), Granule::default()], [Granule::default(), Granule::default()]],
            sb_samples: [[0.0; 32 * 576]; 2],
            synth_buf: [[0.0; 512 * 2]; 2],
            synth_buf_offset: [0; 2],
            dither_state: [0; 2],
            mdct_buf: [[0.0; 576]; 2],
            reservoir: Vec::new(),
            granule_start_bits: [0; 2],
            t: tables(),
        }
    }

    fn sb(&mut self, ch: usize, frame_idx: usize, subband: usize) -> &mut f32 {
        &mut self.sb_samples[ch][frame_idx * SBLIMIT + subband]
    }

    fn decode_layer1(&mut self, gb: &mut GetBitContext) -> i32 {
        let nb = self.hdr.nb_channels as usize;
        let mut allocation = [[0u8; SBLIMIT]; 2];
        let mut scale_factors = [[0u8; SBLIMIT]; 2];
        let bound: usize = if self.hdr.mode == MPA_JSTEREO {
            ((self.hdr.mode_ext + 1) * 4) as usize
        } else {
            SBLIMIT
        };
        for i in 0..bound {
            for ch in 0..nb {
                allocation[ch][i] = gb.get_bits(4) as u8;
            }
        }
        for i in bound..SBLIMIT {
            allocation[0][i] = gb.get_bits(4) as u8;
        }
        for i in 0..bound {
            for ch in 0..nb {
                if allocation[ch][i] != 0 {
                    scale_factors[ch][i] = gb.get_bits(6) as u8;
                }
            }
        }
        for i in bound..SBLIMIT {
            if allocation[0][i] != 0 {
                scale_factors[0][i] = gb.get_bits(6) as u8;
                scale_factors[1][i] = gb.get_bits(6) as u8;
            }
        }
        for j in 0..12 {
            for i in 0..bound {
                for ch in 0..nb {
                    let n = allocation[ch][i] as i32;
                    let v = if n != 0 {
                        let mant = gb.get_bits(n + 1) as i32;
                        l1_unscale(self.t, n, mant, scale_factors[ch][i] as i32) as f32
                    } else {
                        0.0
                    };
                    *self.sb(ch, j, i) = v;
                }
            }
            for i in bound..SBLIMIT {
                let n = allocation[0][i] as i32;
                if n != 0 {
                    let mant = gb.get_bits(n + 1) as i32;
                    let v0 = l1_unscale(self.t, n, mant, scale_factors[0][i] as i32) as f32;
                    let v1 = l1_unscale(self.t, n, mant, scale_factors[1][i] as i32) as f32;
                    *self.sb(0, j, i) = v0;
                    *self.sb(1, j, i) = v1;
                } else {
                    *self.sb(0, j, i) = 0.0;
                    *self.sb(1, j, i) = 0.0;
                }
            }
        }
        12
    }

    fn l2_select_table(bitrate_kbps: i32, nb_channels: i32, freq: i32, lsf: i32) -> usize {
        let ch_bitrate = bitrate_kbps / nb_channels.max(1);
        if lsf == 0 {
            if (freq == 48000 && ch_bitrate >= 56) || (56..=80).contains(&ch_bitrate) {
                0
            } else if freq != 48000 && ch_bitrate >= 96 {
                1
            } else if freq != 32000 && ch_bitrate <= 48 {
                2
            } else {
                3
            }
        } else {
            4
        }
    }

    fn decode_layer2(&mut self, gb: &mut GetBitContext) -> i32 {
        let nb = self.hdr.nb_channels as usize;
        let table = Self::l2_select_table(self.hdr.bit_rate / 1000, nb as i32, self.hdr.sample_rate, self.hdr.lsf);
        let sblimit = SBLIMIT_TABLE[table] as usize;
        let alloc_table: &[u8] = match table {
            0 | 1 => ALLOC_TABLE_1,
            2 | 3 => ALLOC_TABLE_3,
            _ => ALLOC_TABLE_4,
        };
        let mut bound: usize = if self.hdr.mode == MPA_JSTEREO {
            ((self.hdr.mode_ext + 1) * 4) as usize
        } else {
            sblimit
        };
        if bound > sblimit {
            bound = sblimit;
        }
        let mut bit_alloc = [[0u8; SBLIMIT]; 2];
        let mut scale_code = [[0u8; SBLIMIT]; 2];
        let mut scale_factors = [[[0u8; 3]; SBLIMIT]; 2];
        let mut j = 0usize;
        for i in 0..bound {
            let bab = alloc_table[j] as u32;
            for ch in 0..nb {
                bit_alloc[ch][i] = gb.get_bits(bab as i32) as u8;
            }
            j += 1 << bab;
        }
        for i in bound..sblimit {
            let bab = alloc_table[j] as u32;
            let v = gb.get_bits(bab as i32) as u8;
            bit_alloc[0][i] = v;
            bit_alloc[1][i] = v;
            j += 1 << bab;
        }
        for i in 0..sblimit {
            for ch in 0..nb {
                if bit_alloc[ch][i] != 0 {
                    scale_code[ch][i] = gb.get_bits(2) as u8;
                }
            }
        }
        for i in 0..sblimit {
            for ch in 0..nb {
                if bit_alloc[ch][i] != 0 {
                    let sf = &mut scale_factors[ch][i];
                    match scale_code[ch][i] {
                        2 => {
                            sf[0] = gb.get_bits(6) as u8;
                            sf[1] = sf[0];
                            sf[2] = sf[0];
                        }
                        1 => {
                            sf[0] = gb.get_bits(6) as u8;
                            sf[2] = gb.get_bits(6) as u8;
                            sf[1] = sf[0];
                        }
                        3 => {
                            sf[0] = gb.get_bits(6) as u8;
                            sf[2] = gb.get_bits(6) as u8;
                            sf[1] = sf[2];
                        }
                        _ => {
                            sf[0] = gb.get_bits(6) as u8;
                            sf[1] = gb.get_bits(6) as u8;
                            sf[2] = gb.get_bits(6) as u8;
                        }
                    }
                }
            }
        }
        for k in 0..3 {
            for l in (0..12).step_by(3) {
                let mut j = 0usize;
                for i in 0..bound {
                    let bab = alloc_table[j] as usize;
                    let b = bit_alloc[0][i] as usize;
                    for ch in 0..nb {
                        let b = bit_alloc[ch][i] as usize;
                        if b != 0 {
                            let scale = scale_factors[ch][i][k] as i32;
                            let qindex = alloc_table[j + b] as usize;
                            let bits = QUANT_BITS[qindex];
                            if bits < 0 {
                                let v = gb.get_bits(-bits) as i32;
                                let v2 = self.t.division_tabs[qindex][v as usize];
                                let steps = QUANT_STEPS[qindex];
                                *self.sb(ch, k * 12 + l, i) = l2_unscale_group(self.t, steps, v2 & 15, scale) as f32;
                                *self.sb(ch, k * 12 + l + 1, i) = l2_unscale_group(self.t, steps, (v2 >> 4) & 15, scale) as f32;
                                *self.sb(ch, k * 12 + l + 2, i) = l2_unscale_group(self.t, steps, v2 >> 8, scale) as f32;
                            } else {
                                for m in 0..3 {
                                    let mant = gb.get_bits(bits) as i32;
                                    let v = l1_unscale(self.t, bits - 1, mant, scale) as f32;
                                    *self.sb(ch, k * 12 + l + m, i) = v;
                                }
                            }
                        } else {
                            *self.sb(ch, k * 12 + l, i) = 0.0;
                            *self.sb(ch, k * 12 + l + 1, i) = 0.0;
                            *self.sb(ch, k * 12 + l + 2, i) = 0.0;
                        }
                    }
                    j += 1 << bab;
                }
                for i in bound..sblimit {
                    let bab = alloc_table[j] as usize;
                    let b = bit_alloc[0][i] as usize;
                    if b != 0 {
                        let scale0 = scale_factors[0][i][k] as i32;
                        let scale1 = scale_factors[1][i][k] as i32;
                        let qindex = alloc_table[j + b] as usize;
                        let bits = QUANT_BITS[qindex];
                        if bits < 0 {
                            let mut v = gb.get_bits(-bits) as i32;
                            let steps = QUANT_STEPS[qindex];
                            let mant0 = v % steps;
                            v /= steps;
                            *self.sb(0, k * 12 + l, i) = l2_unscale_group(self.t, steps, mant0, scale0) as f32;
                            *self.sb(1, k * 12 + l, i) = l2_unscale_group(self.t, steps, mant0, scale1) as f32;
                            let mant1 = v % steps;
                            v /= steps;
                            *self.sb(0, k * 12 + l + 1, i) = l2_unscale_group(self.t, steps, mant1, scale0) as f32;
                            *self.sb(1, k * 12 + l + 1, i) = l2_unscale_group(self.t, steps, mant1, scale1) as f32;
                            *self.sb(0, k * 12 + l + 2, i) = l2_unscale_group(self.t, steps, v, scale0) as f32;
                            *self.sb(1, k * 12 + l + 2, i) = l2_unscale_group(self.t, steps, v, scale1) as f32;
                        } else {
                            for m in 0..3 {
                                let mant = gb.get_bits(bits) as i32;
                                *self.sb(0, k * 12 + l + m, i) = l1_unscale(self.t, bits - 1, mant, scale0) as f32;
                                *self.sb(1, k * 12 + l + m, i) = l1_unscale(self.t, bits - 1, mant, scale1) as f32;
                            }
                        }
                    } else {
                        for t in 0..3 {
                            *self.sb(0, k * 12 + l + t, i) = 0.0;
                            *self.sb(1, k * 12 + l + t, i) = 0.0;
                        }
                    }
                    j += 1 << bab;
                }
                for i in sblimit..SBLIMIT {
                    for ch in 0..nb {
                        *self.sb(ch, k * 12 + l, i) = 0.0;
                        *self.sb(ch, k * 12 + l + 1, i) = 0.0;
                        *self.sb(ch, k * 12 + l + 2, i) = 0.0;
                    }
                }
            }
        }
        36
    }

    fn init_short_region(sri: i32, g: &mut Granule) {
        if g.block_type == 2 {
            if sri != 8 {
                g.region_size[0] = 36 / 2;
            } else {
                g.region_size[0] = 72 / 2;
            }
        } else if sri <= 2 {
            g.region_size[0] = 36 / 2;
        } else if sri != 8 {
            g.region_size[0] = 54 / 2;
        } else {
            g.region_size[0] = 108 / 2;
        }
        g.region_size[1] = 576 / 2;
    }

    fn init_long_region(band_index_row: &[u16; 23], g: &mut Granule, ra1: i32, ra2: i32) {
        g.region_size[0] = band_index_row[(ra1 + 1) as usize] as i32;
        let l = (ra1 + ra2 + 2).min(22);
        g.region_size[1] = band_index_row[l as usize] as i32;
    }

    fn compute_band_indexes(sri: i32, g: &mut Granule) {
        if g.block_type == 2 {
            if g.switch_point != 0 {
                if sri <= 2 {
                    g.long_end = 8;
                } else {
                    g.long_end = 6;
                }
                g.short_start = 3;
            } else {
                g.long_end = 0;
                g.short_start = 0;
            }
        } else {
            g.short_start = 13;
            g.long_end = 22;
        }
    }

    fn exponents_from_scale_factors(&self, g: &Granule, exponents: &mut [i16; 576]) {
        let gain = g.global_gain - 210;
        let shift = g.scalefac_scale + 1;
        let sri = self.hdr.sample_rate_index as usize;
        let pretab = &PRETAB[g.preflag as usize];
        let mut idx = 0usize;
        for i in 0..g.long_end as usize {
            let v0 = gain - (((g.scale_factors[i] as i32 + pretab[i] as i32) << shift)) + 400;
            let len = BAND_SIZE_LONG[sri][i] as usize;
            for _ in 0..len {
                exponents[idx] = v0 as i16;
                idx += 1;
            }
        }
        if g.short_start < 13 {
            let gains: [i32; 3] = [
                gain - (g.subblock_gain[0] << 3),
                gain - (g.subblock_gain[1] << 3),
                gain - (g.subblock_gain[2] << 3),
            ];
            let mut k = g.long_end as usize;
            for i in g.short_start as usize..13 {
                let len = BAND_SIZE_SHORT[sri][i] as usize;
                for l in 0..3 {
                    let v0 = gains[l] - ((g.scale_factors[k] as i32) << shift) + 400;
                    k += 1;
                    for _ in 0..len {
                        exponents[idx] = v0 as i16;
                        idx += 1;
                    }
                }
            }
        }
    }

    fn huffman_decode(&mut self, gb: &mut GetBitContext, ch: usize, gr: usize, exponents: &[i16; 576], end_pos2: i32) {
        let g = &mut self.granules[ch][gr];
        let mut s_index = 0usize;
        let end_pos = end_pos2.min(gb.bits_left() + gb.get_bits_count());
        let _ = end_pos;
        for i in 0..3 {
            let mut j = g.region_size[i];
            if j == 0 {
                continue;
            }
            let k = g.table_select[i] as usize;
            let l = HUFF_DATA[k][0] as usize;
            let linbits = HUFF_DATA[k][1] as i32;
            if l == 0 {
                for x in g.sb_hybrid[s_index..s_index + 2 * j as usize].iter_mut() {
                    *x = 0.0;
                }
                s_index += 2 * j as usize;
                continue;
            }
            let vlctab = &self.t.huff_vlc[l].as_ref().unwrap();
            while j > 0 {
                j -= 1;
                let y = vlctab.get_vlc2(gb, 3);
                if y == 0 {
                    g.sb_hybrid[s_index] = 0.0;
                    g.sb_hybrid[s_index + 1] = 0.0;
                    s_index += 2;
                    continue;
                }
                let exponent = exponents[s_index] as i32;
                if y & 16 != 0 {
                    let mut x = y >> 5;
                    let yv = y & 0xF;
                    if x < 15 {
                        let v = expval_f(self.t, exponent, x);
                        g.sb_hybrid[s_index] = if gb.get_bits1() != 0 { -v } else { v };
                    } else {
                        x += gb.get_bits(linbits) as i32;
                        let mut v = expval_f(self.t, exponent, x);
                        if gb.get_bits1() != 0 {
                            v = -v;
                        }
                        g.sb_hybrid[s_index] = v;
                    }
                    if yv < 15 {
                        let v = expval_f(self.t, exponent, yv);
                        g.sb_hybrid[s_index + 1] = if gb.get_bits1() != 0 { -v } else { v };
                    } else {
                        let mut v = expval_f(self.t, exponent, yv + gb.get_bits(linbits) as i32);
                        if gb.get_bits1() != 0 {
                            v = -v;
                        }
                        g.sb_hybrid[s_index + 1] = v;
                    }
                } else {
                    let yv = y & 0xF;
                    let mut x = (y >> 5) + yv;
                    let pos = s_index + (yv != 0) as usize;
                    if x < 15 {
                        let v = expval_f(self.t, exponent, x);
                        g.sb_hybrid[pos] = if gb.get_bits1() != 0 { -v } else { v };
                    } else {
                        x += gb.get_bits(linbits) as i32;
                        let mut v = expval_f(self.t, exponent, x);
                        if gb.get_bits1() != 0 {
                            v = -v;
                        }
                        g.sb_hybrid[pos] = v;
                    }
                    g.sb_hybrid[s_index + (yv == 0) as usize] = 0.0;
                }
                s_index += 2;
            }
        }
        // high frequencies (quad rules)
        let quad = &self.t.huff_quad[g.count1table_select as usize];
        while s_index <= 572 && gb.get_bits_count() < end_pos2 {
            let code = quad.get_vlc2(gb, 1);
            if code < 0 {
                break;
            }
            g.sb_hybrid[s_index] = 0.0;
            g.sb_hybrid[s_index + 1] = 0.0;
            g.sb_hybrid[s_index + 2] = 0.0;
            g.sb_hybrid[s_index + 3] = 0.0;
            let mut code_v = code;
            while code_v != 0 {
                const IDXTAB: [usize; 16] = [3, 3, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0];
                let pos = s_index + IDXTAB[code_v as usize];
                code_v ^= 8 >> IDXTAB[code_v as usize];
                let v = self.t.exp_table[exponents[pos] as usize];
                g.sb_hybrid[pos] = if gb.get_bits1() != 0 { -v } else { v };
            }
            s_index += 4;
            if gb.get_bits_count() >= end_pos2 {
                break;
            }
        }
        for x in g.sb_hybrid[s_index..].iter_mut() {
            *x = 0.0;
        }
    }

    fn compute_stereo(&mut self, gr: usize) {
        if self.hdr.nb_channels != 2 {
            return;
        }
        let ms = self.hdr.mode_ext & MODE_EXT_MS_STEREO != 0;
        if self.hdr.mode_ext & MODE_EXT_I_STEREO != 0 {
            let sri = self.hdr.sample_rate_index as usize;
            let (is_tab0, is_tab1, sf_max, is_illegal): ([f32; 32], [f32; 32], i32, u64) = if self.hdr.lsf != 0 {
                let sel = (self.granules[1][gr].scalefac_compress & 1) as usize;
                let mut a = [0f32; 32];
                let mut b = [0f32; 32];
                a.copy_from_slice(&self.t.is_table_lsf[sel][0]);
                b.copy_from_slice(&self.t.is_table_lsf[sel][1]);
                (a, b, 32, self.granules[1][gr].is_illegal)
            } else {
                let mut a = [0f32; 32];
                let mut b = [0f32; 32];
                for i in 0..7 {
                    a[i] = IS_TABLE[i];
                    b[i] = IS_TABLE[7 + i];
                }
                (a, b, 7, 0)
            };
            let g1ss = self.granules[1][gr].short_start as i32;
            let g1le = self.granules[1][gr].long_end as i32;
            let mut end0 = 576usize;
            let mut end1 = 576usize;
            let mut non_zero_short = [false; 3];
            let mut k: i32 = (13 - g1ss) * 3 + g1le - 3;
            let mut i = 12i32;
            while i >= g1ss {
                if i != 11 {
                    k -= 3;
                }
                let len = BAND_SIZE_SHORT[sri][i as usize] as usize;
                for l in (0..3).rev() {
                    end0 -= len;
                    end1 -= len;
                    let mut do_ms = false;
                    if !non_zero_short[l] {
                        let mut found = false;
                        for j in 0..len {
                            if self.granules[1][gr].sb_hybrid[end1 + j] != 0.0 {
                                non_zero_short[l] = true;
                                found = true;
                                break;
                            }
                        }
                        if !found {
                            let sf = self.granules[1][gr].scale_factors[(k + l as i32) as usize] as i32;
                            let illegal = (is_illegal >> (k + l as i32)) & 1 != 0;
                            if sf >= sf_max || illegal {
                                do_ms = true;
                            } else {
                                let v1 = is_tab0[sf as usize];
                                let v2 = is_tab1[sf as usize];
                                for j in 0..len {
                                    let tmp0 = self.granules[0][gr].sb_hybrid[end0 + j];
                                    self.granules[0][gr].sb_hybrid[end0 + j] = tmp0 * v1;
                                    self.granules[1][gr].sb_hybrid[end1 + j] = tmp0 * v2;
                                }
                            }
                        } else {
                            do_ms = true;
                        }
                    } else {
                        do_ms = true;
                    }
                    if do_ms && ms {
                        for j in 0..len {
                            let tmp0 = self.granules[0][gr].sb_hybrid[end0 + j];
                            let tmp1 = self.granules[1][gr].sb_hybrid[end1 + j];
                            self.granules[0][gr].sb_hybrid[end0 + j] = (tmp0 + tmp1) * core::f32::consts::FRAC_1_SQRT_2;
                            self.granules[1][gr].sb_hybrid[end1 + j] = (tmp0 - tmp1) * core::f32::consts::FRAC_1_SQRT_2;
                        }
                    }
                }
                i -= 1;
            }
            let mut non_zero = non_zero_short[0] || non_zero_short[1] || non_zero_short[2];
            let mut i = g1le - 1;
            while i >= 0 {
                let len = BAND_SIZE_LONG[sri][i as usize] as usize;
                end0 -= len;
                end1 -= len;
                let mut do_ms = false;
                if !non_zero {
                    let mut found = false;
                    for j in 0..len {
                        if self.granules[1][gr].sb_hybrid[end1 + j] != 0.0 {
                            non_zero = true;
                            found = true;
                            break;
                        }
                    }
                    if !found {
                        let kk = if i == 21 { 20 } else { i };
                        let sf = self.granules[1][gr].scale_factors[kk as usize] as i32;
                        let illegal = (is_illegal >> kk) & 1 != 0;
                        if sf >= sf_max || illegal {
                            do_ms = true;
                        } else {
                            let v1 = is_tab0[sf as usize];
                            let v2 = is_tab1[sf as usize];
                            for j in 0..len {
                                let tmp0 = self.granules[0][gr].sb_hybrid[end0 + j];
                                self.granules[0][gr].sb_hybrid[end0 + j] = tmp0 * v1;
                                self.granules[1][gr].sb_hybrid[end1 + j] = tmp0 * v2;
                            }
                        }
                    } else {
                        do_ms = true;
                    }
                } else {
                    do_ms = true;
                }
                if do_ms && ms {
                    for j in 0..len {
                        let tmp0 = self.granules[0][gr].sb_hybrid[end0 + j];
                        let tmp1 = self.granules[1][gr].sb_hybrid[end1 + j];
                        self.granules[0][gr].sb_hybrid[end0 + j] = (tmp0 + tmp1) * core::f32::consts::FRAC_1_SQRT_2;
                        self.granules[1][gr].sb_hybrid[end1 + j] = (tmp0 - tmp1) * core::f32::consts::FRAC_1_SQRT_2;
                    }
                }
                i -= 1;
            }
        } else if ms {
            for i in 0..576 {
                let t0 = self.granules[0][gr].sb_hybrid[i];
                let t1 = self.granules[1][gr].sb_hybrid[i];
                self.granules[0][gr].sb_hybrid[i] = t0 + t1;
                self.granules[1][gr].sb_hybrid[i] = t0 - t1;
            }
        }
    }

    fn reorder_block(&mut self, g: &mut Granule) {
        if g.block_type != 2 {
            return;
        }
        let sri = self.hdr.sample_rate_index as usize;
        let mut ptr_off = if g.switch_point != 0 {
            if sri != 8 { 36 } else { 72 }
        } else {
            0
        };
        let mut tmp = [0f32; 576];
        for i in g.short_start as usize..13 {
            let len = BAND_SIZE_SHORT[sri][i] as usize;
            let mut dst = 0usize;
            for j in 0..len {
                tmp[dst] = g.sb_hybrid[ptr_off + j];
                tmp[dst + 1] = g.sb_hybrid[ptr_off + len + j];
                tmp[dst + 2] = g.sb_hybrid[ptr_off + 2 * len + j];
                dst += 3;
                let _ = j;
            }
            g.sb_hybrid[ptr_off..ptr_off + 3 * len].copy_from_slice(&tmp[..3 * len]);
            ptr_off += 3 * len;
        }
    }

    fn compute_antialias(&mut self, g: &mut Granule) {
        let n: i32 = if g.block_type == 2 {
            if g.switch_point == 0 {
                return;
            }
            1
        } else {
            (SBLIMIT - 1) as i32
        };
        let csa = &crate::mp3_tables::CSA_TABLE;
        let mut ptr = 18usize;
        for _ in 0..n {
            for j in 0..8 {
                let tmp0 = g.sb_hybrid[ptr - 1 - j];
                let tmp1 = g.sb_hybrid[ptr + j];
                let c0 = csa[j * 4];
                let c1 = csa[j * 4 + 1];
                g.sb_hybrid[ptr - 1 - j] = tmp0 * c0 - tmp1 * c1;
                g.sb_hybrid[ptr + j] = tmp0 * c1 + tmp1 * c0;
            }
            ptr += 18;
        }
    }
}

// ---- IMDCT36 (Lee decomposition, literal port of mpegaudiodsp_template.c float path) ----

const ICOS36: [f32; 9] = [
    0.50190991877167369479, 0.51763809020504152469, 0.55168895948124587824,
    0.61038729438072803416, 0.70710678118654752439, 0.87172339781054900991,
    1.18310079157624925896, 1.93185165257813657349, 5.73685662283492756461,
];
const ICOS36H: [f32; 9] = [
    0.50190991877167369479 / 2.0, 0.51763809020504152469 / 2.0, 0.55168895948124587824 / 2.0,
    0.61038729438072803416 / 2.0, 0.70710678118654752439 / 2.0, 0.87172339781054900991 / 2.0,
    1.18310079157624925896 / 4.0, 1.93185165257813657349 / 4.0, 0.0,
];

fn imdct12(out: &mut [f32; 12], inp: &[f32]) {
    // inp indexes 0,3,6,...15 (stride 3 over 18 values)
    let c3 = 0.86602540378443864676f32 / 2.0;
    let c4 = 0.70710678118654752439f32 / 2.0;
    let c5 = 0.51763809020504152469f32 / 2.0;
    let c6 = 1.93185165257813657349f32 / 4.0;
    let mut in0 = inp[0];
    let mut in1 = inp[3] + inp[0];
    let mut in2 = inp[6] + inp[3];
    let mut in3 = inp[9] + inp[6];
    let mut in4 = inp[12] + inp[9];
    let mut in5 = inp[15] + inp[12];
    in5 += in3;
    in3 += in1;
    in2 = 2.0 * c3 * in2;
    in3 = 4.0 * c3 * in3;
    let t1 = in0 - in4;
    let t2 = 2.0 * c4 * (in1 - in5);
    out[7] = t1 + t2;
    out[10] = t1 + t2;
    out[1] = t1 - t2;
    out[4] = t1 - t2;
    in0 += in4 * 0.5;
    in4 = in0 + in2;
    in5 += 2.0 * in1;
    in1 = 1.0 * c5 * (in5 + in3);
    out[8] = in4 + in1;
    out[9] = in4 + in1;
    out[2] = in4 - in1;
    out[3] = in4 - in1;
    in0 -= in2;
    in5 = 2.0 * c6 * (in5 - in3);
    out[0] = in0 - in5;
    out[5] = in0 - in5;
    out[6] = in0 + in5;
    out[11] = in0 + in5;
}

impl Mp3State {
    fn imdct36(out: &mut [f32], buf: &mut [f32], inp: &mut [f32; 18], win: &[f32; MDCT_BUF_SIZE]) {
        // inp is modified in place (cumulative sums) per upstream
        let mut tmp = [0f32; 18];
        for i in (1..18).rev() {
            inp[i] += inp[i - 1];
        }
        let mut i = 17usize;
        while i >= 3 {
            inp[i] += inp[i - 2];
            i -= 2;
        }
        let c1 = 0.98480775301220805936f32 / 2.0;
        let c2 = 0.93969262078590838405f32 / 2.0;
        let c3v = 0.86602540378443864676f32 / 2.0;
        let c4 = 0.76604444311897803520f32 / 2.0;
        let c5 = 0.64278760968653932632f32 / 2.0;
        let c7 = 0.34202014332566873304f32 / 2.0;
        let c8 = 0.17364817766693034885f32 / 2.0;
        for j in 0..2 {
            let in1 = |k: usize| inp[j + 2 * k];
            let t2v = in1(4) + in1(8) - in1(2);
            let t3v = in1(0) + in1(6) * 0.5;
            let t1v = in1(0) - in1(6);
            tmp[j + 6] = t1v - t2v * 0.5;
            tmp[j + 16] = t1v + t2v;
            let t0v = 2.0 * c2 * (in1(2) + in1(4));
            let t1b = 1.0 * (-2.0 * c8) * (in1(4) - in1(8));
            let t2b = 2.0 * (-c4) * (in1(2) + in1(8));
            tmp[j + 10] = t3v - t0v - t2b;
            tmp[j + 2] = t3v + t0v + t1b;
            tmp[j + 14] = t3v + t2b - t1b;
            tmp[j + 4] = 2.0 * (-c3v) * (in1(5) + in1(7) - in1(1));
            let t2c = 2.0 * c1 * (in1(1) + in1(5));
            let t3c = 1.0 * (-2.0 * c7) * (in1(5) - in1(7));
            let t0c = 2.0 * c3v * in1(3);
            let t1c = 2.0 * (-c5) * (in1(1) + in1(7));
            tmp[j] = t2c + t3c + t0c;
            tmp[j + 12] = t2c + t1c - t0c;
            tmp[j + 8] = t3c - t1c - t0c;
        }
        let mut i = 0usize;
        for j in 0..4 {
            let t0 = tmp[i];
            let t1 = tmp[i + 2];
            let s0 = t1 + t0;
            let s2 = t1 - t0;
            let t2 = tmp[i + 1];
            let t3 = tmp[i + 3];
            let s1 = 2.0 * ICOS36H[j] * (t3 + t2);
            let s3 = ICOS36[8 - j] * (t3 - t2);
            let t0b = s0 + s1;
            let t1b = s0 - s1;
            out[(9 + j) * SBLIMIT] = 1.0 * win[9 + j] * t1b + buf[4 * (9 + j)];
            out[(8 - j) * SBLIMIT] = 1.0 * win[8 - j] * t1b + buf[4 * (8 - j)];
            buf[4 * (9 + j)] = 1.0 * win[MDCT_BUF_SIZE / 2 + 9 + j] * t0b;
            buf[4 * (8 - j)] = 1.0 * win[MDCT_BUF_SIZE / 2 + 8 - j] * t0b;
            let t0c = s2 + s3;
            let t1c = s2 - s3;
            out[(9 + 8 - j) * SBLIMIT] = 1.0 * win[9 + 8 - j] * t1c + buf[4 * (9 + 8 - j)];
            out[j * SBLIMIT] = 1.0 * win[j] * t1c + buf[4 * j];
            buf[4 * (9 + 8 - j)] = 1.0 * win[MDCT_BUF_SIZE / 2 + 9 + 8 - j] * t0c;
            buf[4 * j] = 1.0 * win[MDCT_BUF_SIZE / 2 + j] * t0c;
            i += 4;
        }
        let s0 = tmp[16];
        let s1 = 2.0 * ICOS36H[4] * tmp[17];
        let t0 = s0 + s1;
        let t1 = s0 - s1;
        out[(9 + 4) * SBLIMIT] = 1.0 * win[9 + 4] * t1 + buf[4 * (9 + 4)];
        out[(8 - 4) * SBLIMIT] = 1.0 * win[8 - 4] * t1 + buf[4 * (8 - 4)];
        buf[4 * (9 + 4)] = 1.0 * win[MDCT_BUF_SIZE / 2 + 9 + 4] * t0;
        buf[4 * (8 - 4)] = 1.0 * win[MDCT_BUF_SIZE / 2 + 8 - 4] * t0;
    }

    fn compute_imdct(&mut self, ch: usize, gr: usize) {
        let (block_type, switch_point, long_end) = {
            let g = &self.granules[ch][gr];
            (g.block_type, g.switch_point, g.long_end)
        };
        // find last non-zero block (sblimit)
        let mut sblimit = SBLIMIT as i32;
        {
            let hyb = &self.granules[ch][gr].sb_hybrid;
            let mut ptr = 576usize;
            loop {
                if ptr < 36 {
                    break;
                }
                ptr -= 6;
                if hyb[ptr..ptr + 6].iter().any(|&x| x != 0.0) {
                    break;
                }
            }
            sblimit = ((ptr / 18) + 1) as i32;
            if sblimit > SBLIMIT as i32 {
                sblimit = SBLIMIT as i32;
            }
        }
        let mdct_long_end = if block_type == 2 {
            if switch_point != 0 { 2 } else { 0 }
        } else {
            sblimit
        };
        // imdct36_blocks over [0, mdct_long_end)
        let mut buf_off = 0usize;
        for j in 0..mdct_long_end as usize {
            let win_idx = (if switch_point != 0 && j < 2 { 0 } else { block_type } as usize) + (4 & ((j & 1) << 2));
            let win = self.t.mdct_win[win_idx];
            let mut inp: [f32; 18] = self.granules[ch][gr].sb_hybrid[j * 18..j * 18 + 18].try_into().unwrap();
            let mut scratch = [0f32; 18 * 32];
            Self::imdct36(&mut scratch, &mut self.mdct_buf[ch][buf_off..], &mut inp, &win);
            for t in 0..18 {
                self.sb_samples[ch][gr * 576 + j + t * SBLIMIT] = scratch[t * SBLIMIT];
            }
            buf_off += if (j & 3) != 3 { 1 } else { 4 * 18 - 3 };
        }
        // short-block region via imdct12
        let mut bufp = 4 * 18 * (mdct_long_end as usize >> 2) + (mdct_long_end as usize & 3);
        let mut ptr18 = mdct_long_end as usize * 18;
        for j in mdct_long_end as usize..sblimit as usize {
            let win = self.t.mdct_win[2 + (4 & ((j & 1) << 2))];
            // first 6 outputs from buf
            for i in 0..6 {
                self.sb_samples[ch][gr * 576 + j + i * SBLIMIT] = self.mdct_buf[ch][bufp + 4 * i];
            }
            let seg = |off: usize, s: &Self| -> [f32; 18] {
                let mut a = [0f32; 18];
                let src = &s.granules[ch][gr].sb_hybrid[ptr18 + off..];
                a[..src.len().min(18)].copy_from_slice(&src[..src.len().min(18)]);
                a
            };
            let mut out2 = [0f32; 12];
            imdct12(&mut out2, &seg(0, self));
            for i in 0..6 {
                self.sb_samples[ch][gr * 576 + j + (i + 6) * SBLIMIT] =
                    out2[i] * win[i] + self.mdct_buf[ch][bufp + 4 * (i + 6)];
                self.mdct_buf[ch][bufp + 4 * (i + 12)] = out2[i + 6] * win[i + 6];
            }
            imdct12(&mut out2, &seg(1, self));
            for i in 0..6 {
                self.sb_samples[ch][gr * 576 + j + (i + 12) * SBLIMIT] =
                    out2[i] * win[i] + self.mdct_buf[ch][bufp + 4 * (i + 12)];
                self.mdct_buf[ch][bufp + 4 * i] = out2[i + 6] * win[i + 6];
            }
            imdct12(&mut out2, &seg(2, self));
            for i in 0..6 {
                self.mdct_buf[ch][bufp + 4 * i] =
                    out2[i] * win[i] + self.mdct_buf[ch][bufp + 4 * i];
                self.mdct_buf[ch][bufp + 4 * (i + 6)] = out2[i + 6] * win[i + 6];
                self.mdct_buf[ch][bufp + 4 * (i + 12)] = 0.0;
            }
            ptr18 += 18;
            bufp += if (j & 3) != 3 { 1 } else { 4 * 18 - 3 };
        }
        // zero bands: flush overlap
        for j in sblimit as usize..SBLIMIT {
            for i in 0..18 {
                self.sb_samples[ch][gr * 576 + j + i * SBLIMIT] = self.mdct_buf[ch][bufp + 4 * i];
                self.mdct_buf[ch][bufp + 4 * i] = 0.0;
            }
            bufp += if (j & 3) != 3 { 1 } else { 4 * 18 - 3 };
        }
    }
}

// ---- DCT32 (literal butterfly port of dct32_template.c float path) ----

macro_rules! bf {
    ($v:ident, $a:literal, $b:literal, $c:expr, $s:literal) => {{
        let tmp0 = $v[$a] + $v[$b];
        let tmp1 = $v[$a] - $v[$b];
        $v[$a] = tmp0;
        $v[$b] = ((1u32 << $s) as f32) * $c * tmp1;
    }};
}
macro_rules! bf0 {
    ($v:ident, $tab:ident, $a:literal, $b:literal, $c:expr, $s:literal) => {{
        let tmp0 = $tab[$a] + $tab[$b];
        let tmp1 = $tab[$a] - $tab[$b];
        $v[$a] = tmp0;
        $v[$b] = ((1u32 << $s) as f32) * $c * tmp1;
    }};
}

const COS0: [f32; 16] = [
    0.50060299823519630134 / 2.0, 0.50547095989754365998 / 2.0, 0.51544730992262454697 / 2.0,
    0.53104259108978417447 / 2.0, 0.55310389603444452782 / 2.0, 0.58293496820613387367 / 2.0,
    0.62250412303566481615 / 2.0, 0.67480834145500574602 / 2.0, 0.74453627100229844977 / 2.0,
    0.83934964541552703873 / 2.0, 0.97256823786196069369 / 2.0, 1.16943993343288495515 / 4.0,
    1.48416461631416627724 / 4.0, 2.05778100995341155085 / 8.0, 3.40760841846871878570 / 8.0,
    10.19000812354805681150 / 32.0,
];
const COS1: [f32; 8] = [
    0.50241928618815570551 / 2.0, 0.52249861493968888062 / 2.0, 0.56694403481635770368 / 2.0,
    0.64682178335999012954 / 2.0, 0.78815462345125022473 / 2.0, 1.06067768599034747134 / 4.0,
    1.72244709823833392782 / 4.0, 5.10114861868916385802 / 16.0,
];
const COS2: [f32; 4] = [
    0.50979557910415916894 / 2.0, 0.60134488693504528054 / 2.0, 0.89997622313641570463 / 2.0,
    2.56291544774150617881 / 8.0,
];
const COS3: [f32; 2] = [0.54119610014619698439 / 2.0, 1.30656296487637652785 / 4.0];
const COS4: f32 = core::f32::consts::FRAC_1_SQRT_2 / 2.0;

fn dct32(out: &mut [f32; 32], tab: &[f32; 32]) {
    let mut v = [0f32; 32];
    macro_rules! bf1 {
        ($a:literal, $b:literal, $c:literal, $d:literal) => {{
            bf!(v, $a, $b, COS4, 1);
            bf!(v, $c, $d, -COS4, 1);
            v[$c] += v[$d];
        }};
    }
    macro_rules! bf2 {
        ($a:literal, $b:literal, $c:literal, $d:literal) => {{
            bf!(v, $a, $b, COS4, 1);
            bf!(v, $c, $d, -COS4, 1);
            v[$c] += v[$d];
            v[$a] += v[$c];
            v[$c] += v[$b];
            v[$b] += v[$d];
        }};
    }
    bf0!(v, tab, 0, 31, COS0[0], 1);
    bf0!(v, tab, 15, 16, COS0[15], 5);
    bf!(v, 0, 15, COS1[0], 1);
    bf!(v, 16, 31, -COS1[0], 1);
    bf0!(v, tab, 7, 24, COS0[7], 1);
    bf0!(v, tab, 8, 23, COS0[8], 1);
    bf!(v, 7, 8, COS1[7], 4);
    bf!(v, 23, 24, -COS1[7], 4);
    bf!(v, 0, 7, COS2[0], 1);
    bf!(v, 8, 15, -COS2[0], 1);
    bf!(v, 16, 23, COS2[0], 1);
    bf!(v, 24, 31, -COS2[0], 1);
    bf0!(v, tab, 3, 28, COS0[3], 1);
    bf0!(v, tab, 12, 19, COS0[12], 2);
    bf!(v, 3, 12, COS1[3], 1);
    bf!(v, 19, 28, -COS1[3], 1);
    bf0!(v, tab, 4, 27, COS0[4], 1);
    bf0!(v, tab, 11, 20, COS0[11], 2);
    bf!(v, 4, 11, COS1[4], 1);
    bf!(v, 20, 27, -COS1[4], 1);
    bf!(v, 3, 4, COS2[3], 3);
    bf!(v, 11, 12, -COS2[3], 3);
    bf!(v, 19, 20, COS2[3], 3);
    bf!(v, 27, 28, -COS2[3], 3);
    bf!(v, 0, 3, COS3[0], 1);
    bf!(v, 4, 7, -COS3[0], 1);
    bf!(v, 8, 11, COS3[0], 1);
    bf!(v, 12, 15, -COS3[0], 1);
    bf!(v, 16, 19, COS3[0], 1);
    bf!(v, 20, 23, -COS3[0], 1);
    bf!(v, 24, 27, COS3[0], 1);
    bf!(v, 28, 31, -COS3[0], 1);
    bf0!(v, tab, 1, 30, COS0[1], 1);
    bf0!(v, tab, 14, 17, COS0[14], 3);
    bf!(v, 1, 14, COS1[1], 1);
    bf!(v, 17, 30, -COS1[1], 1);
    bf0!(v, tab, 6, 25, COS0[6], 1);
    bf0!(v, tab, 9, 22, COS0[9], 1);
    bf!(v, 6, 9, COS1[6], 2);
    bf!(v, 22, 25, -COS1[6], 2);
    bf!(v, 1, 6, COS2[1], 1);
    bf!(v, 9, 14, -COS2[1], 1);
    bf!(v, 17, 22, COS2[1], 1);
    bf!(v, 25, 30, -COS2[1], 1);
    bf0!(v, tab, 2, 29, COS0[2], 1);
    bf0!(v, tab, 13, 18, COS0[13], 3);
    bf!(v, 2, 13, COS1[2], 1);
    bf!(v, 18, 29, -COS1[2], 1);
    bf0!(v, tab, 5, 26, COS0[5], 1);
    bf0!(v, tab, 10, 21, COS0[10], 1);
    bf!(v, 5, 10, COS1[5], 2);
    bf!(v, 21, 26, -COS1[5], 2);
    bf!(v, 2, 5, COS2[2], 1);
    bf!(v, 10, 13, -COS2[2], 1);
    bf!(v, 18, 21, COS2[2], 1);
    bf!(v, 26, 29, -COS2[2], 1);
    bf!(v, 1, 2, COS3[1], 2);
    bf!(v, 5, 6, -COS3[1], 2);
    bf!(v, 9, 10, COS3[1], 2);
    bf!(v, 13, 14, -COS3[1], 2);
    bf!(v, 17, 18, COS3[1], 2);
    bf!(v, 21, 22, -COS3[1], 2);
    bf!(v, 25, 26, COS3[1], 2);
    bf!(v, 29, 30, -COS3[1], 2);
    bf1!(0, 1, 2, 3);
    bf2!(4, 5, 6, 7);
    bf1!(8, 9, 10, 11);
    bf2!(12, 13, 14, 15);
    bf1!(16, 17, 18, 19);
    bf2!(20, 21, 22, 23);
    bf1!(24, 25, 26, 27);
    bf2!(28, 29, 30, 31);
    v[8] += v[12];
    v[12] += v[10];
    v[10] += v[14];
    v[14] += v[9];
    v[9] += v[13];
    v[13] += v[11];
    v[11] += v[15];
    out[0] = v[0];
    out[16] = v[1];
    out[8] = v[2];
    out[24] = v[3];
    out[4] = v[4];
    out[20] = v[5];
    out[12] = v[6];
    out[28] = v[7];
    out[2] = v[8];
    out[18] = v[9];
    out[10] = v[10];
    out[26] = v[11];
    out[6] = v[12];
    out[22] = v[13];
    out[14] = v[14];
    out[30] = v[15];
    v[24] += v[28];
    v[28] += v[26];
    v[26] += v[30];
    v[30] += v[25];
    v[25] += v[29];
    v[29] += v[27];
    v[27] += v[31];
    out[1] = v[16] + v[24];
    out[17] = v[17] + v[25];
    out[9] = v[18] + v[26];
    out[25] = v[19] + v[27];
    out[5] = v[20] + v[28];
    out[21] = v[21] + v[29];
    out[13] = v[22] + v[30];
    out[29] = v[23] + v[31];
    out[3] = v[24] + v[20];
    out[19] = v[25] + v[21];
    out[11] = v[26] + v[22];
    out[27] = v[27] + v[23];
    out[7] = v[28] + v[18];
    out[23] = v[29] + v[19];
    out[15] = v[30] + v[17];
    out[31] = v[31];
}

fn apply_window(buf: &mut [f32], base: usize, window: &[f32], dither_state: &mut i32, out: &mut [f32]) {
    { let tmp: [f32; 32] = buf[base..base + 32].try_into().unwrap(); buf[base + 512..base + 512 + 32].copy_from_slice(&tmp); }
    let mut sum: f32 = *dither_state as f32;
    let mut sum2: f32;
    let round = |sum: &mut f32| -> f32 {
        let s = *sum;
        *sum = 0.0;
        s
    };
    {
        let mut p = base + 16;
        for k in 0..8 {
            sum += window[k * 64] * buf[p + k * 64];
        }
        p = base + 48;
        for k in 0..8 {
            sum -= window[32 + k * 64] * buf[p + k * 64];
        }
        out[0] = round(&mut sum);
    }
    let mut w = 1usize;
    let mut w2 = 31usize;
    for j in 1..16usize {
        sum2 = 0.0;
        {
            let p = base + 16 + j;
            for k in 0..8 {
                let tmp = buf[p + k * 64];
                sum += window[w + k * 64] * tmp;
                sum2 -= window[w2 + k * 64] * tmp;
            }
        }
        {
            let p = base + 48 - j;
            for k in 0..8 {
                let tmp = buf[p + k * 64];
                sum -= window[32 + w + k * 64] * tmp;
                sum2 -= window[32 + w2 + k * 64] * tmp;
            }
        }
        out[j] = round(&mut sum);
        sum += sum2;
        out[32 - j] = round(&mut sum);
        w += 1;
        w2 -= 1;
    }
    {
        let p = base + 32;
        for k in 0..8 {
            sum -= window[32 + w + k * 64] * buf[p + k * 64];
        }
        out[16] = round(&mut sum);
    }
    *dither_state = sum as i32;
}

impl Mp3State {
    fn synth_filter(&mut self, ch: usize, sb: &[f32; 32], out: &mut [f32]) {
        let offset = self.synth_buf_offset[ch] as usize;
        let mut tmp32 = [0f32; 32];
        dct32(&mut tmp32, sb);
        self.synth_buf[ch][offset..offset + 32].copy_from_slice(&tmp32);
        let mut dst = [0f32; 32];
        apply_window(&mut self.synth_buf[ch], offset, &self.t.synth_window, &mut self.dither_state[ch], &mut dst);
        out[..32].copy_from_slice(&dst);
        self.synth_buf_offset[ch] = ((offset as i32 - 32) & 511) as i32;
    }
}

impl Mp3State {
    fn scalefactors_lsf(&mut self, gb: &mut GetBitContext, ch: usize, gr: usize) {
        let (tindex, mode_ext, block_type, switch_point) = {
            let g = &self.granules[ch][gr];
            let ti = if g.block_type == 2 {
                if g.switch_point != 0 { 2 } else { 1 }
            } else {
                0
            };
            (ti, self.hdr.mode_ext, g.block_type, g.switch_point)
        };
        let _ = (block_type, switch_point);
        let sf0 = self.granules[ch][gr].scalefac_compress;
        let (slen, tindex2, preflag_set) = if (mode_ext & MODE_EXT_I_STEREO) != 0 && ch == 1 {
            let sf = sf0 >> 1;
            if sf < 180 {
                (lsf_sf_expand(sf, 6, 6, 0), 3, false)
            } else if sf < 244 {
                (lsf_sf_expand(sf - 180, 4, 4, 0), 4, false)
            } else {
                (lsf_sf_expand(sf - 244, 3, 0, 0), 5, false)
            }
        } else if sf0 < 400 {
            (lsf_sf_expand(sf0, 5, 4, 4), 0, false)
        } else if sf0 < 500 {
            (lsf_sf_expand(sf0 - 400, 5, 4, 0), 1, false)
        } else {
            (lsf_sf_expand(sf0 - 500, 3, 0, 0), 2, true)
        };
        if preflag_set {
            self.granules[ch][gr].preflag = 1;
        }
        let mut illegal: u64 = 0;
        let mut j = 0usize;
        for (k, &sl) in slen.iter().enumerate() {
            let n = LSF_NSF_TABLE[tindex2][tindex][k] as usize;
            if sl != 0 {
                for _ in 0..n {
                    let v = gb.get_bits(sl as i32) as u8;
                    if v as u32 == (1u32 << sl) - 1 {
                        illegal |= 1u64 << j;
                    }
                    self.granules[ch][gr].scale_factors[j] = v;
                    j += 1;
                }
            } else {
                for _ in 0..n {
                    self.granules[ch][gr].scale_factors[j] = 0;
                    j += 1;
                }
            }
        }
        while j < 40 {
            self.granules[ch][gr].scale_factors[j] = 0;
            j += 1;
        }
        self.granules[ch][gr].is_illegal = illegal;
    }

    fn scalefactors_mpeg1(&mut self, gb: &mut GetBitContext, ch: usize, gr: usize) {
        let g = &self.granules[ch][gr];
        let slen1 = SLEN_TABLE[0][g.scalefac_compress as usize] as i32;
        let slen2 = SLEN_TABLE[1][g.scalefac_compress as usize] as i32;
        let block_type = g.block_type;
        let switch_point = g.switch_point;
        let mut j = 0usize;
        if block_type == 2 {
            let n = if switch_point != 0 { 17 } else { 18 };
            if slen1 != 0 {
                for _ in 0..n {
                    self.granules[ch][gr].scale_factors[j] = gb.get_bits(slen1) as u8;
                    j += 1;
                }
            } else {
                for _ in 0..n {
                    self.granules[ch][gr].scale_factors[j] = 0;
                    j += 1;
                }
            }
            if slen2 != 0 {
                for _ in 0..18 {
                    self.granules[ch][gr].scale_factors[j] = gb.get_bits(slen2) as u8;
                    j += 1;
                }
                for _ in 0..3 {
                    self.granules[ch][gr].scale_factors[j] = 0;
                    j += 1;
                }
            } else {
                for _ in 0..21 {
                    self.granules[ch][gr].scale_factors[j] = 0;
                    j += 1;
                }
            }
        } else {
            let scfsi = g.scfsi;
            let sc: [u8; 40] = self.granules[ch][0].scale_factors;
            for k in 0..4 {
                let n = if k == 0 { 6 } else { 5 };
                if (scfsi & (0x8 >> k)) == 0 {
                    let slen = if k < 2 { slen1 } else { slen2 };
                    if slen != 0 {
                        for _ in 0..n {
                            self.granules[ch][gr].scale_factors[j] = gb.get_bits(slen) as u8;
                            j += 1;
                        }
                    } else {
                        for _ in 0..n {
                            self.granules[ch][gr].scale_factors[j] = 0;
                            j += 1;
                        }
                    }
                } else {
                    for _ in 0..n {
                        self.granules[ch][gr].scale_factors[j] = sc[j];
                        j += 1;
                    }
                }
            }
            self.granules[ch][gr].scale_factors[j] = 0;
        }
    }

    fn decode_layer3(&mut self, gb_frame: &mut GetBitContext, frame_bytes: &[u8]) -> Result<i32, i32> {
        let nb = self.hdr.nb_channels as usize;
        let lsf = self.hdr.lsf != 0;
        let (nb_granules, main_data_begin) = if lsf {
            let mdb = gb_frame.get_bits(8) as usize;
            gb_frame.skip_bits(nb as i32);
            (1usize, mdb)
        } else {
            let mdb = gb_frame.get_bits(9) as usize;
            if nb == 2 {
                gb_frame.skip_bits(3);
            } else {
                gb_frame.skip_bits(5);
            }
            for ch in 0..nb {
                self.granules[ch][0].scfsi = 0;
                self.granules[ch][1].scfsi = gb_frame.get_bits(4) as i32;
            }
            (2usize, mdb)
        };
        for gr in 0..nb_granules {
            for ch in 0..nb {
                let g = &mut self.granules[ch][gr];
                g.part2_3_length = gb_frame.get_bits(12) as i32;
                g.big_values = gb_frame.get_bits(9) as i32;
                if g.big_values > 288 {
                    return Err(AVERROR_INVALIDDATA);
                }
                g.global_gain = gb_frame.get_bits(8) as i32;
                if (self.hdr.mode_ext & (MODE_EXT_MS_STEREO | MODE_EXT_I_STEREO)) == MODE_EXT_MS_STEREO {
                    g.global_gain -= 2;
                }
                if lsf {
                    g.scalefac_compress = gb_frame.get_bits(9) as i32;
                } else {
                    g.scalefac_compress = gb_frame.get_bits(4) as i32;
                }
                let blocksplit_flag = gb_frame.get_bits1() != 0;
                if blocksplit_flag {
                    g.block_type = gb_frame.get_bits(2) as i32;
                    if g.block_type == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    g.switch_point = gb_frame.get_bits1() as i32;
                    for i in 0..2 {
                        g.table_select[i] = gb_frame.get_bits(5) as i32;
                    }
                    for i in 0..3 {
                        g.subblock_gain[i] = gb_frame.get_bits(3) as i32;
                    }
                    let sri = self.hdr.sample_rate_index;
                    Self::init_short_region(sri, g);
                } else {
                    g.block_type = 0;
                    g.switch_point = 0;
                    for i in 0..3 {
                        g.table_select[i] = gb_frame.get_bits(5) as i32;
                    }
                    let ra1 = gb_frame.get_bits(4) as i32;
                    let ra2 = gb_frame.get_bits(3) as i32;
                    let row = self.t.band_index_long[self.hdr.sample_rate_index as usize];
                    Self::init_long_region(&row, g, ra1, ra2);
                }
                // region_offset2size
                {
                    let mut j = 0i32;
                    g.region_size[2] = 576 / 2;
                    for i in 0..3 {
                        let kk = g.region_size[i].min(g.big_values);
                        g.region_size[i] = kk - j;
                        j = kk;
                    }
                }
                let sri2 = self.hdr.sample_rate_index;
                Self::compute_band_indexes(sri2, g);
                g.preflag = 0;
                if !lsf {
                    g.preflag = gb_frame.get_bits1() as i32;
                }
                g.scalefac_scale = gb_frame.get_bits1() as i32;
                g.count1table_select = gb_frame.get_bits1() as i32;
            }
        }
        // combined buffer: reservoir ++ this frame's main data. The main data
        // starts at bit `sideinfo_end_bit` of frame_bytes, which is generally
        // not byte-aligned (MPEG-1 mono sideinfo = 140 bits); repack the tail
        // at bit granularity so the junction carries no padding bits.
        let sideinfo_end_bit = gb_frame.get_bits_count();
        let byte_off = (sideinfo_end_bit / 8) as usize;
        let bit_off = (sideinfo_end_bit % 8) as u32;
        let mut frame_rest: Vec<u8> = Vec::with_capacity(frame_bytes.len().saturating_sub(byte_off));
        if bit_off == 0 {
            frame_rest.extend_from_slice(&frame_bytes[byte_off.min(frame_bytes.len())..]);
        } else {
            let src = &frame_bytes[byte_off.min(frame_bytes.len())..];
            for i in 0..src.len() {
                let hi = (src[i] as u32) << bit_off;
                let lo = if i + 1 < src.len() { (src[i + 1] as u32) >> (8 - bit_off) } else { 0 };
                frame_rest.push(((hi | lo) & 0xFF) as u8);
            }
        }
        let mut combined: Vec<u8> = Vec::with_capacity(self.reservoir.len() + frame_rest.len());
        combined.extend_from_slice(&self.reservoir);
        combined.extend_from_slice(&frame_rest);
        let reservoir_bits = (self.reservoir.len() * 8) as i32;
        // granules fully inside the missing backstep region are zero-decoded
        // (upstream pre-loop); track with a fake bit budget.
        let mut avail_bits = reservoir_bits;
        let mut start_gr = 0usize;
        'pre: for gr in 0..nb_granules {
            for ch in 0..nb {
                let g = &mut self.granules[ch][gr];
                if (avail_bits >> 3) < main_data_begin as i32 {
                    avail_bits += g.part2_3_length;
                    g.sb_hybrid = [0.0; 576];
                    self.compute_imdct(ch, gr);
                    if ch == nb - 1 {
                        start_gr = gr + 1;
                    }
                } else {
                    break 'pre;
                }
            }
        }
        let skip_bits = avail_bits - (main_data_begin as i32) * 8;
        let mut gb = GetBitContext::init_get_bits(&combined);
        if skip_bits > 0 {
            gb.skip_bits(skip_bits);
        }
        for gr in start_gr..nb_granules {
            for ch in 0..nb {
                self.granule_start_bits[ch] = gb.get_bits_count();
                if lsf {
                    self.scalefactors_lsf(&mut gb, ch, gr);
                } else {
                    self.scalefactors_mpeg1(&mut gb, ch, gr);
                }
                let mut exponents = [0i16; 576];
                {
                    let g = &self.granules[ch][gr];
                    self.exponents_from_scale_factors(g, &mut exponents);
                }
                let granule_end = self.granule_start_bits[ch] + self.granules[ch][gr].part2_3_length;
                self.huffman_decode(&mut gb, ch, gr, &exponents, granule_end);
                // skip to end of this granule's part2_3_length region
                let target = self.granule_start_bits[ch] + self.granules[ch][gr].part2_3_length;
                if gb.get_bits_count() < target {
                    gb.skip_bits(target - gb.get_bits_count());
                }
            }
            if self.hdr.mode == MPA_JSTEREO {
                self.compute_stereo(gr);
            }
            for ch in 0..nb {
                {
                    let mut g = std::mem::take(&mut self.granules[ch][gr]);
                    self.reorder_block(&mut g);
                    self.compute_antialias(&mut g);
                    self.granules[ch][gr] = g;
                }
                self.compute_imdct(ch, gr);
            }
            // record next granule starts (same combined coords for both channels:
            // upstream reads ch0 then ch1 sequentially; part2_3_length of ch1
            // starts right after ch0's region)
            if gr + 1 < nb_granules {
                self.granule_start_bits = [gb.get_bits_count(), gb.get_bits_count()];
            }
        }
        // new reservoir: bytes after consumed granule bits, capped to BACKSTEP
        let consumed_byte = ((gb.get_bits_count() + 7) / 8).max(0) as usize;
        let mut rest: Vec<u8> = if consumed_byte < combined.len() {
            combined[consumed_byte..].to_vec()
        } else {
            Vec::new()
        };
        if rest.len() > BACKSTEP_SIZE {
            rest.drain(..rest.len() - BACKSTEP_SIZE);
        }
        self.reservoir = rest;
        Ok((nb_granules * 18) as i32)
    }
}

fn lsf_sf_expand(sf_in: i32, n1: i32, n2: i32, n3: i32) -> [i32; 4] {
    fn split(sf: &mut i32, n: i32) -> i32 {
        if n == 3 {
            let m = (*sf * 171) >> 9;
            let dst = *sf - 3 * m;
            *sf = m;
            dst
        } else if n == 4 {
            let dst = *sf & 3;
            *sf >>= 2;
            dst
        } else if n == 5 {
            let m = (*sf * 205) >> 10;
            let dst = *sf - 5 * m;
            *sf = m;
            dst
        } else if n == 6 {
            let m = (*sf * 171) >> 10;
            let dst = *sf - 6 * m;
            *sf = m;
            dst
        } else {
            0
        }
    }
    let mut sf = sf_in;
    let s3 = split(&mut sf, n3);
    let s2 = split(&mut sf, n2);
    let s1 = split(&mut sf, n1);
    [sf, s1, s2, s3]
}

pub struct Mp3Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    state: Mp3State,
    leftover: Vec<u8>,
}

impl Mp3Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            state: Mp3State::new(),
            leftover: Vec::new(),
        }
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<Vec<AVFrame>, i32> {
        let mut buf: Vec<u8> = Vec::with_capacity(self.leftover.len() + data.len());
        buf.extend_from_slice(&self.leftover);
        buf.extend_from_slice(data);
        self.leftover.clear();
        let mut frames = Vec::new();
        loop {
            // skip leading zeros (upstream decode_frame skips zero bytes)
            let mut start = 0usize;
            while start < buf.len() && buf[start] == 0 {
                start += 1;
            }
            if start > 0 {
                buf.drain(..start);
            }
            if buf.len() < 4 {
                self.leftover = buf;
                return Ok(frames);
            }
            if &buf[0..3] == b"TAG" {
                // ID3v1 tag: skip whole packet remainder like upstream consumers
                return Ok(frames);
            }
            let header = u32::from_be_bytes(buf[0..4].try_into().unwrap());
            let mut hdr = MpaHeader::default();
            match decode_header(&mut hdr, header) {
                Ok(()) => {}
                Err(1) => {
                    // free format: unsupported
                    return Err(AVERROR_INVALIDDATA);
                }
                Err(_) => {
                    // resync: find next syncword
                    match find_sync(&buf[1..]) {
                        Some(off) => {
                            buf.drain(..off + 1);
                            continue;
                        }
                        None => {
                            self.leftover = buf;
                            return Ok(frames);
                        }
                    }
                }
            }
            if (hdr.frame_size as usize) > buf.len() {
                self.leftover = buf;
                return Ok(frames);
            }
            let frame_bytes = buf[..hdr.frame_size as usize].to_vec();
            self.state.hdr = hdr;
            let nb_frames = self.decode_one_frame(&frame_bytes)?;
            frames.push(nb_frames);
            buf.drain(..hdr.frame_size as usize);
            if buf.is_empty() {
                break;
            }
        }
        Ok(frames)
    }

    fn decode_one_frame(&mut self, frame: &[u8]) -> Result<AVFrame, i32> {
        let hdr = self.state.hdr;
        let mut gb = GetBitContext::init_get_bits(&frame[HEADER_SIZE..]);
        if hdr.error_protection != 0 {
            gb.skip_bits(16); // crc
        }
        let nb_frames = match hdr.layer {
            1 => self.state.decode_layer1(&mut gb),
            2 => {
                let r = self.state.decode_layer2(&mut gb);
                r
            }
            _ => self.state.decode_layer3(&mut gb, &frame[HEADER_SIZE + if hdr.error_protection != 0 { 2 } else { 0 }..])?,
        };
        let nb = hdr.nb_channels as usize;
        let mut out_frame = AVFrame::new();
        out_frame.format = AV_SAMPLE_FMT_FLTP;
        out_frame.channels = hdr.nb_channels;
        out_frame.sample_rate = hdr.sample_rate;
        out_frame.nb_samples = nb_frames * 32;
        out_frame.width = nb_frames * 32;
        out_frame.height = nb_frames * 32;
        out_frame.time_base = AVRational::new(1, hdr.sample_rate.max(1));
        out_frame.channel_layout = if nb == 1 { 0x4 } else { 0x3 };
        for ch in 0..nb {
            let mut pcm = vec![0f32; (nb_frames * 32) as usize];
            for i in 0..nb_frames as usize {
                let mut sb = [0f32; 32];
                for s in 0..32 {
                    sb[s] = self.state.sb_samples[ch][i * SBLIMIT + s];
                }
                let mut chunk = [0f32; 32];
                self.state.synth_filter(ch, &sb, &mut chunk);
                pcm[i * 32..i * 32 + 32].copy_from_slice(&chunk);
            }
            let bytes: Vec<u8> = pcm.iter().flat_map(|v| v.to_le_bytes()).collect();
            out_frame.linesize[ch] = bytes.len() as i32;
            out_frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
        }
        Ok(out_frame)
    }
}

fn find_sync(buf: &[u8]) -> Option<usize> {
    if buf.len() < 2 {
        return None;
    }
    for i in 0..buf.len() - 1 {
        if buf[i] == 0xFF && (buf[i + 1] & 0xE0) == 0xE0 {
            return Some(i);
        }
    }
    None
}

impl Decoder for Mp3Decoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let frames = self.decode_packet(pkt.data())?;
                for f in frames {
                    self.queue.push_back(f);
                }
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
        self.leftover.clear();
        self.state = Mp3State::new();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MP3
    }

    fn name(&self) -> &'static str {
        "mp3"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dct32_testvec() {
        let x: [f32; 32] = std::array::from_fn(|i| ((i * 37 % 11) as f32 - 5.0) * 0.37);
        let mut out = [0f32; 32];
        dct32(&mut out, &x);
    }

    #[test]
    fn header_parse() {
        let mut h = MpaHeader::default();
        // MPEG1 LayerIII 128k 44.1k stereo: 0xFFFB9000 (mode=00)
        decode_header(&mut h, 0xFFFB_9000).unwrap();
        assert_eq!(h.layer, 3);
        assert_eq!(h.sample_rate, 44100);
        assert_eq!(h.nb_channels, 2);
        assert_eq!(h.bit_rate, 128000);
        assert_eq!(h.frame_size, (128 * 144000) / 44100 + 0);
    }
}
