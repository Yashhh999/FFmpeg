//! MP2 (MPEG audio layer 2) encoder and MP2 fixed-point encoder — literal
//! port of `libavcodec/mpegaudioenc.c` (release/9.1).
//!
//! Both encoders share the whole pipeline; `is_fixed` only changes the
//! quantization stage (float `scale_factor_inv_table` vs integer
//! `scale_factor_shift`/`scale_factor_mult`). The analysis filterbank,
//! `idct32` and bit allocation are integer arithmetic and reproduce C's
//! 32-bit `int` semantics (`wrapping_*` where C overflows).
//!
//! Shared MPEG-audio tables live in [`crate::mp3_tables`] (the MP3 decoder's
//! port of `mpegaudiodata.c` / `mpegaudiodsp_data.c`); the encoder-only tables
//! (`quant_snr`, `fixed_smr`, `nb_scale_factors`) are defined here from
//! `mpegaudiotab.h`.
//!
//! The float quantization step is the only non-integer part of the float
//! encoder: `(float)sample * inv_table` is f32, then `(a + 1.0) * steps * 0.5`
//! is evaluated in f64 exactly like the C expression (float promoted to
//! double) and truncated to `int`.

use crate::mp3_tables::{
    ALLOC_TABLE_1, ALLOC_TABLE_3, ALLOC_TABLE_4, BITRATE_TAB, ENWINDOW, FREQ_TAB, QUANT_BITS,
    QUANT_STEPS, SBLIMIT_TABLE,
};
use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::{AV_SAMPLE_FMT_S16, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational};

const FRAC_BITS: u32 = 15;
const WFRAC_BITS: u32 = 14;
const WSHIFT: i32 = (WFRAC_BITS + 15 - FRAC_BITS) as i32;
const SAMPLES_BUF_SIZE: usize = 4096;
const SBLIMIT: usize = 32;
const MPA_MAX_CHANNELS: usize = 2;
const MPA_FRAME_SIZE: usize = 1152;
const FRAC_ONE: i32 = 1 << FRAC_BITS;

const MPA_STEREO: i32 = 0;
const MPA_MONO: i32 = 3;

/// `FIX(a)`.
#[inline]
fn fix(a: f64) -> i32 {
    (a * FRAC_ONE as f64) as i32
}

/// `MUL(a,b)`.
#[inline]
fn mul(a: i32, b: i32) -> i32 {
    (((a as i64) * (b as i64)) >> FRAC_BITS) as i32
}

/// `costab32[]` from `mpegaudiotab.h` (FIX of the exact double constants).
const COSTAB32_D: [f64; 30] = [
    0.54119610014619701222,
    1.3065629648763763537,
    0.50979557910415917998,
    2.5629154477415054814,
    0.89997622313641556513,
    0.60134488693504528634,
    0.5024192861881556782,
    5.1011486186891552563,
    0.78815462345125020249,
    0.64682178335999007679,
    0.56694403481635768927,
    1.0606776859903470633,
    1.7224470982383341955,
    0.52249861493968885462,
    10.19000812354803287,
    0.674808341455005678,
    1.1694399334328846596,
    0.53104259108978413284,
    2.0577810099534108446,
    0.58293496820613388554,
    0.83934964541552681272,
    0.50547095989754364798,
    3.4076084184687189804,
    0.62250412303566482475,
    0.97256823786196078263,
    0.51544730992262455249,
    1.4841646163141661852,
    0.5531038960344445421,
    0.74453627100229857749,
    0.5006029982351962726,
];

/// `bitinv32[]`.
const BITINV32: [usize; 32] = [
    0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30, 1, 17, 9, 25, 5, 21, 13, 29, 3, 19,
    11, 27, 7, 23, 15, 31,
];

/// `quant_snr[]` (`mpegaudiotab.h`).
const QUANT_SNR: [u16; 17] = [
    70, 110, 160, 208, 253, 316, 378, 439, 499, 559, 620, 680, 740, 800, 861, 920, 980,
];

/// `fixed_smr[]` (`mpegaudiotab.h`).
const FIXED_SMR: [f32; SBLIMIT] = [
    30.0, 17.0, 16.0, 10.0, 3.0, 12.0, 8.0, 2.5, 5.0, 5.0, 6.0, 6.0, 5.0, 6.0, 10.0, 6.0, -4.0,
    -10.0, -21.0, -30.0, -42.0, -55.0, -68.0, -75.0, -75.0, -75.0, -75.0, -75.0, -91.0, -107.0,
    -110.0, -108.0,
];

/// `nb_scale_factors[]`.
const NB_SCALE_FACTORS: [u8; 4] = [3, 2, 1, 2];

/// `ff_mpa_alloc_tables[5]` (the encoder's `alloc_table_N` selection).
const ALLOC_TABLES: [&[u8]; 5] = [
    ALLOC_TABLE_1,
    ALLOC_TABLE_1,
    ALLOC_TABLE_3,
    ALLOC_TABLE_3,
    ALLOC_TABLE_4,
];

/// `ff_mpa_l2_select_table` (`mpegaudio.c`).
fn l2_select_table(bitrate: i32, nb_channels: i32, freq: i32, lsf: i32) -> usize {
    let ch_bitrate = bitrate / nb_channels;
    let table = if lsf == 0 {
        if (freq == 48000 && ch_bitrate >= 56) || (ch_bitrate >= 56 && ch_bitrate <= 80) {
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
    };
    table as usize
}

/// `idct32`: 32-point integer IDCT of the analysis filterbank.
fn idct32(out: &mut [i32; 32], tab: &mut [i32; 32], xp: &[i32; 30], sqrt2_half: i32) {
    let mut j = 31i32;
    while j >= 3 {
        tab[j as usize] += tab[(j - 2) as usize];
        j -= 2;
    }

    let mut t = 30i32;
    loop {
        tab[t as usize] += tab[(t - 4) as usize];
        tab[(t + 1) as usize] += tab[(t + 1 - 4) as usize];
        t -= 4;
        if t == 2 {
            break;
        }
    }

    let mut t = 28i32;
    loop {
        for q in 0..4 {
            tab[(t + q) as usize] += tab[(t + q - 8) as usize];
        }
        t -= 8;
        if t == 4 {
            break;
        }
    }

    let mut t = 0i32;
    loop {
        for idx in [3usize, 6, 11, 12, 13, 15] {
            tab[t as usize + idx] = -tab[t as usize + idx];
        }
        t += 16;
        if t == 32 {
            break;
        }
    }

    let mut xpi = 0usize;
    let mut t = 0i32;
    loop {
        let x3 = mul(tab[(t + 16) as usize], sqrt2_half);
        let x4 = tab[t as usize] - x3;
        let x3 = tab[t as usize] + x3;

        let x2 = mul(
            -(tab[(t + 24) as usize] + tab[(t + 8) as usize]),
            sqrt2_half,
        );
        let x1 = mul(tab[(t + 8) as usize] - x2, xp[xpi]);
        let x2 = mul(tab[(t + 8) as usize] + x2, xp[xpi + 1]);

        tab[t as usize] = x3 + x1;
        tab[(t + 8) as usize] = x4 - x2;
        tab[(t + 16) as usize] = x4 + x2;
        tab[(t + 24) as usize] = x3 - x1;
        t += 1;
        if t == 8 {
            break;
        }
    }
    xpi += 2;

    let mut t = 0i32;
    loop {
        let xr = mul(tab[(t + 28) as usize], xp[xpi]);
        tab[(t + 28) as usize] = tab[t as usize] - xr;
        tab[t as usize] = tab[t as usize] + xr;

        let xr = mul(tab[(t + 4) as usize], xp[xpi + 1]);
        tab[(t + 4) as usize] = tab[(t + 24) as usize] - xr;
        tab[(t + 24) as usize] = tab[(t + 24) as usize] + xr;

        let xr = mul(tab[(t + 20) as usize], xp[xpi + 2]);
        tab[(t + 20) as usize] = tab[(t + 8) as usize] - xr;
        tab[(t + 8) as usize] = tab[(t + 8) as usize] + xr;

        let xr = mul(tab[(t + 12) as usize], xp[xpi + 3]);
        tab[(t + 12) as usize] = tab[(t + 16) as usize] - xr;
        tab[(t + 16) as usize] = tab[(t + 16) as usize] + xr;
        t += 1;
        if t == 4 {
            break;
        }
    }
    xpi += 4;

    for i in 0..4usize {
        let xr = mul(tab[30 - i * 4], xp[xpi]);
        tab[30 - i * 4] = tab[i * 4] - xr;
        tab[i * 4] = tab[i * 4] + xr;

        let xr = mul(tab[2 + i * 4], xp[xpi + 1]);
        tab[2 + i * 4] = tab[28 - i * 4] - xr;
        tab[28 - i * 4] = tab[28 - i * 4] + xr;

        let xr = mul(tab[31 - i * 4], xp[xpi]);
        tab[31 - i * 4] = tab[1 + i * 4] - xr;
        tab[1 + i * 4] = tab[1 + i * 4] + xr;

        let xr = mul(tab[3 + i * 4], xp[xpi + 1]);
        tab[3 + i * 4] = tab[29 - i * 4] - xr;
        tab[29 - i * 4] = tab[29 - i * 4] + xr;

        xpi += 2;
    }

    let mut t = 30i32;
    let mut t1 = 1i32;
    loop {
        let xr = mul(tab[t1 as usize], xp[xpi]);
        xpi += 1;
        tab[t1 as usize] = tab[t as usize] - xr;
        tab[t as usize] = tab[t as usize] + xr;
        t -= 2;
        t1 += 2;
        if t < 0 {
            break;
        }
    }

    for i in 0..32usize {
        out[i] = tab[BITINV32[i]];
    }
}

/// `MpegAudioContext` (the fields used by the two encoders).
pub struct Mp2Encoder {
    is_fixed: bool,
    nb_channels: usize,
    lsf: i32,
    bitrate_index: i32,
    freq_index: i32,
    frame_size: i32,
    frame_frac: i32,
    frame_frac_incr: i32,
    do_padding: i32,
    samples_buf: [[i16; SAMPLES_BUF_SIZE]; MPA_MAX_CHANNELS],
    samples_offset: [i32; MPA_MAX_CHANNELS],
    sb_samples: [[[[i32; SBLIMIT]; 12]; 3]; MPA_MAX_CHANNELS],
    scale_factors: [[[u8; 3]; SBLIMIT]; MPA_MAX_CHANNELS],
    scale_code: [[u8; SBLIMIT]; MPA_MAX_CHANNELS],
    sblimit: usize,
    alloc_table: &'static [u8],
    filter_bank: [i16; 512],
    scale_factor_table: [i32; 64],
    scale_diff_table: [u8; 128],
    scale_factor_inv_table: [f32; 64],
    scale_factor_shift: [i8; 64],
    scale_factor_mult: [u16; 64],
    total_quant_bits: [u16; 17],
    costab32: [i32; 30],
    sqrt2_half: i32,
    /// Interleaved s16 FIFO of not-yet-encoded input (`av_audio_fifo` in
    /// `encode.c`): frames are split into 1152-sample units, the tail is
    /// padded with silence on EOF.
    fifo: Vec<i16>,
    sample_rate: i32,
    /// Samples (per channel) emitted so far, used for packet timestamps.
    emitted_samples: u64,
    queue: std::collections::VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Mp2Encoder {
    /// Float MP2 encoder (`ff_mp2_encoder`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_fixed(false)
    }

    /// Fixed-point MP2 encoder (`ff_mp2fixed_encoder`).
    #[must_use]
    pub fn new_fixed() -> Self {
        Self::with_fixed(true)
    }

    fn with_fixed(is_fixed: bool) -> Self {
        Self {
            is_fixed,
            nb_channels: 0,
            lsf: 0,
            bitrate_index: 0,
            freq_index: 0,
            frame_size: 0,
            frame_frac: 0,
            frame_frac_incr: 0,
            do_padding: 0,
            samples_buf: [[0; SAMPLES_BUF_SIZE]; MPA_MAX_CHANNELS],
            samples_offset: [0; MPA_MAX_CHANNELS],
            sb_samples: [[[[0; SBLIMIT]; 12]; 3]; MPA_MAX_CHANNELS],
            scale_factors: [[[0; 3]; SBLIMIT]; MPA_MAX_CHANNELS],
            scale_code: [[0; SBLIMIT]; MPA_MAX_CHANNELS],
            sblimit: 0,
            alloc_table: ALLOC_TABLE_1,
            filter_bank: [0; 512],
            scale_factor_table: [0; 64],
            scale_diff_table: [0; 128],
            scale_factor_inv_table: [0.0; 64],
            scale_factor_shift: [0; 64],
            scale_factor_mult: [0; 64],
            total_quant_bits: [0; 17],
            costab32: [0; 30],
            sqrt2_half: 0,
            fifo: Vec::new(),
            sample_rate: 44100,
            emitted_samples: 0,
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `mpa_encode_init`.
    fn init(&mut self, freq: i32, bit_rate_in: i64, channels: usize) -> Result<(), i32> {
        let mut bitrate = (bit_rate_in / 1000) as i32;
        self.nb_channels = channels;

        /* encoding freq */
        self.lsf = 0;
        let mut i = 0usize;
        loop {
            if i >= 3 {
                return Err(-22); // av_assert1(i < 3) in C
            }
            if FREQ_TAB[i] == freq {
                break;
            }
            if FREQ_TAB[i] / 2 == freq {
                self.lsf = 1;
                break;
            }
            i += 1;
        }
        self.freq_index = i as i32;

        /* encoding bitrate & frequency */
        let lsf = self.lsf as usize;
        let mut bi = 1usize;
        while bi < 15 {
            if BITRATE_TAB[lsf][1][bi] as i32 == bitrate {
                break;
            }
            bi += 1;
        }
        if bi == 15 && bit_rate_in == 0 {
            bi = 14;
            bitrate = BITRATE_TAB[lsf][1][bi] as i32;
        }
        if bi == 15 {
            return Err(-22); // AVERROR(EINVAL)
        }
        self.bitrate_index = bi as i32;

        /* compute total header size & pad bit */
        let a: f32 =
            (((bitrate * 1000 * MPA_FRAME_SIZE as i32) as f32) as f64 / (freq as f64 * 8.0)) as f32;
        self.frame_size = (a as i32) * 8;

        /* frame fractional size to compute padding */
        self.frame_frac = 0;
        self.frame_frac_incr = (((a as f64) - (a as f64).floor()) * 65536.0) as i32;

        /* select the right allocation table */
        let table = l2_select_table(bitrate, self.nb_channels as i32, freq, self.lsf);

        /* number of used subbands */
        self.sblimit = SBLIMIT_TABLE[table] as usize;
        self.alloc_table = ALLOC_TABLES[table];

        for i in 0..MPA_MAX_CHANNELS {
            self.samples_offset[i] = 0;
        }

        for i in 0..257usize {
            let mut v = ENWINDOW[i];
            v = (v + (1 << (16 - WFRAC_BITS - 1))) >> (16 - WFRAC_BITS);
            self.filter_bank[i] = v as i16;
            if (i & 63) != 0 {
                v = -v;
            }
            if i != 0 {
                self.filter_bank[512 - i] = v as i16;
            }
        }

        for i in 0..64usize {
            let mut v = (f64::exp2((3.0 - i as f64) / 3.0) * f64::from(1i32 << 20)) as i32;
            if v <= 0 {
                v = 1;
            }
            self.scale_factor_table[i] = v;
            if self.is_fixed {
                const P: i32 = 15;
                self.scale_factor_shift[i] = (21 - P - (i as i32 / 3)) as i8;
                self.scale_factor_mult[i] =
                    (f64::from(1i32 << P) * f64::exp2((i % 3) as f64 / 3.0)) as u16;
            } else {
                self.scale_factor_inv_table[i] =
                    (f64::exp2((i as f64 - 3.0) / 3.0) / f64::from((1i32 << 20) as f32)) as f32;
            }
        }

        let mut scale_diff_table = [0u8; 128];
        for i in 0..128usize {
            let mut v = i as i32 - 64;
            v = if v <= -3 {
                0
            } else if v < 0 {
                1
            } else if v == 0 {
                2
            } else if v < 3 {
                3
            } else {
                4
            };
            scale_diff_table[i] = v as u8;
        }
        self.scale_diff_table = scale_diff_table;

        for i in 0..17usize {
            let mut v = QUANT_BITS[i];
            if v < 0 {
                v = -v;
            } else {
                v *= 3;
            }
            self.total_quant_bits[i] = (12 * v) as u16;
        }

        for i in 0..30usize {
            self.costab32[i] = fix(COSTAB32_D[i]);
        }
        self.sqrt2_half = fix(std::f64::consts::SQRT_2 * 0.5);
        self.sample_rate = freq;

        Ok(())
    }

    /// `filter` (polyphase synthesis window + 32-point IDCT).
    fn filter(&mut self, ch: usize, samples: &[i16], start: usize, incr: usize) {
        let mut offset = self.samples_offset[ch];
        let mut pos = start;

        for j in 0..36usize {
            /* 32 samples at once */
            for i in 0..32usize {
                self.samples_buf[ch][(offset + (31 - i) as i32) as usize] = samples[pos];
                pos += incr;
            }

            /* filter */
            let mut tmp = [0i32; 64];
            for i in 0..64usize {
                let base = offset as usize + i;
                let mut sum = self.samples_buf[ch][base] as i32 * self.filter_bank[i] as i32;
                for k in 1..8usize {
                    sum = sum.wrapping_add(
                        self.samples_buf[ch][base + k * 64] as i32
                            * self.filter_bank[i + k * 64] as i32,
                    );
                }
                tmp[i] = sum;
            }

            let mut tmp1 = [0i32; 32];
            tmp1[0] = tmp[16] >> WSHIFT;
            for i in 1..=16usize {
                tmp1[i] = (tmp[i + 16] + tmp[16 - i]) >> WSHIFT;
            }
            for i in 17..=31usize {
                tmp1[i] = (tmp[i + 16] - tmp[80 - i]) >> WSHIFT;
            }

            let mut out = [0i32; 32];
            let costab = self.costab32;
            idct32(&mut out, &mut tmp1, &costab, self.sqrt2_half);

            for t in 0..32usize {
                self.sb_samples[ch][j / 12][j % 12][t] = out[t];
            }

            /* advance of 32 samples */
            offset -= 32;
            /* handle the wrap around */
            if offset < 0 {
                let sb = &mut self.samples_buf[ch];
                sb.copy_within(0..(512 - 32), SAMPLES_BUF_SIZE - (512 - 32));
                offset = (SAMPLES_BUF_SIZE - 512) as i32;
            }
        }
        self.samples_offset[ch] = offset;
    }

    /// `compute_scale_factors` (free function in C, reading the static tables).
    fn compute_scale_factors(&mut self, ch: usize) {
        let sblimit = self.sblimit;
        for j in 0..sblimit {
            let mut sf = [0u8; 3];
            for i in 0..3usize {
                /* find the max absolute value */
                let mut vmax = self.sb_samples[ch][i][0][j].wrapping_abs();
                for k in 1..12usize {
                    let v = self.sb_samples[ch][i][k][j].wrapping_abs();
                    if v > vmax {
                        vmax = v;
                    }
                }
                /* compute the scale factor index using log 2 computations */
                let index = if vmax > 1 {
                    let n = 31 - (vmax as u32).leading_zeros() as i32; // av_log2
                    let mut index = (21 - n) * 3 - 3;
                    if index >= 0 {
                        while vmax <= self.scale_factor_table[(index + 1) as usize] {
                            index += 1;
                        }
                    } else {
                        index = 0; /* very unlikely case of overflow */
                    }
                    index
                } else {
                    62 /* value 63 is not allowed */
                };
                sf[i] = index as u8;
            }

            /* compute the transmission factor: are the scale factors close? */
            let d1 = self.scale_diff_table[(sf[0] as i32 - sf[1] as i32 + 64) as usize];
            let d2 = self.scale_diff_table[(sf[1] as i32 - sf[2] as i32 + 64) as usize];

            /* handle the 25 cases (switch (d1 * 5 + d2)) */
            let code = match d1 as i32 * 5 + d2 as i32 {
                0 | 4 | 19 | 20 | 24 => 0,
                1 | 2 | 21 | 22 => {
                    sf[2] = sf[1];
                    3
                }
                3 | 23 => {
                    sf[1] = sf[2];
                    3
                }
                5 | 9 | 14 => {
                    sf[1] = sf[0];
                    1
                }
                6 | 7 | 10 | 11 | 12 => {
                    sf[2] = sf[0];
                    sf[1] = sf[0];
                    2
                }
                13 | 18 => {
                    sf[1] = sf[2];
                    sf[0] = sf[2];
                    2
                }
                15 | 16 | 17 => {
                    sf[2] = sf[1];
                    sf[0] = sf[1];
                    2
                }
                8 => {
                    if sf[0] > sf[2] {
                        sf[0] = sf[2];
                    }
                    sf[2] = sf[0];
                    sf[1] = sf[0];
                    2
                }
                _ => {
                    // av_assert2(0); cannot happen
                    0
                }
            };
            self.scale_code[ch][j] = code;
            self.scale_factors[ch][j] = sf;
        }
    }

    /// `compute_bit_allocation`: returns `(frame_size_bytes, padding_bits)`.
    fn compute_bit_allocation(
        &mut self,
        smr1: &[[i16; SBLIMIT]; MPA_MAX_CHANNELS],
        bit_alloc: &mut [[u8; SBLIMIT]; MPA_MAX_CHANNELS],
    ) -> (u32, i32) {
        const SB_NOTALLOCATED: u8 = 0;
        const SB_ALLOCATED: u8 = 1;
        const SB_NOMORE: u8 = 2;

        let mut smr = *smr1;
        let mut subband_status = [[SB_NOTALLOCATED; SBLIMIT]; MPA_MAX_CHANNELS];
        *bit_alloc = [[0u8; SBLIMIT]; MPA_MAX_CHANNELS];

        /* compute frame size and padding */
        let mut max_frame_size = self.frame_size;
        self.frame_frac += self.frame_frac_incr;
        if self.frame_frac >= 65536 {
            self.frame_frac -= 65536;
            self.do_padding = 1;
            max_frame_size += 8;
        } else {
            self.do_padding = 0;
        }

        /* compute the header + bit alloc size */
        let mut current_frame_size = 32i32;
        let mut j = 0usize;
        for _ in 0..self.sblimit {
            let incr = self.alloc_table[j] as i32;
            current_frame_size += incr * self.nb_channels as i32;
            j += 1 << incr;
        }

        loop {
            /* look for the subband with the largest signal to mask ratio */
            let mut max_sb: i32 = -1;
            let mut max_ch: i32 = -1;
            let mut max_smr: i32 = i32::MIN;
            for ch in 0..self.nb_channels {
                for i in 0..self.sblimit {
                    if smr[ch][i] as i32 > max_smr && subband_status[ch][i] != SB_NOMORE {
                        max_smr = smr[ch][i] as i32;
                        max_sb = i as i32;
                        max_ch = ch as i32;
                    }
                }
            }
            if max_sb < 0 {
                break;
            }
            let (max_ch, max_sb) = (max_ch as usize, max_sb as usize);

            /* find alloc table entry */
            let mut j = 0usize;
            for _ in 0..max_sb {
                j += 1 << self.alloc_table[j];
            }

            let incr = if subband_status[max_ch][max_sb] == SB_NOTALLOCATED {
                /* nothing was coded for this band: add the necessary bits */
                let mut incr =
                    2 + NB_SCALE_FACTORS[self.scale_code[max_ch][max_sb] as usize] as i32 * 6;
                incr += self.total_quant_bits[self.alloc_table[j + 1] as usize] as i32;
                incr
            } else {
                /* increments bit allocation */
                let b = bit_alloc[max_ch][max_sb] as usize;
                self.total_quant_bits[self.alloc_table[j + b + 1] as usize] as i32
                    - self.total_quant_bits[self.alloc_table[j + b] as usize] as i32
            };

            if current_frame_size + incr <= max_frame_size {
                /* can increase size */
                bit_alloc[max_ch][max_sb] += 1;
                let b = bit_alloc[max_ch][max_sb] as usize;
                current_frame_size += incr;
                /* decrease smr by the resolution we added */
                smr[max_ch][max_sb] = (smr1[max_ch][max_sb] as i32
                    - QUANT_SNR[self.alloc_table[j + b] as usize] as i32)
                    as i16;
                /* max allocation size reached ? */
                if b == (1usize << self.alloc_table[j]) - 1 {
                    subband_status[max_ch][max_sb] = SB_NOMORE;
                } else {
                    subband_status[max_ch][max_sb] = SB_ALLOCATED;
                }
            } else {
                /* cannot increase the size of this subband */
                subband_status[max_ch][max_sb] = SB_NOMORE;
            }
        }
        let padding = max_frame_size - current_frame_size;
        debug_assert!(padding >= 0);
        ((max_frame_size / 8) as u32, padding)
    }

    /// `encode_subbands` (quantization and bit packing).
    fn encode_subbands(
        &self,
        p: &mut PutBitContext,
        bit_alloc: &[[u8; SBLIMIT]; MPA_MAX_CHANNELS],
        is_fixed: bool,
    ) {
        for k in 0..3usize {
            for l in (0..12).step_by(3) {
                let mut j = 0usize;
                for i in 0..self.sblimit {
                    let bit_alloc_bits = self.alloc_table[j];
                    for ch in 0..self.nb_channels {
                        let b = bit_alloc[ch][i] as usize;
                        if b != 0 {
                            /* we encode 3 sub band samples of the same sub band at a time */
                            let qindex = self.alloc_table[j + b] as usize;
                            let steps = QUANT_STEPS[qindex];
                            let mut q = [0i32; 3];

                            for m in 0..3usize {
                                let sample = self.sb_samples[ch][k][l + m][i];
                                /* divide by scale factor */
                                if !is_fixed {
                                    let a = sample as f32
                                        * self.scale_factor_inv_table
                                            [self.scale_factors[ch][i][k] as usize];
                                    // C: (int)((a + 1.0) * steps * 0.5) with `a` float
                                    // promoted to double for the arithmetic.
                                    q[m] = ((a as f64 + 1.0) * steps as f64 * 0.5) as i32;
                                } else {
                                    let e = self.scale_factors[ch][i][k] as usize;
                                    let shift = self.scale_factor_shift[e] as i32;
                                    let mult = self.scale_factor_mult[e] as i32;

                                    /* normalize to P bits */
                                    let mut q1 = if shift < 0 {
                                        sample.wrapping_shl((-shift) as u32)
                                    } else {
                                        sample >> shift
                                    };
                                    q1 = q1.wrapping_mul(mult) >> 15;
                                    q1 = q1.wrapping_add(1 << 15);
                                    if q1 < 0 {
                                        q1 = 0;
                                    }
                                    q[m] = ((q1 as u32).wrapping_mul(steps as u32) >> 16) as i32;
                                }
                                if q[m] >= steps {
                                    q[m] = steps - 1;
                                }
                            }
                            let bits = QUANT_BITS[qindex];
                            if bits < 0 {
                                /* group the 3 values to save bits */
                                p.put_bits(-bits, (q[0] + steps * (q[1] + steps * q[2])) as u64);
                            } else {
                                p.put_bits(bits, q[0] as u64);
                                p.put_bits(bits, q[1] as u64);
                                p.put_bits(bits, q[2] as u64);
                            }
                        }
                    }
                    /* next subband in alloc table */
                    j += 1 << bit_alloc_bits;
                }
            }
        }
    }

    /// `encode_frame`.
    fn encode_frame(
        &self,
        buf_size: usize,
        bit_alloc: &[[u8; SBLIMIT]; MPA_MAX_CHANNELS],
        padding: i32,
    ) -> Vec<u8> {
        let mut p = PutBitContext::with_capacity(buf_size);

        /* header */
        p.put_bits(12, 0xfff);
        p.put_bits(1, (1 - self.lsf) as u64); /* 1 = MPEG-1 ID, 0 = MPEG-2 lsf ID */
        p.put_bits(2, (4 - 2) as u64); /* layer 2 */
        p.put_bits(1, 1); /* no error protection */
        p.put_bits(4, self.bitrate_index as u64);
        p.put_bits(2, self.freq_index as u64);
        p.put_bits(1, self.do_padding as u64); /* use padding */
        p.put_bits(1, 0); /* private_bit */
        p.put_bits(
            2,
            if self.nb_channels == 2 {
                MPA_STEREO
            } else {
                MPA_MONO
            } as u64,
        );
        p.put_bits(2, 0); /* mode_ext */
        p.put_bits(1, 0); /* no copyright */
        p.put_bits(1, 1); /* original */
        p.put_bits(2, 0); /* no emphasis */

        /* bit allocation */
        let mut j = 0usize;
        for i in 0..self.sblimit {
            let bit_alloc_bits = self.alloc_table[j];
            for ch in 0..self.nb_channels {
                p.put_bits(bit_alloc_bits as i32, bit_alloc[ch][i] as u64);
            }
            j += 1 << bit_alloc_bits;
        }

        /* scale codes */
        for i in 0..self.sblimit {
            for ch in 0..self.nb_channels {
                if bit_alloc[ch][i] != 0 {
                    p.put_bits(2, self.scale_code[ch][i] as u64);
                }
            }
        }

        /* scale factors */
        for i in 0..self.sblimit {
            for ch in 0..self.nb_channels {
                if bit_alloc[ch][i] != 0 {
                    let sf = &self.scale_factors[ch][i];
                    match self.scale_code[ch][i] {
                        0 => p.put_bits(
                            18,
                            ((sf[0] as u64) << 12 | (sf[1] as u64) << 6 | sf[2] as u64) as u64,
                        ),
                        3 | 1 => p.put_bits(12, ((sf[0] as u64) << 6 | sf[2] as u64) as u64),
                        2 => p.put_bits(6, sf[0] as u64),
                        _ => {}
                    }
                }
            }
        }

        self.encode_subbands(&mut p, bit_alloc, self.is_fixed);

        debug_assert_eq!(buf_size as i32 * 8 - p.put_bits_count(), padding);

        /* flush */
        p.flush_put_bits();

        /* padding */
        let mut out = p.finish();
        out.resize(buf_size, 0);
        out
    }

    /// One `mpa_encode_frame`: encode 1152 interleaved samples.
    fn encode_one_frame(&mut self, samples: &[i16]) -> Vec<u8> {
        let mut smr = [[0i16; SBLIMIT]; MPA_MAX_CHANNELS];
        let mut bit_alloc = [[0u8; SBLIMIT]; MPA_MAX_CHANNELS];

        for i in 0..self.nb_channels {
            self.filter(i, samples, i, self.nb_channels);
        }

        for i in 0..self.nb_channels {
            self.compute_scale_factors(i);
        }
        for i in 0..self.nb_channels {
            for k in 0..self.sblimit {
                smr[i][k] = (FIXED_SMR[k] * 10.0) as i16;
            }
        }

        let (frame_size, padding) = self.compute_bit_allocation(&smr, &mut bit_alloc);
        self.encode_frame(frame_size as usize, &bit_alloc, padding)
    }

    fn drain_frames(&mut self) {
        let frame_samples = MPA_FRAME_SIZE * self.nb_channels;
        while self.fifo.len() >= frame_samples {
            let samples: Vec<i16> = self.fifo.drain(..frame_samples).collect();
            let data = self.encode_one_frame(&samples);
            let mut pkt = AVPacket::new(&data);
            pkt.pts = self.emitted_samples as i64;
            pkt.duration = MPA_FRAME_SIZE as i64;
            pkt.time_base = AVRational::new(1, self.sample_rate.max(1));
            self.emitted_samples += MPA_FRAME_SIZE as u64;
            self.queue.push_back(pkt);
        }
    }
}

impl Default for Mp2Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder for Mp2Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels;
        if !(1..=2).contains(&channels) || par.sample_rate <= 0 {
            return Err(-22);
        }
        self.init(par.sample_rate, par.bit_rate, channels as usize)?;
        self.fifo.clear();
        self.emitted_samples = 0;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&rustmpeg_util::AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                // encode.c pads the tail with silence at EOF.
                let frame_samples = MPA_FRAME_SIZE * self.nb_channels;
                if !self.fifo.is_empty() {
                    self.fifo.resize(frame_samples, 0);
                    self.drain_frames();
                }
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if f.format != AV_SAMPLE_FMT_S16 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let plane = f.plane(0);
                let n = plane.len() / 2;
                self.fifo.extend(
                    plane[..n * 2]
                        .chunks_exact(2)
                        .map(|c| i16::from_le_bytes([c[0], c[1]])),
                );
                self.drain_frames();
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MP2
    }

    fn name(&self) -> &'static str {
        if self.is_fixed { "mp2fixed" } else { "mp2" }
    }
}

// The encoder keeps the C static tables' scratch state; nothing else.

impl Mp2Encoder {
    /// Sample rate configured by `open` (upstream `avctx->sample_rate`).
    #[must_use]
    pub fn sample_rate(&self) -> i32 {
        self.sample_rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_par::ChannelLayout;

    fn par(sample_rate: i32, channels: i32, bit_rate: i64) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP2);
        p.sample_rate = sample_rate;
        p.bit_rate = bit_rate;
        p.ch_layout = ChannelLayout {
            mask: if channels == 2 { 0x3 } else { 0x4 },
            nb_channels: channels,
        };
        p
    }

    #[test]
    fn init_rejects_unknown_sample_rate() {
        let mut e = Mp2Encoder::new();
        assert_eq!(e.open(&par(12345, 2, 192000)).unwrap_err(), -22);
    }

    #[test]
    fn init_rejects_unknown_bitrate() {
        let mut e = Mp2Encoder::new();
        assert_eq!(e.open(&par(44100, 2, 123000)).unwrap_err(), -22);
    }

    #[test]
    fn unset_bitrate_defaults_to_index_14() {
        let mut e = Mp2Encoder::new();
        e.open(&par(44100, 2, 0)).unwrap();
        assert_eq!(e.bitrate_index, 14);
    }

    #[test]
    fn halved_sample_rate_selects_lsf() {
        let mut e = Mp2Encoder::new();
        e.open(&par(22050, 1, 64000)).unwrap();
        assert_eq!(e.lsf, 1);
        assert_eq!(e.freq_index, 0);
        // lsf always selects allocation table 4 (sblimit 30)
        assert_eq!(e.sblimit, 30);
    }
}
