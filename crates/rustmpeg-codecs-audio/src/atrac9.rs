//! ATRAC9 decoder, clean-room port of FFmpeg release/9.1
//! `libavcodec/atrac9dec.c` (+ `atrac9tab.h` tables in `atrac9_tables.rs`).
//!
//! Supported (everything upstream decodes):
//! - all six channel configurations from extradata (mono, dual mono,
//!   stereo, 5.1, 7.1, quad),
//! - all sample rates / frame sizes in `at9_tab_sri_frame_log2`
//!   (64/128/256-sample frames),
//! - superframes of 1 or 4 frames (`avg_frame_size` from extradata),
//! - scalefactor coding modes 0..4, gradient modes 0..3, band extension
//!   modes 0..4 with the noise generator, intensity stereo.
//!
//! Output is `AV_SAMPLE_FMT_FLTP` (one f32 plane per channel), like
//! upstream. There is no polyphase filterbank stage in `atrac9dec.c`:
//! the synthesis is just the windowed IMDCT overlap-add, which is what
//! this port implements.
//!
//! # Float-exactness notes
//!
//! The inverse MDCT is the literal `ff_tx_mdct_inv` (`tx_template.c`) with
//! the split-radix `fft##_ns` sub-transform and `ff_tx_mdct_gen_exp`
//! twiddles; the overlap-add is `ff_vector_fmul_window_c`, and the band
//! extension noise is `av_bmg_get` on the same lagged-Fibonacci PRNG
//! (`av_lfg_init` + `av_lfg_get`). All float math is f32/f64 in the same
//! operation order as the C, so the output matches FFmpeg's portable C
//! path bit for bit. FFmpeg's x86 AVX2 assembly FFT/MDCT path produces
//! slightly different floats (observed max difference ~9e-8 against the C
//! path on the embedded sample) and is not reproduced here.
//!
//! # Extradata
//!
//! 12 bytes, as upstream: `u32le version` (0..2), then the 8-byte
//! configuration word `0xFE | samplerate_idx:4 | block_config:3 |
//! verification:1 | avg_frame_size-1:11 | superframe_idx:2` (big-endian
//! bit order) plus 4 reserved bytes. `block_align` comes from the
//! container.
//!
//! # Truncation / malformed input
//!
//! The bit reader zero-fills past the end (checked mode), and every
//! bitstream-derived index is range-checked by construction exactly as
//! in the C. Errors are reported as `AVERROR_INVALIDDATA`, never panics.

#[path = "atrac9_tables.rs"]
mod tables;

use tables::{
    at9_band_ext_scales_m0, at9_band_ext_scales_m2, at9_band_ext_scales_m3,
    at9_band_ext_scales_m4, at9_coeffs_tab, at9_huffman_coeffs, at9_huffman_sf_signed,
    at9_huffman_sf_unsigned, at9_q_unit_to_coeff_cnt, at9_q_unit_to_coeff_idx,
    at9_q_unit_to_codebookidx, at9_quant_step_coarse, at9_quant_step_fine, at9_sfb_a_tab,
    at9_sfb_b_tab, at9_scalefactor_c, at9_tab_b_dist, at9_tab_band_ext_cnt,
    at9_tab_band_ext_group, at9_tab_band_ext_lengths, at9_tab_band_q_unit_map,
    at9_tab_samplerates, at9_tab_sf_weights, at9_tab_sri_frame_log2, at9_tab_sri_max_bands,
};

use rustmpeg_bitstream::{sign_extend32, GetBitContext, VlcTable};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ATRAC9;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AvMd5, AVBuffer, AVFrame, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA,
    AV_SAMPLE_FMT_FLTP,
};
use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// Block layout (atrac9tab.h at9_block_layout)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockType {
    Sce,
    Cpe,
    Lfe,
}

struct BlockConfig {
    channel_layout: u64,
    types: [BlockType; 5],
    plane_map: [[usize; 2]; 5],
    count: usize,
}

// AV_CH_LAYOUT_MONO = 0x4, STEREO = 0x3, 5POINT1 = 0x3F, 7POINT1 = 0xFF,
// QUAD = 0x33.
static AT9_BLOCK_LAYOUT: [BlockConfig; 6] = [
    // Mono
    BlockConfig {
        channel_layout: 0x4,
        types: [BlockType::Sce; 5],
        plane_map: [[0; 2]; 5],
        count: 1,
    },
    // Dual mono
    BlockConfig {
        channel_layout: 0x3,
        types: [
            BlockType::Sce,
            BlockType::Sce,
            BlockType::Sce,
            BlockType::Sce,
            BlockType::Sce,
        ],
        plane_map: [[0, 0], [1, 0], [0, 0], [0, 0], [0, 0]],
        count: 2,
    },
    // Stereo
    BlockConfig {
        channel_layout: 0x3,
        types: [
            BlockType::Cpe,
            BlockType::Sce,
            BlockType::Sce,
            BlockType::Sce,
            BlockType::Sce,
        ],
        plane_map: [[0, 1], [0, 0], [0, 0], [0, 0], [0, 0]],
        count: 1,
    },
    // 5.1
    BlockConfig {
        channel_layout: 0x3F,
        types: [
            BlockType::Cpe,
            BlockType::Sce,
            BlockType::Lfe,
            BlockType::Cpe,
            BlockType::Sce,
        ],
        plane_map: [[0, 1], [2, 0], [3, 0], [4, 5], [0, 0]],
        count: 4,
    },
    // 7.1
    BlockConfig {
        channel_layout: 0xFF,
        types: [
            BlockType::Cpe,
            BlockType::Sce,
            BlockType::Lfe,
            BlockType::Cpe,
            BlockType::Cpe,
        ],
        plane_map: [[0, 1], [2, 0], [3, 0], [4, 5], [6, 7]],
        count: 5,
    },
    // Quad
    BlockConfig {
        channel_layout: 0x33,
        types: [
            BlockType::Cpe,
            BlockType::Cpe,
            BlockType::Sce,
            BlockType::Sce,
            BlockType::Sce,
        ],
        plane_map: [[0, 1], [2, 3], [0, 0], [0, 0], [0, 0]],
        count: 2,
    },
];

// ---------------------------------------------------------------------------
// MDCT / FFT (literal port of libavutil tx_template.c: ff_tx_mdct_inv +
// ff_tx_fft##_ns split-radix sub-transform, for the C codelet path)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct Cpx {
    re: f32,
    im: f32,
}

/// `CMUL(dre, dim, are, aim, bre, bim)`.
#[inline]
fn cmul(are: f32, aim: f32, bre: f32, bim: f32) -> (f32, f32) {
    (are * bre - aim * bim, are * bim + aim * bre)
}

/// `BF(x, y, a, b)` returns `(x, y) = (a - b, a + b)`.
#[inline]
fn bf(a: f32, b: f32) -> (f32, f32) {
    (a - b, a + b)
}

fn fft2_ns(b: &mut [Cpx]) {
    let (tre, d0re) = bf(b[0].re, b[1].re);
    let (tim, d0im) = bf(b[0].im, b[1].im);
    b[0].re = d0re;
    b[0].im = d0im;
    b[1] = Cpx { re: tre, im: tim };
}

fn fft4_ns(b: &mut [Cpx]) {
    let (t3, t1) = bf(b[0].re, b[1].re);
    let (t8, t6) = bf(b[3].re, b[2].re);
    let (d2re, d0re) = bf(t1, t6);
    let (t4, t2) = bf(b[0].im, b[1].im);
    let (t7, t5) = bf(b[2].im, b[3].im);
    let (d3im, d1im) = bf(t4, t8);
    let (d3re, d1re) = bf(t3, t7);
    let (d2im, d0im) = bf(t2, t5);
    b[2].re = d2re;
    b[0].re = d0re;
    b[3].im = d3im;
    b[1].im = d1im;
    b[3].re = d3re;
    b[1].re = d1re;
    b[2].im = d2im;
    b[0].im = d0im;
}

/// `BUTTERFLIES(a0, a1, a2, a3)` from tx_template.c; `t1`, `t2`, `t5`, `t6`
/// are inputs produced by earlier steps.
#[allow(clippy::too_many_arguments)]
fn butterflies(
    z: &mut [Cpx],
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    t1: f32,
    t2: f32,
    t5_in: f32,
    t6_in: f32,
) {
    let r0 = z[a0].re;
    let i0 = z[a0].im;
    let r1 = z[a1].re;
    let i1 = z[a1].im;
    let (t3, t5) = bf(t5_in, t1);
    let (a2re, a0re) = bf(r0, t5);
    let (a3im, a1im) = bf(i1, t3);
    let (t4, t6) = bf(t2, t6_in);
    let (a3re, a1re) = bf(r1, t4);
    let (a2im, a0im) = bf(i0, t6);
    z[a2].re = a2re;
    z[a0].re = a0re;
    z[a3].im = a3im;
    z[a1].im = a1im;
    z[a3].re = a3re;
    z[a1].re = a1re;
    z[a2].im = a2im;
    z[a0].im = a0im;
}

/// `TRANSFORM(a0, a1, a2, a3, wre, wim)`.
#[allow(clippy::too_many_arguments)]
fn transform(z: &mut [Cpx], a0: usize, a1: usize, a2: usize, a3: usize, wre: f32, wim: f32) {
    let (t1, t2) = cmul(z[a2].re, z[a2].im, wre, -wim);
    let (t5, t6) = cmul(z[a3].re, z[a3].im, wre, wim);
    butterflies(z, a0, a1, a2, a3, t1, t2, t5, t6);
}

fn fft8_ns(b: &mut [Cpx], tab8: &[f32]) {
    fft4_ns(&mut b[0..4]);
    let (t1, d5re) = bf(b[4].re, -b[5].re);
    let (t2, d5im) = bf(b[4].im, -b[5].im);
    let (t5, d7re) = bf(b[6].re, -b[7].re);
    let (t6, d7im) = bf(b[6].im, -b[7].im);
    b[5].re = d5re;
    b[5].im = d5im;
    b[7].re = d7re;
    b[7].im = d7im;
    butterflies(b, 0, 2, 4, 6, t1, t2, t5, t6);
    transform(b, 1, 3, 5, 7, tab8[1], tab8[1]);
}

fn fft16_ns(b: &mut [Cpx], tabs: &[Vec<f32>]) {
    let cos = &tabs[4];
    let (c1, c2, c3) = (cos[1], cos[2], cos[3]);
    fft8_ns(&mut b[0..8], &tabs[3]);
    fft4_ns(&mut b[8..12]);
    fft4_ns(&mut b[12..16]);
    let t1 = b[8].re;
    let t2 = b[8].im;
    let t5 = b[12].re;
    let t6 = b[12].im;
    butterflies(b, 0, 4, 8, 12, t1, t2, t5, t6);
    transform(b, 2, 6, 10, 14, c2, c2);
    transform(b, 1, 5, 9, 13, c1, c3);
    transform(b, 3, 7, 11, 15, c3, c1);
}

/// `ff_tx_fft_sr_combine`.
fn sr_combine(z: &mut [Cpx], cos: &[f32], len: usize) {
    let o1 = 2 * len;
    let o2 = 4 * len;
    let o3 = 6 * len;
    let mut base = 0usize;
    let mut cbase = 0usize;
    let mut k = 0usize;
    while k < len {
        // wim = cos + o1 - 7 - 8*(k/4), indexed wim[7] .. wim[0].
        let w = o1 - 7 - 2 * k;
        transform(z, base, o1 + base, o2 + base, o3 + base, cos[cbase], cos[w + 7]);
        transform(z, base + 2, o1 + base + 2, o2 + base + 2, o3 + base + 2, cos[cbase + 2], cos[w + 5]);
        transform(z, base + 4, o1 + base + 4, o2 + base + 4, o3 + base + 4, cos[cbase + 4], cos[w + 3]);
        transform(z, base + 6, o1 + base + 6, o2 + base + 6, o3 + base + 6, cos[cbase + 6], cos[w + 1]);

        transform(z, base + 1, o1 + base + 1, o2 + base + 1, o3 + base + 1, cos[cbase + 1], cos[w + 6]);
        transform(z, base + 3, o1 + base + 3, o2 + base + 3, o3 + base + 3, cos[cbase + 3], cos[w + 4]);
        transform(z, base + 5, o1 + base + 5, o2 + base + 5, o3 + base + 5, cos[cbase + 5], cos[w + 2]);
        transform(z, base + 7, o1 + base + 7, o2 + base + 7, o3 + base + 7, cos[cbase + 7], cos[w]);

        base += 8;
        cbase += 8;
        k += 4;
    }
}

/// `ff_tx_fft##_ns` for any power-of-two length (split radix).
fn fft_ns(b: &mut [Cpx], tabs: &[Vec<f32>]) {
    let n = b.len();
    match n {
        2 => fft2_ns(b),
        4 => fft4_ns(b),
        8 => fft8_ns(b, &tabs[3]),
        16 => fft16_ns(b, tabs),
        _ => {
            let n2 = n / 2;
            let n4 = n / 4;
            fft_ns(&mut b[..n2], tabs);
            fft_ns(&mut b[2 * n4..3 * n4], tabs);
            fft_ns(&mut b[3 * n4..4 * n4], tabs);
            let log = n.trailing_zeros() as usize;
            sr_combine(b, &tabs[log], n4 >> 1);
        }
    }
}

/// `split_radix_permutation` (libavutil/tx.c).
fn split_radix_permutation(i: i32, len: i32, inv: i32) -> i32 {
    let mut len = len >> 1;
    if len <= 1 {
        return i & 1;
    }
    if i & len == 0 {
        return split_radix_permutation(i, len, inv) * 2;
    }
    len >>= 1;
    split_radix_permutation(i, len, inv) * 4 + 1 - 2 * (((i & len) == 0) as i32 ^ inv)
}

/// Inverse MDCT exactly as `av_tx_init(AV_TX_FLOAT_MDCT, inv=1, n,
/// scale=1/32768)` + `ff_tx_mdct_inv` on the portable C path.
struct Mdct {
    n: usize,
    /// `s->map`, already doubled for the inverse transform.
    map: Vec<usize>,
    exp: Vec<Cpx>,
    /// Twiddle cosine tables indexed by log2(FFT length).
    tabs: Vec<Vec<f32>>,
    scratch: Vec<Cpx>,
}

impl Mdct {
    fn new(n: usize) -> Self {
        let fft_len = n >> 1;
        let inv = 1i32;
        let map: Vec<usize> = (0..fft_len)
            .map(|i| {
                let p = split_radix_permutation(i as i32, fft_len as i32, inv);
                ((-p) & (fft_len as i32 - 1)) as usize
            })
            .collect();

        // ff_tx_tab_<len>[i] = cos(i * 2*M_PI/len) as TXSample, i < len/4,
        // with a trailing zero.
        let max_log = fft_len.trailing_zeros() as usize;
        let mut tabs: Vec<Vec<f32>> = vec![Vec::new(); max_log + 1];
        for log in 3..=max_log {
            let len = 1usize << log;
            let freq = 2.0 * std::f64::consts::PI / len as f64;
            let mut t: Vec<f32> = (0..len / 4).map(|i| (i as f64 * freq).cos() as f32).collect();
            t.push(0.0);
            tabs[log] = t;
        }

        // ff_tx_mdct_gen_exp (scale > 0).
        let len4 = n >> 1;
        let scale_d = 1.0f64 / 32768.0;
        let theta = 1.0 / 8.0;
        let scale = scale_d.abs().sqrt();
        let mut exp = vec![Cpx::default(); 2 * len4];
        for i in 0..len4 {
            let alpha = std::f64::consts::FRAC_PI_2 * (i as f64 + theta) / len4 as f64;
            exp[len4 + i] = Cpx {
                re: (alpha.cos() * scale) as f32,
                im: (alpha.sin() * scale) as f32,
            };
        }
        for i in 0..len4 {
            exp[i] = exp[len4 + map[i]];
        }

        let map = map.iter().map(|&k| k << 1).collect();

        Mdct {
            n,
            map,
            exp,
            tabs,
            scratch: vec![Cpx::default(); fft_len],
        }
    }

    /// `ff_tx_mdct_inv`: `src` is `n` coefficients, `dst` is `n` samples.
    fn imdct(&mut self, dst: &mut [f32], src: &[f32]) {
        let len2 = self.n >> 1;
        let len4 = self.n >> 2;
        let z = &mut self.scratch;
        for i in 0..len2 {
            let k = self.map[i];
            let tmp = Cpx {
                re: src[len2 * 2 - 1 - k],
                im: src[k],
            };
            let (re, im) = cmul(tmp.re, tmp.im, self.exp[i].re, self.exp[i].im);
            z[i] = Cpx { re, im };
        }

        fft_ns(z, &self.tabs);

        for i in 0..len4 {
            let i0 = len4 + i;
            let i1 = len4 - i - 1;
            let src1 = Cpx {
                re: z[i1].im,
                im: z[i1].re,
            };
            let src0 = Cpx {
                re: z[i0].im,
                im: z[i0].re,
            };
            let (re, im) = cmul(src1.re, src1.im, self.exp[len2 + i1].im, self.exp[len2 + i1].re);
            z[i1].re = re;
            z[i0].im = im;
            let (re, im) = cmul(src0.re, src0.im, self.exp[len2 + i0].im, self.exp[len2 + i0].re);
            z[i0].re = re;
            z[i1].im = im;
        }

        for i in 0..len2 {
            dst[2 * i] = z[i].re;
            dst[2 * i + 1] = z[i].im;
        }
    }
}

// ---------------------------------------------------------------------------
// Lagged Fibonacci PRNG (libavutil/lfg.c) and Box-Muller noise
// ---------------------------------------------------------------------------

struct Lfg {
    state: [u32; 64],
    index: u32,
}

impl Lfg {
    /// `av_lfg_init(c, seed)`: MD5-derived state, first 8 words stay zero.
    /// C reuses one 16-byte buffer: `av_md5_sum(tmp, tmp, 16)` leaves the
    /// digest in `tmp`, and the next round only overwrites `tmp[0..5]`, so
    /// bytes 5..15 carry over from the previous digest.
    fn init(seed: u32) -> Self {
        let mut state = [0u32; 64];
        let mut tmp = [0u8; 16];
        for i in (8..64).step_by(4) {
            tmp[0..4].copy_from_slice(&seed.to_le_bytes());
            tmp[4] = i as u8;
            let d = AvMd5::digest(&tmp);
            tmp = d;
            for k in 0..4 {
                state[i + k] = u32::from_le_bytes([d[4 * k], d[4 * k + 1], d[4 * k + 2], d[4 * k + 3]]);
            }
        }
        Lfg { state, index: 0 }
    }

    /// `av_lfg_get`.
    fn get(&mut self) -> u32 {
        let idx = (self.index & 63) as usize;
        let a = self.state[idx.wrapping_sub(24) & 63]
            .wrapping_add(self.state[idx.wrapping_sub(55) & 63]);
        self.state[idx] = a;
        self.index = self.index.wrapping_add(1);
        a
    }

    /// `av_bmg_get`.
    fn bmg(&mut self) -> [f64; 2] {
        let mut x1;
        let mut x2;
        let mut w;
        loop {
            x1 = 2.0 / f64::from(u32::MAX) * f64::from(self.get()) - 1.0;
            x2 = 2.0 / f64::from(u32::MAX) * f64::from(self.get()) - 1.0;
            w = x1 * x1 + x2 * x2;
            if w < 1.0 {
                break;
            }
        }
        w = ((-2.0 * w.ln()) / w).sqrt();
        [x1 * w, x2 * w]
    }
}

// ---------------------------------------------------------------------------
// Decoder state (ATRAC9ChannelData / ATRAC9BlockData / ATRAC9Context)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ChannelData {
    band_ext: i32,
    q_unit_cnt: i32,
    band_ext_data: [i32; 4],
    scalefactors: [i32; 31],
    scalefactors_prev: [i32; 31],
    precision_coarse: [i32; 30],
    precision_fine: [i32; 30],
    precision_mask: [i32; 30],
    codebookset: [i32; 30],
    q_coeffs_coarse: [i32; 256],
    q_coeffs_fine: [i32; 256],
    coeffs: [f32; 256],
    prev_win: [f32; 128],
}

impl Default for ChannelData {
    fn default() -> Self {
        ChannelData {
            band_ext: 0,
            q_unit_cnt: 0,
            band_ext_data: [0; 4],
            scalefactors: [0; 31],
            scalefactors_prev: [0; 31],
            precision_coarse: [0; 30],
            precision_fine: [0; 30],
            precision_mask: [0; 30],
            codebookset: [0; 30],
            q_coeffs_coarse: [0; 256],
            q_coeffs_fine: [0; 256],
            coeffs: [0.0; 256],
            prev_win: [0.0; 128],
        }
    }
}

#[derive(Clone, Default)]
struct BlockData {
    channel: [ChannelData; 2],
    band_count: i32,
    q_unit_cnt: i32,
    q_unit_cnt_prev: i32,
    stereo_q_unit: i32,
    has_band_ext: i32,
    has_band_ext_data: i32,
    band_ext_q_unit: i32,
    grad_mode: i32,
    grad_boundary: i32,
    gradient: [i32; 31],
    cpe_base_channel: i32,
    is_signs: [i32; 30],
    reusable: i32,
}

/// Scalefactor / coefficient VLCs (atrac9_init_static).
struct Vlcs {
    sf: [[Option<VlcTable>; 8]; 2],
    coeff: [[[Option<VlcTable>; 4]; 8]; 2],
}

fn build_vlc(entries: &[[u8; 2]], nb_codes: usize, offset: i32) -> Result<VlcTable, i32> {
    let lens: Vec<i8> = entries[..nb_codes].iter().map(|e| e[1] as i8).collect();
    let syms: Vec<i32> = entries[..nb_codes]
        .iter()
        .map(|e| i32::from(e[0]))
        .collect();
    VlcTable::init_from_lengths(8, &lens, Some(&syms), offset)
}

impl Vlcs {
    fn new() -> Result<Self, i32> {
        let mut sf: [[Option<VlcTable>; 8]; 2] = std::array::from_fn(|_| std::array::from_fn(|_| None));
        let mut coeff: [[[Option<VlcTable>; 4]; 8]; 2] =
            std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| None)));

        // Unsigned scalefactor VLCs.
        let mut pos = 0usize;
        for len in 1..7 {
            let hf = at9_huffman_sf_unsigned[len];
            sf[0][len] = Some(build_vlc(&at9_sfb_a_tab[pos..], hf.size, 0)?);
            pos += hf.size;
        }
        // Signed scalefactor VLCs (symbols offset by -16).
        let mut pos = 0usize;
        for len in 2..6 {
            let hf = at9_huffman_sf_signed[len];
            sf[1][len] = Some(build_vlc(&at9_sfb_b_tab[pos..], hf.size, -16)?);
            pos += hf.size;
        }
        // Coefficient VLCs.
        let mut pos = 0usize;
        for i in 0..2 {
            for j in 2..8 {
                for k in i..4 {
                    let hf = at9_huffman_coeffs[i][j][k];
                    coeff[i][j][k] = Some(build_vlc(&at9_coeffs_tab[pos..], hf.size, 0)?);
                    pos += hf.size;
                }
            }
        }

        Ok(Vlcs { sf, coeff })
    }
}

/// `av_clip_uintp2_c`.
#[inline]
fn clip_uintp2(a: i32, p: u32) -> i32 {
    if p >= 31 {
        a
    } else {
        a.clamp(0, (1i32 << p) - 1)
    }
}

/// `av_zero_extend`.
#[inline]
fn zero_extend(x: i32, bits: i32) -> i32 {
    if bits >= 32 {
        x
    } else {
        x & ((1i32 << bits) - 1)
    }
}

fn parse_gradient(
    alloc_curve: &[[u8; 48]; 48],
    b: &mut BlockData,
    gb: &mut GetBitContext,
) -> Result<(), i32> {
    b.grad_mode = gb.get_bits(2) as i32;
    let (grad_range, grad_value) = if b.grad_mode != 0 {
        (
            [gb.get_bits(5) as i32, 31],
            [gb.get_bits(5) as i32, 31],
        )
    } else {
        (
            [gb.get_bits(6) as i32, gb.get_bits(6) as i32 + 1],
            [gb.get_bits(5) as i32, gb.get_bits(5) as i32],
        )
    };
    b.grad_boundary = gb.get_bits(4) as i32;

    if grad_range[0] >= grad_range[1] || grad_range[1] > 31 {
        return Err(AVERROR_INVALIDDATA);
    }
    if b.grad_boundary > b.q_unit_cnt {
        return Err(AVERROR_INVALIDDATA);
    }

    let values = grad_value[1] - grad_value[0];
    let sign = 1 - 2 * i32::from(values < 0);
    let base = grad_value[0] + sign;
    let scale = values.abs().wrapping_sub(1) as f32 / 31.0f32;
    let curve = &alloc_curve[(grad_range[1] - grad_range[0] - 1) as usize];

    for i in 0..=b.q_unit_cnt as usize {
        b.gradient[i] = grad_value[usize::from(i >= grad_range[0] as usize)];
    }
    for i in grad_range[0]..grad_range[1] {
        let idx = (i - grad_range[0]) as usize;
        b.gradient[i as usize] = base + sign * (scale * f32::from(curve[idx])) as i32;
    }

    Ok(())
}

impl BlockData {
    fn calc_precision(&mut self, ch: usize) {
        let q_unit_cnt = self.q_unit_cnt;
        let grad_mode = self.grad_mode;
        let grad_boundary = self.grad_boundary;
        let gradient = self.gradient;

        {
            let c = &mut self.channel[ch];
            c.precision_mask = [0; 30];
            for i in 1..q_unit_cnt as usize {
                let delta = (c.scalefactors[i] - c.scalefactors[i - 1]).abs().wrapping_sub(1);
                if delta > 0 {
                    let neg = usize::from(c.scalefactors[i - 1] > c.scalefactors[i]);
                    c.precision_mask[i - neg] += delta.min(5);
                }
            }
        }

        if grad_mode != 0 {
            for i in 0..q_unit_cnt as usize {
                let c = &mut self.channel[ch];
                c.precision_coarse[i] = c.scalefactors[i];
                c.precision_coarse[i] += c.precision_mask[i] - gradient[i];
                if c.precision_coarse[i] < 0 {
                    continue;
                }
                match grad_mode {
                    1 => c.precision_coarse[i] >>= 1,
                    2 => c.precision_coarse[i] = (3 * c.precision_coarse[i]) >> 3,
                    3 => c.precision_coarse[i] >>= 2,
                    _ => {}
                }
            }
        } else {
            for i in 0..q_unit_cnt as usize {
                let c = &mut self.channel[ch];
                c.precision_coarse[i] = c.scalefactors[i] - gradient[i];
            }
        }

        let c = &mut self.channel[ch];
        for i in 0..q_unit_cnt as usize {
            c.precision_coarse[i] = c.precision_coarse[i].max(1);
        }
        for i in 0..grad_boundary as usize {
            c.precision_coarse[i] += 1;
        }
        for i in 0..q_unit_cnt as usize {
            c.precision_fine[i] = 0;
            if c.precision_coarse[i] > 15 {
                c.precision_fine[i] = c.precision_coarse[i].min(30) - 15;
                c.precision_coarse[i] = 15;
            }
        }
    }

    fn calc_codebook_idx(&mut self, ch: usize, samplerate_idx: i32) {
        let q_unit_cnt = self.channel[ch].q_unit_cnt;
        let c = &mut self.channel[ch];
        let last_sf = c.scalefactors[q_unit_cnt as usize];

        c.codebookset = [0; 30];

        if q_unit_cnt <= 1 {
            return;
        }
        if samplerate_idx > 7 {
            return;
        }

        c.scalefactors[q_unit_cnt as usize] = c.scalefactors[q_unit_cnt as usize - 1];

        let mut avg = 0;
        if q_unit_cnt > 12 {
            for i in 0..12 {
                avg += c.scalefactors[i];
            }
            avg = (avg + 6) / 12;
        }

        for i in 8..q_unit_cnt as usize {
            let prev = c.scalefactors[i - 1];
            let cur = c.scalefactors[i];
            let next = c.scalefactors[i + 1];
            let min = prev.min(next);
            if cur - min >= 3 || 2 * cur - prev - next >= 3 {
                c.codebookset[i] = 1;
            }
        }

        for i in 12..q_unit_cnt as usize {
            let cur = c.scalefactors[i];
            let cnd = i32::from(at9_q_unit_to_coeff_cnt[i] == 16);
            let min = c.scalefactors[i + 1].min(c.scalefactors[i - 1]);
            if c.codebookset[i] != 0 {
                continue;
            }
            c.codebookset[i] = i32::from((cur - min) >= 2 && cur >= (avg - cnd));
        }

        c.scalefactors[q_unit_cnt as usize] = last_sf;
    }

    fn read_coeffs_coarse(&mut self, ch: usize, gb: &mut GetBitContext, vlcs: &Vlcs, sri: i32) {
        let max_prec = if sri > 7 { 1 } else { 7 };
        let c = &mut self.channel[ch];
        c.q_coeffs_coarse = [0; 256];

        for i in 0..c.q_unit_cnt as usize {
            let coff = at9_q_unit_to_coeff_idx[i] as usize;
            let bands = at9_q_unit_to_coeff_cnt[i] as usize;
            let prec = c.precision_coarse[i] + 1;

            if prec <= max_prec {
                let cb = c.codebookset[i] as usize;
                let cbi = at9_q_unit_to_codebookidx[i] as usize;
                let tab = vlcs.coeff[cb][prec as usize][cbi].as_ref();
                let huff = at9_huffman_coeffs[cb][prec as usize][cbi];
                let groups = bands >> huff.value_cnt_pow;

                for g in 0..groups {
                    let mut val = match tab {
                        Some(t) => t.get_vlc2(gb, 2) as u16,
                        None => 0,
                    };
                    for k in 0..huff.value_cnt as usize {
                        c.q_coeffs_coarse[coff + g * huff.value_cnt as usize + k] =
                            sign_extend32(u32::from(val), huff.value_bits);
                        val >>= huff.value_bits;
                    }
                }
            } else {
                for j in 0..bands {
                    c.q_coeffs_coarse[coff + j] = sign_extend32(gb.get_bits(prec) as u32, prec);
                }
            }
        }
    }

    fn read_coeffs_fine(&mut self, ch: usize, gb: &mut GetBitContext) {
        let c = &mut self.channel[ch];
        c.q_coeffs_fine = [0; 256];

        for i in 0..c.q_unit_cnt as usize {
            let start = at9_q_unit_to_coeff_idx[i] as usize;
            let end = at9_q_unit_to_coeff_idx[i + 1] as usize;
            let len = c.precision_fine[i] + 1;

            if c.precision_fine[i] <= 0 {
                continue;
            }

            for j in start..end {
                c.q_coeffs_fine[j] = sign_extend32(gb.get_bits(len) as u32, len);
            }
        }
    }

    fn dequantize(&mut self, ch: usize) {
        let c = &mut self.channel[ch];
        c.coeffs = [0.0; 256];

        for i in 0..c.q_unit_cnt as usize {
            let start = at9_q_unit_to_coeff_idx[i] as usize;
            let end = at9_q_unit_to_coeff_idx[i + 1] as usize;

            let coarse_c = at9_quant_step_coarse[c.precision_coarse[i] as usize];
            let fine_c = at9_quant_step_fine[c.precision_fine[i] as usize];

            for j in start..end {
                let vc = c.q_coeffs_coarse[j] as f32 * coarse_c;
                let vf = c.q_coeffs_fine[j] as f32 * fine_c;
                c.coeffs[j] = vc + vf;
            }
        }
    }

    fn read_scalefactors(
        &mut self,
        gb: &mut GetBitContext,
        ch: usize,
        first_in_pkt: bool,
        sf_vlc: &[[Option<VlcTable>; 8]; 2],
    ) -> Result<(), i32> {
        const MODE_MAP: [[usize; 4]; 2] = [[0, 1, 2, 3], [0, 2, 3, 4]];
        let mode = MODE_MAP[ch][gb.get_bits(2) as usize];
        let band_ext_q_unit = self.band_ext_q_unit as usize;
        let q_unit_cnt_prev = self.q_unit_cnt_prev as usize;

        self.channel[ch].scalefactors = [0; 31];

        if first_in_pkt && (mode == 4 || (mode == 3 && ch == 0)) {
            return Err(AVERROR_INVALIDDATA);
        }

        match mode {
            0 => {
                // VLC delta offset.
                let sf_weights = at9_tab_sf_weights[gb.get_bits(3) as usize];
                let base = gb.get_bits(5) as i32;
                let len = gb.get_bits(2) as i32 + 3;
                let tab = sf_vlc[0][len as usize].as_ref();

                let c = &mut self.channel[ch];
                c.scalefactors[0] = gb.get_bits(len) as i32;
                for i in 1..band_ext_q_unit {
                    let d = tab.map_or(0, |t| t.get_vlc2(gb, 1));
                    let val = c.scalefactors[i - 1] + d;
                    c.scalefactors[i] = zero_extend(val, len);
                }
                for i in 0..band_ext_q_unit {
                    c.scalefactors[i] += base - i32::from(sf_weights[i]);
                }
            }
            1 => {
                // CLC offset.
                let len = gb.get_bits(2) as i32 + 2;
                let base = if len < 5 { gb.get_bits(5) as i32 } else { 0 };
                let c = &mut self.channel[ch];
                for i in 0..band_ext_q_unit {
                    c.scalefactors[i] = base + gb.get_bits(len) as i32;
                }
            }
            2 | 4 => {
                // VLC distance to baseline.
                let (baseline, baseline_len) = if mode == 4 {
                    (self.channel[ch].scalefactors_prev, q_unit_cnt_prev)
                } else if ch == 1 {
                    (self.channel[0].scalefactors, band_ext_q_unit)
                } else {
                    (self.channel[ch].scalefactors_prev, q_unit_cnt_prev)
                };
                let len = gb.get_bits(2) as i32 + 2;
                let unit_cnt = band_ext_q_unit.min(baseline_len);
                let tab = sf_vlc[1][len as usize].as_ref();
                let c = &mut self.channel[ch];
                for i in 0..unit_cnt {
                    let dist = tab.map_or(0, |t| t.get_vlc2(gb, 1));
                    c.scalefactors[i] = baseline[i] + dist;
                }
                for i in unit_cnt..band_ext_q_unit {
                    c.scalefactors[i] = gb.get_bits(5) as i32;
                }
            }
            _ => {
                // mode 3: VLC offset with baseline.
                let (baseline, baseline_len) = if ch == 1 {
                    (self.channel[0].scalefactors, band_ext_q_unit)
                } else {
                    (self.channel[ch].scalefactors_prev, q_unit_cnt_prev)
                };
                let base = gb.get_bits(5) as i32 - (1 << (5 - 1));
                let len = gb.get_bits(2) as i32 + 1;
                let unit_cnt = band_ext_q_unit.min(baseline_len);
                let tab = sf_vlc[0][len as usize].as_ref();
                let c = &mut self.channel[ch];
                c.scalefactors[0] = gb.get_bits(len) as i32;
                for i in 1..unit_cnt {
                    let d = tab.map_or(0, |t| t.get_vlc2(gb, 1));
                    let val = c.scalefactors[i - 1] + d;
                    c.scalefactors[i] = zero_extend(val, len);
                }
                for i in 0..unit_cnt {
                    c.scalefactors[i] += base + baseline[i];
                }
                for i in unit_cnt..band_ext_q_unit {
                    c.scalefactors[i] = gb.get_bits(5) as i32;
                }
            }
        }

        let c = &mut self.channel[ch];
        for i in 0..band_ext_q_unit {
            if c.scalefactors[i] < 0 || c.scalefactors[i] > 31 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        c.scalefactors_prev = c.scalefactors;
        Ok(())
    }

    fn apply_intensity_stereo(&mut self, stereo: bool) {
        if !stereo {
            return;
        }
        if self.q_unit_cnt <= self.stereo_q_unit {
            return;
        }
        let base = self.cpe_base_channel as usize;
        let (lo, hi) = self.channel.split_at_mut(1);
        let (src, dst) = if base == 0 {
            (&lo[0].coeffs, &mut hi[0].coeffs)
        } else {
            (&hi[0].coeffs, &mut lo[0].coeffs)
        };
        for i in self.stereo_q_unit as usize..self.q_unit_cnt as usize {
            let sign = self.is_signs[i] as f32;
            let start = at9_q_unit_to_coeff_idx[i] as usize;
            let end = at9_q_unit_to_coeff_idx[i + 1] as usize;
            for j in start..end {
                dst[j] = sign * src[j];
            }
        }
    }

    fn apply_scalefactors(&mut self, stereo: bool) {
        let q_unit_cnt = self.q_unit_cnt;
        for i in 0..=usize::from(stereo) {
            let c = &mut self.channel[i];
            for j in 0..q_unit_cnt as usize {
                let start = at9_q_unit_to_coeff_idx[j] as usize;
                let end = at9_q_unit_to_coeff_idx[j + 1] as usize;
                let scalefactor = c.scalefactors[j];
                let scale = at9_scalefactor_c[scalefactor as usize];
                for k in start..end {
                    c.coeffs[k] *= scale;
                }
            }
        }
    }

    fn apply_band_extension(&mut self, stereo: bool, lfg: &mut Lfg) {
        let q_unit_cnt = self.q_unit_cnt as usize;
        // Upstream indexes at9_tab_band_ext_group[q_unit_cnt - 13] directly;
        // parse_band_ext has already validated 13..=20 for every reachable
        // call, but a malformed stream must never panic.
        let Some(group) = q_unit_cnt
            .checked_sub(13)
            .and_then(|i| at9_tab_band_ext_group.get(i))
        else {
            return;
        };
        let g_units: [usize; 4] = [q_unit_cnt, group[0] as usize, group[1] as usize, (group[1] as usize).max(22)];
        let g_bins: [usize; 4] = [
            at9_q_unit_to_coeff_idx[g_units[0]] as usize,
            at9_q_unit_to_coeff_idx[g_units[1]] as usize,
            at9_q_unit_to_coeff_idx[g_units[2]] as usize,
            at9_q_unit_to_coeff_idx[g_units[3]] as usize,
        ];
        let ext_band = group[2] as usize;

        for ch in 0..=usize::from(stereo) {
            let c = &mut self.channel[ch];

            // Mirror the spectrum.
            for i in 0..3 {
                for j in 0..(g_bins[i + 1] - g_bins[i]) {
                    c.coeffs[g_bins[i] + j] = c.coeffs[g_bins[i] - j - 1];
                }
            }

            match c.band_ext {
                0 => {
                    let mut sf = [0.0f32; 6];
                    let l = g_units[3] - g_units[0] - 1;
                    let n_start = at9_q_unit_to_coeff_idx[g_units[3] - 1] as usize;
                    let n_cnt = at9_q_unit_to_coeff_cnt[g_units[3] - 1] as usize;
                    match ext_band {
                        3 => {
                            sf[0] = at9_band_ext_scales_m0[0][0][c.band_ext_data[0] as usize];
                            sf[1] = at9_band_ext_scales_m0[0][1][c.band_ext_data[0] as usize];
                            sf[2] = at9_band_ext_scales_m0[0][2][c.band_ext_data[1] as usize];
                            sf[3] = at9_band_ext_scales_m0[0][3][c.band_ext_data[2] as usize];
                            sf[4] = at9_band_ext_scales_m0[0][4][c.band_ext_data[3] as usize];
                        }
                        4 => {
                            sf[0] = at9_band_ext_scales_m0[1][0][c.band_ext_data[0] as usize];
                            sf[1] = at9_band_ext_scales_m0[1][1][c.band_ext_data[0] as usize];
                            sf[2] = at9_band_ext_scales_m0[1][2][c.band_ext_data[1] as usize];
                            sf[3] = at9_band_ext_scales_m0[1][3][c.band_ext_data[2] as usize];
                            sf[4] = at9_band_ext_scales_m0[1][4][c.band_ext_data[3] as usize];
                        }
                        5 => {
                            sf[0] = at9_band_ext_scales_m0[2][0][c.band_ext_data[0] as usize];
                            sf[1] = at9_band_ext_scales_m0[2][1][c.band_ext_data[1] as usize];
                            sf[2] = at9_band_ext_scales_m0[2][2][c.band_ext_data[1] as usize];
                        }
                        _ => {}
                    }
                    // C writes sf[l] with l <= 5 for every reachable case;
                    // guard anyway so malformed data can never panic.
                    if let Some(slot) = sf.get_mut(l) {
                        *slot = at9_scalefactor_c[c.scalefactors[g_units[0]] as usize];
                    }

                    fill_with_noise(lfg, c, n_start, n_cnt);
                    scale_band_ext_coeffs(c, &sf, g_units[0], g_units[3]);
                }
                1 => {
                    let mut sf = [0.0f32; 6];
                    for i in g_units[0]..g_units[3] {
                        // sf has 6 entries; the C writes out of bounds if the
                        // extension spans more than 6 units (unreachable for
                        // validated streams), so guard it here.
                        if let Some(slot) = sf.get_mut(i - g_units[0]) {
                            *slot = at9_scalefactor_c[c.scalefactors[i] as usize];
                        }
                    }
                    fill_with_noise(lfg, c, g_bins[0], g_bins[3] - g_bins[0]);
                    scale_band_ext_coeffs(c, &sf, g_units[0], g_units[3]);
                }
                2 => {
                    let g_sf = [
                        at9_band_ext_scales_m2[c.band_ext_data[0] as usize],
                        at9_band_ext_scales_m2[c.band_ext_data[1] as usize],
                    ];
                    for i in 0..2 {
                        for j in g_bins[i]..g_bins[i + 1] {
                            c.coeffs[j] *= g_sf[i];
                        }
                    }
                }
                3 => {
                    let mut scale = at9_band_ext_scales_m3[c.band_ext_data[0] as usize][0];
                    let mut rate = at9_band_ext_scales_m3[c.band_ext_data[1] as usize][1];
                    rate = 2.0f64.powf(f64::from(rate)) as f32;
                    for i in g_bins[0]..g_bins[3] {
                        scale *= rate;
                        c.coeffs[i] *= scale;
                    }
                }
                _ => {
                    // case 4
                    let m = at9_band_ext_scales_m4[c.band_ext_data[0] as usize];
                    let g_sf = [0.7079468f32 * m, 0.5011902f32 * m, 0.3548279f32 * m];
                    for i in 0..3 {
                        for j in g_bins[i]..g_bins[i + 1] {
                            c.coeffs[j] *= g_sf[i];
                        }
                    }
                }
            }
        }
    }
}

fn scale_band_ext_coeffs(c: &mut ChannelData, sf: &[f32; 6], s_unit: usize, e_unit: usize) {
    for i in s_unit..e_unit {
        let start = at9_q_unit_to_coeff_idx[i] as usize;
        let end = at9_q_unit_to_coeff_idx[i + 1] as usize;
        let scale = sf.get(i - s_unit).copied().unwrap_or(0.0);
        for j in start..end {
            c.coeffs[j] *= scale;
        }
    }
}

fn fill_with_noise(lfg: &mut Lfg, c: &mut ChannelData, start: usize, count: usize) {
    let mut maxval = 0.0f32;
    let mut i = 0;
    while i < count {
        let tmp = lfg.bmg();
        c.coeffs[start + i] = tmp[0] as f32;
        c.coeffs[start + i + 1] = tmp[1] as f32;
        let m = tmp[0].abs().max(tmp[1].abs()).max(f64::from(maxval));
        maxval = m as f32;
        i += 2;
    }
    for i in 0..count {
        c.coeffs[start + i] /= maxval;
    }
}

/// `ff_vector_fmul_window_c`.
fn vector_fmul_window(dst: &mut [f32], src0: &[f32], src1: &[f32], win: &[f32], len: usize) {
    // C advances dst/win/src0 by len; dst[i] and dst[j] below are the i and
    // j accesses of the offset pointers.
    for i in 0..len {
        let j = len - 1 - i;
        let s0 = src0[i];
        let s1 = src1[j];
        let wi = win[i];
        let wj = win[len + j];
        dst[i] = s0 * wj - s1 * wi;
        dst[len + j] = s0 * wi + s1 * wj;
    }
}

struct Atrac9Context {
    vlcs: Vlcs,
    block: [BlockData; 5],
    lfg: Lfg,
    frame_log2: i32,
    avg_frame_size: i32,
    frame_count: i32,
    samplerate_idx: i32,
    block_config: usize,
    alloc_curve: [[u8; 48]; 48],
    imdct_win: [f32; 256],
    mdct: Mdct,
    temp: [f32; 256],
}

impl Atrac9Context {
    fn new(
        samplerate_idx: i32,
        block_config: usize,
        avg_frame_size: i32,
        frame_count: i32,
    ) -> Result<Self, i32> {
        let frame_log2 = i32::from(at9_tab_sri_frame_log2[samplerate_idx as usize]);
        let mdct = Mdct::new(1usize << frame_log2);

        let mut imdct_win = [0.0f32; 256];
        let len = 1usize << frame_log2;
        for (i, slot) in imdct_win.iter_mut().enumerate().take(len) {
            let sidx = (i as f32 + 0.5f32) / len as f32;
            let eidx = (len as f32 - i as f32 - 0.5f32) / len as f32;
            let s_c = ((f64::from(sidx) * std::f64::consts::PI - std::f64::consts::FRAC_PI_2)
                as f32)
                .sin()
                * 0.5f32
                + 0.5f32;
            let e_c = ((f64::from(eidx) * std::f64::consts::PI - std::f64::consts::FRAC_PI_2)
                as f32)
                .sin()
                * 0.5f32
                + 0.5f32;
            *slot = s_c / (s_c * s_c + e_c * e_c);
        }

        let mut alloc_curve = [[0u8; 48]; 48];
        let alloc_c_len = at9_tab_b_dist.len();
        for i in 1..=alloc_c_len {
            for j in 0..i {
                alloc_curve[i - 1][j] = at9_tab_b_dist[(j * alloc_c_len) / i];
            }
        }

        Ok(Atrac9Context {
            vlcs: Vlcs::new()?,            block: std::array::from_fn(|_| BlockData::default()),
            lfg: Lfg::init(0xFBAD_F00D),
            frame_log2,
            avg_frame_size,
            frame_count,
            samplerate_idx,
            block_config,
            alloc_curve,
            imdct_win,
            mdct,
            temp: [0.0; 256],
        })
    }

    /// `atrac9_decode_block`, with the frame planes passed separately.
    fn decode_block(
        &mut self,
        gb: &mut GetBitContext,
        block_idx: usize,
        out: &mut [Vec<f32>],
        frame_idx: usize,
    ) -> Result<(), i32> {
        let cfg_idx = self.block_config;
        let cfg = &AT9_BLOCK_LAYOUT[cfg_idx];
        let stereo = cfg.types[block_idx] == BlockType::Cpe;
        let sri = self.samplerate_idx;

        let b = &mut self.block[block_idx];
        decode_block_inner(
            b,
            gb,
            block_idx,
            out,
            frame_idx,
            stereo,
            &self.vlcs,
            &mut self.lfg,
            &mut self.mdct,
            &self.alloc_curve,
            &self.imdct_win,
            &mut self.temp,
            sri,
            cfg,
        )
    }
}

/// `atrac9_decode_block` body (free function so the context fields can be
/// borrowed independently, like the C pointer-based implementation).
#[allow(clippy::too_many_arguments)]
fn decode_block_inner(
    b: &mut BlockData,
    gb: &mut GetBitContext,
    block_idx: usize,
    out: &mut [Vec<f32>],
    frame_idx: usize,
    stereo: bool,
    vlcs: &Vlcs,
    lfg: &mut Lfg,
    mdct: &mut Mdct,
    alloc_curve: &[[u8; 48]; 48],
    imdct_win: &[f32; 256],
    temp: &mut [f32; 256],
    sri: i32,
    cfg: &BlockConfig,
) -> Result<(), i32> {
    let first_in_pkt = gb.get_bits1() == 0;
    let reuse_params = gb.get_bits1() != 0;

    if cfg.types[block_idx] == BlockType::Lfe {
        let precision = if reuse_params { 8 } else { 4 };
        {
            let c = &mut b.channel[0];
            c.q_unit_cnt = 2;
            b.q_unit_cnt = 2;

            c.scalefactors = [0; 31];
            c.q_coeffs_fine = [0; 256];
            c.q_coeffs_coarse = [0; 256];

            for i in 0..2usize {
                c.scalefactors[i] = gb.get_bits(5) as i32;
                c.precision_coarse[i] = precision;
                c.precision_fine[i] = 0;
            }
            for i in 0..2usize {
                let start = at9_q_unit_to_coeff_idx[i] as usize;
                let end = at9_q_unit_to_coeff_idx[i + 1] as usize;
                let prec = c.precision_coarse[i];
                for j in start..end {
                    c.q_coeffs_coarse[j] = gb.get_bits(prec + 1) as i32;
                }
            }
        }
        b.dequantize(0);
        b.apply_scalefactors(false);
        do_imdct(b, out, frame_idx, stereo, block_idx, mdct, imdct_win, temp, cfg);
        return Ok(());
    }

    if first_in_pkt && reuse_params {
        return Err(AVERROR_INVALIDDATA);
    }

    // Band parameters.
    if !reuse_params {
        let min_band_count = if sri > 7 { 1 } else { 3 };
        b.reusable = 0;
        b.band_count = gb.get_bits(4) as i32 + min_band_count;
        b.q_unit_cnt = i32::from(at9_tab_band_q_unit_map[b.band_count as usize]);

        b.band_ext_q_unit = b.q_unit_cnt;
        b.stereo_q_unit = b.q_unit_cnt;

        if b.band_count > i32::from(at9_tab_sri_max_bands[sri as usize]) {
            return Err(AVERROR_INVALIDDATA);
        }

        if stereo {
            let stereo_band = gb.get_bits(4) as i32 + min_band_count;
            if stereo_band > b.band_count {
                return Err(AVERROR_INVALIDDATA);
            }
            b.stereo_q_unit = i32::from(at9_tab_band_q_unit_map[stereo_band as usize]);
        }

        b.has_band_ext = gb.get_bits1() as i32;
        if b.has_band_ext != 0 {
            let ext_band = gb.get_bits(4) as i32 + min_band_count;
            if ext_band < b.band_count {
                return Err(AVERROR_INVALIDDATA);
            }
            b.band_ext_q_unit = i32::from(at9_tab_band_q_unit_map[ext_band as usize]);
        }
        b.reusable = 1;
    }
    if b.reusable == 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    // Calculate bit alloc gradient.
    parse_gradient(alloc_curve, b, gb)?;

    // IS data.
    b.cpe_base_channel = 0;
    if stereo {
        b.cpe_base_channel = gb.get_bits1() as i32;
        if gb.get_bits1() != 0 {
            for i in b.stereo_q_unit as usize..b.q_unit_cnt as usize {
                b.is_signs[i] = 1 - 2 * gb.get_bits1() as i32;
            }
        } else {
            b.is_signs = [1; 30];
        }
    }

    // Band extension.
    parse_band_ext(b, gb, stereo)?;

    // Scalefactors.
    for i in 0..=usize::from(stereo) {
        b.channel[i].q_unit_cnt = if i as i32 == b.cpe_base_channel {
            b.q_unit_cnt
        } else {
            b.stereo_q_unit
        };
        b.read_scalefactors(gb, i, first_in_pkt, &vlcs.sf)?;
        b.calc_precision(i);
        b.calc_codebook_idx(i, sri);
        b.read_coeffs_coarse(i, gb, vlcs, sri);
        b.read_coeffs_fine(i, gb);
        b.dequantize(i);
    }

    b.q_unit_cnt_prev = if b.has_band_ext != 0 {
        b.band_ext_q_unit
    } else {
        b.q_unit_cnt
    };

    b.apply_intensity_stereo(stereo);
    b.apply_scalefactors(stereo);

    if b.has_band_ext != 0 && b.has_band_ext_data != 0 {
        b.apply_band_extension(stereo, lfg);
    }

    do_imdct(b, out, frame_idx, stereo, block_idx, mdct, imdct_win, temp, cfg);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn do_imdct(
    b: &mut BlockData,
    out: &mut [Vec<f32>],
    frame_idx: usize,
    stereo: bool,
    block_idx: usize,
    mdct: &mut Mdct,
    imdct_win: &[f32; 256],
    temp: &mut [f32; 256],
    cfg: &BlockConfig,
) {
    let wsize = mdct.n;
    for i in 0..=usize::from(stereo) {
        let dst_idx = cfg.plane_map[block_idx][i];
        let offset = wsize * frame_idx;

        mdct.imdct(temp, &b.channel[i].coeffs);
        vector_fmul_window(
            &mut out[dst_idx][offset..offset + wsize],
            &b.channel[i].prev_win,
            temp,
            imdct_win,
            wsize >> 1,
        );
        b.channel[i].prev_win[..wsize >> 1].copy_from_slice(&temp[wsize >> 1..wsize]);
    }
}

/// `parse_band_ext`.
fn parse_band_ext(b: &mut BlockData, gb: &mut GetBitContext, stereo: bool) -> Result<(), i32> {
    let mut ext_band = 0usize;

    if b.has_band_ext != 0 {
        if b.q_unit_cnt < 13 || b.q_unit_cnt > 20 {
            return Err(AVERROR_INVALIDDATA);
        }
        ext_band = at9_tab_band_ext_group[(b.q_unit_cnt - 13) as usize][2] as usize;
        if stereo {
            let v = gb.get_bits(2) as i32;
            b.channel[1].band_ext = if ext_band > 2 { v } else { 4 };
        } else {
            gb.skip_bits1();
        }
    }

    b.has_band_ext_data = gb.get_bits1() as i32;
    if b.has_band_ext_data == 0 {
        return Ok(());
    }

    if b.has_band_ext == 0 {
        gb.skip_bits(2);
        let n = gb.get_bits(5);
        gb.skip_bits_long(n as i32);
        return Ok(());
    }

    let v = gb.get_bits(2) as i32;
    b.channel[0].band_ext = if ext_band > 2 { v } else { 4 };

    if gb.get_bits(5) == 0 {
        for i in 0..=usize::from(stereo) {
            let c = &mut b.channel[i];
            let count = at9_tab_band_ext_cnt[c.band_ext as usize][ext_band] as usize;
            for j in 0..count {
                let len = u32::from(at9_tab_band_ext_lengths[c.band_ext as usize][ext_band][j]);
                c.band_ext_data[j] = clip_uintp2(c.band_ext_data[j], len);
            }
        }
        return Ok(());
    }

    for i in 0..=usize::from(stereo) {
        let c = &mut b.channel[i];
        let count = at9_tab_band_ext_cnt[c.band_ext as usize][ext_band] as usize;
        for j in 0..count {
            let len = i32::from(at9_tab_band_ext_lengths[c.band_ext as usize][ext_band][j]);
            c.band_ext_data[j] = gb.get_bits(len) as i32;
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Public decoder
// ---------------------------------------------------------------------------

/// ATRAC9 decoder (`ff_atrac9_decoder`).
pub struct Atrac9Decoder {
    ctx: Option<Atrac9Context>,
    channel_layout: u64,
    channels: usize,
    sample_rate: i32,
    block_align: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl Default for Atrac9Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Atrac9Decoder {
    #[must_use]
    pub fn new() -> Self {
        Atrac9Decoder {
            ctx: None,
            channel_layout: 0,
            channels: 0,
            sample_rate: 0,
            block_align: 0,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    fn make_frame(&self, planes: &[Vec<f32>], pts: i64, tb: AVRational) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.nb_samples = planes.first().map_or(0, Vec::len) as i32;
        frame.sample_rate = self.sample_rate;
        frame.channels = self.channels as i32;
        frame.channel_layout = self.channel_layout;
        frame.pts = pts;
        frame.time_base = tb;
        for (i, plane) in planes.iter().enumerate() {
            let bytes: Vec<u8> = plane.iter().flat_map(|v| v.to_le_bytes()).collect();
            frame.linesize[i] = bytes.len() as i32;
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
        }
        frame
    }

    fn decode_packet(&mut self, data: &[u8], pts: i64, tb: AVRational) -> Result<(), i32> {
        let ctx = self.ctx.as_mut().ok_or(AVERROR_INVALIDDATA)?;
        let cfg_idx = ctx.block_config;
        let cfg = &AT9_BLOCK_LAYOUT[cfg_idx];
        let frames = ((data.len() as i32) / ctx.avg_frame_size).min(ctx.frame_count);
        let nb_samples = ((1usize << ctx.frame_log2) * frames.max(0) as usize) as i32;

        let mut planes: Vec<Vec<f32>> = (0..self.channels)
            .map(|_| vec![0.0f32; nb_samples as usize])
            .collect();

        let mut gb = GetBitContext::init_get_bits(data);
        for i in 0..frames.max(0) as usize {
            for j in 0..cfg.count {
                ctx.decode_block(&mut gb, j, &mut planes, i)?;
                gb.align_get_bits();
            }
        }

        let frame = self.make_frame(&planes, pts, tb);
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for Atrac9Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let block_align = par.block_align;
        if block_align <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let extradata = &par.extradata;
        if extradata.len() != 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let version = u32::from_le_bytes([extradata[0], extradata[1], extradata[2], extradata[3]]);
        if version > 2 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut gb = GetBitContext::init_get_bits(&extradata[4..]);
        if gb.get_bits(8) != 0xFE {
            return Err(AVERROR_INVALIDDATA);
        }
        let samplerate_idx = gb.get_bits(4) as i32;
        let sample_rate = at9_tab_samplerates[samplerate_idx as usize];
        let block_config_idx = gb.get_bits(3) as usize;
        if block_config_idx > 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        let cfg = &AT9_BLOCK_LAYOUT[block_config_idx];
        let channel_layout = cfg.channel_layout;
        let channels = channel_layout.count_ones() as usize;

        if gb.get_bits1() != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let avg_frame_size = gb.get_bits(11) as i32 + 1;
        let superframe_idx = gb.get_bits(2) as i32;
        if superframe_idx & 1 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let frame_count = 1 << superframe_idx;

        self.ctx = Some(Atrac9Context::new(
            samplerate_idx,
            block_config_idx,
            avg_frame_size,
            frame_count,
        )?);
        self.channel_layout = channel_layout;
        self.channels = channels;
        self.sample_rate = sample_rate;
        self.block_align = block_align;
        self.queue.clear();
        self.flushed = false;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if self.ctx.is_none() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = pkt.data().to_vec();
                self.decode_packet(&data, pkt.pts, pkt.time_base)
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            return Ok(f);
        }
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        if let Some(ctx) = self.ctx.as_mut() {
            for j in 0..AT9_BLOCK_LAYOUT[ctx.block_config].count {
                let stereo = AT9_BLOCK_LAYOUT[ctx.block_config].types[j] == BlockType::Cpe;
                for i in 0..=usize::from(stereo) {
                    ctx.block[j].channel[i].prev_win = [0.0; 128];
                }
            }
        }
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ATRAC9
    }

    fn name(&self) -> &'static str {
        "atrac9"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// First four `av_lfg_get` outputs after `av_lfg_init(&lfg, 0xFBADF00D)`,
    /// computed independently from the literal C algorithm
    /// (MD5-seeded state, lagged Fibonacci).
    const LFG_EXPECTED: [u32; 4] = [0xb69e_5bc6, 0x6a4c_b5a6, 0x8cc6_c0e8, 0x79da_d61e];

    /// Literal `ff_tx_mdct_naive_inv` (tx_template.c): double accumulation,
    /// scale 1/32768, half output.
    fn naive_imdct(n: usize, src: &[f32]) -> Vec<f32> {
        let len = n >> 1;
        let len2 = len * 2;
        let phase = std::f64::consts::PI / (4.0 * len2 as f64);
        let scale = 1.0f64 / 32768.0;
        let mut dst = vec![0.0f32; n];
        for i in 0..len {
            let mut sum_d = 0.0f64;
            let mut sum_u = 0.0f64;
            let i_d = phase * (4 * len - 2 * i - 1) as f64;
            let i_u = phase * (3 * len2 + 2 * i + 1) as f64;
            for j in 0..len2 {
                let a = (2 * j + 1) as f64;
                sum_d += (a * i_d).cos() * f64::from(src[j]);
                sum_u += (a * i_u).cos() * f64::from(src[j]);
            }
            dst[i] = (sum_d * scale) as f32;
            dst[i + len] = (-sum_u * scale) as f32;
        }
        dst
    }

    #[test]
    fn imdct_matches_naive_inverse() {
        for n in [64usize, 128, 256] {
            let mut m = Mdct::new(n);
            let src: Vec<f32> = (0..n)
                .map(|i| ((i as f64 * 0.37).sin() * ((i % 7) as f64 + 0.5)) as f32)
                .collect();
            let want = naive_imdct(n, &src);
            let mut got = vec![0.0f32; n];
            m.imdct(&mut got, &src);
            let maxv = want.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    (g - w).abs() <= 2e-4 * maxv.max(1.0),
                    "n={n} [{i}] got {g} want {w}"
                );
            }
        }
    }

    #[test]
    fn vlc_tables_build() {
        let v = Vlcs::new().unwrap();
        assert_eq!(v.sf[0][6].as_ref().unwrap().bits(), 8);
        assert_eq!(v.sf[1][5].as_ref().unwrap().bits(), 8);
        assert_eq!(v.coeff[0][7][3].as_ref().unwrap().bits(), 8);
        assert!(v.coeff[1][2][0].is_none()); // never built (k starts at cb)
        assert_eq!(v.coeff[1][2][1].as_ref().unwrap().bits(), 8);
    }

    #[test]
    fn signed_scalefactor_vlc_decodes() {
        // sf_vlc[1][5] (at9_huffman_sf_signed[5]) with the -16 symbol offset:
        // the 3-bit code 000 is the symbol 0 entry.
        let v = Vlcs::new().unwrap();
        let t = v.sf[1][5].as_ref().unwrap();
        let mut gb = GetBitContext::init_get_bits(&[0b0000_0000, 0]);
        assert_eq!(t.get_vlc2(&mut gb, 1), 0);
        assert_eq!(gb.get_bits_count(), 3);
    }

    #[test]
    fn lfg_sequence_is_stable() {
        let mut lfg = Lfg::init(0xFBAD_F00D);
        let got: Vec<u32> = (0..4).map(|_| lfg.get()).collect();
        // Values produced by the literal C algorithm (av_lfg_init + av_lfg_get).
        assert_eq!(got, LFG_EXPECTED);
    }
}

