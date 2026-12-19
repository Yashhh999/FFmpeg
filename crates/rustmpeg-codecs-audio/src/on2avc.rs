//! On2 Audio for Video Codec decoder - literal port of
//! `libavcodec/on2avc.c` (release/9.1), with the `on2avcdata.c` tables in
//! [`crate::on2avcdata`].
//!
//! Bit-exactness notes:
//! * The transforms are the literal `av_tx` ones ([`crate::tx`]): inverse
//!   MDCTs and forward FFTs on the split-radix C codelets, so references
//!   must be decoded with `ffmpeg -cpuflags 0`.
//! * `pretwiddle`/`twiddle` keep C's mixed precision: `double` accumulators
//!   and products stored back into `float` with one rounding.
//! * `on2avc_scale` keeps the `((float)v * sqrtf(|v|)) * scale` order.
//!
//! Limits: at most 2 channels (upstream rejects more). Both the AV500
//! (single subframe) and the length-prefixed multi-subframe packet layouts
//! are implemented; the FATE `vp7/potter-40.vp7` fixture (AV500 mono,
//! 16 kHz) only exercises LONG windows, so the 8SHORT / EXT window
//! reconstruction, stereo and the 44.1 kHz twiddle tables are literal ports
//! without an available FATE oracle.

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::manual_memcpy
)]

use crate::on2avcdata as tab;
use crate::tx::{Fft, Imdct};
use rustmpeg_bitstream::reader::{GetBitContext, sign_extend32};
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ON2AVC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::float_dsp::vector_fmul_window;
use rustmpeg_util::{
    AV_SAMPLE_FMT_FLTP, AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket,
};

const ON2AVC_SUBFRAME_SIZE: usize = 1024;
const ON2AVC_MAX_BANDS: usize = 112;
const ON2AVC_ESC_CB: i32 = 15;
const ON2AVC_SCALE_DIFFS: usize = 121;

const WINDOW_TYPE_LONG: usize = 0;
const WINDOW_TYPE_LONG_STOP: usize = 1;
const WINDOW_TYPE_LONG_START: usize = 2;
const WINDOW_TYPE_8SHORT: usize = 3;
const WINDOW_TYPE_EXT4: usize = 4;
const WINDOW_TYPE_EXT5: usize = 5;
const WINDOW_TYPE_EXT6: usize = 6;
const WINDOW_TYPE_EXT7: usize = 7;

/// `ff_exp10()` (`libavutil/ffmath.h`).
fn ff_exp10(x: f64) -> f64 {
    const M_LOG2_10: f64 = 3.32192809488736234787;
    (M_LOG2_10 * x).exp2()
}

/// `on2avc_scale()`.
#[inline]
fn on2avc_scale(v: i32, scale: f32) -> f32 {
    let vf = v as f32;
    vf * vf.abs().sqrt() * scale
}

/// `get_egolomb()`.
fn get_egolomb(gb: &mut GetBitContext) -> i32 {
    let mut v = 4i32;
    while gb.get_bits1() != 0 {
        v += 1;
        if v > 30 {
            v = 30;
            break;
        }
    }
    (1i32 << v) + gb.get_bits_long(v) as i32
}

/* ------------------------------- twiddling ------------------------------- */

fn zero_head_and_tail(src: &mut [f32], len: usize, order0: usize, order1: usize) {
    for v in src[..order0].iter_mut() {
        *v = 0.0;
    }
    for v in src[len - order1..len].iter_mut() {
        *v = 0.0;
    }
}

fn pretwiddle(
    src: &[f32],
    dst: &mut [f32],
    dst_len: usize,
    tab_step: usize,
    step: usize,
    order0: usize,
    order1: usize,
    tabs: &tab::RowTab,
) {
    let tab = tabs.row(0);
    for i in 0..tab_step {
        let mut sum = 0.0f64;
        for j in 0..order0 {
            sum += f64::from(src[j]) * tab[j * tab_step + i];
        }
        dst[i] = (f64::from(dst[i]) + sum) as f32;
    }

    let out_off = dst_len - tab_step;
    let tab = tabs.row(order0);
    let src2_off = (dst_len - tab_step) / step + 1 + order0;
    for i in 0..tab_step {
        let mut sum = 0.0f64;
        for j in 0..order1 {
            sum += f64::from(src[src2_off + j]) * tab[j * tab_step + i];
        }
        dst[out_off + i] = (f64::from(dst[out_off + i]) + sum) as f32;
    }
}

fn twiddle(
    src1: &[f32],
    src2: &mut [f32],
    src2_len: usize,
    tab: &[f64],
    tab_len: usize,
    step: usize,
    order0: usize,
    order1: usize,
    tabs: &tab::RowTab,
) {
    let steps = (src2_len - tab_len) / step + 1;
    pretwiddle(src1, src2, src2_len, tab_len, step, order0, order1, tabs);
    let mut mask = tab_len - 1;

    for i in 0..steps {
        let in0 = src1[order0 + i];
        let pos = (src2_len - 1) & mask;

        if pos < tab_len {
            let mut t = 0usize;
            for j in (0..=pos).rev() {
                src2[j] = (f64::from(src2[j]) + f64::from(in0) * tab[t]) as f32;
                t += 1;
            }
            for j in 0..tab_len - pos - 1 {
                src2[src2_len - j - 1] =
                    (f64::from(src2[src2_len - j - 1]) + f64::from(in0) * tab[pos + 1 + j]) as f32;
            }
        } else {
            for j in 0..tab_len {
                src2[pos - j] = (f64::from(src2[pos - j]) + f64::from(in0) * tab[j]) as f32;
            }
        }
        mask = pos + step;
    }
}

/// `combine_fft()`: complex multiply-accumulate over four inputs.
#[allow(clippy::too_many_arguments)]
fn combine_fft(
    s0: &[f32],
    s1: &[f32],
    s2: &[f32],
    s3: &[f32],
    dst: &mut [f32],
    t0: &[f32],
    t1: &[f32],
    t2: &[f32],
    t3: &[f32],
    len: usize,
    step: usize,
) {
    let len2 = len >> 1;
    let len4 = len >> 2;
    let mut tmp = step;
    let mut half = len2;
    while tmp > 1 {
        half <<= 1;
        tmp >>= 1;
    }

    let h0 = &t0[half..];
    let h1 = &t1[half..];
    let h2 = &t2[half..];
    let h3 = &t3[half..];

    // CMUL0(dst, 0, ...)
    let is = 0usize;
    let it = 0usize;
    dst[0] = s0[is] * t0[it] + s1[is] * t1[it] + s2[is] * t2[it] + s3[is] * t3[it];
    dst[1] = s0[is] * t0[it + 1] + s1[is] * t1[it + 1] + s2[is] * t2[it + 1] + s3[is] * t3[it + 1];

    let hoff = 2 * step * (len4 >> 1);

    let mut j = 2usize;
    let mut k = 2 * step;
    let mut d1 = 2usize;
    let mut d2 = 2 + (len >> 1);
    for _ in 0..(len4 - 1) >> 1 {
        // CMUL1(d1, ...)
        dst[d1] = s0[j] * t0[k] - s0[j + 1] * t0[k + 1] + s1[j] * t1[k] - s1[j + 1] * t1[k + 1]
            + s2[j] * t2[k]
            - s2[j + 1] * t2[k + 1]
            + s3[j] * t3[k]
            - s3[j + 1] * t3[k + 1];
        dst[d1 + 1] = s0[j] * t0[k + 1]
            + s0[j + 1] * t0[k]
            + s1[j] * t1[k + 1]
            + s1[j + 1] * t1[k]
            + s2[j] * t2[k + 1]
            + s2[j + 1] * t2[k]
            + s3[j] * t3[k + 1]
            + s3[j + 1] * t3[k];
        // CMUL1(d2, ...) with h tables
        dst[d2] = s0[j] * h0[k] - s0[j + 1] * h0[k + 1] + s1[j] * h1[k] - s1[j + 1] * h1[k + 1]
            + s2[j] * h2[k]
            - s2[j + 1] * h2[k + 1]
            + s3[j] * h3[k]
            - s3[j + 1] * h3[k + 1];
        dst[d2 + 1] = s0[j] * h0[k + 1]
            + s0[j + 1] * h0[k]
            + s1[j] * h1[k + 1]
            + s1[j + 1] * h1[k]
            + s2[j] * h2[k + 1]
            + s2[j + 1] * h2[k]
            + s3[j] * h3[k + 1]
            + s3[j + 1] * h3[k];
        j += 2;
        k += 2 * step;
        d1 += 2;
        d2 += 2;
    }

    // CMUL0(dst, len4, ..., 1, hoff)
    {
        let is = 1usize;
        let it = hoff;
        dst[len4] = s0[is] * t0[it] + s1[is] * t1[it] + s2[is] * t2[it] + s3[is] * t3[it];
        dst[len4 + 1] =
            s0[is] * t0[it + 1] + s1[is] * t1[it + 1] + s2[is] * t2[it + 1] + s3[is] * t3[it + 1];
    }
    // CMUL0(dst, len4 + len2, ..., h tables, 1, hoff)
    {
        let is = 1usize;
        let it = hoff;
        dst[len4 + len2] = s0[is] * h0[it] + s1[is] * h1[it] + s2[is] * h2[it] + s3[is] * h3[it];
        dst[len4 + len2 + 1] =
            s0[is] * h0[it + 1] + s1[is] * h1[it + 1] + s2[is] * h2[it + 1] + s3[is] * h3[it + 1];
    }

    let mut j = len4;
    let mut k = hoff + 2 * step * len4;
    let mut d1 = len4 + 2;
    let mut d2 = len4 + 2 + len2;
    for _ in 0..(len4 - 2) >> 1 {
        // CMUL2(d1, ...)
        dst[d1] = s0[j] * t0[k]
            + s0[j + 1] * t0[k + 1]
            + s1[j] * t1[k]
            + s1[j + 1] * t1[k + 1]
            + s2[j] * t2[k]
            + s2[j + 1] * t2[k + 1]
            + s3[j] * t3[k]
            + s3[j + 1] * t3[k + 1];
        dst[d1 + 1] = s0[j] * t0[k + 1] - s0[j + 1] * t0[k] + s1[j] * t1[k + 1] - s1[j + 1] * t1[k]
            + s2[j] * t2[k + 1]
            - s2[j + 1] * t2[k]
            + s3[j] * t3[k + 1]
            - s3[j + 1] * t3[k];
        // CMUL2(d2, ...) with h tables
        dst[d2] = s0[j] * h0[k]
            + s0[j + 1] * h0[k + 1]
            + s1[j] * h1[k]
            + s1[j + 1] * h1[k + 1]
            + s2[j] * h2[k]
            + s2[j + 1] * h2[k + 1]
            + s3[j] * h3[k]
            + s3[j + 1] * h3[k + 1];
        dst[d2 + 1] = s0[j] * h0[k + 1] - s0[j + 1] * h0[k] + s1[j] * h1[k + 1] - s1[j + 1] * h1[k]
            + s2[j] * h2[k + 1]
            - s2[j + 1] * h2[k]
            + s3[j] * h3[k + 1]
            - s3[j + 1] * h3[k];
        j -= 2;
        k += 2 * step;
        d1 += 2;
        d2 += 2;
    }

    // CMUL0(dst, len2 + 4, ..., 0, k)
    {
        let is = 0usize;
        let it = k;
        dst[len2 + 4] = s0[is] * t0[it] + s1[is] * t1[it] + s2[is] * t2[it] + s3[is] * t3[it];
        dst[len2 + 4 + 1] =
            s0[is] * t0[it + 1] + s1[is] * t1[it + 1] + s2[is] * t2[it + 1] + s3[is] * t3[it + 1];
    }
}

/// `wtf_end_512()`: the upstream `out` parameter is unused in the C body (the
/// final result lands in `src`); kept out of the Rust signature on purpose.
fn wtf_end_512(
    fft64: &mut Fft,
    fft256: &mut Fft,
    src: &mut [f32],
    tmp0: &mut [f32],
    tmp1: &mut [f32],
) {
    tmp1[..384].copy_from_slice(&tmp0[..384]);
    tmp0[384..512].copy_from_slice(&tmp1[384..512]);

    zero_head_and_tail(tmp1, 128, 16, 4);
    zero_head_and_tail(&mut tmp1[128..], 128, 16, 4);
    zero_head_and_tail(&mut tmp1[256..], 128, 13, 7);
    zero_head_and_tail(&mut tmp1[384..], 128, 15, 5);

    fft64.run_f32(&tmp1[0..128], &mut src[0..128]);
    fft64.run_f32(&tmp1[128..256], &mut src[128..256]);
    fft64.run_f32(&tmp1[256..384], &mut src[256..384]);
    fft64.run_f32(&tmp1[384..512], &mut src[384..512]);

    {
        let s = &*src;
        combine_fft(
            &s[0..],
            &s[128..],
            &s[256..],
            &s[384..],
            tmp1,
            &tab::FF_ON2AVC_CTAB_1,
            &tab::FF_ON2AVC_CTAB_2,
            &tab::FF_ON2AVC_CTAB_3,
            &tab::FF_ON2AVC_CTAB_4,
            512,
            2,
        );
    }

    fft256.run_f32(tmp1, src);

    pretwiddle(
        &tmp0[0..],
        &mut src[0..],
        512,
        84,
        4,
        16,
        4,
        &tab::FF_ON2AVC_TABS_20_84_1,
    );
    pretwiddle(
        &tmp0[128..],
        &mut src[0..],
        512,
        84,
        4,
        16,
        4,
        &tab::FF_ON2AVC_TABS_20_84_2,
    );
    pretwiddle(
        &tmp0[256..],
        &mut src[0..],
        512,
        84,
        4,
        13,
        7,
        &tab::FF_ON2AVC_TABS_20_84_3,
    );
    pretwiddle(
        &tmp0[384..],
        &mut src[0..],
        512,
        84,
        4,
        15,
        5,
        &tab::FF_ON2AVC_TABS_20_84_4,
    );
}

/// `wtf_end_1024()` (same unused-`out` note as [`wtf_end_512`]).
fn wtf_end_1024(
    fft128: &mut Fft,
    fft512: &mut Fft,
    src: &mut [f32],
    tmp0: &mut [f32],
    tmp1: &mut [f32],
) {
    tmp1[..768].copy_from_slice(&tmp0[..768]);
    tmp0[768..1024].copy_from_slice(&tmp1[768..1024]);

    zero_head_and_tail(tmp1, 256, 16, 4);
    zero_head_and_tail(&mut tmp1[256..], 256, 16, 4);
    zero_head_and_tail(&mut tmp1[512..], 256, 13, 7);
    zero_head_and_tail(&mut tmp1[768..], 256, 15, 5);

    fft128.run_f32(&tmp1[0..256], &mut src[0..256]);
    fft128.run_f32(&tmp1[256..512], &mut src[256..512]);
    fft128.run_f32(&tmp1[512..768], &mut src[512..768]);
    fft128.run_f32(&tmp1[768..1024], &mut src[768..1024]);

    {
        let s = &*src;
        combine_fft(
            &s[0..],
            &s[256..],
            &s[512..],
            &s[768..],
            tmp1,
            &tab::FF_ON2AVC_CTAB_1,
            &tab::FF_ON2AVC_CTAB_2,
            &tab::FF_ON2AVC_CTAB_3,
            &tab::FF_ON2AVC_CTAB_4,
            1024,
            1,
        );
    }

    fft512.run_f32(tmp1, src);

    pretwiddle(
        &tmp0[0..],
        &mut src[0..],
        1024,
        84,
        4,
        16,
        4,
        &tab::FF_ON2AVC_TABS_20_84_1,
    );
    pretwiddle(
        &tmp0[256..],
        &mut src[0..],
        1024,
        84,
        4,
        16,
        4,
        &tab::FF_ON2AVC_TABS_20_84_2,
    );
    pretwiddle(
        &tmp0[512..],
        &mut src[0..],
        1024,
        84,
        4,
        13,
        7,
        &tab::FF_ON2AVC_TABS_20_84_3,
    );
    pretwiddle(
        &tmp0[768..],
        &mut src[0..],
        1024,
        84,
        4,
        15,
        5,
        &tab::FF_ON2AVC_TABS_20_84_4,
    );
}

/* -------------------------------- decoder -------------------------------- */

/// `on2avc_decode_quads`.
fn decode_quads(
    cb: &VlcTable,
    gb: &mut GetBitContext,
    dst: &mut [f32],
    dst_size: usize,
    band_scale: f32,
) {
    let mut i = 0usize;
    while i < dst_size {
        let val = cb.get_vlc2(gb, 2);
        for j in 0..4 {
            let val1 = sign_extend32(((val >> (12 - j * 4)) & 0xF) as u32, 4);
            if i + j < dst.len() {
                dst[i + j] = on2avc_scale(val1, band_scale);
            }
        }
        i += 4;
    }
}

/// `on2avc_decode_pairs`.
fn decode_pairs(
    cb: &VlcTable,
    gb: &mut GetBitContext,
    dst: &mut [f32],
    dst_size: usize,
    vtype: usize,
    band_scale: f32,
) {
    let mut i = 0usize;
    while i < dst_size {
        let val = cb.get_vlc2(gb, 2);
        let mut val1 = sign_extend32((val >> 8) as u32, 8);
        let mut val2 = sign_extend32((val & 0xFF) as u32, 8);
        if vtype as i32 == ON2AVC_ESC_CB {
            if val1 <= -16 || val1 >= 16 {
                let sign = 1 - i32::from(val1 < 0) * 2;
                val1 = sign * get_egolomb(gb);
            }
            if val2 <= -16 || val2 >= 16 {
                let sign = 1 - i32::from(val2 < 0) * 2;
                val2 = sign * get_egolomb(gb);
            }
        }
        dst[i] = on2avc_scale(val1, band_scale);
        if i + 1 < dst.len() {
            dst[i + 1] = on2avc_scale(val2, band_scale);
        }
        i += 2;
    }
}

/// On2AVC decoder (`ff_on2avc_decoder`).
pub struct On2AvcDecoder {
    is_av500: bool,
    modes: &'static [tab::On2AvcMode; 8],
    window_type: usize,
    prev_window_type: usize,
    num_windows: usize,
    num_bands: usize,
    band_start: &'static [i32],
    grouping: [i32; 8],
    ms_present: i32,
    ms_info: [i32; ON2AVC_MAX_BANDS],
    is_long: bool,
    band_type: [u8; ON2AVC_MAX_BANDS],
    band_run_end: [u8; ON2AVC_MAX_BANDS],
    band_scales: [f32; ON2AVC_MAX_BANDS],
    scale_diff: Option<VlcTable>,
    cb_vlc: Vec<Option<VlcTable>>,
    scale_tab: [f32; 128],
    coeffs: [[f32; ON2AVC_SUBFRAME_SIZE]; 2],
    delay: [[f32; ON2AVC_SUBFRAME_SIZE]; 2],
    temp: [f32; ON2AVC_SUBFRAME_SIZE * 2],
    mdct_buf: [f32; ON2AVC_SUBFRAME_SIZE],
    long_win: [f32; ON2AVC_SUBFRAME_SIZE],
    short_win: [f32; ON2AVC_SUBFRAME_SIZE / 8],
    mdct: Imdct,
    mdct_half: Imdct,
    mdct_small: Imdct,
    fft64: Fft,
    fft128: Fft,
    fft256: Fft,
    fft512: Fft,
    channels: usize,
    sample_rate: i32,
    queue: std::collections::VecDeque<AVFrame>,
    opened: bool,
    flushed: bool,
}

impl On2AvcDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            is_av500: false,
            modes: &tab::FF_ON2AVC_MODES_40,
            window_type: 0,
            prev_window_type: 0,
            num_windows: 1,
            num_bands: 49,
            band_start: &tab::ON2AVC_SWB_START_LONG,
            grouping: [0; 8],
            ms_present: 0,
            ms_info: [0; ON2AVC_MAX_BANDS],
            is_long: true,
            band_type: [0; ON2AVC_MAX_BANDS],
            band_run_end: [0; ON2AVC_MAX_BANDS],
            band_scales: [0.0; ON2AVC_MAX_BANDS],
            scale_diff: None,
            cb_vlc: (0..16).map(|_| None).collect(),
            scale_tab: [0.0; 128],
            coeffs: [[0.0; ON2AVC_SUBFRAME_SIZE]; 2],
            delay: [[0.0; ON2AVC_SUBFRAME_SIZE]; 2],
            temp: [0.0; ON2AVC_SUBFRAME_SIZE * 2],
            mdct_buf: [0.0; ON2AVC_SUBFRAME_SIZE],
            long_win: [0.0; ON2AVC_SUBFRAME_SIZE],
            short_win: [0.0; ON2AVC_SUBFRAME_SIZE / 8],
            mdct: Imdct::new(128, 1.0),
            mdct_half: Imdct::new(128, 1.0),
            mdct_small: Imdct::new(128, 1.0),
            fft64: Fft::new(64, false),
            fft128: Fft::new(128, false),
            fft256: Fft::new(256, true),
            fft512: Fft::new(512, true),
            channels: 0,
            sample_rate: 0,
            queue: std::collections::VecDeque::new(),
            opened: false,
            flushed: false,
        }
    }

    /// `on2avc_decode_init`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels;
        if channels > 2 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if channels <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.channels = channels as usize;
        self.sample_rate = par.sample_rate;
        self.is_av500 = par.codec_tag == 0x500;

        for i in 0..20 {
            self.scale_tab[i] = ((ff_exp10(i as f64 * 0.1) * 16.0 - 0.01).ceil() / 32.0) as f32;
        }
        for i in 20..128 {
            self.scale_tab[i] = (ff_exp10(i as f64 * 0.1) * 0.5 - 0.01).ceil() as f32;
        }

        if par.sample_rate < 32000 || channels == 1 {
            self.long_win
                .copy_from_slice(&tab::FF_ON2AVC_WINDOW_LONG_24000);
        } else {
            self.long_win
                .copy_from_slice(&tab::FF_ON2AVC_WINDOW_LONG_32000);
        }
        self.short_win.copy_from_slice(&tab::FF_ON2AVC_WINDOW_SHORT);

        self.modes = if par.sample_rate <= 40000 {
            &tab::FF_ON2AVC_MODES_40
        } else {
            &tab::FF_ON2AVC_MODES_44
        };

        self.mdct = Imdct::new(1024, 1.0 / (1024.0 * 32768.0));
        self.mdct_half = Imdct::new(512, 1.0 / (512.0 * 32768.0));
        self.mdct_small = Imdct::new(128, 1.0 / (128.0 * 32768.0));

        self.fft512 = Fft::new(512, true);
        self.fft256 = Fft::new(256, true);
        self.fft128 = Fft::new(128, false);
        self.fft64 = Fft::new(64, false);

        let scale_syms = tab::FF_ON2AVC_SCALE_DIFF_SYMS
            .iter()
            .map(|&x| i32::from(x))
            .collect::<Vec<_>>();
        let scale_lens = tab::FF_ON2AVC_SCALE_DIFF_BITS
            .iter()
            .map(|&x| x as i8)
            .collect::<Vec<_>>();
        debug_assert_eq!(scale_syms.len(), ON2AVC_SCALE_DIFFS);
        self.scale_diff = Some(VlcTable::init_from_lengths(
            9,
            &scale_lens,
            Some(&scale_syms),
            -60,
        )?);

        let mut lens = 0usize;
        let mut syms = 0usize;
        for i in 1..16 {
            let idx = i - 1;
            let elems = tab::FF_ON2AVC_CB_ELEMS[idx] as usize;
            let l: Vec<i8> = tab::FF_ON2AVC_CB_LENS[lens..lens + elems]
                .iter()
                .map(|&x| x as i8)
                .collect();
            let s: Vec<i32> = tab::FF_ON2AVC_CB_SYMS[syms..syms + elems]
                .iter()
                .map(|&x| i32::from(x))
                .collect();
            self.cb_vlc[i] = Some(VlcTable::init_from_lengths(9, &l, Some(&s), 0)?);
            lens += elems;
            syms += elems;
        }

        Ok(())
    }

    /// `on2avc_read_ms_info`.
    fn read_ms_info(&mut self, gb: &mut GetBitContext) {
        let mut band_off = 0usize;
        self.ms_present = gb.get_bits1() as i32;
        if self.ms_present == 0 {
            return;
        }
        for w in 0..self.num_windows {
            if self.grouping[w] == 0 {
                let nb = self.num_bands;
                self.ms_info.copy_within(band_off - nb..band_off, band_off);
                band_off += nb;
                continue;
            }
            for _b in 0..self.num_bands {
                self.ms_info[band_off] = gb.get_bits1() as i32;
                band_off += 1;
            }
        }
    }

    /// `on2avc_decode_band_types`.
    fn decode_band_types(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let bits_per_sect = if self.is_long { 5 } else { 3 };
        let esc_val = (1u32 << bits_per_sect) - 1;
        let num_bands = self.num_bands * self.num_windows;
        let mut band = 0usize;

        while band < num_bands {
            let band_type = gb.get_bits(4);
            let mut run_len = 1usize;
            let mut run;
            loop {
                run = gb.get_bits(bits_per_sect) as usize;
                if run > num_bands - band - run_len {
                    return Err(AVERROR_INVALIDDATA);
                }
                run_len += run;
                if run as u32 != esc_val {
                    break;
                }
            }
            for i in band..band + run_len {
                self.band_type[i] = band_type as u8;
                self.band_run_end[i] = (band + run_len) as u8;
            }
            band += run_len;
        }
        Ok(())
    }

    /// `on2avc_decode_band_scales`.
    fn decode_band_scales(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let mut first = true;
        let mut scale = 0i32;
        let mut band_off = 0usize;

        for w in 0..self.num_windows {
            if self.grouping[w] == 0 {
                let nb = self.num_bands;
                self.band_scales
                    .copy_within(band_off - nb..band_off, band_off);
                band_off += nb;
                continue;
            }
            for b in 0..self.num_bands {
                if self.band_type[band_off] == 0 {
                    let mut all_zero = true;
                    for w2 in w + 1..self.num_windows {
                        if self.grouping[w2] != 0 {
                            break;
                        }
                        if self.band_type[w2 * self.num_bands + b] != 0 {
                            all_zero = false;
                            break;
                        }
                    }
                    if all_zero {
                        self.band_scales[band_off] = 0.0;
                        band_off += 1;
                        continue;
                    }
                }
                if first {
                    scale = gb.get_bits(7) as i32;
                    first = false;
                } else {
                    scale += self
                        .scale_diff
                        .as_ref()
                        .ok_or(AVERROR_INVALIDDATA)?
                        .get_vlc2(gb, 3);
                }
                if !(0..=127).contains(&scale) {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.band_scales[band_off] = self.scale_tab[scale as usize];
                band_off += 1;
            }
        }
        Ok(())
    }

    /// `on2avc_read_channel_data`.
    fn read_channel_data(&mut self, gb: &mut GetBitContext, ch: usize) -> Result<(), i32> {
        self.decode_band_types(gb)?;
        self.decode_band_scales(gb)?;

        for v in self.coeffs[ch].iter_mut() {
            *v = 0.0;
        }

        let mut off = 0usize;
        let mut band_idx = 0usize;
        for _w in 0..self.num_windows {
            for b in 0..self.num_bands {
                let band_size = (self.band_start[b + 1] - self.band_start[b]) as usize;
                let band_type = self.band_type[band_idx + b];
                if band_type == 0 {
                    off += band_size;
                    continue;
                }
                let scale = self.band_scales[band_idx + b];
                // C writes in whole quads/pairs, so hand out the rest of the
                // coefficient buffer rather than the exact band.
                let Some(cb) = &self.cb_vlc[band_type as usize] else {
                    off += band_size;
                    continue;
                };
                let rest = &mut self.coeffs[ch][off..];
                if band_type < 9 {
                    decode_quads(cb, gb, rest, band_size, scale);
                } else {
                    decode_pairs(cb, gb, rest, band_size, band_type as usize, scale);
                }
                off += band_size;
            }
            band_idx += self.num_bands;
        }
        Ok(())
    }

    /// `on2avc_apply_ms`.
    fn apply_ms(&mut self) {
        let mut band_off = 0usize;
        for _w in 0..self.num_windows {
            for b in 0..self.num_bands {
                let start = self.band_start[b] as usize;
                let end = self.band_start[b + 1] as usize;
                if self.ms_info[band_off + b] != 0 {
                    for i in start..end {
                        let l = self.coeffs[0][i];
                        let r = self.coeffs[1][i];
                        self.coeffs[0][i] = l + r;
                        self.coeffs[1][i] = l - r;
                    }
                }
            }
            band_off += self.num_bands;
        }
    }

    /* ------------------------------ windows ------------------------------ */

    fn wtf(&mut self, out: &mut [f32], src: &mut [f32], size: usize) {
        if self.sample_rate <= 40000 {
            self.wtf_40(out, src, size);
        } else {
            self.wtf_44(out, src, size);
        }
    }

    /// `wtf_40`.
    fn wtf_40(&mut self, out: &mut [f32], src: &mut [f32], size: usize) {
        let _ = &mut *out;
        for v in self.temp.iter_mut() {
            *v = 0.0;
        }
        let (tmp0, tmp1) = self.temp.split_at_mut(1024);
        if size == 512 {
            twiddle(
                src,
                tmp0,
                16,
                &tab::FF_ON2AVC_TAB_10_1,
                10,
                2,
                1,
                3,
                &tab::FF_ON2AVC_TABS_4_10_1,
            );
            twiddle(
                &src[8..],
                tmp0,
                16,
                &tab::FF_ON2AVC_TAB_10_2,
                10,
                2,
                3,
                1,
                &tab::FF_ON2AVC_TABS_4_10_2,
            );
            twiddle(
                &src[16..],
                &mut tmp0[16..],
                16,
                &tab::FF_ON2AVC_TAB_10_2,
                10,
                2,
                3,
                1,
                &tab::FF_ON2AVC_TABS_4_10_2,
            );
            twiddle(
                &src[24..],
                &mut tmp0[16..],
                16,
                &tab::FF_ON2AVC_TAB_10_1,
                10,
                2,
                1,
                3,
                &tab::FF_ON2AVC_TABS_4_10_1,
            );
            twiddle(
                &src[32..],
                &mut tmp0[32..],
                16,
                &tab::FF_ON2AVC_TAB_10_1,
                10,
                2,
                1,
                3,
                &tab::FF_ON2AVC_TABS_4_10_1,
            );
            twiddle(
                &src[40..],
                &mut tmp0[32..],
                16,
                &tab::FF_ON2AVC_TAB_10_2,
                10,
                2,
                3,
                1,
                &tab::FF_ON2AVC_TABS_4_10_2,
            );
            twiddle(
                &src[48..],
                &mut tmp0[48..],
                16,
                &tab::FF_ON2AVC_TAB_10_2,
                10,
                2,
                3,
                1,
                &tab::FF_ON2AVC_TABS_4_10_2,
            );
            twiddle(
                &src[56..],
                &mut tmp0[48..],
                16,
                &tab::FF_ON2AVC_TAB_10_1,
                10,
                2,
                1,
                3,
                &tab::FF_ON2AVC_TABS_4_10_1,
            );
            twiddle(
                tmp0,
                tmp1,
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                &tmp0[16..],
                tmp1,
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &tmp0[32..],
                &mut tmp1[32..],
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &tmp0[48..],
                &mut tmp1[32..],
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                &src[64..],
                &mut tmp1[64..],
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                &src[80..],
                &mut tmp1[64..],
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &src[96..],
                &mut tmp1[96..],
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &src[112..],
                &mut tmp1[96..],
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                &src[128..],
                &mut tmp1[128..],
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                &src[144..],
                &mut tmp1[128..],
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &src[160..],
                &mut tmp1[160..],
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &src[176..],
                &mut tmp1[160..],
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                tmp1,
                tmp0,
                128,
                &tab::FF_ON2AVC_TAB_84_1,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_1,
            );
            twiddle(
                &tmp1[32..],
                tmp0,
                128,
                &tab::FF_ON2AVC_TAB_84_2,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_2,
            );
            twiddle(
                &tmp1[64..],
                tmp0,
                128,
                &tab::FF_ON2AVC_TAB_84_3,
                84,
                4,
                13,
                7,
                &tab::FF_ON2AVC_TABS_20_84_3,
            );
            twiddle(
                &tmp1[96..],
                tmp0,
                128,
                &tab::FF_ON2AVC_TAB_84_4,
                84,
                4,
                15,
                5,
                &tab::FF_ON2AVC_TABS_20_84_4,
            );
            twiddle(
                &tmp1[128..],
                &mut tmp0[128..],
                128,
                &tab::FF_ON2AVC_TAB_84_4,
                84,
                4,
                15,
                5,
                &tab::FF_ON2AVC_TABS_20_84_4,
            );
            twiddle(
                &tmp1[160..],
                &mut tmp0[128..],
                128,
                &tab::FF_ON2AVC_TAB_84_3,
                84,
                4,
                13,
                7,
                &tab::FF_ON2AVC_TABS_20_84_3,
            );
            twiddle(
                &src[192..],
                &mut tmp0[128..],
                128,
                &tab::FF_ON2AVC_TAB_84_2,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_2,
            );
            twiddle(
                &src[224..],
                &mut tmp0[128..],
                128,
                &tab::FF_ON2AVC_TAB_84_1,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_1,
            );
            twiddle(
                &src[256..],
                &mut tmp0[256..],
                128,
                &tab::FF_ON2AVC_TAB_84_1,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_1,
            );
            twiddle(
                &src[288..],
                &mut tmp0[256..],
                128,
                &tab::FF_ON2AVC_TAB_84_2,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_2,
            );
            twiddle(
                &src[320..],
                &mut tmp0[256..],
                128,
                &tab::FF_ON2AVC_TAB_84_3,
                84,
                4,
                13,
                7,
                &tab::FF_ON2AVC_TABS_20_84_3,
            );
            twiddle(
                &src[352..],
                &mut tmp0[256..],
                128,
                &tab::FF_ON2AVC_TAB_84_4,
                84,
                4,
                15,
                5,
                &tab::FF_ON2AVC_TABS_20_84_4,
            );
            wtf_end_512(&mut self.fft64, &mut self.fft256, src, tmp0, tmp1);
        } else {
            twiddle(
                src,
                tmp0,
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                &src[16..],
                tmp0,
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &src[32..],
                &mut tmp0[32..],
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &src[48..],
                &mut tmp0[32..],
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                &src[64..],
                &mut tmp0[64..],
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                &src[80..],
                &mut tmp0[64..],
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &src[96..],
                &mut tmp0[96..],
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &src[112..],
                &mut tmp0[96..],
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                tmp0,
                tmp1,
                64,
                &tab::FF_ON2AVC_TAB_40_1,
                40,
                2,
                11,
                8,
                &tab::FF_ON2AVC_TABS_19_40_1,
            );
            twiddle(
                &tmp0[32..],
                tmp1,
                64,
                &tab::FF_ON2AVC_TAB_40_2,
                40,
                2,
                8,
                11,
                &tab::FF_ON2AVC_TABS_19_40_2,
            );
            twiddle(
                &tmp0[64..],
                &mut tmp1[64..],
                64,
                &tab::FF_ON2AVC_TAB_40_2,
                40,
                2,
                8,
                11,
                &tab::FF_ON2AVC_TABS_19_40_2,
            );
            twiddle(
                &tmp0[96..],
                &mut tmp1[64..],
                64,
                &tab::FF_ON2AVC_TAB_40_1,
                40,
                2,
                11,
                8,
                &tab::FF_ON2AVC_TABS_19_40_1,
            );
            twiddle(
                &src[128..],
                &mut tmp1[128..],
                64,
                &tab::FF_ON2AVC_TAB_40_1,
                40,
                2,
                11,
                8,
                &tab::FF_ON2AVC_TABS_19_40_1,
            );
            twiddle(
                &src[160..],
                &mut tmp1[128..],
                64,
                &tab::FF_ON2AVC_TAB_40_2,
                40,
                2,
                8,
                11,
                &tab::FF_ON2AVC_TABS_19_40_2,
            );
            twiddle(
                &src[192..],
                &mut tmp1[192..],
                64,
                &tab::FF_ON2AVC_TAB_40_2,
                40,
                2,
                8,
                11,
                &tab::FF_ON2AVC_TABS_19_40_2,
            );
            twiddle(
                &src[224..],
                &mut tmp1[192..],
                64,
                &tab::FF_ON2AVC_TAB_40_1,
                40,
                2,
                11,
                8,
                &tab::FF_ON2AVC_TABS_19_40_1,
            );
            twiddle(
                &src[256..],
                &mut tmp1[256..],
                64,
                &tab::FF_ON2AVC_TAB_40_1,
                40,
                2,
                11,
                8,
                &tab::FF_ON2AVC_TABS_19_40_1,
            );
            twiddle(
                &src[288..],
                &mut tmp1[256..],
                64,
                &tab::FF_ON2AVC_TAB_40_2,
                40,
                2,
                8,
                11,
                &tab::FF_ON2AVC_TABS_19_40_2,
            );
            twiddle(
                &src[320..],
                &mut tmp1[320..],
                64,
                &tab::FF_ON2AVC_TAB_40_2,
                40,
                2,
                8,
                11,
                &tab::FF_ON2AVC_TABS_19_40_2,
            );
            twiddle(
                &src[352..],
                &mut tmp1[320..],
                64,
                &tab::FF_ON2AVC_TAB_40_1,
                40,
                2,
                11,
                8,
                &tab::FF_ON2AVC_TABS_19_40_1,
            );
            twiddle(
                tmp1,
                tmp0,
                256,
                &tab::FF_ON2AVC_TAB_84_1,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_1,
            );
            twiddle(
                &tmp1[64..],
                tmp0,
                256,
                &tab::FF_ON2AVC_TAB_84_2,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_2,
            );
            twiddle(
                &tmp1[128..],
                tmp0,
                256,
                &tab::FF_ON2AVC_TAB_84_3,
                84,
                4,
                13,
                7,
                &tab::FF_ON2AVC_TABS_20_84_3,
            );
            twiddle(
                &tmp1[192..],
                tmp0,
                256,
                &tab::FF_ON2AVC_TAB_84_4,
                84,
                4,
                15,
                5,
                &tab::FF_ON2AVC_TABS_20_84_4,
            );
            twiddle(
                &tmp1[256..],
                &mut tmp0[256..],
                256,
                &tab::FF_ON2AVC_TAB_84_4,
                84,
                4,
                15,
                5,
                &tab::FF_ON2AVC_TABS_20_84_4,
            );
            twiddle(
                &tmp1[320..],
                &mut tmp0[256..],
                256,
                &tab::FF_ON2AVC_TAB_84_3,
                84,
                4,
                13,
                7,
                &tab::FF_ON2AVC_TABS_20_84_3,
            );
            twiddle(
                &src[384..],
                &mut tmp0[256..],
                256,
                &tab::FF_ON2AVC_TAB_84_2,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_2,
            );
            twiddle(
                &src[448..],
                &mut tmp0[256..],
                256,
                &tab::FF_ON2AVC_TAB_84_1,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_1,
            );
            twiddle(
                &src[512..],
                &mut tmp0[512..],
                256,
                &tab::FF_ON2AVC_TAB_84_1,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_1,
            );
            twiddle(
                &src[576..],
                &mut tmp0[512..],
                256,
                &tab::FF_ON2AVC_TAB_84_2,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_2,
            );
            twiddle(
                &src[640..],
                &mut tmp0[512..],
                256,
                &tab::FF_ON2AVC_TAB_84_3,
                84,
                4,
                13,
                7,
                &tab::FF_ON2AVC_TABS_20_84_3,
            );
            twiddle(
                &src[704..],
                &mut tmp0[512..],
                256,
                &tab::FF_ON2AVC_TAB_84_4,
                84,
                4,
                15,
                5,
                &tab::FF_ON2AVC_TABS_20_84_4,
            );
            wtf_end_1024(&mut self.fft128, &mut self.fft512, src, tmp0, tmp1);
        }
    }

    /// `wtf_44`.
    fn wtf_44(&mut self, out: &mut [f32], src: &mut [f32], size: usize) {
        let _ = &mut *out;
        for v in self.temp.iter_mut() {
            *v = 0.0;
        }
        let (tmp0, tmp1) = self.temp.split_at_mut(1024);
        if size == 512 {
            twiddle(
                src,
                tmp0,
                16,
                &tab::FF_ON2AVC_TAB_10_1,
                10,
                2,
                1,
                3,
                &tab::FF_ON2AVC_TABS_4_10_1,
            );
            twiddle(
                &src[8..],
                tmp0,
                16,
                &tab::FF_ON2AVC_TAB_10_2,
                10,
                2,
                3,
                1,
                &tab::FF_ON2AVC_TABS_4_10_2,
            );
            twiddle(
                &src[16..],
                &mut tmp0[16..],
                16,
                &tab::FF_ON2AVC_TAB_10_2,
                10,
                2,
                3,
                1,
                &tab::FF_ON2AVC_TABS_4_10_2,
            );
            twiddle(
                &src[24..],
                &mut tmp0[16..],
                16,
                &tab::FF_ON2AVC_TAB_10_1,
                10,
                2,
                1,
                3,
                &tab::FF_ON2AVC_TABS_4_10_1,
            );
            twiddle(
                &src[32..],
                &mut tmp0[32..],
                16,
                &tab::FF_ON2AVC_TAB_10_1,
                10,
                2,
                1,
                3,
                &tab::FF_ON2AVC_TABS_4_10_1,
            );
            twiddle(
                &src[40..],
                &mut tmp0[32..],
                16,
                &tab::FF_ON2AVC_TAB_10_2,
                10,
                2,
                3,
                1,
                &tab::FF_ON2AVC_TABS_4_10_2,
            );
            twiddle(
                &src[48..],
                &mut tmp0[48..],
                16,
                &tab::FF_ON2AVC_TAB_10_2,
                10,
                2,
                3,
                1,
                &tab::FF_ON2AVC_TABS_4_10_2,
            );
            twiddle(
                &src[56..],
                &mut tmp0[48..],
                16,
                &tab::FF_ON2AVC_TAB_10_1,
                10,
                2,
                1,
                3,
                &tab::FF_ON2AVC_TABS_4_10_1,
            );
            twiddle(
                tmp0,
                tmp1,
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                &tmp0[16..],
                tmp1,
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &tmp0[32..],
                &mut tmp1[32..],
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &tmp0[48..],
                &mut tmp1[32..],
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                &src[64..],
                &mut tmp1[64..],
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                &src[80..],
                &mut tmp1[64..],
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &src[96..],
                &mut tmp1[96..],
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &src[112..],
                &mut tmp1[96..],
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                tmp1,
                tmp0,
                128,
                &tab::FF_ON2AVC_TAB_84_1,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_1,
            );
            twiddle(
                &tmp1[32..],
                tmp0,
                128,
                &tab::FF_ON2AVC_TAB_84_2,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_2,
            );
            twiddle(
                &tmp1[64..],
                tmp0,
                128,
                &tab::FF_ON2AVC_TAB_84_3,
                84,
                4,
                13,
                7,
                &tab::FF_ON2AVC_TABS_20_84_3,
            );
            twiddle(
                &tmp1[96..],
                tmp0,
                128,
                &tab::FF_ON2AVC_TAB_84_4,
                84,
                4,
                15,
                5,
                &tab::FF_ON2AVC_TABS_20_84_4,
            );
            twiddle(
                &src[128..],
                &mut tmp0[128..],
                128,
                &tab::FF_ON2AVC_TAB_84_4,
                84,
                4,
                15,
                5,
                &tab::FF_ON2AVC_TABS_20_84_4,
            );
            twiddle(
                &src[160..],
                &mut tmp0[128..],
                128,
                &tab::FF_ON2AVC_TAB_84_3,
                84,
                4,
                13,
                7,
                &tab::FF_ON2AVC_TABS_20_84_3,
            );
            twiddle(
                &src[192..],
                &mut tmp0[128..],
                128,
                &tab::FF_ON2AVC_TAB_84_2,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_2,
            );
            twiddle(
                &src[224..],
                &mut tmp0[128..],
                128,
                &tab::FF_ON2AVC_TAB_84_1,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_1,
            );
            twiddle(
                &src[256..],
                &mut tmp0[256..],
                128,
                &tab::FF_ON2AVC_TAB_40_1,
                40,
                2,
                11,
                8,
                &tab::FF_ON2AVC_TABS_19_40_1,
            );
            twiddle(
                &src[320..],
                &mut tmp0[256..],
                128,
                &tab::FF_ON2AVC_TAB_40_2,
                40,
                2,
                8,
                11,
                &tab::FF_ON2AVC_TABS_19_40_2,
            );
            wtf_end_512(&mut self.fft64, &mut self.fft256, src, tmp0, tmp1);
        } else {
            twiddle(
                src,
                tmp0,
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                &src[16..],
                tmp0,
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &src[32..],
                &mut tmp0[32..],
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &src[48..],
                &mut tmp0[32..],
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                &src[64..],
                &mut tmp0[64..],
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                &src[80..],
                &mut tmp0[64..],
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &src[96..],
                &mut tmp0[96..],
                32,
                &tab::FF_ON2AVC_TAB_20_2,
                20,
                2,
                4,
                5,
                &tab::FF_ON2AVC_TABS_9_20_2,
            );
            twiddle(
                &src[112..],
                &mut tmp0[96..],
                32,
                &tab::FF_ON2AVC_TAB_20_1,
                20,
                2,
                5,
                4,
                &tab::FF_ON2AVC_TABS_9_20_1,
            );
            twiddle(
                tmp0,
                tmp1,
                64,
                &tab::FF_ON2AVC_TAB_40_1,
                40,
                2,
                11,
                8,
                &tab::FF_ON2AVC_TABS_19_40_1,
            );
            twiddle(
                &tmp0[32..],
                tmp1,
                64,
                &tab::FF_ON2AVC_TAB_40_2,
                40,
                2,
                8,
                11,
                &tab::FF_ON2AVC_TABS_19_40_2,
            );
            twiddle(
                &tmp0[64..],
                &mut tmp1[64..],
                64,
                &tab::FF_ON2AVC_TAB_40_2,
                40,
                2,
                8,
                11,
                &tab::FF_ON2AVC_TABS_19_40_2,
            );
            twiddle(
                &tmp0[96..],
                &mut tmp1[64..],
                64,
                &tab::FF_ON2AVC_TAB_40_1,
                40,
                2,
                11,
                8,
                &tab::FF_ON2AVC_TABS_19_40_1,
            );
            twiddle(
                &src[128..],
                &mut tmp1[128..],
                64,
                &tab::FF_ON2AVC_TAB_40_1,
                40,
                2,
                11,
                8,
                &tab::FF_ON2AVC_TABS_19_40_1,
            );
            twiddle(
                &src[160..],
                &mut tmp1[128..],
                64,
                &tab::FF_ON2AVC_TAB_40_2,
                40,
                2,
                8,
                11,
                &tab::FF_ON2AVC_TABS_19_40_2,
            );
            twiddle(
                &src[192..],
                &mut tmp1[192..],
                64,
                &tab::FF_ON2AVC_TAB_40_2,
                40,
                2,
                8,
                11,
                &tab::FF_ON2AVC_TABS_19_40_2,
            );
            twiddle(
                &src[224..],
                &mut tmp1[192..],
                64,
                &tab::FF_ON2AVC_TAB_40_1,
                40,
                2,
                11,
                8,
                &tab::FF_ON2AVC_TABS_19_40_1,
            );
            twiddle(
                tmp1,
                tmp0,
                256,
                &tab::FF_ON2AVC_TAB_84_1,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_1,
            );
            twiddle(
                &tmp1[64..],
                tmp0,
                256,
                &tab::FF_ON2AVC_TAB_84_2,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_2,
            );
            twiddle(
                &tmp1[128..],
                tmp0,
                256,
                &tab::FF_ON2AVC_TAB_84_3,
                84,
                4,
                13,
                7,
                &tab::FF_ON2AVC_TABS_20_84_3,
            );
            twiddle(
                &tmp1[192..],
                tmp0,
                256,
                &tab::FF_ON2AVC_TAB_84_4,
                84,
                4,
                15,
                5,
                &tab::FF_ON2AVC_TABS_20_84_4,
            );
            twiddle(
                &src[256..],
                &mut tmp0[256..],
                256,
                &tab::FF_ON2AVC_TAB_84_4,
                84,
                4,
                15,
                5,
                &tab::FF_ON2AVC_TABS_20_84_4,
            );
            twiddle(
                &src[320..],
                &mut tmp0[256..],
                256,
                &tab::FF_ON2AVC_TAB_84_3,
                84,
                4,
                13,
                7,
                &tab::FF_ON2AVC_TABS_20_84_3,
            );
            twiddle(
                &src[384..],
                &mut tmp0[256..],
                256,
                &tab::FF_ON2AVC_TAB_84_2,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_2,
            );
            twiddle(
                &src[448..],
                &mut tmp0[256..],
                256,
                &tab::FF_ON2AVC_TAB_84_1,
                84,
                4,
                16,
                4,
                &tab::FF_ON2AVC_TABS_20_84_1,
            );
            twiddle(
                &src[512..],
                &mut tmp0[512..],
                256,
                &tab::FF_ON2AVC_TAB_40_1,
                40,
                2,
                11,
                8,
                &tab::FF_ON2AVC_TABS_19_40_1,
            );
            twiddle(
                &src[640..],
                &mut tmp0[512..],
                256,
                &tab::FF_ON2AVC_TAB_40_2,
                40,
                2,
                8,
                11,
                &tab::FF_ON2AVC_TABS_19_40_2,
            );
            wtf_end_1024(&mut self.fft128, &mut self.fft512, src, tmp0, tmp1);
        }
    }

    /* -------------------------- reconstruction -------------------------- */

    /// `on2avc_reconstruct_channel`.
    fn reconstruct_channel(&mut self, channel: usize, out: &mut [f32], offset: usize) {
        let input = self.coeffs[channel];
        let mut saved = self.delay[channel];
        let mut buf = self.mdct_buf;
        let mut temp = [0.0f32; 128];

        match self.window_type {
            WINDOW_TYPE_LONG_START | WINDOW_TYPE_LONG_STOP | WINDOW_TYPE_LONG => {
                self.mdct.imdct(&mut buf, &input);
            }
            WINDOW_TYPE_8SHORT => {
                let mut i = 0;
                while i < ON2AVC_SUBFRAME_SIZE {
                    self.mdct_small
                        .imdct(&mut buf[i..i + 128], &input[i..i + 128]);
                    i += ON2AVC_SUBFRAME_SIZE / 8;
                }
            }
            _ => {}
        }

        let out = &mut out[offset..];
        let prev = self.prev_window_type;
        let cur = self.window_type;
        if (prev == WINDOW_TYPE_LONG || prev == WINDOW_TYPE_LONG_STOP)
            && (cur == WINDOW_TYPE_LONG || cur == WINDOW_TYPE_LONG_START)
        {
            vector_fmul_window(out, &saved, &buf, &self.long_win, 512);
        } else {
            out[..448].copy_from_slice(&saved[..448]);
            if cur == WINDOW_TYPE_8SHORT {
                vector_fmul_window(&mut out[448..], &saved[448..], &buf, &self.short_win, 64);
                vector_fmul_window(
                    &mut out[448 + 128..],
                    &buf[64..],
                    &buf[128..],
                    &self.short_win,
                    64,
                );
                vector_fmul_window(
                    &mut out[448 + 256..],
                    &buf[128 + 64..],
                    &buf[256..],
                    &self.short_win,
                    64,
                );
                vector_fmul_window(
                    &mut out[448 + 384..],
                    &buf[256 + 64..],
                    &buf[384..],
                    &self.short_win,
                    64,
                );
                vector_fmul_window(
                    &mut temp,
                    &buf[384 + 64..],
                    &buf[512..],
                    &self.short_win,
                    64,
                );
                out[448 + 512..448 + 576].copy_from_slice(&temp[..64]);
            } else {
                vector_fmul_window(&mut out[448..], &saved[448..], &buf, &self.short_win, 64);
                out[576..1024].copy_from_slice(&buf[64..512]);
            }
        }

        match cur {
            WINDOW_TYPE_8SHORT => {
                saved[..64].copy_from_slice(&temp[64..128]);
                vector_fmul_window(
                    &mut saved[64..],
                    &buf[512 + 64..],
                    &buf[640..],
                    &self.short_win,
                    64,
                );
                vector_fmul_window(
                    &mut saved[192..],
                    &buf[640 + 64..],
                    &buf[768..],
                    &self.short_win,
                    64,
                );
                vector_fmul_window(
                    &mut saved[320..],
                    &buf[768 + 64..],
                    &buf[896..],
                    &self.short_win,
                    64,
                );
                saved[448..512].copy_from_slice(&buf[960..1024]);
            }
            WINDOW_TYPE_LONG_START => {
                saved[..448].copy_from_slice(&buf[512..960]);
                saved[448..512].copy_from_slice(&buf[960..1024]);
            }
            WINDOW_TYPE_LONG_STOP | WINDOW_TYPE_LONG => {
                saved[..512].copy_from_slice(&buf[512..1024]);
            }
            _ => {}
        }

        self.delay[channel] = saved;
        self.mdct_buf = buf;
    }

    /// `on2avc_reconstruct_channel_ext`.
    fn reconstruct_channel_ext(&mut self, planes: &mut [Vec<f32>], offset: usize) {
        for ch in 0..self.channels {
            let mut input = self.coeffs[ch];
            let mut saved = self.delay[ch];
            let mut buf = self.mdct_buf;

            match self.window_type {
                WINDOW_TYPE_EXT7 => self.mdct.imdct(&mut buf, &input),
                WINDOW_TYPE_EXT4 => self.wtf(&mut buf, &mut input, 1024),
                WINDOW_TYPE_EXT5 => {
                    self.wtf(&mut buf, &mut input, 512);
                    self.mdct_half.imdct(&mut buf[512..], &input[512..]);
                    for i in 0..256 {
                        buf.swap(512 + i, 1023 - i);
                    }
                }
                WINDOW_TYPE_EXT6 => {
                    self.mdct_half.imdct(&mut buf, &input);
                    for i in 0..256 {
                        buf.swap(i, 511 - i);
                    }
                    self.wtf(&mut buf[512..], &mut input[512..], 512);
                }
                _ => {}
            }

            let out = &mut planes[ch][offset..];
            out[..448].copy_from_slice(&saved[..448]);
            vector_fmul_window(&mut out[448..], &saved[448..], &buf, &self.short_win, 64);
            out[576..1024].copy_from_slice(&buf[64..512]);
            saved[..448].copy_from_slice(&buf[512..960]);
            saved[448..512].copy_from_slice(&buf[7 * 128 + 64..7 * 128 + 128]);
            self.delay[ch] = saved;
            self.mdct_buf = buf;
        }
    }

    /// `on2avc_decode_subframe`.
    fn decode_subframe(
        &mut self,
        buf: &[u8],
        planes: &mut [Vec<f32>],
        offset: usize,
    ) -> Result<(), i32> {
        let mut gb = GetBitContext::init_get_bits(buf);
        if gb.get_bits1() != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.prev_window_type = self.window_type;
        self.window_type = gb.get_bits(3) as usize;
        let mode = self.modes[self.window_type];
        self.band_start = mode.band_start;
        self.num_windows = mode.num_windows as usize;
        self.num_bands = mode.num_bands as usize;
        self.is_long = self.window_type != WINDOW_TYPE_8SHORT;

        self.grouping[0] = 1;
        for i in 1..self.num_windows {
            self.grouping[i] = i32::from(gb.get_bits1() == 0);
        }

        self.read_ms_info(&mut gb);
        for i in 0..self.channels {
            self.read_channel_data(&mut gb, i)?;
        }
        if self.channels == 2 && self.ms_present != 0 {
            self.apply_ms();
        }
        if self.window_type < WINDOW_TYPE_EXT4 {
            for i in 0..self.channels {
                let mut plane = std::mem::take(&mut planes[i]);
                self.reconstruct_channel(i, &mut plane, offset);
                planes[i] = plane;
            }
        } else {
            self.reconstruct_channel_ext(planes, offset);
        }
        Ok(())
    }

    /// `on2avc_decode_frame`.
    fn decode_packet(&mut self, buf: &[u8]) -> Result<Option<AVFrame>, i32> {
        let channels = self.channels;
        let mut planes: Vec<Vec<f32>>;
        if self.is_av500 {
            planes = vec![vec![0.0f32; ON2AVC_SUBFRAME_SIZE]; channels];
            self.decode_subframe(buf, &mut planes, 0)?;
        } else {
            let mut num_frames = 0usize;
            let mut pos = 0usize;
            while buf.len().saturating_sub(pos) > 2 {
                let frame_size = u16::from_le_bytes([buf[pos], buf[pos + 1]]) as usize;
                pos += 2;
                if frame_size == 0 || frame_size > buf.len() - pos {
                    return Err(AVERROR_INVALIDDATA);
                }
                num_frames += 1;
                pos += frame_size;
            }
            if num_frames == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            planes = vec![vec![0.0f32; ON2AVC_SUBFRAME_SIZE * num_frames]; channels];
            pos = 0;
            let mut audio_off = 0usize;
            while buf.len().saturating_sub(pos) > 2 {
                let frame_size = u16::from_le_bytes([buf[pos], buf[pos + 1]]) as usize;
                pos += 2;
                self.decode_subframe(&buf[pos..pos + frame_size], &mut planes, audio_off)?;
                audio_off += ON2AVC_SUBFRAME_SIZE;
                pos += frame_size;
            }
        }

        let nb_samples = planes.first().map_or(0, Vec::len);
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = nb_samples as i32;
        frame.channels = channels as i32;
        frame.time_base = rustmpeg_util::AVRational::new(1, self.sample_rate.max(1));
        frame.channel_layout = if channels == 2 { 0x3 } else { 0x4 };
        for (i, plane) in planes.iter().enumerate() {
            let bytes: Vec<u8> = plane.iter().flat_map(|x| x.to_le_bytes()).collect();
            frame.linesize[i] = bytes.len() as i32;
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
        }
        Ok(Some(frame))
    }
}

impl Default for On2AvcDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for On2AvcDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init(par)?;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if let Some(frame) = self.decode_packet(pkt.data())? {
                    self.queue.push_back(frame);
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
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ON2AVC
    }

    fn name(&self) -> &'static str {
        "on2avc"
    }
}
