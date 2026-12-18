//! Musepack decoder core - literal port of `libavcodec/mpc.c`, plus the
//! fixed-point MPEG audio synthesis filter (`mpegaudiodsp_template.c` fixed
//! path and `dct32_template.c` fixed path) that Musepack shares with MP2/MP3.
//!
//! `mpc7.rs` and `mpc8.rs` build on the [`MpcContext`] and the synthesis
//! implemented here (upstream keeps them in the same `MPCContext`).
//!
//! Integer semantics follow the C exactly: `int` arithmetic wraps, the
//! synthesis accumulator is 64-bit and the 32-bit DCT uses `MULH` (high half
//! of a 64-bit signed product).

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::manual_clamp,
    clippy::needless_range_loop
)]
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AV_SAMPLE_FMT_S16P, AVBuffer, AVChannelLayout, AVFrame};

include!("mpc_shared_tables.rs");
include!("mpa_window_table.rs");

/// Build a planar `s16` frame from per-channel sample vectors.
#[must_use]
pub fn make_s16p_frame(planes: &[Vec<i16>], nb_samples: i32, sample_rate: i32) -> AVFrame {
    let mut frame = AVFrame::new();
    frame.nb_samples = nb_samples;
    frame.sample_rate = sample_rate;
    frame.channels = planes.len() as i32;
    frame.format = AV_SAMPLE_FMT_S16P;
    frame.ch_layout = AVChannelLayout {
        order: 1, // AV_CHANNEL_ORDER_NATIVE
        nb_channels: planes.len() as i32,
        mask: if planes.len() == 2 { 0x3 } else { 0x4 },
        map: Vec::new(),
    };
    for (i, plane) in planes.iter().enumerate() {
        let mut bytes = Vec::with_capacity(plane.len() * 2);
        for v in plane {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
        frame.data_offset[i] = 0;
        frame.linesize[i] = (plane.len() * 2) as i32;
    }
    frame
}

/// `BANDS`.
pub const BANDS: usize = 32;
/// `SAMPLES_PER_BAND`.
pub const SAMPLES_PER_BAND: usize = 36;
/// `MPC_FRAME_SIZE`.
pub const MPC_FRAME_SIZE: usize = BANDS * SAMPLES_PER_BAND;
/// `SBLIMIT` (number of subbands).
const SBLIMIT: usize = 32;

/// `FRAC_BITS` from `mpegaudio.h`.
const FRAC_BITS: i32 = 23;
/// `WFRAC_BITS` from `mpegaudio.h`.
const WFRAC_BITS: i32 = 16;
/// `OUT_SHIFT = WFRAC_BITS + FRAC_BITS - 15`.
const OUT_SHIFT: i32 = WFRAC_BITS + FRAC_BITS - 15;

/// `Band` from `mpc.h`. The upstream `Q` field is unused and dropped.
#[derive(Clone, Copy, Default)]
pub struct Band {
    /// mid-stereo flag
    pub msf: i32,
    pub res: [i32; 2],
    pub scfi: [i32; 2],
    pub scf_idx: [[i32; 3]; 2],
}

/// `AVLFG` (`libavutil/lfg.h`).
pub struct Lfg {
    state: [u32; 64],
    index: u32,
}

impl Lfg {
    /// `av_lfg_init(c, seed)`: MD5-derived state, first 8 words stay zero.
    #[must_use]
    pub fn new(seed: u32) -> Self {
        let mut state = [0u32; 64];
        let mut tmp = [0u8; 16];
        for i in (8..64).step_by(4) {
            tmp[0..4].copy_from_slice(&seed.to_le_bytes());
            tmp[4] = i as u8;
            let d = AvMd5::digest(&tmp);
            tmp = d;
            for k in 0..4 {
                state[i + k] =
                    u32::from_le_bytes([d[4 * k], d[4 * k + 1], d[4 * k + 2], d[4 * k + 3]]);
            }
        }
        Self { state, index: 0 }
    }

    /// `av_lfg_get`.
    #[inline]
    pub fn get(&mut self) -> u32 {
        let idx = (self.index & 63) as usize;
        let a = self.state[idx.wrapping_sub(24) & 63]
            .wrapping_add(self.state[idx.wrapping_sub(55) & 63]);
        self.state[idx] = a;
        self.index = self.index.wrapping_add(1);
        a
    }
}

impl Default for Lfg {
    fn default() -> Self {
        Self::new(0xDEAD_BEEF)
    }
}

/// `FFMIN(FFMAX(a, amin), amax)` with the MPA float bounds followed by the
/// C float -> int conversion (truncation).
#[inline]
fn av_clipf_to_int(a: f32) -> i32 {
    // av_clipf(a, INT32_MIN, INT32_MAX): INT32_MAX rounds to 2^31 as float.
    let v = a.max(-2_147_483_648.0).min(2_147_483_648.0);
    // Rust saturates on out-of-range; C is undefined only for exactly 2^31.
    v as i32
}

/// `av_clip_int16`.
#[inline]
fn av_clip_int16(a: i32) -> i16 {
    if a.wrapping_add(0x8000) & !0xFFFF != 0 {
        ((a >> 31) ^ 0x7FFF) as i16
    } else {
        a as i16
    }
}

// ---------------------------------------------------------------------------
// DCT32, fixed path (`dct32_template.c` with DCT32_FLOAT == 0)
// ---------------------------------------------------------------------------

/// `MULH(a, b)` = high 32 bits of the signed 64-bit product.
#[inline]
fn mulh(a: i32, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b)) >> 32) as i32
}

/// `MULH3(x, y, s)` = `MULH((s) * (x), y)`; `(s) * (x)` is unsigned 32-bit.
#[inline]
fn mulh3(x: u32, y: i32, s: u32) -> i32 {
    mulh(s.wrapping_mul(x) as i32, y)
}

// FIXHR(cos(...)) constants, literal values of the C macros.
const COS0_0: i32 = 1_075_036_753;
const COS0_1: i32 = 1_085_490_621;
const COS0_2: i32 = 1_106_914_669;
const COS0_3: i32 = 1_140_405_281;
const COS0_4: i32 = 1_187_781_572;
const COS0_5: i32 = 1_251_843_312;
const COS0_6: i32 = 1_336_817_425;
const COS0_7: i32 = 1_449_139_879;
const COS0_8: i32 = 1_598_879_467;
const COS0_9: i32 = 1_802_489_638;
const COS0_10: i32 = 2_088_574_387;
const COS0_11: i32 = 1_255_676_567;
const COS0_12: i32 = 1_593_609_622;
const COS0_13: i32 = 1_104_762_768;
const COS0_14: i32 = 1_829_445_839;
const COS0_15: i32 = 1_367_679_739;
const COS1_0: i32 = 1_078_937_202;
const COS1_1: i32 = 1_122_057_232;
const COS1_2: i32 = 1_217_503_044;
const COS1_3: i32 = 1_389_039_203;
const COS1_4: i32 = 1_692_549_166;
const COS1_5: i32 = 1_138_893_993;
const COS1_6: i32 = 1_849_463_489;
const COS1_7: i32 = 1_369_329_156;
const COS2_0: i32 = 1_094_777_670;
const COS2_1: i32 = 1_291_378_312;
const COS2_2: i32 = 1_932_684_223;
const COS2_3: i32 = 1_375_954_754;
const COS3_0: i32 = 1_162_209_775;
const COS3_1: i32 = 1_402_911_301;
const COS4_0: i32 = 1_518_500_250;

/// `ff_dct32_fixed`.
#[allow(clippy::too_many_lines)]
fn dct32(out: &mut [i32; 32], tab: &[i32; 32]) {
    let mut val = [0u32; 32];
    for (v, t) in val.iter_mut().zip(tab.iter()) {
        *v = *t as u32;
    }

    macro_rules! bf {
        ($a:expr, $b:expr, $c:expr, $s:expr) => {{
            let tmp0 = val[$a].wrapping_add(val[$b]);
            let tmp1 = val[$a].wrapping_sub(val[$b]);
            val[$a] = tmp0;
            val[$b] = mulh3(tmp1, $c, 1u32 << $s) as u32;
        }};
    }
    macro_rules! bf0 {
        ($a:expr, $b:expr, $c:expr, $s:expr) => {{
            let tmp0 = (tab[$a] as u32).wrapping_add(tab[$b] as u32);
            let tmp1 = (tab[$a] as u32).wrapping_sub(tab[$b] as u32);
            val[$a] = tmp0;
            val[$b] = mulh3(tmp1, $c, 1u32 << $s) as u32;
        }};
    }
    macro_rules! bf1 {
        ($a:expr, $b:expr, $c:expr, $d:expr) => {{
            bf!($a, $b, COS4_0, 1);
            bf!($c, $d, -COS4_0, 1);
            val[$c] = val[$c].wrapping_add(val[$d]);
        }};
    }
    macro_rules! bf2 {
        ($a:expr, $b:expr, $c:expr, $d:expr) => {{
            bf!($a, $b, COS4_0, 1);
            bf!($c, $d, -COS4_0, 1);
            val[$c] = val[$c].wrapping_add(val[$d]);
            val[$a] = val[$a].wrapping_add(val[$c]);
            val[$c] = val[$c].wrapping_add(val[$b]);
            val[$b] = val[$b].wrapping_add(val[$d]);
        }};
    }
    macro_rules! add {
        ($a:expr, $b:expr) => {
            val[$a] = val[$a].wrapping_add(val[$b]);
        };
    }

    /* pass 1 */
    bf0!(0, 31, COS0_0, 1);
    bf0!(15, 16, COS0_15, 5);
    /* pass 2 */
    bf!(0, 15, COS1_0, 1);
    bf!(16, 31, -COS1_0, 1);
    /* pass 1 */
    bf0!(7, 24, COS0_7, 1);
    bf0!(8, 23, COS0_8, 1);
    /* pass 2 */
    bf!(7, 8, COS1_7, 4);
    bf!(23, 24, -COS1_7, 4);
    /* pass 3 */
    bf!(0, 7, COS2_0, 1);
    bf!(8, 15, -COS2_0, 1);
    bf!(16, 23, COS2_0, 1);
    bf!(24, 31, -COS2_0, 1);
    /* pass 1 */
    bf0!(3, 28, COS0_3, 1);
    bf0!(12, 19, COS0_12, 2);
    /* pass 2 */
    bf!(3, 12, COS1_3, 1);
    bf!(19, 28, -COS1_3, 1);
    /* pass 1 */
    bf0!(4, 27, COS0_4, 1);
    bf0!(11, 20, COS0_11, 2);
    /* pass 2 */
    bf!(4, 11, COS1_4, 1);
    bf!(20, 27, -COS1_4, 1);
    /* pass 3 */
    bf!(3, 4, COS2_3, 3);
    bf!(11, 12, -COS2_3, 3);
    bf!(19, 20, COS2_3, 3);
    bf!(27, 28, -COS2_3, 3);
    /* pass 4 */
    bf!(0, 3, COS3_0, 1);
    bf!(4, 7, -COS3_0, 1);
    bf!(8, 11, COS3_0, 1);
    bf!(12, 15, -COS3_0, 1);
    bf!(16, 19, COS3_0, 1);
    bf!(20, 23, -COS3_0, 1);
    bf!(24, 27, COS3_0, 1);
    bf!(28, 31, -COS3_0, 1);

    /* pass 1 */
    bf0!(1, 30, COS0_1, 1);
    bf0!(14, 17, COS0_14, 3);
    /* pass 2 */
    bf!(1, 14, COS1_1, 1);
    bf!(17, 30, -COS1_1, 1);
    /* pass 1 */
    bf0!(6, 25, COS0_6, 1);
    bf0!(9, 22, COS0_9, 1);
    /* pass 2 */
    bf!(6, 9, COS1_6, 2);
    bf!(22, 25, -COS1_6, 2);
    /* pass 3 */
    bf!(1, 6, COS2_1, 1);
    bf!(9, 14, -COS2_1, 1);
    bf!(17, 22, COS2_1, 1);
    bf!(25, 30, -COS2_1, 1);

    /* pass 1 */
    bf0!(2, 29, COS0_2, 1);
    bf0!(13, 18, COS0_13, 3);
    /* pass 2 */
    bf!(2, 13, COS1_2, 1);
    bf!(18, 29, -COS1_2, 1);
    /* pass 1 */
    bf0!(5, 26, COS0_5, 1);
    bf0!(10, 21, COS0_10, 1);
    /* pass 2 */
    bf!(5, 10, COS1_5, 2);
    bf!(21, 26, -COS1_5, 2);
    /* pass 3 */
    bf!(2, 5, COS2_2, 1);
    bf!(10, 13, -COS2_2, 1);
    bf!(18, 21, COS2_2, 1);
    bf!(26, 29, -COS2_2, 1);
    /* pass 4 */
    bf!(1, 2, COS3_1, 2);
    bf!(5, 6, -COS3_1, 2);
    bf!(9, 10, COS3_1, 2);
    bf!(13, 14, -COS3_1, 2);
    bf!(17, 18, COS3_1, 2);
    bf!(21, 22, -COS3_1, 2);
    bf!(25, 26, COS3_1, 2);
    bf!(29, 30, -COS3_1, 2);

    /* pass 5 */
    bf1!(0, 1, 2, 3);
    bf2!(4, 5, 6, 7);
    bf1!(8, 9, 10, 11);
    bf2!(12, 13, 14, 15);
    bf1!(16, 17, 18, 19);
    bf2!(20, 21, 22, 23);
    bf1!(24, 25, 26, 27);
    bf2!(28, 29, 30, 31);

    /* pass 6 */
    add!(8, 12);
    add!(12, 10);
    add!(10, 14);
    add!(14, 9);
    add!(9, 13);
    add!(13, 11);
    add!(11, 15);

    out[0] = val[0] as i32;
    out[16] = val[1] as i32;
    out[8] = val[2] as i32;
    out[24] = val[3] as i32;
    out[4] = val[4] as i32;
    out[20] = val[5] as i32;
    out[12] = val[6] as i32;
    out[28] = val[7] as i32;
    out[2] = val[8] as i32;
    out[18] = val[9] as i32;
    out[10] = val[10] as i32;
    out[26] = val[11] as i32;
    out[6] = val[12] as i32;
    out[22] = val[13] as i32;
    out[14] = val[14] as i32;
    out[30] = val[15] as i32;

    add!(24, 28);
    add!(28, 26);
    add!(26, 30);
    add!(30, 25);
    add!(25, 29);
    add!(29, 27);
    add!(27, 31);

    out[1] = (val[16] as i32).wrapping_add(val[24] as i32);
    out[17] = (val[17] as i32).wrapping_add(val[25] as i32);
    out[9] = (val[18] as i32).wrapping_add(val[26] as i32);
    out[25] = (val[19] as i32).wrapping_add(val[27] as i32);
    out[5] = (val[20] as i32).wrapping_add(val[28] as i32);
    out[21] = (val[21] as i32).wrapping_add(val[29] as i32);
    out[13] = (val[22] as i32).wrapping_add(val[30] as i32);
    out[29] = (val[23] as i32).wrapping_add(val[31] as i32);
    out[3] = (val[24] as i32).wrapping_add(val[20] as i32);
    out[19] = (val[25] as i32).wrapping_add(val[21] as i32);
    out[11] = (val[26] as i32).wrapping_add(val[22] as i32);
    out[27] = (val[27] as i32).wrapping_add(val[23] as i32);
    out[7] = (val[28] as i32).wrapping_add(val[18] as i32);
    out[23] = (val[29] as i32).wrapping_add(val[19] as i32);
    out[15] = (val[30] as i32).wrapping_add(val[17] as i32);
    out[31] = val[31] as i32;
}

// ---------------------------------------------------------------------------
// MPEG audio synthesis filter, fixed path
// ---------------------------------------------------------------------------

/// Fixed-point MPA synthesis state (`MPADSPContext` subset).
pub struct MpaDsp {
    window: [i32; 768],
}

impl MpaDsp {
    /// `ff_mpa_synth_init_fixed`.
    #[must_use]
    pub fn new() -> Self {
        let mut window = [0i32; 768];
        for i in 0..257usize {
            let mut v = ff_mpa_enwindow[i];
            window[i] = v;
            if (i & 63) != 0 {
                v = -v;
            }
            if i != 0 {
                window[512 - i] = v;
            }
        }
        for i in 0..8usize {
            for j in 0..16usize {
                window[512 + 16 * i + j] = window[64 * i + 32 - j];
            }
        }
        for i in 0..8usize {
            for j in 0..16usize {
                window[512 + 128 + 16 * i + j] = window[64 * i + 48 - j];
            }
        }
        Self { window }
    }
}

impl Default for MpaDsp {
    fn default() -> Self {
        Self::new()
    }
}

/// `round_sample`.
#[inline]
fn round_sample(sum: &mut i64) -> i16 {
    let sum1 = (*sum >> OUT_SHIFT) as i32;
    *sum &= (1i64 << OUT_SHIFT) - 1;
    av_clip_int16(sum1)
}

/// `ff_mpadsp_apply_window_fixed` for `incr == 1`.
///
/// `base` is the rotating `synth_buf_offset`: upstream passes
/// `synth_buf_ptr + offset` to this function, so every access is relative
/// to it (including the wrap copy at `base + 512`).
fn apply_window(
    synth_buf: &mut [i32; 1024],
    base: usize,
    window: &[i32; 768],
    dither_state: &mut i32,
    samples: &mut [i16; 32],
) {
    // copy to avoid wrap
    let (lo, hi) = synth_buf.split_at_mut(base + 512);
    hi[0..32].copy_from_slice(&lo[base..base + 32]);

    let mut sum: i64 = i64::from(*dither_state);
    let mut w = 0usize;
    let mut w2 = 31usize;

    let mut p = base + 16;
    for k in 0..8 {
        sum += i64::from(window[w + k * 64]) * i64::from(synth_buf[p + k * 64]);
    }
    p = base + 48;
    for k in 0..8 {
        sum -= i64::from(window[w + 32 + k * 64]) * i64::from(synth_buf[p + k * 64]);
    }
    samples[0] = round_sample(&mut sum);
    w += 1;

    for j in 1..16usize {
        let mut sum2: i64 = 0;
        p = base + 16 + j;
        for k in 0..8 {
            let tmp = i64::from(synth_buf[p + k * 64]);
            sum += i64::from(window[w + k * 64]) * tmp;
            sum2 -= i64::from(window[w2 + k * 64]) * tmp;
        }
        p = base + 48 - j;
        for k in 0..8 {
            let tmp = i64::from(synth_buf[p + k * 64]);
            sum -= i64::from(window[w + 32 + k * 64]) * tmp;
            sum2 -= i64::from(window[w2 + 32 + k * 64]) * tmp;
        }

        samples[j] = round_sample(&mut sum);
        sum += sum2;
        samples[32 - j] = round_sample(&mut sum);
        w += 1;
        w2 -= 1;
    }

    p = base + 32;
    for k in 0..8 {
        sum -= i64::from(window[w + 32 + k * 64]) * i64::from(synth_buf[p + k * 64]);
    }
    samples[16] = round_sample(&mut sum);
    *dither_state = sum as i32;
}

/// `ff_mpa_synth_filter_fixed` (with `incr == 1`).
fn synth_filter(
    dsp: &MpaDsp,
    synth_buf: &mut [i32; 1024],
    synth_buf_offset: &mut i32,
    dither_state: &mut i32,
    samples: &mut [i16],
    sb_samples: &[i32; 32],
) {
    let offset = *synth_buf_offset as usize;
    let mut tmp = [0i32; 32];
    dct32(&mut tmp, sb_samples);
    synth_buf[offset..offset + 32].copy_from_slice(&tmp);
    let mut out = [0i16; 32];
    apply_window(synth_buf, offset, &dsp.window, dither_state, &mut out);
    samples.copy_from_slice(&out);
    *synth_buf_offset = (offset as i32 - 32) & 511;
}

// ---------------------------------------------------------------------------
// MPCContext and synthesis (`mpc.c`)
// ---------------------------------------------------------------------------

/// Shared `MPCContext` state (synthesis buffers, bands, Q, LFG, ...).
pub struct MpcContext {
    pub mss: i32,
    pub maxbands: i32,
    pub last_max_band: i32,
    pub last_bits_used: i32,
    pub old_dscf: [[i32; BANDS]; 2],
    pub bands: [Band; BANDS],
    pub q: [[i32; MPC_FRAME_SIZE]; 2],
    pub cur_frame: i32,
    pub frames: i32,
    pub rnd: Lfg,
    pub synth_buf: [[i32; 1024]; 2],
    pub synth_buf_offset: [i32; 2],
    pub sb_samples: [[[i32; SBLIMIT]; SAMPLES_PER_BAND]; 2],
}

impl Default for MpcContext {
    fn default() -> Self {
        Self {
            mss: 0,
            maxbands: 0,
            last_max_band: 0,
            last_bits_used: 0,
            old_dscf: [[0; BANDS]; 2],
            bands: [Band::default(); BANDS],
            q: [[0; MPC_FRAME_SIZE]; 2],
            cur_frame: 0,
            frames: 0,
            rnd: Lfg::default(),
            synth_buf: [[0; 1024]; 2],
            synth_buf_offset: [0; 2],
            sb_samples: [[[0; SBLIMIT]; SAMPLES_PER_BAND]; 2],
        }
    }
}

impl MpcContext {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `mpc_synth()`.
    fn synth(&mut self, dsp: &MpaDsp, out: &mut [Vec<i16>], channels: usize) {
        let mut dither_state = 0i32;

        for ch in 0..channels {
            for i in 0..SAMPLES_PER_BAND {
                let mut chunk = [0i16; 32];
                synth_filter(
                    dsp,
                    &mut self.synth_buf[ch],
                    &mut self.synth_buf_offset[ch],
                    &mut dither_state,
                    &mut chunk,
                    &self.sb_samples[ch][i],
                );
                out[ch][32 * i..32 * i + 32].copy_from_slice(&chunk);
            }
        }
    }

    /// `ff_mpc_dequantize_and_synth()`.
    pub fn dequantize_and_synth(
        &mut self,
        dsp: &MpaDsp,
        maxband: i32,
        out: &mut [Vec<i16>],
        channels: usize,
    ) {
        for sb in &mut self.sb_samples {
            for b in sb {
                b.fill(0);
            }
        }
        let mut off = 0usize;
        let mut i = 0i32;
        while i <= maxband {
            for ch in 0..2usize {
                let res = self.bands[i as usize].res[ch];
                if res != 0 {
                    // Upstream indexes mpc_CC[res+1] unchecked; out-of-range
                    // values (malformed SV8) read out of bounds there.
                    let cc = if (-1..18).contains(&res) {
                        mpc_CC[(res + 1) as usize]
                    } else {
                        0.0
                    };
                    let mut j = 0usize;
                    let mut mul =
                        cc * mpc_SCF[(self.bands[i as usize].scf_idx[ch][0] & 0xFF) as usize];
                    while j < 12 {
                        self.sb_samples[ch][j][i as usize] =
                            av_clipf_to_int(mul * self.q[ch][j + off] as f32);
                        j += 1;
                    }
                    mul = cc * mpc_SCF[(self.bands[i as usize].scf_idx[ch][1] & 0xFF) as usize];
                    while j < 24 {
                        self.sb_samples[ch][j][i as usize] =
                            av_clipf_to_int(mul * self.q[ch][j + off] as f32);
                        j += 1;
                    }
                    mul = cc * mpc_SCF[(self.bands[i as usize].scf_idx[ch][2] & 0xFF) as usize];
                    while j < SAMPLES_PER_BAND {
                        self.sb_samples[ch][j][i as usize] =
                            av_clipf_to_int(mul * self.q[ch][j + off] as f32);
                        j += 1;
                    }
                }
            }
            if self.bands[i as usize].msf != 0 {
                for j in 0..SAMPLES_PER_BAND {
                    let t1 = self.sb_samples[0][j][i as usize] as u32;
                    let t2 = self.sb_samples[1][j][i as usize] as u32;
                    self.sb_samples[0][j][i as usize] = t1.wrapping_add(t2) as i32;
                    self.sb_samples[1][j][i as usize] = t1.wrapping_sub(t2) as i32;
                }
            }
            off += SAMPLES_PER_BAND;
            i += 1;
        }

        self.synth(dsp, out, channels);
    }
}
