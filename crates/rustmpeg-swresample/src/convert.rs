//! Audio format conversion and buffer framework - literal port of
//! `libswresample/audioconvert.c` (release/9.1) plus `dsd2pcm.c`.
//!
//! `convert_sample` is the C `CONV_FUNC` table entry for one packed sample
//! pair; `AudioData`/`AudioConvert`/`swri_audio_convert` are the strided
//! planar/packed driver used by [`crate::context::SwrContext`].
//!
//! Integer paths use C's truncating shifts/multiplies (`wrapping` where C
//! would overflow). Float paths use `lrintf`/`llrint` equivalents:
//! round-to-nearest-even then saturating clip (`av_clip*`), exactly as
//! `av_clip_int16(lrintf(...))` etc. compose in C.

use std::sync::OnceLock;

use rustmpeg_util::{
    av_clip_int16, av_clip_uint8, av_get_bytes_per_sample, av_get_packed_sample_fmt,
    av_get_planar_sample_fmt, av_sample_fmt_is_planar, AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DSD,
    AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_U8,
};

/// `SWR_CH_MAX` (swresample_internal.h).
pub const SWR_CH_MAX: usize = 64;

#[inline]
pub fn clipl_i32(v: i64) -> i32 {
    if v > i32::MAX as i64 {
        i32::MAX
    } else if v < i32::MIN as i64 {
        i32::MIN
    } else {
        v as i32
    }
}

/// `lrintf`: round half-to-even to i32 (C default rounding mode).
/// Out-of-range/NaN follow C's UB-free clip composition: Rust saturates.
#[inline]
pub fn lrintf(v: f32) -> i32 {
    let r = v.round_ties_even();
    if r >= i32::MAX as f32 {
        i32::MAX
    } else if r <= i32::MIN as f32 {
        i32::MIN
    } else {
        r as i32
    }
}

/// `llrintf` -> i64.
#[inline]
pub fn llrintf(v: f32) -> i64 {
    let r = v.round_ties_even();
    if r >= i64::MAX as f32 {
        i64::MAX
    } else if r <= i64::MIN as f32 {
        i64::MIN
    } else {
        r as i64
    }
}

/// `lrint` (double arg) -> i32.
#[inline]
pub fn lrint(v: f64) -> i32 {
    let r = v.round_ties_even();
    if r >= i32::MAX as f64 {
        i32::MAX
    } else if r <= i32::MIN as f64 {
        i32::MIN
    } else {
        r as i32
    }
}

/// `llrint` (double arg) -> i64.
#[inline]
pub fn llrint(v: f64) -> i64 {
    let r = v.round_ties_even();
    if r >= i64::MAX as f64 {
        i64::MAX
    } else if r <= i64::MIN as f64 {
        i64::MIN
    } else {
        r as i64
    }
}

#[inline]
fn read_i16(s: &[u8]) -> i16 {
    i16::from_le_bytes([s[0], s[1]])
}
#[inline]
fn read_i32(s: &[u8]) -> i32 {
    i32::from_le_bytes([s[0], s[1], s[2], s[3]])
}
#[inline]
fn read_i64(s: &[u8]) -> i64 {
    i64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
}
#[inline]
fn read_f32(s: &[u8]) -> f32 {
    f32::from_le_bytes([s[0], s[1], s[2], s[3]])
}
#[inline]
fn read_f64(s: &[u8]) -> f64 {
    f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
}

/// One packed sample conversion (`CONV_FUNC` body): `dst_fmt`/`src_fmt` are
/// packed formats (U8/S16/S32/FLT/DBL/S64). DSD pairs are handled by
/// [`swri_audio_convert`] (stateful filter) and are not accepted here.
pub fn convert_sample(dst_fmt: i32, src_fmt: i32, src: &[u8], dst: &mut [u8]) {
    match (src_fmt, dst_fmt) {
        // --- from U8 ---
        (AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_U8) => dst[0] = src[0],
        (AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_S16) => {
            let v = ((src[0] as i32 - 0x80) << 8) as i16;
            dst[..2].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_S32) => {
            let v = ((src[0] as i32 - 0x80) << 24) as i32;
            dst[..4].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_S64) => {
            let v = ((src[0] as i64 - 0x80) << 56) as i64;
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_FLT) => {
            let v = (src[0] as i32 - 0x80) as f32 * (1.0f32 / (1 << 7) as f32);
            dst[..4].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_DBL) => {
            let v = (src[0] as i32 - 0x80) as f64 * (1.0 / (1 << 7) as f64);
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        // --- from S16 ---
        (AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_U8) => {
            let v = read_i16(src);
            dst[0] = ((v >> 8) as i32 + 0x80) as u8;
        }
        (AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16) => dst[..2].copy_from_slice(&src[..2]),
        (AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32) => {
            let v = read_i16(src) as i32 * (1 << 16);
            dst[..4].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S64) => {
            let v = (read_i16(src) as i64) << 48;
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_FLT) => {
            let v = read_i16(src) as f32 * (1.0f32 / (1 << 15) as f32);
            dst[..4].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_DBL) => {
            let v = read_i16(src) as f64 * (1.0 / (1 << 15) as f64);
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        // --- from S32 ---
        (AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_U8) => {
            let v = read_i32(src);
            dst[0] = ((v >> 24) + 0x80) as u8;
        }
        (AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S16) => {
            let v = read_i32(src);
            dst[..2].copy_from_slice(&((v >> 16) as i16).to_le_bytes());
        }
        (AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S32) => dst[..4].copy_from_slice(&src[..4]),
        (AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S64) => {
            let v = (read_i32(src) as i64) << 32;
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_FLT) => {
            let v = read_i32(src) as f32 * (1.0f32 / (1u32 << 31) as f32);
            dst[..4].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_DBL) => {
            let v = read_i32(src) as f64 * (1.0 / (1u32 << 31) as f64);
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        // --- from S64 ---
        (AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_U8) => {
            let v = read_i64(src);
            dst[0] = ((v >> 56) + 0x80) as u8;
        }
        (AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_S16) => {
            let v = read_i64(src);
            dst[..2].copy_from_slice(&((v >> 48) as i16).to_le_bytes());
        }
        (AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_S32) => {
            let v = read_i64(src);
            dst[..4].copy_from_slice(&((v >> 32) as i32).to_le_bytes());
        }
        (AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_S64) => dst[..8].copy_from_slice(&src[..8]),
        (AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_FLT) => {
            let v = read_i64(src) as f32 * (1.0f32 / 9223372036854775808.0f32);
            dst[..4].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_DBL) => {
            let v = read_i64(src) as f64 * (1.0 / 9223372036854775808.0);
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        // --- from FLT ---
        (AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_U8) => {
            let v = read_f32(src);
            dst[0] = av_clip_uint8(lrintf(v * (1 << 7) as f32) + 0x80);
        }
        (AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16) => {
            let v = read_f32(src);
            dst[..2].copy_from_slice(&av_clip_int16(lrintf(v * (1 << 15) as f32)).to_le_bytes());
        }
        (AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S32) => {
            let v = read_f32(src);
            dst[..4].copy_from_slice(&clipl_i32(llrintf(v * (1u32 << 31) as f32)).to_le_bytes());
        }
        (AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S64) => {
            let v = read_f32(src);
            dst[..8].copy_from_slice(&llrintf(v * 9223372036854775808.0f32).to_le_bytes());
        }
        (AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLT) => dst[..4].copy_from_slice(&src[..4]),
        (AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_DBL) => {
            let v = read_f32(src) as f64;
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        // --- from DBL ---
        (AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_U8) => {
            let v = read_f64(src);
            dst[0] = av_clip_uint8(lrint(v * (1 << 7) as f64) + 0x80);
        }
        (AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_S16) => {
            let v = read_f64(src);
            dst[..2].copy_from_slice(&av_clip_int16(lrint(v * (1 << 15) as f64)).to_le_bytes());
        }
        (AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_S32) => {
            let v = read_f64(src);
            dst[..4].copy_from_slice(&clipl_i32(llrint(v * (1u32 << 31) as f64)).to_le_bytes());
        }
        (AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_S64) => {
            let v = read_f64(src);
            dst[..8].copy_from_slice(&llrint(v * 9223372036854775808.0).to_le_bytes());
        }
        (AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_FLT) => {
            let v = read_f64(src) as f32;
            dst[..4].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBL) => dst[..8].copy_from_slice(&src[..8]),
        // DSD identity only (the DSD->FLT filter needs per-channel state).
        (AV_SAMPLE_FMT_DSD, AV_SAMPLE_FMT_DSD) => dst[0] = src[0],
        _ => {
            // Unsupported pair: DSD->FLT goes through swri_audio_convert's
            // stateful path; anything else is rejected at alloc time.
            let n = 8.min(dst.len());
            dst[..n].fill(0);
        }
    }
}

// ---------------------------------------------------------------------------
// dsd2pcm.c
// ---------------------------------------------------------------------------

const DSD_HTAPS: usize = 48;
const DSD_FIFOSIZE: usize = 16;
const DSD_FIFOMASK: usize = DSD_FIFOSIZE - 1;
const DSD_CTABLES: usize = DSD_HTAPS.div_ceil(8);

const HTAPS: [f64; DSD_HTAPS] = [
    0.09950731974056658, 0.09562845727714668, 0.08819647126516944,
    0.07782552527068175, 0.06534876523171299, 0.05172629311427257,
    0.0379429484910187, 0.02490921351762261, 0.0133774746265897,
    0.003883043418804416, -0.003284703416210726, -0.008080250212687497,
    -0.01067241812471033, -0.01139427235000863, -0.0106813877974587,
    -0.009007905078766049, -0.006828859761015335, -0.004535184322001496,
    -0.002425035959059578, -0.0006922187080790708, 0.0005700762133516592,
    0.001353838005269448, 0.001713709169690937, 0.001742046839472948,
    0.001545601648013235, 0.001226696225277855, 0.0008704322683580222,
    0.0005381636200535649, 0.000266446345425276, 7.002968738383528e-05,
    -5.279407053811266e-05, -0.0001140625650874684, -0.0001304796361231895,
    -0.0001189970287491285, -9.396247155265073e-05, -6.577634378272832e-05,
    -4.07492895872535e-05, -2.17407957554587e-05, -9.163058931391722e-06,
    -2.017460145032201e-06, 1.249721855219005e-06, 2.166655190537392e-06,
    1.930520892991082e-06, 1.319400334374195e-06, 7.410039764949091e-07,
    3.423230509967409e-07, 1.244182214744588e-07, 3.130441005359396e-08,
];

fn ctables() -> &'static [[f64; 256]; DSD_CTABLES] {
    static TABLES: OnceLock<[[f64; 256]; DSD_CTABLES]> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut t = [[0.0f64; 256]; DSD_CTABLES];
        for e in 0..256usize {
            let mut acc = [0.0f64; DSD_CTABLES];
            for m in 0..8 {
                let bit = ((e >> (7 - m)) & 1) as i32;
                let sign = (bit * 2 - 1) as f64;
                for (ti, a) in acc.iter_mut().enumerate() {
                    *a += sign * HTAPS[ti * 8 + m];
                }
            }
            for (ti, a) in acc.iter().enumerate() {
                t[DSD_CTABLES - 1 - ti][e] = *a;
            }
        }
        t
    })
}

/// Per-channel DSD filter state (`DSDContext`).
#[derive(Clone, Debug)]
pub struct DsdContext {
    pub buf: [u8; DSD_FIFOSIZE],
    pub pos: u32,
}

impl Default for DsdContext {
    fn default() -> Self {
        Self {
            buf: [0x69; DSD_FIFOSIZE],
            pos: 0,
        }
    }
}

/// `swri_dsd2pcm_translate`: one channel of MSB-first DSD bytes to f32.
pub fn swri_dsd2pcm_translate(
    s: &mut DsdContext,
    mut samples: usize,
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    let tables = ctables();
    let mut buf = s.buf;
    let mut pos = s.pos as usize;
    let mut sp = 0usize;
    let mut dp = 0usize;
    while samples > 0 {
        samples -= 1;
        buf[pos] = src[sp];
        sp += src_stride;

        let p = (pos.wrapping_sub(DSD_CTABLES)) & DSD_FIFOMASK;
        buf[p] = buf[p].reverse_bits();

        let mut sum = 0.0f64;
        for i in 0..DSD_CTABLES {
            let a = buf[(pos.wrapping_sub(i)) & DSD_FIFOMASK] as usize;
            let b = buf[(pos.wrapping_sub(DSD_CTABLES * 2 - 1) + i) & DSD_FIFOMASK] as usize;
            sum += tables[i][a] + tables[i][b];
        }
        let v = sum as f32;
        dst[dp..dp + 4].copy_from_slice(&v.to_le_bytes());
        dp += dst_stride;

        pos = (pos + 1) & DSD_FIFOMASK;
    }
    s.pos = pos as u32;
    s.buf = buf;
}

// ---------------------------------------------------------------------------
// AudioData / AudioConvert
// ---------------------------------------------------------------------------

/// Byte-plane audio buffer matching C `AudioData`. Planar formats hold one
/// plane per channel; packed formats hold the interleaved buffer in
/// `ch[0]` (channel views are computed as `i*ch_count + ch`).
#[derive(Clone, Debug, Default)]
pub struct AudioData {
    pub ch: Vec<Vec<u8>>,
    pub ch_count: i32,
    pub bps: usize,
    /// Allocated capacity in samples (bookkeeping only).
    pub count: i32,
    pub planar: bool,
    pub fmt: i32,
}

impl AudioData {
    pub fn new(fmt: i32, ch_count: i32) -> Self {
        let mut a = Self {
            ch: Vec::new(),
            ch_count,
            bps: 0,
            count: 0,
            planar: false,
            fmt: -1,
        };
        a.set_fmt(fmt);
        a
    }

    /// `set_audiodata_fmt` (mono is always treated as planar).
    pub fn set_fmt(&mut self, fmt: i32) {
        self.fmt = fmt;
        self.bps = av_get_bytes_per_sample(fmt).max(0) as usize;
        self.planar = av_sample_fmt_is_planar(fmt);
        if self.ch_count == 1 {
            self.planar = true;
        }
        let planes = if self.planar {
            self.ch_count.max(0) as usize
        } else {
            1
        };
        self.ch.resize(planes, Vec::new());
    }

    /// `swri_realloc_audio(a, count)` capacity semantics: no-op when the
    /// current capacity suffices, otherwise grow to `2*count` samples
    /// (C doubles) and zero-fill the new region. Returns true when it grew.
    pub fn alloc(&mut self, samples: usize) -> bool {
        if self.bps == 0 || self.ch_count <= 0 {
            return false;
        }
        if self.count >= samples as i32 {
            return false;
        }
        let samples = samples.saturating_mul(2);
        let per_plane = samples
            .checked_mul(self.bps)
            .and_then(|v| {
                if self.planar {
                    Some(v)
                } else {
                    v.checked_mul(self.ch_count as usize)
                }
            });
        let Some(need) = per_plane else {
            return false;
        };
        for plane in &mut self.ch {
            if plane.len() < need {
                plane.resize(need, 0);
            }
        }
        self.count = samples.min(i32::MAX as usize) as i32;
        true
    }

    /// Read-only sample bytes for channel `ch`, sample `i` (absolute index).
    #[inline]
    pub fn sample(&self, ch: usize, i: usize) -> &[u8] {
        if self.planar {
            let off = i * self.bps;
            &self.ch[ch][off..off + self.bps]
        } else {
            let off = (i * self.ch_count as usize + ch) * self.bps;
            &self.ch[0][off..off + self.bps]
        }
    }

    /// Write sample bytes for channel `ch`, sample `i`.
    #[inline]
    pub fn sample_mut(&mut self, ch: usize, i: usize, val: &[u8]) {
        if self.planar {
            let off = i * self.bps;
            self.ch[ch][off..off + self.bps].copy_from_slice(&val[..self.bps]);
        } else {
            let off = (i * self.ch_count as usize + ch) * self.bps;
            self.ch[0][off..off + self.bps].copy_from_slice(&val[..self.bps]);
        }
    }
}

/// `AudioConvert`.
#[derive(Clone, Debug)]
pub struct AudioConvert {
    pub channels: i32,
    pub out_fmt: i32,
    pub in_fmt: i32,
    pub ch_map: Option<Vec<i32>>,
    pub silence: [u8; 8],
    pub dsd_state: Vec<DsdContext>,
}

/// Silence fill byte for a format (audioconvert.c `ctx->silence` init):
/// U8/U8P -> 0x80, DSD -> 0x69, else 0x00.
pub fn silence_byte(packed_fmt: i32) -> u8 {
    match packed_fmt {
        AV_SAMPLE_FMT_U8 => 0x80,
        AV_SAMPLE_FMT_DSD => 0x69,
        _ => 0x00,
    }
}

/// Whether the C converter table has a (packed) pair. DSD source only
/// converts to FLT (via the dsd2pcm filter) or DSD identity.
pub fn pair_supported(out_fmt_packed: i32, in_fmt_packed: i32) -> bool {
    if in_fmt_packed == AV_SAMPLE_FMT_DSD {
        return out_fmt_packed == AV_SAMPLE_FMT_DSD || out_fmt_packed == AV_SAMPLE_FMT_FLT;
    }
    matches!((in_fmt_packed, out_fmt_packed), (0..=4 | 10, 0..=4 | 10))
}

impl AudioConvert {
    /// `swri_audio_convert_alloc` (channel map as owned slice).
    pub fn new(out_fmt: i32, in_fmt: i32, channels: i32, ch_map: Option<Vec<i32>>) -> Option<Self> {
        let out_p = av_get_packed_sample_fmt(out_fmt);
        let in_p = av_get_packed_sample_fmt(in_fmt);
        if !pair_supported(out_p, in_p) {
            return None;
        }
        let (mut in_fmt, mut out_fmt) = (in_fmt, out_fmt);
        if channels == 1 {
            in_fmt = av_get_planar_sample_fmt(in_fmt);
            out_fmt = av_get_planar_sample_fmt(out_fmt);
        }
        let mut silence = [0u8; 8];
        if in_fmt == AV_SAMPLE_FMT_U8 || in_fmt == rustmpeg_util::AV_SAMPLE_FMT_U8P {
            silence = [0x80; 8];
        }
        let mut dsd_state = Vec::new();
        if in_fmt == AV_SAMPLE_FMT_DSD {
            silence = [0x69; 8];
            dsd_state = vec![DsdContext::default(); channels.max(0) as usize];
        }
        Some(Self {
            channels,
            out_fmt,
            in_fmt,
            ch_map,
            silence,
            dsd_state,
        })
    }

    /// `swri_audio_convert(ctx, out, in, len)` scalar path.
    pub fn convert(&mut self, out: &mut AudioData, input: &AudioData, len: i32) {
        let out_p = av_get_packed_sample_fmt(self.out_fmt);
        let in_p = av_get_packed_sample_fmt(self.in_fmt);
        let os = if out.planar { 1 } else { out.ch_count as usize } * out.bps;
        let len = len.max(0) as usize;
        let mut tmp = [0u8; 8];
        for ch in 0..self.channels.max(0) as usize {
            let ich = match &self.ch_map {
                Some(m) => m.get(ch).copied().unwrap_or(-1),
                None => ch as i32,
            };
            let is = if ich < 0 {
                0
            } else if input.planar {
                input.bps
            } else {
                input.ch_count as usize * input.bps
            };
            for i in 0..len {
                let src: &[u8] = if ich < 0 {
                    &self.silence[..input.bps]
                } else if input.planar {
                    let off = i * is;
                    &input.ch[ich as usize][off..off + input.bps]
                } else {
                    let off = (i * input.ch_count as usize + ich as usize) * input.bps;
                    &input.ch[0][off..off + input.bps]
                };
                if in_p == AV_SAMPLE_FMT_DSD && out_p == AV_SAMPLE_FMT_FLT {
                    // DSD -> FLT: stateful 96-tap FIR, one byte in -> one f32 out.
                    let st = &mut self.dsd_state[ch];
                    let d = &mut tmp[..4];
                    let srcb = [src[0]];
                    swri_dsd2pcm_translate(st, 1, &srcb, 1, d, 4);
                } else {
                    convert_sample(out_p, in_p, src, &mut tmp);
                }
                if out.planar {
                    let off = i * out.bps;
                    out.ch[ch][off..off + out.bps].copy_from_slice(&tmp[..out.bps]);
                } else {
                    let off = (i * out.ch_count as usize + ch) * out.bps;
                    out.ch[0][off..off + out.bps].copy_from_slice(&tmp[..out.bps]);
                }
            }
        }
        let _ = os;
    }
}

/// `swri_audio_convert` free-standing form (owned converter).
pub fn swri_audio_convert(conv: &mut AudioConvert, out: &mut AudioData, input: &AudioData, len: i32) {
    conv.convert(out, input, len)
}

/// Convert a strided packed buffer: src stride `is`, dst stride `os`,
/// `nb_samples` samples. Mirrors one `conv_f` call.
pub fn convert_buffer(
    dst_fmt: i32,
    src_fmt: i32,
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    nb_samples: usize,
) {
    for i in 0..nb_samples {
        let s = &src[i * src_stride..(i + 1) * src_stride];
        let d0 = i * dst_stride;
        let d = &mut dst[d0..d0 + dst_stride];
        convert_sample(dst_fmt, src_fmt, s, d);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::*;

    #[test]
    fn integer_shifts_exact() {
        let mut d = [0u8; 8];
        convert_sample(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_U8, &[255], &mut d);
        assert_eq!(i16::from_le_bytes(d[..2].try_into().unwrap()), 32512);
        convert_sample(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_U8, &[0], &mut d);
        assert_eq!(i16::from_le_bytes(d[..2].try_into().unwrap()), -32768);
        convert_sample(AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_S16, &0x7FFFi16.to_le_bytes(), &mut d);
        assert_eq!(d[0], 255);
        convert_sample(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, &(-1i32).to_le_bytes(), &mut d);
        assert_eq!(i16::from_le_bytes(d[..2].try_into().unwrap()), -1);
        convert_sample(AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S16, &32767i16.to_le_bytes(), &mut d);
        assert_eq!(i32::from_le_bytes(d[..4].try_into().unwrap()), 32767 << 16);
        convert_sample(AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S64, &i64::MIN.to_le_bytes(), &mut d);
        assert_eq!(f32::from_le_bytes(d[..4].try_into().unwrap()), -1.0f32);
    }

    #[test]
    fn float_rounding_and_clip() {
        let mut d = [0u8; 8];
        convert_sample(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_FLT, &1.0f32.to_le_bytes(), &mut d);
        assert_eq!(i16::from_le_bytes(d[..2].try_into().unwrap()), 32767);
        convert_sample(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_FLT, &0.5f32.to_le_bytes(), &mut d);
        assert_eq!(i16::from_le_bytes(d[..2].try_into().unwrap()), 16384);
        convert_sample(AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_FLT, &(-1.0f32).to_le_bytes(), &mut d);
        assert_eq!(d[0], 0);
        assert_eq!(lrintf(1.5), 2);
        assert_eq!(lrintf(2.5), 2);
        assert_eq!(lrintf(-2.5), -2);
        convert_sample(AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_DBL, &2.0f64.to_le_bytes(), &mut d);
        assert_eq!(i32::from_le_bytes(d[..4].try_into().unwrap()), i32::MAX);
        convert_sample(AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16, &16384i16.to_le_bytes(), &mut d);
        assert_eq!(f32::from_le_bytes(d[..4].try_into().unwrap()), 0.5f32);
    }

    #[test]
    fn pair_support_and_buffer() {
        assert!(pair_supported(AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16));
        assert!(pair_supported(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16));
        assert!(pair_supported(AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_DSD));
        assert!(!pair_supported(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_DSD));
        assert_eq!(silence_byte(AV_SAMPLE_FMT_U8), 0x80);
        assert_eq!(silence_byte(AV_SAMPLE_FMT_FLT), 0x00);
        let src: Vec<u8> = [0i16, 16384i16, -32768i16].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut dst = vec![0u8; 12];
        convert_buffer(AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16, &src, 2, &mut dst, 4, 3);
        assert_eq!(f32::from_le_bytes(dst[0..4].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(dst[4..8].try_into().unwrap()), 0.5);
        assert_eq!(f32::from_le_bytes(dst[8..12].try_into().unwrap()), -1.0);
    }

    #[test]
    fn planar_packed_driver() {
        // s16 packed stereo -> fltp stereo
        let mut inbuf = AudioData::new(AV_SAMPLE_FMT_S16, 2);
        inbuf.ch[0] = [1i16, 2, 3, 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = AudioData::new(AV_SAMPLE_FMT_FLTP, 2);
        out.alloc(2);
        let mut conv = AudioConvert::new(AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16, 2, None).unwrap();
        conv.convert(&mut out, &inbuf, 2);
        let l = f32::from_le_bytes(out.ch[0][0..4].try_into().unwrap());
        let r = f32::from_le_bytes(out.ch[1][0..4].try_into().unwrap());
        assert_eq!((l, r), (1.0 / 32768.0, 2.0 / 32768.0));
        // channel map with muted channel: ch_map [-1, 0]
        let mut conv2 = AudioConvert::new(AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16, 2, Some(vec![-1, 0])).unwrap();
        out.ch[0].fill(0);
        out.ch[1].fill(0);
        conv2.convert(&mut out, &inbuf, 2);
        assert_eq!(f32::from_le_bytes(out.ch[0][0..4].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(out.ch[1][0..4].try_into().unwrap()), 1.0 / 32768.0);
    }

    #[test]
    fn dsd_to_float_runs() {
        let mut st = DsdContext::default();
        let mut out = [0u8; 4];
        swri_dsd2pcm_translate(&mut st, 1, &[0xAA], 1, &mut out, 4);
        assert!(f32::from_le_bytes(out).is_finite());
	}
}
