//! `SwrContext` and the `swr_convert` pipeline - literal port of
//! `libswresample/swresample.c` (release/9.1): internal sample-format
//! selection, resample/rematrix ordering, the ring of intermediate
//! `AudioData` buffers, the `resample()` buffering loop (input buffer,
//! padless handling, flush reflection), `swr_convert_internal`, dither
//! mixing and `swr_convert`/`swr_get_out_samples`/`swr_get_delay`.
//!
//! Public entry points keep the historical crate API (`alloc_set_opts`,
//! `convert`, `flush_convert`, `get_out_samples`, `rematrix_map`) while the
//! numerics follow C.
//!
//! Documented limits vs the C library:
//! - Scalar C kernels only (no SIMD): results equal the C reference, which
//!   is what the oracle fixtures were generated with (`-cpuflags 0`).
//! - The soxr engine is not ported (`engine` is always swr); soxr-only
//!   options (`precision`, `cheby`) have no effect.
//! - Timestamp/async compensation (`swr_next_pts`, `async`, soft
//!   compensation) is not ported; the resampler's own
//!   `set_compensation` (hard compensation) is.
//! - `swr_set_channel_mapping` (C `channel_map`) is available as
//!   `channel_map`; the historical `rematrix_map` field keeps its old
//!   "mixing matrix" meaning.
//! - The C full-convert fast path returns `out_count`; this port returns
//!   `in_count` to match the historical crate contract (values are the
//!   same `in_count` samples).

use crate::convert::{AudioConvert, AudioData, SWR_CH_MAX};
use crate::channel_layout::{
    av_channel_layout_check, av_channel_layout_compare, av_channel_layout_default,
    AVChannelLayout, AV_CHANNEL_ORDER_UNSPEC,
};
use crate::dither::{
    mix_2_1, noise_shaping, swri_dither_init, swri_get_dither, DitherContext, MixCoeffs,
    SWR_DITHER_NS,
};
use crate::rematrix::{
    swri_rematrix, swri_rematrix_build, swri_rematrix_init, MixAny, NativeMatrix, NativeOne,
};
use crate::resample::{FilterType, ResampleContext, ResampleParams};
use rustmpeg_util::{
    av_get_bytes_per_sample, av_get_packed_sample_fmt, av_get_planar_sample_fmt,
    av_rescale, av_rescale_rnd, av_sample_fmt_is_planar, AvRounding, AV_SAMPLE_FMT_DBLP,
    AV_SAMPLE_FMT_DSD, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_NONE, AV_SAMPLE_FMT_S16P,
    AV_SAMPLE_FMT_S32P, AV_SAMPLE_FMT_U8,
};

/// `SWR_FLAG_RESAMPLE` (swresample.h).
pub const SWR_FLAG_RESAMPLE: i32 = 1 << 0;
/// `SWR_FLAG_EQUIV_SAMPLE_FMT`.
pub const SWR_FLAG_EQUIV_SAMPLE_FMT: i32 = 1 << 1;

const MAX_DROP_STEP: i32 = 16384;
const MAX_SILENCE_STEP: i32 = 16384;

/// `SwrContext` (numeric subset of the C struct plus historical API fields).
#[derive(Clone, Debug)]
pub struct SwrContext {
    // ---- AVOptions ----
    pub in_sample_fmt: i32,
    pub out_sample_fmt: i32,
    pub user_int_sample_fmt: i32,
    pub int_sample_fmt: i32,
    pub in_sample_rate: i32,
    pub out_sample_rate: i32,
    pub flags: i32,
    pub slev: f32,
    pub clev: f32,
    pub lfe_mix_level: f32,
    pub rematrix_volume: f32,
    pub rematrix_maxval: f32,
    pub matrix_encoding: i32,
    pub filter_size: i32,
    pub phase_shift: i32,
    pub linear_interp: bool,
    pub exact_rational: bool,
    pub cutoff: f64,
    pub filter_type: FilterType,
    pub kaiser_beta: f64,
    pub user_dither_method: i32,

    // ---- channel layouts ----
    pub user_in_chlayout: AVChannelLayout,
    pub user_out_chlayout: AVChannelLayout,
    pub user_used_chlayout: AVChannelLayout,
    pub in_ch_layout: AVChannelLayout,
    pub out_ch_layout: AVChannelLayout,
    pub used_ch_layout: AVChannelLayout,

    // ---- derived state ----
    pub in_ch_count: i32,
    pub out_ch_count: i32,
    pub rematrix: bool,
    pub rematrix_custom: bool,
    pub resample_first: bool,
    pub resample: Option<ResampleContext>,
    pub in_buffer: AudioData,
    pub in_buffer_index: i32,
    pub in_buffer_count: i32,
    pub resample_in_constraint: i32,
    pub flushed: i32,
    pub drop_output: i32,
    pub in_convert: Option<AudioConvert>,
    pub out_convert: Option<AudioConvert>,
    pub full_convert: Option<AudioConvert>,
    pub channel_map: Option<Vec<i32>>,
    /// Historical crate API hook: a channel index map applied as a mixing
    /// matrix (normalized), not C's per-channel input map.
    pub rematrix_map: Option<Vec<i32>>,
    pub dither: DitherContext,

    // ---- rematrix storage ----
    pub matrix: [[f64; SWR_CH_MAX]; SWR_CH_MAX],
    pub matrix_flt: [[f32; SWR_CH_MAX]; SWR_CH_MAX],
    pub matrix32: [[i32; SWR_CH_MAX]; SWR_CH_MAX],
    pub matrix_ch: [[u8; SWR_CH_MAX + 1]; SWR_CH_MAX],
    pub native_matrix: NativeMatrix,
    pub native_one: NativeOne,
    pub mix_any: MixAny,
    pub mix_clip: bool,
    /// Legacy `rematrix_map` has been turned into a custom matrix.
    legacy_map_installed: bool,

    initialized: bool,
}

impl Default for SwrContext {
    fn default() -> Self {
        Self::new()
    }
}

impl SwrContext {
    /// `swr_alloc()` with `av_opt_set_defaults`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            in_sample_fmt: AV_SAMPLE_FMT_NONE,
            out_sample_fmt: AV_SAMPLE_FMT_NONE,
            user_int_sample_fmt: AV_SAMPLE_FMT_NONE,
            int_sample_fmt: AV_SAMPLE_FMT_NONE,
            in_sample_rate: 0,
            out_sample_rate: 0,
            flags: 0,
            slev: std::f32::consts::FRAC_1_SQRT_2,
            clev: std::f32::consts::FRAC_1_SQRT_2,
            lfe_mix_level: 0.0,
            rematrix_volume: 1.0,
            rematrix_maxval: 0.0,
            matrix_encoding: 0,
            filter_size: 32,
            phase_shift: 10,
            linear_interp: true,
            exact_rational: true,
            cutoff: 0.0,
            filter_type: FilterType::Kaiser,
            kaiser_beta: 9.0,
            user_dither_method: 0,
            user_in_chlayout: AVChannelLayout::default(),
            user_out_chlayout: AVChannelLayout::default(),
            user_used_chlayout: AVChannelLayout::default(),
            in_ch_layout: AVChannelLayout::default(),
            out_ch_layout: AVChannelLayout::default(),
            used_ch_layout: AVChannelLayout::default(),
            in_ch_count: 0,
            out_ch_count: 0,
            rematrix: false,
            rematrix_custom: false,
            resample_first: false,
            resample: None,
            in_buffer: AudioData::default(),
            in_buffer_index: 0,
            in_buffer_count: 0,
            resample_in_constraint: 0,
            flushed: 0,
            drop_output: 0,
            in_convert: None,
            out_convert: None,
            full_convert: None,
            channel_map: None,
            rematrix_map: None,
            dither: DitherContext::default(),
            matrix: [[0.0; SWR_CH_MAX]; SWR_CH_MAX],
            matrix_flt: [[0.0; SWR_CH_MAX]; SWR_CH_MAX],
            matrix32: [[0; SWR_CH_MAX]; SWR_CH_MAX],
            matrix_ch: [[0; SWR_CH_MAX + 1]; SWR_CH_MAX],
            native_matrix: NativeMatrix::Int(Vec::new()),
            native_one: NativeOne::I(0),
            mix_any: MixAny::None,
            mix_clip: false,
            legacy_map_installed: false,
            initialized: false,
        }
    }

    /// `swr_alloc_set_opts2` equivalent (masks, as in the historical API).
    pub fn alloc_set_opts(
        out_ch_layout: u64,
        out_fmt: i32,
        out_rate: i32,
        in_ch_layout: u64,
        in_fmt: i32,
        in_rate: i32,
    ) -> Result<Self, i32> {
        let mut s = Self::new();
        s.user_out_chlayout = mask_layout(out_ch_layout);
        s.user_in_chlayout = mask_layout(in_ch_layout);
        s.out_sample_fmt = out_fmt;
        s.out_sample_rate = out_rate;
        s.in_sample_fmt = in_fmt;
        s.in_sample_rate = in_rate;
        s.init()?;
        Ok(s)
    }

    /// `swr_is_initialized`.
    #[inline]
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Number of output channels (`s->out.ch_count`).
    #[inline]
    pub fn out_count(&self) -> i32 {
        self.out_ch_count
    }

    fn clear_context(&mut self) {
        self.in_buffer_index = 0;
        self.in_buffer_count = 0;
        self.resample_in_constraint = 0;
        self.flushed = 0;
        self.in_convert = None;
        self.out_convert = None;
        self.full_convert = None;
        self.legacy_map_installed = false;
        self.initialized = false;
    }

    /// `swr_init`.
    pub fn init(&mut self) -> Result<(), i32> {
        self.clear_context();
        if !(0..rustmpeg_util::AV_SAMPLE_FMT_NB).contains(&self.in_sample_fmt) {
            return Err(-22);
        }
        if !(0..rustmpeg_util::AV_SAMPLE_FMT_NB).contains(&self.out_sample_fmt) {
            return Err(-22);
        }
        if self.in_sample_rate <= 0 || self.out_sample_rate <= 0 {
            return Err(-22);
        }
        if self.out_sample_fmt == AV_SAMPLE_FMT_DSD
            && !(self.in_sample_fmt == AV_SAMPLE_FMT_DSD
                && self.in_sample_rate == self.out_sample_rate
                && self.flags & SWR_FLAG_RESAMPLE == 0)
        {
            return Err(-22);
        }

        self.out_ch_count = self.user_out_chlayout.nb_channels;
        self.in_ch_count = self.user_in_chlayout.nb_channels;
        if !av_channel_layout_check(&self.user_in_chlayout)
            || !av_channel_layout_check(&self.user_out_chlayout)
        {
            return Err(-22);
        }
        self.in_ch_layout = self.user_in_chlayout.clone();
        self.out_ch_layout = self.user_out_chlayout.clone();
        self.used_ch_layout = self.user_used_chlayout.clone();

        self.int_sample_fmt = self.user_int_sample_fmt;
        self.dither.method = self.user_dither_method;

        if !av_channel_layout_check(&self.used_ch_layout) {
            self.used_ch_layout = av_channel_layout_default(self.in_ch_count);
        }
        if self.used_ch_layout.nb_channels != self.in_ch_layout.nb_channels {
            self.in_ch_layout = AVChannelLayout::unspecified();
        }
        if self.used_ch_layout.order == AV_CHANNEL_ORDER_UNSPEC {
            self.used_ch_layout =
                av_channel_layout_default(self.used_ch_layout.nb_channels);
        }
        if self.in_ch_layout.order == AV_CHANNEL_ORDER_UNSPEC {
            self.in_ch_layout = self.used_ch_layout.clone();
        }
        if self.out_ch_layout.order == AV_CHANNEL_ORDER_UNSPEC {
            self.out_ch_layout = av_channel_layout_default(self.out_ch_count);
        }

        self.rematrix = av_channel_layout_compare(&self.out_ch_layout, &self.in_ch_layout) != 0
            || self.rematrix_volume != 1.0
            || self.rematrix_custom;

        // Historical API: rematrix_map is a mixing matrix, not C's channel map.
        if let Some(map) = self.rematrix_map.clone() {
            self.install_legacy_rematrix_map(&map);
            self.legacy_map_installed = true;
            self.rematrix = true;
        }

        if (self.out_ch_layout.order == AV_CHANNEL_ORDER_UNSPEC
            || self.in_ch_layout.order == AV_CHANNEL_ORDER_UNSPEC)
            && self.used_ch_layout.nb_channels != self.out_ch_count
            && !self.rematrix_custom
        {
            return Err(-22);
        }

        let mut mixing = 0;
        if self.rematrix {
            mixing = swri_rematrix_build(self)?;
        }

        // ---- internal sample format selection ----
        if self.int_sample_fmt == AV_SAMPLE_FMT_NONE {
            let in_bps = av_get_bytes_per_sample(self.in_sample_fmt);
            let out_bps = av_get_bytes_per_sample(self.out_sample_fmt);
            if self.in_sample_fmt == AV_SAMPLE_FMT_DSD && self.out_sample_fmt != AV_SAMPLE_FMT_DSD {
                self.int_sample_fmt = AV_SAMPLE_FMT_FLTP;
            } else if in_bps <= 2 && out_bps <= 2 && self.out_sample_rate == self.in_sample_rate {
                self.int_sample_fmt = AV_SAMPLE_FMT_S16P;
            } else if in_bps + out_bps <= 3 {
                self.int_sample_fmt = AV_SAMPLE_FMT_S16P;
            } else if in_bps <= 2
                && mixing == 0
                && self.out_sample_rate == self.in_sample_rate
                && self.flags & SWR_FLAG_RESAMPLE == 0
            {
                self.int_sample_fmt = AV_SAMPLE_FMT_S16P;
            } else if av_get_planar_sample_fmt(self.in_sample_fmt) == AV_SAMPLE_FMT_S32P
                && av_get_planar_sample_fmt(self.out_sample_fmt) == AV_SAMPLE_FMT_S32P
                && mixing == 0
                && self.out_sample_rate == self.in_sample_rate
                && self.flags & SWR_FLAG_RESAMPLE == 0
            {
                self.int_sample_fmt = AV_SAMPLE_FMT_S32P;
            } else if in_bps <= 4 {
                self.int_sample_fmt = AV_SAMPLE_FMT_FLTP;
            } else {
                self.int_sample_fmt = AV_SAMPLE_FMT_DBLP;
            }
        }
        if !matches!(
            self.int_sample_fmt,
            AV_SAMPLE_FMT_S16P | AV_SAMPLE_FMT_S32P | AV_SAMPLE_FMT_FLTP | AV_SAMPLE_FMT_DBLP
        ) {
            return Err(-22);
        }

        // `s->in` / `s->out` descriptors.
        let mut in_data = AudioData::new(self.in_sample_fmt, self.in_ch_count);
        in_data.alloc(0);
        let mut out_data = AudioData::new(self.out_sample_fmt, self.out_ch_count);
        out_data.alloc(0);

        if self.out_sample_rate != self.in_sample_rate || self.flags & SWR_FLAG_RESAMPLE != 0 {
            let params = ResampleParams {
                out_rate: self.out_sample_rate,
                in_rate: self.in_sample_rate,
                filter_size: self.filter_size,
                phase_shift: self.phase_shift,
                linear: self.linear_interp,
                cutoff: self.cutoff,
                format: self.int_sample_fmt,
                filter_type: self.filter_type,
                kaiser_beta: self.kaiser_beta,
                exact_rational: self.exact_rational,
            };
            self.resample = ResampleContext::init(self.resample.take(), params);
            if self.resample.is_none() {
                return Err(-22);
            }
        } else {
            self.resample = None;
        }

        if self.in_ch_count == 0 {
            self.in_ch_count = self.in_ch_layout.nb_channels;
        }
        if !av_channel_layout_check(&self.used_ch_layout) {
            self.used_ch_layout = av_channel_layout_default(self.in_ch_count);
        }
        if self.out_ch_count == 0 {
            self.out_ch_count = self.out_ch_layout.nb_channels;
        }
        if self.in_ch_count == 0 {
            return Err(-22);
        }
        if self.in_ch_layout.order != AV_CHANNEL_ORDER_UNSPEC
            && self.used_ch_layout.nb_channels != self.in_ch_layout.nb_channels
        {
            return Err(-22);
        }

        let used_ch = self.used_ch_layout.nb_channels;
        let lhs = self.out_ch_count / used_ch - 1;
        let rhs = (self.out_sample_rate as f32 / self.in_sample_rate as f32) as f64 - 1.0;
        self.resample_first = (lhs as f64) < rhs;

        self.in_buffer = in_data.clone();
        self.in_buffer_index = 0;
        self.in_buffer_count = 0;
        if self.channel_map.is_some() && self.resample.is_some() {
            self.in_buffer.ch_count = used_ch;
        }
        if !self.resample_first {
            self.in_buffer.ch_count = self.out_ch_count;
        }

        swri_dither_init(
            &mut self.dither,
            self.out_sample_fmt,
            self.int_sample_fmt,
            self.out_sample_rate,
        )?;

        if self.resample.is_none()
            && !self.rematrix
            && self.channel_map.is_none()
            && self.dither.method == 0
        {
            self.full_convert =
                AudioConvert::new(self.out_sample_fmt, self.in_sample_fmt, self.in_ch_count, None);
            if self.full_convert.is_some() {
                self.initialized = true;
                return Ok(());
            }
        }

        self.in_convert = AudioConvert::new(
            self.int_sample_fmt,
            self.in_sample_fmt,
            used_ch,
            self.channel_map.clone(),
        );
        self.out_convert = AudioConvert::new(
            self.out_sample_fmt,
            self.int_sample_fmt,
            self.out_ch_count,
            None,
        );
        if self.in_convert.is_none() || self.out_convert.is_none() {
            return Err(-22);
        }

        if self.resample.is_some() {
            self.in_buffer.set_fmt(self.int_sample_fmt);
        }
        let mut postin = AudioData::new(self.int_sample_fmt, used_ch);
        postin.alloc(0);
        let mut midbuf = AudioData::new(
            self.int_sample_fmt,
            if self.resample_first { used_ch } else { self.out_ch_count },
        );
        midbuf.alloc(0);
        let mut preout = AudioData::new(self.int_sample_fmt, self.out_ch_count);
        preout.alloc(0);
        let _ = (&mut postin, &mut midbuf, &mut preout);

        self.dither.noise = AudioData::new(self.int_sample_fmt, self.out_ch_count);
        self.dither.noise.alloc(0);
        self.dither.temp = AudioData::new(self.int_sample_fmt, self.out_ch_count);
        self.dither.temp.alloc(0);
        if self.dither.method > SWR_DITHER_NS {
            self.dither.noise.bps = 4;
            self.dither.noise.fmt = AV_SAMPLE_FMT_FLTP;
            self.dither.noise.planar = true;
            self.dither.noise_scale = 1.0;
        }

        if self.rematrix || self.dither.method != 0 {
            swri_rematrix_init(self)?;
        }

        self.initialized = true;
        Ok(())
    }

    fn install_legacy_rematrix_map(&mut self, map: &[i32]) {
        let in_ch = self.used_ch_layout.nb_channels.max(0) as usize;
        let out_ch = self.out_ch_count.max(0) as usize;
        let mut m = vec![vec![0.0f64; in_ch.max(1)]; out_ch.max(1)];
        for (o, &ich) in map.iter().enumerate() {
            if o < m.len() && ich >= 0 && (ich as usize) < m[o].len() {
                m[o][ich as usize] = 1.0;
            }
        }
        let mut max_sum = 0.0f64;
        for row in &m {
            let sum: f64 = row.iter().map(|v| v.abs()).sum();
            max_sum = max_sum.max(sum);
        }
        if max_sum > 0.0 {
            for row in &mut m {
                for v in row {
                    *v /= max_sum;
                }
            }
        }
        self.matrix = [[0.0; SWR_CH_MAX]; SWR_CH_MAX];
        for (o, row) in m.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                self.matrix[o][j] = v;
            }
        }
        self.rematrix_custom = true;
    }

    /// `swr_get_out_samples`.
    pub fn get_out_samples(&self, in_samples: i64) -> i64 {
        if in_samples < 0 {
            return -22;
        }
        let out_samples = if let Some(c) = &self.resample {
            let num = c.get_out_samples_num(self.in_buffer_count, in_samples);
            let mut v = av_rescale_rnd(
                num,
                self.out_sample_rate as i64,
                self.in_sample_rate as i64 * c.phase_count as i64,
                AvRounding::Up,
            ) + 2;
            if c.compensation_distance != 0 {
                if v > i32::MAX as i64 {
                    return -22;
                }
                v = i64::max(v, (v * c.ideal_dst_incr as i64 - 1) / c.dst_incr as i64 + 1);
            }
            v
        } else {
            self.in_buffer_count as i64 + in_samples
        };
        if out_samples > i32::MAX as i64 {
            return -22;
        }
        out_samples
    }

    /// `swr_get_delay(base)`.
    pub fn get_delay(&self, base: i64) -> i64 {
        if let Some(c) = &self.resample {
            let num = c.get_delay_num(self.in_buffer_count);
            av_rescale(
                num,
                base,
                self.in_sample_rate as i64 * c.src_incr as i64 * c.phase_count as i64,
            )
        } else {
            (self.in_buffer_count as i64 * base + (self.in_sample_rate >> 1) as i64)
                / self.in_sample_rate as i64
        }
    }

    /// `swr_set_compensation`.
    pub fn set_compensation(&mut self, sample_delta: i32, compensation_distance: i32) -> i32 {
        if compensation_distance < 0 || (compensation_distance == 0 && sample_delta != 0) {
            return -22;
        }
        if self.resample.is_none() {
            self.flags |= SWR_FLAG_RESAMPLE;
            if let Err(e) = self.init() {
                return e;
            }
        }
        match &mut self.resample {
            Some(c) => c.set_compensation(sample_delta, compensation_distance),
            None => -22,
        }
    }

    /// `swr_convert` / `swr_convert` with NULL input (`flush_convert`).
    pub fn convert(
        &mut self,
        out_planes: &mut [&mut [u8]],
        out_capacity_samples: i32,
        in_planes: &[&[u8]],
        in_count: i32,
    ) -> Result<i32, i32> {
        if !self.initialized {
            return Err(-22);
        }
        // Historical API: rematrix_map may be assigned after init; install it
        // lazily before the first conversion.
        if self.rematrix_map.is_some() && !self.legacy_map_installed {
            let map = self.rematrix_map.clone().unwrap();
            self.install_legacy_rematrix_map(&map);
            self.rematrix = true;
            swri_rematrix_init(self)?;
            self.legacy_map_installed = true;
        }
        let in_arg = if in_planes.is_empty() {
            None
        } else {
            Some(in_planes)
        };
        let mut remaining_in = in_count;

        // Drop previously requested output first (swr_drop_output loop).
        while self.drop_output > 0 {
            let step = self.drop_output.min(MAX_DROP_STEP);
            let mut tmp = AudioData::new(self.out_sample_fmt, self.out_ch_count);
            tmp.alloc(step as usize);
            self.drop_output *= -1;
            let ret = self.convert_no_drop(&mut tmp, step, in_arg, remaining_in);
            self.drop_output *= -1;
            let ret = ret?;
            remaining_in = 0;
            if ret > 0 {
                self.drop_output -= ret;
                continue;
            }
            return Ok(0);
        }

        let mut out = AudioData::new(self.out_sample_fmt, self.out_ch_count);
        out.alloc(out_capacity_samples.max(0) as usize);
        let ret = self.convert_no_drop(
            &mut out,
            out_capacity_samples,
            in_arg,
            remaining_in,
        )?;
        if ret > 0 {
            write_out_planes(&out, out_planes, ret);
        }
        Ok(ret)
    }

    /// Drain the tail at EOF (`swr_convert` with NULL input).
    pub fn flush_convert(
        &mut self,
        out_planes: &mut [&mut [u8]],
        out_capacity_samples: i32,
    ) -> Result<i32, i32> {
        self.convert(out_planes, out_capacity_samples, &[], 0)
    }

    fn fill_in(&self, planes: &[&[u8]]) -> AudioData {
        let mut a = AudioData::new(self.in_sample_fmt, self.in_ch_count);
        if a.planar {
            for ch in 0..self.in_ch_count.max(0) as usize {
                if let Some(p) = planes.get(ch) {
                    a.ch[ch] = p.to_vec();
                }
            }
        } else if let Some(p) = planes.first() {
            a.ch[0] = p.to_vec();
        }
        a
    }

    fn convert_no_drop(
        &mut self,
        out: &mut AudioData,
        out_count: i32,
        in_arg: Option<&[&[u8]]>,
        in_count: i32,
    ) -> Result<i32, i32> {
        let input = match in_arg {
            Some(planes) => self.fill_in(planes),
            None => {
                if self.resample.is_some() {
                    if self.flushed == 0 {
                        self.resample_flush()?;
                    }
                    self.resample_in_constraint = 0;
                    self.flushed = 1;
                } else if self.in_buffer_count == 0 {
                    return Ok(0);
                }
                AudioData::new(self.in_sample_fmt, self.in_ch_count)
            }
        };

        if self.resample.is_some() {
            self.swr_convert_internal(out, out_count, &input, in_count)
        } else {
            // Same-rate path with the input ring buffer.
            let mut ret2 = 0i32;
            let mut out_count = out_count;
            let mut out_off = 0usize;
            let size = out_count.min(self.in_buffer_count);
            if size > 0 {
                let buffered = self.in_buffer_copy(self.in_buffer_index as usize, size as usize);
                let ret = self.swr_convert_internal(out, size, &buffered, size)?;
                if ret < 0 {
                    return Ok(ret);
                }
                ret2 = ret;
                self.in_buffer_count -= ret;
                self.in_buffer_index += ret;
                out_count -= ret;
                out_off += ret.max(0) as usize;
                if self.in_buffer_count == 0 {
                    self.in_buffer_index = 0;
                }
            }
            let mut in_off = 0usize;
            let mut in_count = in_count;
            if in_count > 0 {
                let size = self.in_buffer_index + self.in_buffer_count + in_count - out_count;
                if size > self.in_buffer.count as i32 {
                    self.in_buffer.alloc(size.max(0) as usize);
                }
                if out_count > 0 {
                    let size = in_count.min(out_count);
                    let chunk = slice_planes(&input, in_off, size as usize);
                    let ret = self.swr_convert_internal(out, size, &chunk, size)?;
                    in_off += ret.max(0) as usize;
                    in_count -= ret;
                    ret2 += ret;
                }
                if in_count > 0 {
                    self.buffer_append(&input, in_off, in_count as usize);
                    self.in_buffer_count += in_count;
                }
            }
            let _ = out_off;
            Ok(ret2)
        }
    }

    /// `swr_convert_internal`.
    fn swr_convert_internal(
        &mut self,
        out: &mut AudioData,
        mut out_count: i32,
        input: &AudioData,
        in_count: i32,
    ) -> Result<i32, i32> {
        if let Some(fc) = &mut self.full_convert {
            fc.convert(out, input, in_count);
            // C returns out_count here; the historical crate API (and the
            // callers in this workspace) expect the number of valid samples.
            return Ok(in_count);
        }
        let used_ch = self.used_ch_layout.nb_channels;
        let out_ch = self.out_ch_count;
        let int_fmt = self.int_sample_fmt;

        let mut postin = AudioData::new(int_fmt, used_ch);
        postin.alloc(in_count.max(1) as usize);
        let mut midbuf = AudioData::new(
            int_fmt,
            if self.resample_first { used_ch } else { out_ch },
        );
        midbuf.alloc(if self.resample_first {
            out_count.max(1)
        } else {
            in_count.max(1)
        } as usize);
        let mut preout = AudioData::new(int_fmt, out_ch);
        preout.alloc(out_count.max(1) as usize);

        if let Some(conv) = &mut self.in_convert {
            conv.convert(&mut postin, input, in_count);
        }

        let cur: AudioData;
        if self.resample_first {
            let mid = if self.resample.is_some() {
                out_count = self.resample(&mut midbuf, out_count, &postin, in_count)?;
                midbuf
            } else {
                postin
            };
            if self.rematrix && out_count > 0 {
                swri_rematrix(self, &mut preout, &mid, out_count, false);
                cur = preout;
            } else {
                cur = mid;
            }
        } else {
            let mid = if self.rematrix && in_count > 0 {
                swri_rematrix(self, &mut midbuf, &postin, in_count, false);
                midbuf
            } else {
                postin
            };
            if self.resample.is_some() {
                out_count = self.resample(&mut preout, out_count, &mid, in_count)?;
                cur = preout;
            } else {
                cur = mid;
            }
        }

        if out_count <= 0 {
            return Ok(out_count);
        }

        // If the output format equals the internal one (and is planar), C
        // aliases preout to out and skips the final conversion (and dither).
        let final_alias = self.int_sample_fmt == self.out_sample_fmt
            && out.planar
            && !(self.out_sample_fmt == AV_SAMPLE_FMT_S32P
                && (self.dither.output_sample_bits & 31) != 0);
        if final_alias {
            copy_audio(out, &cur, out_count as usize);
            return Ok(out_count);
        }

        let mut conv_src = cur;
        if self.dither.method != 0 {
            self.apply_dither(&mut conv_src, out_count)?;
        }
        if let Some(conv) = &mut self.out_convert {
            conv.convert(out, &conv_src, out_count);
        }
        Ok(out_count)
    }

    /// Dither mixing / noise shaping block from `swr_convert_internal`.
    fn apply_dither(&mut self, conv_src: &mut AudioData, out_count: i32) -> Result<(), i32> {
        let dither_count = i32::max(out_count, 1 << 16) as usize;
        let grew = self.dither.noise.alloc(dither_count);
        if grew {
            let nch = self.dither.noise.ch_count as usize;
            let noise_len = self.dither.noise.count;
            for ch in 0..nch {
                let seed =
                    ((12345678913579u64 * ch as u64 + 3141592) % 2718281828u64) as u32;
                let (method, noise_scale, fmt) = (
                    self.dither.method,
                    self.dither.noise_scale,
                    self.dither.noise.fmt,
                );
                swri_get_dither(
                    method,
                    noise_scale,
                    &mut self.dither.noise,
                    noise_len,
                    seed,
                    fmt,
                )?;
            }
        }
        if self.dither.noise_pos + out_count > self.dither.noise.count {
            self.dither.noise_pos = 0;
        }
        let noise_pos = self.dither.noise_pos as usize;
        let noise_bps = self.dither.noise.bps;
        let out_n = out_count.max(0) as usize;
        if self.dither.method < SWR_DITHER_NS {
            let coeffs = match self.native_one {
                NativeOne::I(v) => MixCoeffs::Int(vec![v]),
                NativeOne::F(v) => MixCoeffs::Float(vec![v]),
                NativeOne::D(v) => MixCoeffs::Double(vec![v]),
            };
            for ch in 0..conv_src.ch_count.max(0) as usize {
                let noise = &self.dither.noise.ch[ch][noise_bps * noise_pos..];
                let noise = noise.to_vec();
                let in1 = conv_src.ch[ch].clone();
                mix_2_1(
                    self.int_sample_fmt,
                    &mut conv_src.ch[ch],
                    &in1,
                    &noise,
                    &coeffs,
                    0,
                    0,
                    out_n,
                );
            }
        } else {
            let src = conv_src.clone();
            let noise = self.dither.noise.clone();
            noise_shaping(
                &mut self.dither,
                self.int_sample_fmt,
                conv_src,
                &src,
                &noise,
                out_count,
            );
        }
        self.dither.noise_pos += out_count;
        Ok(())
    }

    /// `resample_flush`: reflect the tail of the input buffer.
    fn resample_flush(&mut self) -> Result<(), i32> {
        let index = self.in_buffer_index.max(0) as usize;
        let count = &mut self.in_buffer_count;
        let c = self.resample.as_ref().unwrap();
        if !c.flush_reflection(&mut self.in_buffer, index, count) {
            return Err(-22);
        }
        Ok(())
    }

    /// `invert_initial_buffer`.
    fn invert_initial_buffer(&mut self, input: &AudioData, in_count: &mut i32) -> Result<i32, i32> {
        let filter_length = match &self.resample {
            Some(c) if c.index < 0 => c.filter_length,
            Some(_) => return Ok(0),
            None => return Ok(0),
        };
        let bps = self.in_buffer.bps;
        let num = i32::min(*in_count + self.in_buffer_count, filter_length as i32 + 1);
        self.in_buffer.alloc(filter_length * 2 + 1);
        for n in self.in_buffer_count..num {
            for ch in 0..input.ch_count.max(0) as usize {
                let src_off = (n - self.in_buffer_count) as usize * bps;
                let dst_off = (filter_length + n as usize) * bps;
                let v = input.ch[ch][src_off..src_off + bps].to_vec();
                self.in_buffer.ch[ch][dst_off..dst_off + bps].copy_from_slice(&v);
            }
        }
        if num < filter_length as i32 + 1 {
            self.in_buffer_count = num;
            self.in_buffer_index = filter_length as i32;
            return Ok(i32::MAX);
        }
        for n in 1..=filter_length {
            for ch in 0..input.ch_count.max(0) as usize {
                let src_off = (filter_length + n) * bps;
                let dst_off = (filter_length - n) * bps;
                let v = self.in_buffer.ch[ch][src_off..src_off + bps].to_vec();
                self.in_buffer.ch[ch][dst_off..dst_off + bps].copy_from_slice(&v);
            }
        }
        let res = num - self.in_buffer_count;
        let mut out_idx = filter_length as i32;
        {
            let c = self.resample.as_mut().unwrap();
            while c.index < 0 {
                out_idx -= 1;
                c.index += c.phase_count as i32;
            }
        }
        self.in_buffer_index = out_idx;
        self.in_buffer_count =
            i32::max(self.in_buffer_count + filter_length as i32, 1 + filter_length as i32 * 2)
                - out_idx;
        Ok(i32::max(res, 0))
    }

    /// `resample(s, out, out_count, in, in_count)` core.
    fn resample(
        &mut self,
        out: &mut AudioData,
        mut out_count: i32,
        input: &AudioData,
        mut in_count: i32,
    ) -> Result<i32, i32> {
        let mut ret_sum = 0i32;
        let mut out_off = 0usize;
        let mut in_off: isize = 0;
        let mut padless: i32 = if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
            7
        } else {
            0
        };

        let mut border = self.invert_initial_buffer(input, &mut in_count)?;
        if border == i32::MAX {
            return Ok(0);
        }
        if border < 0 {
            return Err(border);
        }
        if border > 0 {
            in_off += border as isize;
            in_count -= border;
            self.resample_in_constraint = 0;
        }

        loop {
            if self.resample_in_constraint == 0 && self.in_buffer_count > 0 {
                let ib_index = self.in_buffer_index.max(0) as usize;
                let ib_count = self.in_buffer_count;
                let mut consumed = 0i32;
                let ret = {
                    let c = self.resample.as_mut().unwrap();
                    c.multiple_resample(
                        out,
                        out_off,
                        out_count,
                        &self.in_buffer,
                        ib_index,
                        ib_count,
                        &mut consumed,
                    )
                };
                out_count -= ret;
                ret_sum += ret;
                out_off += ret.max(0) as usize;
                self.in_buffer_count -= consumed;
                self.in_buffer_index += consumed;
                if in_count == 0 {
                    break;
                }
                if self.in_buffer_count <= border {
                    debug_assert!(in_off >= self.in_buffer_count as isize);
                    in_off -= self.in_buffer_count as isize;
                    in_count += self.in_buffer_count;
                    self.in_buffer_count = 0;
                    self.in_buffer_index = 0;
                    border = 0;
                }
            }

            if (self.flushed != 0 || in_count > padless) && self.in_buffer_count == 0 {
                self.in_buffer_index = 0;
                let src_size = i32::max(in_count - padless, 0);
                let mut consumed = 0i32;
                debug_assert!(in_off >= 0);
                let ret = {
                    let c = self.resample.as_mut().unwrap();
                    c.multiple_resample(
                        out,
                        out_off,
                        out_count,
                        input,
                        in_off as usize,
                        src_size,
                        &mut consumed,
                    )
                };
                out_count -= ret;
                ret_sum += ret;
                out_off += ret.max(0) as usize;
                in_count -= consumed;
                in_off += consumed as isize;
            }

            if in_count > 0 {
                let mut count = in_count;
                if self.in_buffer_count > 0 && self.in_buffer_count + 2 < count && out_count > 0 {
                    count = self.in_buffer_count + 2;
                }
                self.buffer_append(input, in_off.max(0) as usize, count as usize);
                self.in_buffer_count += count;
                in_count -= count;
                border += count;
                in_off += count as isize;
                self.resample_in_constraint = 0;
                if self.in_buffer_count != count || in_count > 0 {
                    continue;
                }
                if padless > 0 {
                    padless = 0;
                    continue;
                }
            }
            break;
        }

        self.resample_in_constraint = i32::from(out_count > 0);
        Ok(ret_sum)
    }

    /// Append `count` samples of `src` (at sample offset `src_off`) to the
    /// input buffer at `in_buffer_index + in_buffer_count`.
    fn buffer_append(&mut self, src: &AudioData, src_off: usize, count: usize) {
        let dst_off = (self.in_buffer_index + self.in_buffer_count).max(0) as usize;
        let bps = self.in_buffer.bps;
        self.in_buffer.alloc(dst_off + count);
        for ch in 0..self.in_buffer.ch_count.max(0) as usize {
            let s = &src.ch[ch][src_off * bps..(src_off + count) * bps];
            let d = &mut self.in_buffer.ch[ch][dst_off * bps..(dst_off + count) * bps];
            d.copy_from_slice(s);
        }
    }

    /// Copy `count` buffered samples starting at `off` into a fresh AudioData.
    fn in_buffer_copy(&self, off: usize, count: usize) -> AudioData {
        let mut a = AudioData::new(self.int_sample_fmt, self.in_buffer.ch_count);
        a.alloc(count.max(1));
        let bps = self.in_buffer.bps;
        for ch in 0..a.ch_count.max(0) as usize {
            a.ch[ch][..count * bps]
                .copy_from_slice(&self.in_buffer.ch[ch][off * bps..(off + count) * bps]);
        }
        a
    }

    /// `swr_drop_output` (adds to the drop counter; conversion happens in
    /// the next `convert` call, like C).
    pub fn drop_output(&mut self, count: i32) -> i32 {
        self.drop_output += count;
        if self.drop_output <= 0 {
            return 0;
        }
        0
    }

    /// `swr_inject_silence`: feed `count` silence samples through the
    /// converter, discarding the produced output.
    pub fn inject_silence(&mut self, count: i32) -> i32 {
        if count <= 0 {
            return 0;
        }
        let mut count = count;
        let mut total = 0;
        while count > MAX_SILENCE_STEP {
            total += self.inject_silence(MAX_SILENCE_STEP);
            count -= MAX_SILENCE_STEP;
        }
        let fill = if self.in_sample_fmt == AV_SAMPLE_FMT_DSD {
            0x69
        } else if self.in_sample_fmt == AV_SAMPLE_FMT_U8
            || self.in_sample_fmt == rustmpeg_util::AV_SAMPLE_FMT_U8P
        {
            0x80
        } else {
            0
        };
        let bps = av_get_bytes_per_sample(self.in_sample_fmt).max(0) as usize;
        let ch = self.in_ch_count.max(1) as usize;
        let planes: Vec<Vec<u8>> = if av_sample_fmt_is_planar(self.in_sample_fmt) {
            (0..ch).map(|_| vec![fill; count as usize * bps]).collect()
        } else {
            vec![vec![fill; count as usize * bps * ch]]
        };
        let refs: Vec<&[u8]> = planes.iter().map(|p| p.as_slice()).collect();
        let mut out = AudioData::new(self.out_sample_fmt, self.out_ch_count);
        out.alloc(0);
        let ret = self
            .convert_no_drop(&mut out, 0, Some(&refs), count)
            .unwrap_or(-22);
        total + ret
    }

    /// `swr_convert` with a `convert_packed`-style direct conversion helper:
    /// convert a packed buffer in place (format-only, same rate/channels).
    pub fn convert_packed_into(
        &self,
        dst: &mut [u8],
        src: &[u8],
        nb_samples: i32,
    ) -> Result<i32, i32> {
        let in_bps = av_get_bytes_per_sample(self.in_sample_fmt).max(0) as usize;
        let out_bps = av_get_bytes_per_sample(self.out_sample_fmt).max(0) as usize;
        crate::convert::convert_buffer(
            av_get_packed_sample_fmt(self.out_sample_fmt),
            av_get_packed_sample_fmt(self.in_sample_fmt),
            src,
            in_bps,
            dst,
            out_bps,
            nb_samples.max(0) as usize,
        );
        Ok(nb_samples)
    }
}

fn mask_layout(mask: u64) -> AVChannelLayout {
    if mask == 0 {
        // Historical API default: a single channel when no mask is given.
        AVChannelLayout {
            order: AV_CHANNEL_ORDER_UNSPEC,
            nb_channels: 1,
            mask: 0,
            map: Vec::new(),
        }
    } else {
        AVChannelLayout::from_mask(mask.count_ones() as i32, mask)
    }
}

/// Count channels from a layout mask (`av_channel_layout` nb_channels).
#[inline]
pub fn channel_count(mask: u64) -> i32 {
    mask.count_ones() as i32
}

/// Historical helper: convert a packed buffer using the context formats.
pub fn convert_packed(
    ctx: &mut SwrContext,
    dst: &mut [u8],
    src: &[u8],
    nb_samples: i32,
) -> Result<i32, i32> {
    ctx.convert_packed_into(dst, src, nb_samples)
}

fn write_out_planes(out: &AudioData, planes: &mut [&mut [u8]], n: i32) {
    if n <= 0 {
        return;
    }
    let n = n as usize;
    if out.planar {
        for (ch, plane) in planes.iter_mut().enumerate() {
            if ch >= out.ch.len() {
                break;
            }
            let bytes = n * out.bps;
            let m = bytes.min(plane.len()).min(out.ch[ch].len());
            plane[..m].copy_from_slice(&out.ch[ch][..m]);
        }
    } else if let Some(plane) = planes.first_mut() {
        let bytes = n * out.bps * out.ch_count.max(0) as usize;
        let m = bytes.min(plane.len()).min(out.ch[0].len());
        plane[..m].copy_from_slice(&out.ch[0][..m]);
    }
}

fn copy_audio(dst: &mut AudioData, src: &AudioData, count: usize) {
    let bps = dst.bps;
    if dst.planar {
        for ch in 0..dst.ch_count.max(0) as usize {
            let m = count * bps;
            let m = m.min(dst.ch[ch].len()).min(src.ch[ch].len());
            dst.ch[ch][..m].copy_from_slice(&src.ch[ch][..m]);
        }
    } else {
        let m = count * bps * dst.ch_count.max(0) as usize;
        let m = m.min(dst.ch[0].len()).min(src.ch[0].len());
        dst.ch[0][..m].copy_from_slice(&src.ch[0][..m]);
    }
}

fn slice_planes(src: &AudioData, off: usize, count: usize) -> AudioData {
    let mut a = AudioData::new(src.fmt, src.ch_count);
    a.planar = src.planar;
    a.bps = src.bps;
    a.ch_count = src.ch_count;
    a.fmt = src.fmt;
    let bps = src.bps;
    if src.planar {
        a.ch = src
            .ch
            .iter()
            .map(|p| p[off * bps..(off + count) * bps].to_vec())
            .collect();
    } else {
        let stride = bps * src.ch_count.max(0) as usize;
        a.ch = vec![src.ch[0][off * stride..(off + count) * stride].to_vec()];
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::*;

    #[test]
    fn same_rate_format_conversion() {
        // mono s16 -> flt
        let mut s = SwrContext::alloc_set_opts(
            0x4,
            AV_SAMPLE_FMT_FLT,
            48000,
            0x4,
            AV_SAMPLE_FMT_S16,
            48000,
        )
        .unwrap();
        assert!(s.is_initialized());
        let src: Vec<u8> = [0i16, 16384, -32768, 32767]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut dst = vec![0u8; 16];
        let n = s.convert(&mut [&mut dst], 4, &[&src], 4).unwrap();
        assert_eq!(n, 4);
        assert_eq!(f32::from_le_bytes(dst[0..4].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(dst[4..8].try_into().unwrap()), 0.5);
        assert_eq!(f32::from_le_bytes(dst[8..12].try_into().unwrap()), -1.0);
        let last = f32::from_le_bytes(dst[12..16].try_into().unwrap());
        assert!((last - 32767.0f32 / 32768.0).abs() < 1e-7);
    }

    #[test]
    fn stereo_to_mono_remix() {
        let mut s = SwrContext::alloc_set_opts(
            0x4,
            AV_SAMPLE_FMT_FLTP,
            44100,
            0x3,
            AV_SAMPLE_FMT_FLTP,
            44100,
        )
        .unwrap();
        s.rematrix_map = None;
        let l: Vec<u8> = [1.0f32, 0.5].iter().flat_map(|v| v.to_le_bytes()).collect();
        let r: Vec<u8> = [0.25f32, -0.5].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = vec![0u8; 8];
        s.convert(&mut [&mut out], 2, &[&l, &r], 2).unwrap();
        // stereo -> mono uses FC = sqrt(1/2)*(L+R), maxval INT_MAX: 0.7071*(L+R)
        let v0 = f32::from_le_bytes(out[0..4].try_into().unwrap());
        let v1 = f32::from_le_bytes(out[4..8].try_into().unwrap());
        assert!((v0 - std::f32::consts::FRAC_1_SQRT_2 * 1.25).abs() < 1e-6, "{v0}");
        assert!((v1 - std::f32::consts::FRAC_1_SQRT_2 * 0.0).abs() < 1e-6, "{v1}");
    }

    #[test]
    fn resample_count_and_validation() {
        let mut s = SwrContext::alloc_set_opts(
            0x4,
            AV_SAMPLE_FMT_S16,
            48000,
            0x4,
            AV_SAMPLE_FMT_S16,
            44100,
        )
        .unwrap();
        assert_eq!(s.get_out_samples(441), 501);
        assert!(SwrContext::alloc_set_opts(
            0x4,
            AV_SAMPLE_FMT_S16,
            0,
            0x4,
            AV_SAMPLE_FMT_S16,
            48000
        )
        .is_err());
        let mut s2 = SwrContext::new();
        let mut dst = vec![0u8; 8];
        assert!(s2.convert(&mut [&mut dst], 1, &[&[0u8; 2]], 1).is_err());
        let _ = s.drop_output(10);
        let _ = s.inject_silence(10);
    }

    #[test]
    fn convert_packed_helper() {
        let mut s = SwrContext::alloc_set_opts(
            0x4,
            AV_SAMPLE_FMT_FLT,
            48000,
            0x4,
            AV_SAMPLE_FMT_S16,
            48000,
        )
        .unwrap();
        let src = 16384i16.to_le_bytes();
        let mut dst = [0u8; 4];
        convert_packed(&mut s, &mut dst, &src, 1).unwrap();
        assert_eq!(f32::from_le_bytes(dst), 0.5);
    }

    fn sine_s16(rate: i32, n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| {
                let v = 0.5 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / rate as f64).sin();
                ((v * 32768.0) as i16).to_le_bytes()
            })
            .flatten()
            .collect()
    }

    fn new_swr(out_rate: i32, in_rate: i32) -> SwrContext {
        SwrContext::alloc_set_opts(0x4, AV_SAMPLE_FMT_FLTP, out_rate, 0x4, AV_SAMPLE_FMT_S16, in_rate)
            .unwrap()
    }

    /// Feed `input` in `chunk`-sample pieces, then flush; collect f32 output.
    fn run_stream(ctx: &mut SwrContext, input: &[u8], chunk: usize) -> Vec<u8> {
        let mut out = Vec::new();
        let n_in = input.len() / 2;
        let mut off = 0;
        while off < n_in {
            let take = chunk.min(n_in - off);
            let cap = take * ctx.out_sample_rate as usize / ctx.in_sample_rate as usize + 64 + 4096;
            let mut buf = vec![0u8; cap * 4];
            let n = ctx
                .convert(&mut [&mut buf], cap as i32, &[&input[2 * off..2 * (off + take)]], take as i32)
                .unwrap();
            out.extend_from_slice(&buf[..n as usize * 4]);
            off += take;
        }
        loop {
            let mut buf = vec![0u8; 4096 * 4];
            let n = ctx.flush_convert(&mut [&mut buf], 4096).unwrap();
            if n <= 0 {
                break;
            }
            out.extend_from_slice(&buf[..n as usize * 4]);
        }
        out
    }

    #[test]
    fn chunked_equals_oneshot() {
        let input = sine_s16(44100, 8820);
        let mut a = new_swr(48000, 44100);
        let whole = run_stream(&mut a, &input, 8820);
        assert!(!whole.is_empty());
        for chunk in [1usize, 3, 7, 33, 100, 1024, 5000] {
            let mut b = new_swr(48000, 44100);
            assert_eq!(run_stream(&mut b, &input, chunk), whole, "chunk {chunk}");
        }
    }

    #[test]
    fn compensation_adds_outputs() {
        let input = sine_s16(44100, 8820);
        let mut a = new_swr(48000, 44100);
        let base = run_stream(&mut a, &input, 8820);
        let mut b = new_swr(48000, 44100);
        assert_eq!(b.set_compensation(100, 4410), 0);
        let comp = run_stream(&mut b, &input, 8820);
        assert_eq!(
            comp.len() as i64 - base.len() as i64,
            100 * 4,
            "compensation by +100 samples must add 100 outputs"
        );
    }

    #[test]
    fn drop_output_trims_head() {
        let input = sine_s16(44100, 8820);
        let mut a = new_swr(48000, 44100);
        let base = run_stream(&mut a, &input, 8820);
        let mut b = new_swr(48000, 44100);
        b.drop_output(10);
        let dropped = run_stream(&mut b, &input, 8820);
        assert_eq!(dropped.len(), base.len() - 10 * 4);
        assert_eq!(dropped, base[10 * 4..]);
    }

    #[test]
    fn flush_is_idempotent() {
        let input = sine_s16(44100, 500);
        let mut s = new_swr(48000, 44100);
        let mut buf = vec![0u8; 4096 * 4];
        s.convert(&mut [&mut buf], 4096, &[&input], 500).unwrap();
        loop {
            let mut buf = vec![0u8; 4096 * 4];
            if s.flush_convert(&mut [&mut buf], 4096).unwrap() <= 0 {
                break;
            }
        }
        let mut buf = vec![0u8; 4096 * 4];
        assert_eq!(s.flush_convert(&mut [&mut buf], 4096).unwrap(), 0);
    }
}
