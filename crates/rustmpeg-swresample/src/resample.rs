//! Polyphase resampler - literal port of `libswresample/resample.c`
//! (release/9.1): filter bank construction for all four internal formats,
//! `av_rescale_rnd`-based phase arithmetic (`src_incr`/`dst_incr`), the
//! compensation-distance machinery, `multiple_resample`, delay/output
//! count queries, flush reflection and initial-buffer inversion.
//!
//! The scalar kernels live in [`crate::resample_dsp`] (port of
//! `resample_template.c` / `resample_dsp.c`). No SIMD is used: results are
//! the C reference kernels bit-for-bit.

use rustmpeg_util::{
    av_bessel_i0, av_reduce, AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16P,
    AV_SAMPLE_FMT_S32P,
};

use crate::convert::{clipl_i32, lrintf, llrint, AudioData};

/// `enum SwrFilterType` values (swresample.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterType {
    /// `SWR_FILTER_TYPE_CUBIC` (0)
    Cubic = 0,
    /// `SWR_FILTER_TYPE_BLACKMAN_NUTTALL` (1)
    BlackmanNuttall = 1,
    /// `SWR_FILTER_TYPE_KAISER` (2) - upstream default.
    Kaiser = 2,
}

impl Default for FilterType {
    fn default() -> Self {
        Self::Kaiser
    }
}

impl FilterType {
    pub fn as_i32(self) -> i32 {
        self as i32
    }
    pub fn from_i32(v: i32) -> Self {
        match v {
            0 => Self::Cubic,
            1 => Self::BlackmanNuttall,
            _ => Self::Kaiser,
        }
    }
}

/// Typed filter bank (`c->filter_bank`), one variant per internal format.
#[derive(Clone, Debug)]
pub enum FilterBank {
    S16(Vec<i16>),
    S32(Vec<i32>),
    Flt(Vec<f32>),
    Dbl(Vec<f64>),
}

impl FilterBank {
    fn from_format(format: i32, len: usize) -> Self {
        match format {
            AV_SAMPLE_FMT_S16P => Self::S16(vec![0; len]),
            AV_SAMPLE_FMT_S32P => Self::S32(vec![0; len]),
            AV_SAMPLE_FMT_FLTP => Self::Flt(vec![0.0; len]),
            AV_SAMPLE_FMT_DBLP => Self::Dbl(vec![0.0; len]),
            _ => Self::Flt(vec![0.0; len]),
        }
    }
}

/// `ResampleContext`.
#[derive(Clone, Debug)]
pub struct ResampleContext {
    pub out_rate: i32,
    pub in_rate: i32,

    pub format: i32,
    pub filter_shift: i32,
    pub filter_length: usize,
    pub filter_alloc: usize,
    pub phase_count: usize,
    pub phase_count_compensation: usize,
    pub factor: f64,
    pub linear: bool,
    pub filter_type: i32,
    pub kaiser_beta: f64,
    pub filter_bank: FilterBank,

    pub index: i32,
    pub frac: i32,
    pub src_incr: i32,
    pub dst_incr: i32,
    pub ideal_dst_incr: i32,
    pub dst_incr_div: i32,
    pub dst_incr_mod: i32,
    pub compensation_distance: i32,
}

/// `resample_init` parameters (the SwrContext AVOptions that reach it).
#[derive(Debug, Clone, Copy)]
pub struct ResampleParams {
    pub out_rate: i32,
    pub in_rate: i32,
    pub filter_size: i32,
    pub phase_shift: i32,
    pub linear: bool,
    pub cutoff: f64,
    pub format: i32,
    pub filter_type: FilterType,
    pub kaiser_beta: f64,
    pub exact_rational: bool,
}

impl ResampleContext {
    /// `resample_init(c, ...)`: reuses `existing` when the kernel-defining
    /// parameters are unchanged, exactly like C's comparison block.
    pub fn init(existing: Option<Self>, p: ResampleParams) -> Option<Self> {
        let cutoff = if p.cutoff != 0.0 { p.cutoff } else { 0.97 };
        let factor = f64::min(p.out_rate as f64 * cutoff / p.in_rate as f64, 1.0);
        let mut phase_count: usize = 1usize << p.phase_shift;
        let mut phase_count_compensation = phase_count;
        let mut filter_length = f64::ceil(p.filter_size as f64 / factor) as i32;
        filter_length = filter_length.max(1);
        if filter_length > 1 {
            filter_length = (filter_length + 1) & !1; // FFALIGN(..., 2)
        }
        let filter_length = filter_length as usize;

        if p.exact_rational {
            // av_reduce(&phase_count_exact, &den, out_rate, in_rate, INT_MAX)
            let (pc_exact, _, _) = av_reduce(p.out_rate as i64, p.in_rate as i64, i32::MAX as i64);
            if pc_exact <= phase_count as i32 && pc_exact >= 0 {
                let pc = pc_exact as usize;
                if pc > 0 {
                    phase_count_compensation = pc * (phase_count / pc);
                    phase_count = pc;
                }
            }
        }

        let reuse = match &existing {
            Some(c) => {
                c.phase_count == phase_count
                    && c.linear == p.linear
                    && c.factor == factor
                    && c.filter_length == filter_length
                    && c.format == p.format
                    && c.filter_type == p.filter_type.as_i32()
                    && c.kaiser_beta == p.kaiser_beta
            }
            None => false,
        };

        let mut c = if !reuse {
            let filter_shift = match p.format {
                AV_SAMPLE_FMT_S16P => 15,
                AV_SAMPLE_FMT_S32P => 30,
                AV_SAMPLE_FMT_FLTP | AV_SAMPLE_FMT_DBLP => 0,
                _ => return None,
            };
            if p.filter_size as f64 / factor > i32::MAX as f64 / 256.0 {
                return None; // "Filter length too large"
            }
            let filter_alloc = (filter_length + 7) & !7;
            let mut bank = FilterBank::from_format(p.format, filter_alloc * (phase_count + 1));
            let mut nc = Self {
                out_rate: p.out_rate,
                in_rate: p.in_rate,
                format: p.format,
                filter_shift,
                filter_length,
                filter_alloc,
                phase_count,
                phase_count_compensation,
                factor,
                linear: p.linear,
                filter_type: p.filter_type.as_i32(),
                kaiser_beta: p.kaiser_beta,
                filter_bank: FilterBank::Flt(Vec::new()),
                index: 0,
                frac: 0,
                src_incr: 0,
                dst_incr: 0,
                ideal_dst_incr: 0,
                dst_incr_div: 0,
                dst_incr_mod: 0,
                compensation_distance: 0,
            };
            nc.build_filter(&mut bank, factor, filter_length, filter_alloc, phase_count, 1 << filter_shift);
            // memcpy epilogue: extra row = phase-0 row rotated right by one.
            bank_epilogue(&mut bank, filter_alloc, phase_count);
            nc.filter_bank = bank;
            nc
        } else {
            existing.unwrap()
        };

        c.out_rate = p.out_rate;
        c.in_rate = p.in_rate;
        c.compensation_distance = 0;
        let (mut src_incr, mut dst_incr, exact) =
            av_reduce(p.out_rate as i64, p.in_rate as i64 * phase_count as i64, i32::MAX as i64 / 2);
        if exact == 0 {
            return None;
        }
        while dst_incr < (1 << 20) && src_incr < (1 << 20) {
            dst_incr *= 2;
            src_incr *= 2;
        }
        c.src_incr = src_incr;
        c.dst_incr = dst_incr;
        c.ideal_dst_incr = dst_incr;
        c.dst_incr_div = dst_incr / src_incr;
        c.dst_incr_mod = dst_incr % src_incr;
        c.index = -(phase_count as i32) * (((c.filter_length - 1) / 2) as i32);
        c.frac = 0;
        Some(c)
    }

    /// `c->felem_size` = bytes per filter element = bytes per sample.
    pub fn felem_size(&self) -> usize {
        match self.filter_bank {
            FilterBank::S16(_) => 2,
            FilterBank::S32(_) => 4,
            FilterBank::Flt(_) => 4,
            FilterBank::Dbl(_) => 8,
        }
    }

    /// `rebuild_filter_bank_with_compensation`.
    fn rebuild_filter_bank_with_compensation(&mut self) -> i32 {
        let phase_count = self.phase_count_compensation;
        if phase_count == self.phase_count {
            return 0;
        }
        debug_assert!(self.frac == 0 && self.dst_incr_mod == 0);

        let mut new_bank = FilterBank::from_format(self.format, self.filter_alloc * (phase_count + 1));
        self.build_filter(
            &mut new_bank,
            self.factor,
            self.filter_length,
            self.filter_alloc,
            phase_count,
            1 << self.filter_shift,
        );
        bank_epilogue(&mut new_bank, self.filter_alloc, phase_count);

        let (new_src_incr, new_dst_incr, exact) = av_reduce(
            self.src_incr as i64,
            self.dst_incr as i64 * (phase_count as i64 / self.phase_count as i64),
            i32::MAX as i64 / 2,
        );
        if exact == 0 {
            return -22;
        }
        self.src_incr = new_src_incr;
        self.dst_incr = new_dst_incr;
        while self.dst_incr < (1 << 20) && self.src_incr < (1 << 20) {
            self.dst_incr *= 2;
            self.src_incr *= 2;
        }
        self.ideal_dst_incr = self.dst_incr;
        self.dst_incr_div = self.dst_incr / self.src_incr;
        self.dst_incr_mod = self.dst_incr % self.src_incr;
        self.index *= phase_count as i32 / self.phase_count as i32;
        self.phase_count = phase_count;
        self.filter_bank = new_bank;
        0
    }

    /// `set_compensation(sample_delta, compensation_distance)`.
    pub fn set_compensation(&mut self, sample_delta: i32, compensation_distance: i32) -> i32 {
        if compensation_distance != 0 && sample_delta != 0 {
            let ret = self.rebuild_filter_bank_with_compensation();
            if ret < 0 {
                return ret;
            }
        }
        self.compensation_distance = compensation_distance;
        if compensation_distance != 0 {
            self.dst_incr = self.ideal_dst_incr
                - (self.ideal_dst_incr as i64 * sample_delta as i64 / compensation_distance as i64)
                    as i32;
        } else {
            self.dst_incr = self.ideal_dst_incr;
        }
        self.dst_incr_div = self.dst_incr / self.src_incr;
        self.dst_incr_mod = self.dst_incr % self.src_incr;
        0
    }

    /// `multiple_resample(c, dst, dst_size, src, src_size, consumed)`.
    /// `dst`/`src` are planar internal-format buffers; offsets are in
    /// samples.
    pub fn multiple_resample(
        &mut self,
        dst: &mut AudioData,
        dst_off: usize,
        mut dst_size: i32,
        src: &AudioData,
        src_off: usize,
        mut src_size: i32,
        consumed: &mut i32,
    ) -> i32 {
        let max_src_size = (i64::MAX / 2 / self.phase_count as i64) / self.src_incr as i64;
        if self.compensation_distance != 0 {
            dst_size = dst_size.min(self.compensation_distance);
        }
        src_size = i64::min(src_size as i64, max_src_size) as i32;
        *consumed = 0;
        let bps = self.felem_size();

        if self.filter_length == 1 && self.phase_count == 1 {
            let index2: i64 = (1i64 << 32) * self.frac as i64 / self.src_incr as i64
                + (1i64 << 32) * self.index as i64
                + 1;
            let incr: i64 = (1i64 << 32) * self.dst_incr as i64 / self.src_incr as i64 + 1;
            let new_size: i64 = (src_size as i64 * self.src_incr as i64 - self.frac as i64
                + self.dst_incr as i64
                - 1)
                / self.dst_incr as i64;
            dst_size = i64::max(i64::min(dst_size as i64, new_size), 0) as i32;
            if dst_size > 0 {
                for ch in 0..dst.ch_count as usize {
                    let d = &mut dst.ch[ch][dst_off * bps..];
                    let s = &src.ch[ch][src_off * bps..];
                    crate::resample_dsp::resample_one(self, d, s, dst_size, index2, incr);
                    if ch + 1 == dst.ch_count as usize {
                        self.index = self
                            .index
                            .wrapping_add(dst_size.wrapping_mul(self.dst_incr_div));
                        let frac_sum =
                            self.frac as i64 + dst_size as i64 * self.dst_incr_mod as i64;
                        self.index = self
                            .index
                            .wrapping_add((frac_sum / self.src_incr as i64) as i32);
                        *consumed = self.index;
                        self.frac = (frac_sum % self.src_incr as i64) as i32;
                        self.index = 0;
                    }
                }
            }
        } else {
            let end_index: i64 =
                (1i64 + src_size as i64 - self.filter_length as i64) * self.phase_count as i64;
            let delta_frac: i64 =
                (end_index - self.index as i64) * self.src_incr as i64 - self.frac as i64;
            let delta_n: i64 = (delta_frac + self.dst_incr as i64 - 1) / self.dst_incr as i64;
            dst_size = i64::max(i64::min(dst_size as i64, delta_n), 0) as i32;
            if dst_size > 0 {
                let linear = self.linear && (self.frac != 0 || self.dst_incr_mod != 0);
                for ch in 0..dst.ch_count as usize {
                    let d = &mut dst.ch[ch][dst_off * bps..];
                    let s = &src.ch[ch][src_off * bps..];
                    let upd = ch + 1 == dst.ch_count as usize;
                    *consumed = if linear {
                        crate::resample_dsp::resample_linear(self, d, s, dst_size, upd)
                    } else {
                        crate::resample_dsp::resample_common(self, d, s, dst_size, upd)
                    };
                }
            }
        }

        if self.compensation_distance != 0 {
            self.compensation_distance -= dst_size;
            if self.compensation_distance == 0 {
                self.dst_incr = self.ideal_dst_incr;
                self.dst_incr_div = self.dst_incr / self.src_incr;
                self.dst_incr_mod = self.dst_incr % self.src_incr;
            }
        }
        dst_size
    }

    /// `build_filter(c, filter, factor, tap_count, alloc, phase_count, scale,
    /// filter_type, kaiser_beta)` for the configured `c->format`.
    #[allow(clippy::too_many_arguments)]
    fn build_filter(
        &self,
        filter: &mut FilterBank,
        factor_in: f64,
        tap_count: usize,
        alloc: usize,
        phase_count: usize,
        scale: i32,
    ) {
        let mut factor = factor_in;
        if factor > 1.0 {
            factor = 1.0;
        }
        let ph_nb = if phase_count % 2 == 1 {
            phase_count
        } else {
            phase_count / 2 + 1
        };
        let center = (tap_count - 1) / 2;
        let sin_lut: Vec<f64> = if factor == 1.0 {
            (0..ph_nb)
                .map(|ph| {
                    (std::f64::consts::PI * ph as f64 / phase_count as f64).sin()
                        * if center & 1 != 0 { 1.0 } else { -1.0 }
                })
                .collect()
        } else {
            vec![0.0; ph_nb]
        };
        let mut tab = vec![0.0f64; tap_count + 1];
        let mut norm = 0.0f64;
        for ph in 0..ph_nb {
            let mut s = sin_lut[ph];
            for i in 0..tap_count {
                let x = std::f64::consts::PI
                    * ((i as f64 - center as f64) - ph as f64 / phase_count as f64)
                    * factor;
                let mut y = if x == 0.0 {
                    1.0
                } else if factor == 1.0 {
                    s / x
                } else {
                    x.sin() / x
                };
                match FilterType::from_i32(self.filter_type) {
                    FilterType::Cubic => {
                        let d = -0.5f64;
                        let xx = (((i as f64 - center as f64)
                            - ph as f64 / phase_count as f64)
                            * factor)
                            .abs();
                        if xx < 1.0 {
                            y = 1.0 - 3.0 * xx * xx + 2.0 * xx * xx * xx
                                + d * (-xx * xx + xx * xx * xx);
                        } else {
                            y = d * (-4.0 + 8.0 * xx - 5.0 * xx * xx + xx * xx * xx);
                        }
                    }
                    FilterType::BlackmanNuttall => {
                        let w = 2.0 * x / (factor * tap_count as f64);
                        let t = -w.cos();
                        y *= 0.3635819 - 0.4891775 * t + 0.1365995 * (2.0 * t * t - 1.0)
                            - 0.0106411 * (4.0 * t * t * t - 3.0 * t);
                    }
                    FilterType::Kaiser => {
                        let w = 2.0 * x / (factor * tap_count as f64 * std::f64::consts::PI);
                        y *= av_bessel_i0(self.kaiser_beta * f64::sqrt(f64::max(1.0 - w * w, 0.0)));
                    }
                }
                tab[i] = y;
                s = -s;
                if ph == 0 {
                    norm += y;
                }
            }
            // normalize so that a uniform color remains the same
            match filter {
                FilterBank::S16(f) => {
                    for i in 0..tap_count {
                        f[ph * alloc + i] =
                            rustmpeg_util::av_clip_int16(lrintf((tab[i] * scale as f64 / norm) as f32));
                    }
                    if phase_count % 2 == 0 {
                        for i in 0..tap_count {
                            f[(phase_count - ph) * alloc + tap_count - 1 - i] = f[ph * alloc + i];
                        }
                    }
                }
                FilterBank::S32(f) => {
                    for i in 0..tap_count {
                        f[ph * alloc + i] = clipl_i32(llrint(tab[i] * scale as f64 / norm));
                    }
                    if phase_count % 2 == 0 {
                        for i in 0..tap_count {
                            f[(phase_count - ph) * alloc + tap_count - 1 - i] = f[ph * alloc + i];
                        }
                    }
                }
                FilterBank::Flt(f) => {
                    for i in 0..tap_count {
                        f[ph * alloc + i] = (tab[i] * scale as f64 / norm) as f32;
                    }
                    if phase_count % 2 == 0 {
                        for i in 0..tap_count {
                            f[(phase_count - ph) * alloc + tap_count - 1 - i] = f[ph * alloc + i];
                        }
                    }
                }
                FilterBank::Dbl(f) => {
                    for i in 0..tap_count {
                        f[ph * alloc + i] = tab[i] * scale as f64 / norm;
                    }
                    if phase_count % 2 == 0 {
                        for i in 0..tap_count {
                            f[(phase_count - ph) * alloc + tap_count - 1 - i] = f[ph * alloc + i];
                        }
                    }
                }
            }
        }
    }

    /// `resample_flush(s)` tail reflection over `in_buffer`: appends
    /// `(min(count, filter_length)+1)/2` mirrored samples.
    pub fn flush_reflection(&self, in_buffer: &mut AudioData, in_buffer_index: usize, in_buffer_count: &mut i32) -> bool {
        let reflection = (usize::min(*in_buffer_count as usize, self.filter_length) + 1) / 2;
        in_buffer.alloc(in_buffer_index + *in_buffer_count as usize + reflection);
        let bps = in_buffer.bps;
        for plane in &mut in_buffer.ch {
            for j in 0..reflection {
                let src = (in_buffer_index + *in_buffer_count as usize - j - 1) * bps;
                let dst = (in_buffer_index + *in_buffer_count as usize + j) * bps;
                plane.copy_within(src..src + bps, dst);
            }
        }
        *in_buffer_count += reflection as i32;
        true
    }

    /// `get_delay` numerator before `av_rescale`; the caller supplies the
    /// buffered input count (SwrContext owns it).
    pub fn get_delay_num(&self, in_buffer_count: i32) -> i64 {
        let mut num = in_buffer_count as i64 - ((self.filter_length as i64 - 1) / 2);
        num *= self.phase_count as i64;
        num -= self.index as i64;
        num *= self.src_incr as i64;
        num -= self.frac as i64;
        num
    }

    /// `get_out_samples` for `in_samples` (upper bound), pre-rescale part.
    pub fn get_out_samples_num(&self, in_buffer_count: i32, in_samples: i64) -> i64 {
        let mut num = in_buffer_count as i64 + 2 + in_samples;
        num *= self.phase_count as i64;
        num -= self.index as i64;
        num
    }
}

/// `memcpy` epilogue from `resample_init`: the extra row after the last
/// phase becomes the phase-0 row rotated right by one element.
fn bank_epilogue(bank: &mut FilterBank, alloc: usize, phase_count: usize) {    match bank {
        FilterBank::S16(v) => {
            for i in 0..alloc - 1 {
                v[alloc * phase_count + 1 + i] = v[i];
            }
            v[alloc * phase_count] = v[alloc - 1];
        }
        FilterBank::S32(v) => {
            for i in 0..alloc - 1 {
                v[alloc * phase_count + 1 + i] = v[i];
            }
            v[alloc * phase_count] = v[alloc - 1];
        }
        FilterBank::Flt(v) => {
            for i in 0..alloc - 1 {
                v[alloc * phase_count + 1 + i] = v[i];
            }
            v[alloc * phase_count] = v[alloc - 1];
        }
        FilterBank::Dbl(v) => {
            for i in 0..alloc - 1 {
                v[alloc * phase_count + 1 + i] = v[i];
            }
            v[alloc * phase_count] = v[alloc - 1];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(out_rate: i32, in_rate: i32) -> ResampleParams {
        ResampleParams {
            out_rate,
            in_rate,
            filter_size: 32,
            phase_shift: 10,
            linear: true,
            cutoff: 0.0,
            format: AV_SAMPLE_FMT_FLTP,
            filter_type: FilterType::Kaiser,
            kaiser_beta: 9.0,
            exact_rational: true,
        }
    }

    #[test]
    fn init_geometry_matches_c() {
        // 44100 -> 22050: exact rational 1/2 reduces to one phase.
        let c = ResampleContext::init(None, params(22050, 44100)).unwrap();
        assert_eq!(c.phase_count, 1);
        assert_eq!(c.filter_length, 66); // ceil(32/0.485) = 66
        assert_eq!(c.filter_alloc, 72); // FFALIGN(66, 8)
        assert!((c.factor - 0.485).abs() < 1e-12);
        assert_eq!(c.index, -32);

        // 22050 -> 44100: factor clamps to 1, two phases.
        let up = ResampleContext::init(None, params(44100, 22050)).unwrap();
        assert_eq!(up.phase_count, 2);
        assert_eq!(up.filter_length, 32);

        // 44100 -> 48000: exact rational 160/147, filter_alloc == length.
        let r = ResampleContext::init(None, params(48000, 44100)).unwrap();
        assert_eq!(r.phase_count, 160);
        assert_eq!(r.filter_length, 32);
        assert_eq!(r.filter_alloc, 32);
        assert_eq!(r.src_incr, 8192);
        assert_eq!(r.dst_incr, 1204224);
        assert_eq!(r.dst_incr_div, 147);
        assert_eq!(r.dst_incr_mod, 0);
        assert_eq!(r.index, -2400);
    }

    #[test]
    fn filter_rows_are_normalized_and_mirrored() {
        let c = ResampleContext::init(None, params(48000, 44100)).unwrap();
        let FilterBank::Flt(bank) = &c.filter_bank else {
            panic!("expected float bank");
        };
        let row0: f32 = bank[..c.filter_length].iter().sum();
        assert!((row0 - 1.0).abs() < 2e-6, "row0 sum {row0}");
        // Even phase count: row[pc-ph] is row[ph] reversed.
        let ph = 3;
        for i in 0..c.filter_length {
            assert_eq!(
                bank[(c.phase_count - ph) * c.filter_alloc + c.filter_length - 1 - i],
                bank[ph * c.filter_alloc + i]
            );
        }
        // Extra row is phase-0 rotated right by one.
        assert_eq!(bank[c.phase_count * c.filter_alloc], bank[c.filter_alloc - 1]);
        assert_eq!(bank[c.phase_count * c.filter_alloc + 1], bank[0]);
    }

    #[test]
    fn s16_bank_scale() {
        let mut p = params(48000, 44100);
        p.format = AV_SAMPLE_FMT_S16P;
        let c = ResampleContext::init(None, p).unwrap();
        let FilterBank::S16(bank) = &c.filter_bank else {
            panic!("expected s16 bank");
        };
        let row0: i64 = bank[..c.filter_length].iter().map(|v| *v as i64).sum();
        assert!((row0 - 32768).abs() < 16, "row0 sum {row0}");
    }

    #[test]
    fn reuse_keeps_bank_but_resets_index() {
        let c = ResampleContext::init(None, params(48000, 44100)).unwrap();
        let mut c2 = c.clone();
        c2.index = 12345;
        c2.frac = 7;
        let c3 = ResampleContext::init(Some(c2), params(48000, 44100)).unwrap();
        assert_eq!(c3.index, -2400);
        assert_eq!(c3.frac, 0);
        // Changing a kernel parameter rebuilds.
        let c4 = ResampleContext::init(Some(c3), params(44100, 48000)).unwrap();
        assert_eq!(c4.phase_count, 147);
    }

    #[test]
    fn compensation_changes_rate() {
        let mut c = ResampleContext::init(None, params(48000, 44100)).unwrap();
        assert_eq!(c.phase_count, 160);
        // The "compensation" phase count is rebuilt: 160 * (1024/160) = 960.
        assert_eq!(c.set_compensation(100, 1000), 0);
        assert_eq!(c.phase_count, 960);
        assert_eq!(c.compensation_distance, 1000);
        let ideal = c.ideal_dst_incr;
        assert_eq!(c.dst_incr, ideal - ideal / 10);
        assert_eq!(c.dst_incr_div, c.dst_incr / c.src_incr);
        assert_eq!(c.dst_incr_mod, c.dst_incr % c.src_incr);
        assert_eq!(c.set_compensation(0, 0), 0);
        assert_eq!(c.dst_incr, ideal);
    }
}
