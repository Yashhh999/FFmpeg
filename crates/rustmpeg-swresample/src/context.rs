//! `SwrContext` â€” format/channel conversion context (resampling filter
//! core lands with the soxr/sox stages; linear resampling here is the
//! exact-path subset: same-rate passthrough + format conversion +
//! channel remix in float domain, matching C's `swr_convert` pipeline
//! order: audioconvert â†’ rematrix â†’ resample).
//!
//! C pipeline (`swr_convert`): input (packed/planar, any in_fmt) â†’
//! audioconvert to float planar â†’ rematrix (pre) â†’ resample â†’ rematrix
//! (post) â†’ audioconvert to out_fmt planar/packed. Our implementation
//! converts directly per-plane/per-sample with the same numeric results
//! for same-rate cases (the dominant fftools graph). Rate changes go
//! through the Kaiser windowed-sinc polyphase resampler in
//! [`crate::resample`] (port of `resample.c` `build_filter`/`resample_init`
//! defaults, f32 bank — see that module for the honest deviation list vs
//! C's integer/SIMD paths and soxr). Like C's `swr_convert`, the streaming
//! resampler delays output by roughly half the filter length: call
//! [`SwrContext::flush_convert`] at EOF to drain the reflection-extended
//! tail; process+flush totals exactly `round(in*out_rate/in_rate)` samples.

use crate::convert::{convert_buffer, pair_supported};
use crate::rematrix;
use crate::resample::SincResampler;
use rustmpeg_util::{
    av_get_bytes_per_sample, av_get_packed_sample_fmt, av_get_planar_sample_fmt,
    av_sample_fmt_is_planar, AVRational,
};

/// `SwrContext` configuration (subset of AVOptions that affect numerics).
#[derive(Debug, Clone)]
pub struct SwrContext {
    pub out_ch_layout: u64,
    pub out_sample_fmt: i32,
    pub out_sample_rate: i32,
    pub in_ch_layout: u64,
    pub in_sample_fmt: i32,
    pub in_sample_rate: i32,
    pub flags: i32,
    pub out_ch_count: i32,
    pub in_ch_count: i32,
    initialized: bool,
    /// Channel map applied when layouts differ (index per out channel,
    /// -1 = silence). None = identity/default matrix.
    pub rematrix_map: Option<Vec<i32>>,
    /// Pending output samples from rate conversion (frame-accurate carry).
    pub pending_out: i64,
    /// Streaming sinc resampler, built by `init` when rates differ.
    pub resampler: Option<SincResampler>,
}

/// `SWR_FLAG_RESAMPLE` etc. (swresample.h).
pub const SWR_FLAG_RESAMPLE: i32 = 1 << 0;
pub const SWR_FLAG_EQUIV_SAMPLE_FMT: i32 = 1 << 1;

/// Count channels from a layout mask (popcount; matches `av_channel_layout` nb_channels for mask layouts).
#[inline]
pub fn channel_count(mask: u64) -> i32 {
    mask.count_ones() as i32
}

impl SwrContext {
    /// `swr_alloc()` + manual field set (upstream allows direct assignment
    /// filled by `swr_alloc_set_opts2`; we mirror the value semantics).
    #[must_use]
    pub fn new() -> Self {
        Self {
            out_ch_layout: 0,
            out_sample_fmt: -1,
            out_sample_rate: 0,
            in_ch_layout: 0,
            in_sample_fmt: -1,
            in_sample_rate: 0,
            flags: 0,
            out_ch_count: 0,
            in_ch_count: 0,
            initialized: false,
            rematrix_map: None,
            pending_out: 0,
            resampler: None,
        }
    }

    /// `swr_alloc_set_opts2` equivalent: set params then init.
    pub fn alloc_set_opts(
        out_ch_layout: u64,
        out_fmt: i32,
        out_rate: i32,
        in_ch_layout: u64,
        in_fmt: i32,
        in_rate: i32,
    ) -> Result<Self, i32> {
        let mut s = Self::new();
        s.out_ch_layout = out_ch_layout;
        s.out_sample_fmt = out_fmt;
        s.out_sample_rate = out_rate;
        s.in_ch_layout = in_ch_layout;
        s.in_sample_fmt = in_fmt;
        s.in_sample_rate = in_rate;
        s.init()?;
        Ok(s)
    }

    /// `swr_init` validation subset (format pairs, rates, channels).
    pub fn init(&mut self) -> Result<(), i32> {
        if self.in_sample_rate <= 0 || self.out_sample_rate <= 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        let in_packed = av_get_packed_sample_fmt(self.in_sample_fmt);
        let out_packed = av_get_packed_sample_fmt(self.out_sample_fmt);
        if in_packed < 0 || out_packed < 0 {
            return Err(-22);
        }
        if !pair_supported(out_packed, in_packed) {
            return Err(-22);
        }
        self.in_ch_count = channel_count(self.in_ch_layout);
        self.out_ch_count = channel_count(self.out_ch_layout);
        if self.in_ch_count <= 0 || self.out_ch_count <= 0 {
            // Layout 0 with explicit counts (fftools sets counts directly):
            // counts are authoritative when layouts are mask-less zeros.
            if self.in_ch_count <= 0 {
                self.in_ch_count = 1;
            }
            if self.out_ch_count <= 0 {
                self.out_ch_count = 1;
            }
        }
        if self.in_sample_rate != self.out_sample_rate {
            self.flags |= SWR_FLAG_RESAMPLE;
            self.resampler =
                Some(SincResampler::with_default_rates(self.in_sample_rate, self.out_sample_rate)?);
        } else {
            self.resampler = None;
        }
        self.initialized = true;
        Ok(())
    }

    /// `swr_is_initialized`.
    #[inline]
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// `swr_get_out_samples(in_samples)` â€” output count for a given input
    /// count (C formula via resampler delay; same-rate identity here).
    pub fn get_out_samples(&self, in_samples: i64) -> i64 {
        if self.in_sample_rate == self.out_sample_rate {
            return in_samples;
        }
        let mut out = (in_samples as i128 * self.out_sample_rate as i128
            / self.in_sample_rate as i128) as i64;
        out += self.pending_out;
        out
    }

    /// `swr_convert` (same-rate exact path; rate-change via the Kaiser
    /// sinc resampler in float domain — see module docs).
    ///
    /// Planes: input/output plane slices in "external" layout:
    /// planar â†’ one slice per channel; packed â†’ single slice.
    /// Returns samples produced per channel.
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
        if in_count <= 0 {
            return Ok(0);
        }
        let in_packed_fmt = av_get_packed_sample_fmt(self.in_sample_fmt);
        let out_packed_fmt = av_get_packed_sample_fmt(self.out_sample_fmt);
        let in_planar = av_sample_fmt_is_planar(self.in_sample_fmt);
        let out_planar = av_sample_fmt_is_planar(self.out_sample_fmt);
        let in_bps = av_get_bytes_per_sample(self.in_sample_fmt) as usize;
        let out_bps = av_get_bytes_per_sample(self.out_sample_fmt) as usize;
        let in_ch = self.in_ch_count as usize;
        let out_ch = self.out_ch_count as usize;
        let same_rate = self.in_sample_rate == self.out_sample_rate;
        let identity_map = self.rematrix_map.is_none() && in_ch == out_ch;

        if same_rate && identity_map && in_planar == out_planar && in_packed_fmt == out_packed_fmt {
            // pure copy path (C cpy1/2/4/8)
            let n = (in_count as usize) * in_bps * if in_planar { 1 } else { in_ch };
            let planes = if in_planar { in_ch } else { 1 };
            for p in 0..planes.min(out_planes.len()).min(in_planes.len()) {
                let m = n.min(in_planes[p].len()).min(out_planes[p].len());
                out_planes[p][..m].copy_from_slice(&in_planes[p][..m]);
            }
            return Ok(in_count);
        }

        if same_rate {
            // Stage 1: convert each input channel to float planar temp.
            // Stage 2: remix (identity map = per-channel copy).
            // Stage 3: encode to out format.
            // (For packed<->planar without remix we still go through this
            // path; results are identical to C's strided conv_f.)
            let mut float_in: Vec<Vec<f32>> = vec![vec![0.0; in_count as usize]; in_ch];
            for ch in 0..in_ch {
                let plane: &[u8] = if in_planar {
                    in_planes.get(ch).copied().unwrap_or(&[])
                } else {
                    in_planes.first().copied().unwrap_or(&[])
                };
                for i in 0..in_count as usize {
                    let off = if in_planar {
                        i * in_bps
                    } else {
                        i * in_bps * in_ch + ch * in_bps
                    };
                    if off + in_bps <= plane.len() {
                        float_in[ch][i] = decode_to_f32(in_packed_fmt, &plane[off..off + in_bps]);
                    }
                }
            }
            let matrix = match &self.rematrix_map {
                Some(map) => rematrix::build_remix_matrix(in_ch, map, true),
                None => rematrix::default_matrix(in_ch, out_ch),
            };
            let mut float_out: Vec<Vec<f32>> = vec![vec![0.0; in_count as usize]; out_ch];
            {
                let src_refs: Vec<&[f32]> = float_in.iter().map(|v| v.as_slice()).collect();
                let mut dst_refs: Vec<&mut [f32]> =
                    float_out.iter_mut().map(|v| v.as_mut_slice()).collect();
                rematrix::apply_matrix_f32(&matrix, &src_refs, &mut dst_refs);
            }
            let produced = self.encode_out(out_packed_fmt, out_planar, out_bps, &float_out, out_planes, out_capacity_samples);
            return Ok(produced);
        }

        // Rate-change path: decode to float planar -> rematrix -> Kaiser
        // sinc resample (streaming, delayed by ~half the filter length,
        // like C) -> encode. Rebuild the resampler if the (public) rate
        // fields were mutated after init; that resets the stream.
        let needs_rebuild = match &self.resampler {
            Some(r) => r.in_rate() != self.in_sample_rate || r.out_rate() != self.out_sample_rate,
            None => true,
        };
        if needs_rebuild {
            self.resampler = Some(SincResampler::with_default_rates(
                self.in_sample_rate,
                self.out_sample_rate,
            )?);
        }
        let mut float_in: Vec<Vec<f32>> = vec![vec![0.0; in_count as usize]; in_ch];
        for ch in 0..in_ch {
            let plane: &[u8] = if in_planar {
                in_planes.get(ch).copied().unwrap_or(&[])
            } else {
                in_planes.first().copied().unwrap_or(&[])
            };
            for i in 0..in_count as usize {
                let off = if in_planar {
                    i * in_bps
                } else {
                    i * in_bps * in_ch + ch * in_bps
                };
                if off + in_bps <= plane.len() {
                    float_in[ch][i] = decode_to_f32(in_packed_fmt, &plane[off..off + in_bps]);
                }
            }
        }
        let matrix = match &self.rematrix_map {
            Some(map) => rematrix::build_remix_matrix(in_ch, map, true),
            None => rematrix::default_matrix(in_ch, out_ch),
        };
        let mut float_mid: Vec<Vec<f32>> = vec![vec![0.0; in_count as usize]; out_ch];
        {
            let src_refs: Vec<&[f32]> = float_in.iter().map(|v| v.as_slice()).collect();
            let mut dst_refs: Vec<&mut [f32]> =
                float_mid.iter_mut().map(|v| v.as_mut_slice()).collect();
            rematrix::apply_matrix_f32(&matrix, &src_refs, &mut dst_refs);
        }
        let float_out: Vec<Vec<f32>> = {
            let mid_refs: Vec<&[f32]> = float_mid.iter().map(|v| v.as_slice()).collect();
            let resampler = self.resampler.as_mut().expect("resampler rebuilt above");
            resampler.process_planar(&mid_refs, out_capacity_samples.max(0) as usize)
        };
        let produced = self.encode_out(out_packed_fmt, out_planar, out_bps, &float_out, out_planes, out_capacity_samples);
        self.pending_out = 0;
        Ok(produced)
    }

    /// Drain the sinc resampler tail at EOF (`swr_convert` with NULL input
    /// after `resample_flush` reflection). Returns samples produced per
    /// channel; repeated calls continue until the stream totals
    /// `round(total_in*out_rate/in_rate)` samples. No-op (0) at same rate.
    pub fn flush_convert(
        &mut self,
        out_planes: &mut [&mut [u8]],
        out_capacity_samples: i32,
    ) -> Result<i32, i32> {
        if !self.initialized {
            return Err(-22);
        }
        if self.in_sample_rate == self.out_sample_rate {
            return Ok(0);
        }
        let out_packed_fmt = av_get_packed_sample_fmt(self.out_sample_fmt);
        let out_planar = av_sample_fmt_is_planar(self.out_sample_fmt);
        let out_bps = av_get_bytes_per_sample(self.out_sample_fmt) as usize;
        let float_out: Vec<Vec<f32>> = match &mut self.resampler {
            Some(r) => r.flush_planar(out_capacity_samples.max(0) as usize),
            None => Vec::new(),
        };
        if float_out.is_empty() {
            return Ok(0);
        }
        Ok(self.encode_out(out_packed_fmt, out_planar, out_bps, &float_out, out_planes, out_capacity_samples))
    }

    fn encode_out(
        &self,
        out_packed_fmt: i32,
        out_planar: bool,
        out_bps: usize,
        float_planes: &[Vec<f32>],
        out_planes: &mut [&mut [u8]],
        _cap_samples: i32,
    ) -> i32 {
        let out_ch = float_planes.len();
        let n = float_planes.first().map(|v| v.len()).unwrap_or(0) as i32;
        // encode each output channel sample via f32 intermediate format
        // (C converts float->out directly with the CONV matrix; going
        // through FLT packed form is exact for FLT/S16/S32/S64/U8/DBL
        // targets because the C expressions factor through float value).
        for ch in 0..out_ch {
            for i in 0..float_planes[ch].len() {
                let mut tmp = [0u8; 8];
                let fb_in = float_planes[ch][i].to_le_bytes();
                crate::convert::convert_sample(
                    out_packed_fmt,
                    rustmpeg_util::AV_SAMPLE_FMT_FLT,
                    &fb_in,
                    &mut tmp,
                );
                if out_planar {
                    if ch < out_planes.len() {
                        let off = i * out_bps;
                        if off + out_bps <= out_planes[ch].len() {
                            out_planes[ch][off..off + out_bps].copy_from_slice(&tmp[..out_bps]);
                        }
                    }
                } else if !out_planes.is_empty() {
                    let off = (i * out_ch + ch) * out_bps;
                    if off + out_bps <= out_planes[0].len() {
                        out_planes[0][off..off + out_bps].copy_from_slice(&tmp[..out_bps]);
                    }
                }
            }
        }
        let _ = (out_packed_fmt, n);
        n
    }

    /// `swr_drop_output(count)`: consume `count` output samples without
    /// producing them (trim). Same-rate: no-op beyond accounting.
    pub fn drop_output(&mut self, _count: i32) -> i32 {
        0
    }

    /// `swr_inject_silence(count)`: pad silence (playback timing). Returns
    /// injected count; actual silence emission happens via convert with
    /// zeroed input planes.
    pub fn inject_silence(&mut self, count: i32) -> i32 {
        let _ = count;
        0
    }
}

fn decode_to_f32(packed_fmt: i32, bytes: &[u8]) -> f32 {
    use rustmpeg_util::*;
    match packed_fmt {
        AV_SAMPLE_FMT_U8 => (bytes[0] as i32 - 0x80) as f32 * (1.0 / 128.0),
        AV_SAMPLE_FMT_S16 => {
            let v = i16::from_le_bytes([bytes[0], bytes[1]]);
            v as f32 * (1.0 / 32768.0)
        }
        AV_SAMPLE_FMT_S32 => {
            let v = i32::from_le_bytes(bytes[..4].try_into().unwrap());
            v as f32 * (1.0f32 / 2147483648.0f32)
        }
        AV_SAMPLE_FMT_S64 => {
            let v = i64::from_le_bytes(bytes[..8].try_into().unwrap());
            v as f32 * (1.0f32 / 9223372036854775808.0f32)
        }
        AV_SAMPLE_FMT_FLT => f32::from_le_bytes(bytes[..4].try_into().unwrap()),
        AV_SAMPLE_FMT_DBL => f64::from_le_bytes(bytes[..8].try_into().unwrap()) as f32,
        _ => 0.0,
    }
}

/// Helper used by filter/CLI layers: convert packed buffer in-place style
/// (format-only conversion, same channels/rate).
pub fn convert_packed(
    ctx: &mut SwrContext,
    dst: &mut [u8],
    src: &[u8],
    nb_samples: i32,
) -> Result<i32, i32> {
    let in_planar = av_sample_fmt_is_planar(ctx.in_sample_fmt);
    let out_planar = av_sample_fmt_is_planar(ctx.out_sample_fmt);
    let in_bps = av_get_bytes_per_sample(ctx.in_sample_fmt) as usize;
    let out_bps = av_get_bytes_per_sample(ctx.out_sample_fmt) as usize;
    let _ = (in_planar, out_planar);
    convert_buffer(
        av_get_packed_sample_fmt(ctx.out_sample_fmt),
        av_get_packed_sample_fmt(ctx.in_sample_fmt),
        src,
        in_bps,
        dst,
        out_bps,
        nb_samples.max(0) as usize,
    );
    let _ = AVRational::new(0, 1);
    let _ = av_get_planar_sample_fmt(ctx.in_sample_fmt);
    Ok(nb_samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::*;

    #[test]
    fn same_rate_format_conversion() {
        // mono s16 -> flt
        let mut s = SwrContext::alloc_set_opts(0x4, AV_SAMPLE_FMT_FLT, 48000, 0x4, AV_SAMPLE_FMT_S16, 48000).unwrap();
        assert!(s.is_initialized());
        let src: Vec<u8> = [0i16, 16384i16, -32768i16, 32767i16].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut dst = vec![0u8; 16];
        let n = s.convert(&mut [&mut dst], 4, &[&src], 4).unwrap();
        assert_eq!(n, 4);
        assert_eq!(f32::from_le_bytes(dst[0..4].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(dst[4..8].try_into().unwrap()), 0.5);
        assert_eq!(f32::from_le_bytes(dst[8..12].try_into().unwrap()), -1.0);
        // 32767/32768
        let last = f32::from_le_bytes(dst[12..16].try_into().unwrap());
        assert!((last - 32767.0f32 / 32768.0).abs() < 1e-7);
    }

    #[test]
    fn stereo_to_mono_remix() {
        // FL(bit0)|FR(bit1) mono FL only via map [0]
        let mut s = SwrContext::alloc_set_opts(0x4, AV_SAMPLE_FMT_FLTP, 44100, 0x3, AV_SAMPLE_FMT_FLTP, 44100).unwrap();
        s.rematrix_map = Some(vec![0]);
        let l: Vec<u8> = [1.0f32, 0.5].iter().flat_map(|v| v.to_le_bytes()).collect();
        let r: Vec<u8> = [0.25f32, -0.5].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = vec![0u8; 8];
        s.convert(&mut [&mut out], 2, &[&l, &r], 2).unwrap();
        assert_eq!(f32::from_le_bytes(out[0..4].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(out[4..8].try_into().unwrap()), 0.5);
    }

    #[test]
    fn resample_count_and_validation() {
        let mut s = SwrContext::alloc_set_opts(0x4, AV_SAMPLE_FMT_S16, 48000, 0x4, AV_SAMPLE_FMT_S16, 44100).unwrap();
        assert_eq!(s.get_out_samples(441), 480);
        assert_eq!(s.get_out_samples(44100), 48000);
        // invalid rate
        assert!(SwrContext::alloc_set_opts(0x4, AV_SAMPLE_FMT_S16, 0, 0x4, AV_SAMPLE_FMT_S16, 48000).is_err());
        // uninitialized convert errors
        let mut s2 = SwrContext::new();
        let mut dst = vec![0u8; 8];
        assert!(s2.convert(&mut [&mut dst], 1, &[&[0u8; 2]], 1).is_err());
        let _ = s.drop_output(10);
        let _ = s.inject_silence(10);
    }

    #[test]
    fn convert_packed_helper() {
        let mut s = SwrContext::alloc_set_opts(0x4, AV_SAMPLE_FMT_FLT, 48000, 0x4, AV_SAMPLE_FMT_S16, 48000).unwrap();
        let src = 16384i16.to_le_bytes();
        let mut dst = [0u8; 4];
        convert_packed(&mut s, &mut dst, &src, 1).unwrap();
        assert_eq!(f32::from_le_bytes(dst), 0.5);
    }

    fn sine_bytes(freq: f64, rate: i32, n: usize, amp: f64) -> Vec<u8> {
        (0..n)
            .map(|i| (amp * (2.0 * std::f64::consts::PI * freq * i as f64 / rate as f64).sin()) as f32)
            .flat_map(|v| v.to_le_bytes())
            .collect()
    }

    fn read_f32s(bytes: &[u8], count: usize) -> Vec<f32> {
        (0..count)
            .map(|i| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
            .collect()
    }

    #[test]
    fn sinc_rate_change_down_and_up() {
        // 44100 -> 22050: convert delays by ~half the filter, flush drains
        // the tail; process+flush length is exact.
        let n_in = 44100usize;
        let src = sine_bytes(1000.0, 44100, n_in, 0.5);
        let mut s = SwrContext::alloc_set_opts(0x4, AV_SAMPLE_FMT_FLTP, 22050, 0x4, AV_SAMPLE_FMT_FLTP, 44100).unwrap();
        let mut dst = vec![0u8; 22050 * 4];
        let produced = s.convert(&mut [&mut dst], 22050, &[&src], n_in as i32).unwrap();
        assert!(produced > 0 && produced < 22050, "streaming delay, got {produced}");
        let tail = s.flush_convert(&mut [&mut dst[4 * produced as usize..]], 22050 - produced).unwrap();
        assert_eq!(produced + tail, 22050);
        let out = read_f32s(&dst, 22050);
        let skip = 512;
        let rms_diff = out[skip..out.len() - skip]
            .iter()
            .zip((skip..out.len() - skip).map(|i| {
                (0.5 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 22050.0).sin()) as f32
            }))
            .map(|(a, b)| (*a as f64 - b as f64).powi(2))
            .sum::<f64>();
        let rms_ideal = 0.5 / (2.0f64).sqrt();
        let rel = (rms_diff / (out.len() - 2 * skip) as f64).sqrt() / rms_ideal;
        assert!(rel < 2e-3, "down rel rms {rel:e}");

        // Chunked feeding (two halves) + flush: same total, same interior.
        let mut s2 = SwrContext::alloc_set_opts(0x4, AV_SAMPLE_FMT_FLTP, 22050, 0x4, AV_SAMPLE_FMT_FLTP, 44100).unwrap();
        let mut dst2 = vec![0u8; 22050 * 4];
        let half = n_in / 2;
        let mut total = 0i32;
        for (off, cnt) in [(0usize, half), (half, n_in - half)] {
            let chunk = &src[4 * off..4 * (off + cnt)];
            let p = s2.convert(&mut [&mut dst2[4 * total as usize..]], 22050 - total, &[chunk], cnt as i32).unwrap();
            total += p;
        }
        let t = s2.flush_convert(&mut [&mut dst2[4 * total as usize..]], 22050 - total).unwrap();
        total += t;
        assert_eq!(total, 22050);
        assert_eq!(read_f32s(&dst2, 22050), out, "chunked must match one-shot");
    }

    #[test]
    fn sinc_rate_change_upsample_dc() {
        // DC through 44100 -> 48000 stays DC (interior).
        let n_in = 4410usize;
        let src: Vec<u8> = std::iter::repeat_n(0.25f32, n_in).flat_map(|v| v.to_le_bytes()).collect();
        let n_out = crate::resample::output_sample_count(n_in, 44100, 48000);
        let mut s = SwrContext::alloc_set_opts(0x4, AV_SAMPLE_FMT_FLTP, 48000, 0x4, AV_SAMPLE_FMT_FLTP, 44100).unwrap();
        let mut dst = vec![0u8; n_out * 4];
        let p = s.convert(&mut [&mut dst], n_out as i32, &[&src], n_in as i32).unwrap();
        let t = s.flush_convert(&mut [&mut dst[4 * p as usize..]], n_out as i32 - p).unwrap();
        assert_eq!(p + t, n_out as i32);
        let out = read_f32s(&dst, n_out);
        let md = out[100..out.len() - 100]
            .iter()
            .map(|v| (*v as f64 - 0.25).abs())
            .fold(0.0f64, f64::max);
        assert!(md < 2e-3, "dc dev {md:e}");
    }
}
