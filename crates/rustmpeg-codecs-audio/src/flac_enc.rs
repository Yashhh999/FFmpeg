//! FLAC encoder (16-bit, mono/stereo) — produces a complete native FLAC
//! stream (`fLaC` + STREAMINFO + audio frames) that any conforming FLAC
//! decoder (system FFmpeg/libFLAC, or our own [`crate::flac::FlacDecoder`])
//! decodes sample-exactly.
//!
//! Parity note: canonical upstream `libavcodec/flacenc.c` chooses LPC
//! subframes, mid/side decorrelation, wasted-bit stripping, partitioned
//! Rice orders up to 8, and updates STREAMINFO MD5/framesizes. This encoder
//! deliberately does **not** attempt byte-for-byte parity with upstream
//! encoder output; the contract here is a *valid* FLAC stream (independent
//! channels, fixed predictors, Rice method 0 with raw-bit escape) that
//! decodes losslessly. Fixed predictor orders 0..=4 are selected per
//! subframe by least residual SSE. CRCs use libavutil tables
//! (`av_crc_with`): CRC-8/ATM (poly 0x07) over the frame header and
//! CRC-16/ANSI (poly 0x8005) over the whole frame, matching
//! `ff_flac_`/`flacenc.c` conventions.

use rustmpeg_bitstream::PutBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::crc::{av_crc_with, AvCrcId};
use rustmpeg_util::*;
use std::collections::VecDeque;

use crate::flacencdsp::FlacEncDspContext;

/// One FLAC frame encodes at most this many samples per channel.
pub const FLAC_BLOCK_SIZE: usize = 4096;

const BPS: i32 = 16;
/// Rice parameter reserved value (method 0 => 4-bit parameter, escape = 15).
const RICE_ESCAPE: u32 = 15;
/// Fixed-predictor coefficients: `pred[i] = sum_j coeff[j] * x[i-1-j]`.
const FIXED_COEFFS: [&[i32]; 5] = [
    &[],
    &[1],
    &[2, -1],
    &[3, -3, 1],
    &[4, -6, 4, -1],
];

/// FLAC encoder. Obtain a whole stream with [`FlacEncoder::encode`] or use
/// the `rustmpeg-codec-core` [`Encoder`] trait (send_frame/receive_packet).
#[derive(Debug)]
pub struct FlacEncoder {
    par: Option<AVCodecParameters>,
    channels: usize,
    sample_rate: i32,
    sr_explicit: bool,
    block_size: usize,
    queue: VecDeque<AVPacket>,
    pending: Vec<Vec<i16>>,
    flushed: bool,
    header_emitted: bool,
    frame_index: u64,
    emitted_samples: u64,
}

impl Default for FlacEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl FlacEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            par: None,
            channels: 1,
            sample_rate: 44100,
            sr_explicit: false,
            block_size: FLAC_BLOCK_SIZE,
            queue: VecDeque::new(),
            pending: vec![Vec::new()],
            flushed: false,
            header_emitted: false,
            frame_index: 0,
            emitted_samples: 0,
        }
    }

    /// Encoder with a custom maximum block size (samples/channel/frame),
    /// clamped to the FLAC range 1..=65535.
    #[must_use]
    pub fn with_block_size(block_size: usize) -> Self {
        let mut s = Self::new();
        s.block_size = block_size.clamp(1, 65535);
        s
    }

    /// Encode planar 16-bit samples (`planes` laid out channel-major:
    /// all samples of channel 0, then channel 1) into a complete FLAC
    /// stream. Channels must be 1 or 2 and `planar.len()` a multiple of
    /// `channels`. Panics on invalid arguments (programmer error); use
    /// [`FlacEncoder::try_encode`] for a fallible variant.
    #[must_use]
    pub fn encode(&self, planar: &[i16], channels: usize, sample_rate: i32) -> Vec<u8> {
        self.try_encode(planar, channels, sample_rate)
            .expect("FlacEncoder::encode: channels must be 1|2, len a multiple of channels, sample_rate in 1..=1048575")
    }

    /// Fallible [`FlacEncoder::encode`]; `Err(AVERROR_INVALIDDATA)` on bad args.
    pub fn try_encode(
        &self,
        planar: &[i16],
        channels: usize,
        sample_rate: i32,
    ) -> Result<Vec<u8>, i32> {
        validate_args(planar.len(), channels, sample_rate)?;
        let nsamples = planar.len() / channels;
        let planes: Vec<&[i16]> = (0..channels)
            .map(|c| &planar[c * nsamples..(c + 1) * nsamples])
            .collect();
        let min_bs = if nsamples == 0 {
            self.block_size
        } else {
            nsamples.min(self.block_size)
        };
        let max_bs = if nsamples == 0 {
            self.block_size
        } else {
            nsamples.min(self.block_size)
        };
        let mut out = stream_header(
            channels,
            sample_rate,
            nsamples as u64,
            min_bs,
            max_bs,
        );
        let mut frame_no: u64 = 0;
        let mut pos = 0usize;
        while pos < nsamples {
            let n = (nsamples - pos).min(self.block_size);
            let chunk: Vec<&[i16]> =
                planes.iter().map(|p| &p[pos..pos + n]).collect();
            out.extend_from_slice(&encode_frame(&chunk, channels, frame_no));
            frame_no += 1;
            pos += n;
        }
        Ok(out)
    }

    fn ensure_pending_channels(&mut self) {
        self.pending.resize_with(self.channels, Vec::new);
    }

    fn adapter_header(&mut self, total: u64, min_bs: usize, max_bs: usize) {
        if self.header_emitted {
            return;
        }
        let bytes = stream_header(self.channels, self.sample_rate, total, min_bs, max_bs);
        let mut pkt = AVPacket::new(&bytes);
        pkt.flags = pkt_flag::KEY;
        pkt.time_base = AVRational::new(1, self.sample_rate.max(1));
        self.queue.push_back(pkt);
        self.header_emitted = true;
    }

    fn push_frame_packet(&mut self, chunk: &[Vec<i16>]) {
        let refs: Vec<&[i16]> = chunk.iter().map(|v| v.as_slice()).collect();
        let bytes = encode_frame(&refs, self.channels, self.frame_index);
        self.frame_index += 1;
        let n = chunk.first().map_or(0, Vec::len) as i64;
        let mut pkt = AVPacket::new(&bytes);
        pkt.flags = pkt_flag::KEY;
        pkt.pts = self.emitted_samples as i64;
        pkt.duration = n;
        pkt.time_base = AVRational::new(1, self.sample_rate.max(1));
        self.emitted_samples += n as u64;
        self.queue.push_back(pkt);
    }
}

fn validate_args(len: usize, channels: usize, sample_rate: i32) -> Result<(), i32> {
    if !(1..=2).contains(&channels)
        || sample_rate <= 0
        || sample_rate > 1_048_575
        || len % channels != 0
    {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `fLaC` + single, last STREAMINFO metadata block (34 bytes).
/// Min/max framesize are 0 (unknown, as permitted), MD5 signature is all
/// zero ("unset" per the FLAC format specification).
fn stream_header(
    channels: usize,
    sample_rate: i32,
    total_samples: u64,
    min_blocksize: usize,
    max_blocksize: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + 4 + 34);
    out.extend_from_slice(b"fLaC");
    out.push(0x80); // last-metadata-block | type 0 (STREAMINFO)
    out.extend_from_slice(&[0, 0, 34]);
    // STREAMINFO blocksize fields must be >= 16 (ff_flac_parse_streaminfo
    // and libFLAC reject smaller values), even for final frames shorter
    // than 16 samples.
    let min_bs = (min_blocksize.clamp(16, 65535)) as u16;
    let max_bs = (max_blocksize.clamp(16, 65535).max(min_bs as usize)) as u16;
    out.extend_from_slice(&min_bs.to_be_bytes());
    out.extend_from_slice(&max_bs.to_be_bytes());
    out.extend_from_slice(&[0, 0, 0]); // min framesize: unknown
    out.extend_from_slice(&[0, 0, 0]); // max framesize: unknown
    let packed: u64 = ((sample_rate as u64) << 44)
        | (((channels as u64) - 1) << 41)
        | ((15u64) << 36) // bps-1 = 15
        | (total_samples & ((1u64 << 36) - 1));
    out.extend_from_slice(&packed.to_be_bytes());
    out.extend_from_slice(&[0u8; 16]); // MD5 signature: unset
    out
}

/// Frame-header blocksize code (flac.c `ff_flac_blocksize_table` inverse)
/// plus which extra-bits width (8/16) follows the frame number, if any.
fn blocksize_code(blocksize: usize) -> (u32, i32) {
    match blocksize {
        192 => (1, 0),
        576 => (2, 0),
        1152 => (3, 0),
        2304 => (4, 0),
        4608 => (5, 0),
        256 => (8, 0),
        512 => (9, 0),
        1024 => (10, 0),
        2048 => (11, 0),
        4096 => (12, 0),
        8192 => (13, 0),
        16384 => (14, 0),
        32768 => (15, 0),
        _ if blocksize <= 256 => (6, 8),
        _ => (7, 16),
    }
}

fn write_utf8_number(pb: &mut PutBitContext, val: u64) {
    // Mirror of ff_flac_parse_utf8_number (UTF-8 coded frame/sample number).
    const PREFIX: [u64; 7] = [0, 0xC0, 0xE0, 0xF0, 0xF8, 0xFC, 0xFE];
    if val < 0x80 {
        pb.put_bits(8, val);
        return;
    }
    let extra = if val < (1 << 11) {
        1
    } else if val < (1 << 16) {
        2
    } else if val < (1 << 21) {
        3
    } else if val < (1 << 26) {
        4
    } else if val < (1u64 << 31) {
        5
    } else {
        6
    };
    let first = PREFIX[extra] | (val >> (6 * extra));
    pb.put_bits(8, first);
    for i in (0..extra).rev() {
        pb.put_bits(8, 0x80 | ((val >> (6 * i)) & 0x3F));
    }
}

/// FLAC footer CRC-16 (poly 0x8005, init 0) in stream (BE) word order.
/// The rustmpeg-util `Crc16Ansi` table yields the byte-swapped word
/// (its generated entries are `swap_bytes`ed), so swap back; verified
/// against system-ffmpeg-produced frames and the "123456789" check value.
fn crc16_flac(bytes: &[u8]) -> u16 {
    ((av_crc_with(AvCrcId::Crc16Ansi, 0, bytes) & 0xFFFF) as u16).swap_bytes()
}

fn put_signed(pb: &mut PutBitContext, bits: i32, v: i32) {
    pb.put_bits(bits, v as u32 as u64);
}

fn encode_frame(planes: &[&[i16]], channels: usize, frame_no: u64) -> Vec<u8> {
    let blocksize = planes.first().map_or(0, |p| p.len());
    let (bs_code, bs_extra_bits) = blocksize_code(blocksize);
    let mut pb = PutBitContext::new();
    pb.put_bits(14, 0x3FFE); // sync
    pb.put_bits(1, 0); // reserved
    pb.put_bits(1, 1); // variable-blocksize stream
    pb.put_bits(4, bs_code as u64);
    pb.put_bits(4, 0); // sample rate: from STREAMINFO
    pb.put_bits(4, (channels - 1) as u64); // independent channels
    pb.put_bits(3, 4); // bps code 4 = 16 bps
    pb.put_bits(1, 0); // reserved
    write_utf8_number(&mut pb, frame_no);
    if bs_extra_bits == 8 {
        pb.put_bits(8, (blocksize - 1) as u64);
    } else if bs_extra_bits == 16 {
        pb.put_bits(16, (blocksize - 1) as u64);
    }
    pb.flush_put_bits();
    let crc8 = (av_crc_with(AvCrcId::Crc8Atm, 0, pb.output()) & 0xFF) as u64;
    pb.put_bits(8, crc8);
    pb.flush_put_bits();
    for plane in planes {
        encode_subframe(&mut pb, plane);
    }
    pb.flush_put_bits();
    pb.put_bits(16, crc16_flac(pb.output()) as u64);
    pb.finish()
}

fn residuals_for(samples: &[i32], order: usize) -> Vec<i32> {
    // flacencdsp's flac_lpc_encode_c_16 is the exact unrolled fixed-predictor
    // residual computation: FLAC fixed predictors are LPC with shift 0 and
    // the binomial coefficients in FIXED_COEFFS. Only residuals[order..] are
    // consumed downstream (Rice partition 0 starts at `order`), so the
    // warm-up region filled by the DSP (samples, not zeros) is unobservable.
    let mut res = vec![0i32; samples.len()];
    let lpc16_encode = FlacEncDspContext::new().lpc16_encode;
    lpc16_encode(
        &mut res,
        samples,
        samples.len(),
        order,
        FIXED_COEFFS[order],
        0,
    );
    res
}

fn sse_of(residuals: &[i32], order: usize) -> u64 {
    residuals[order..]
        .iter()
        .map(|&r| (r as i64).unsigned_abs().pow(2))
        .sum()
}

fn encode_subframe(pb: &mut PutBitContext, samples: &[i16]) {
    if samples.is_empty() {
        return;
    }
    // Constant subframe shortcut: all samples identical.
    if samples.iter().all(|&s| s == samples[0]) {
        pb.put_bits(1, 0);
        pb.put_bits(6, 0); // CONSTANT
        pb.put_bits(1, 0); // no wasted bits
        put_signed(pb, BPS, samples[0] as i32);
        return;
    }
    // Fixed predictors, orders 0..=4, least residual SSE wins.
    let max_order = 4usize.min(samples.len().saturating_sub(1));
    let smp: Vec<i32> = samples.iter().map(|&s| i32::from(s)).collect();
    let mut best_order = 0usize;
    let mut best_sse = u64::MAX;
    for order in 0..=max_order {
        let res = residuals_for(&smp, order);
        let sse = sse_of(&res, order);
        if sse < best_sse {
            best_sse = sse;
            best_order = order;
        }
    }
    let residuals = residuals_for(&smp, best_order);
    pb.put_bits(1, 0);
    pb.put_bits(6, (8 + best_order) as u64); // fixed predictor, order 0..=4
    pb.put_bits(1, 0); // no wasted bits
    for &s in &samples[..best_order] {
        put_signed(pb, BPS, s as i32);
    }
    write_residuals(pb, &residuals, best_order);
}

fn zigzag(v: i32) -> u32 {
    ((v.wrapping_shl(1)) ^ (v >> 31)) as u32
}

/// Signed bits needed to hold `v` (escape-width computation; >= 1).
fn signed_bits(v: i32) -> u32 {
    if v >= 0 {
        if v == 0 {
            1
        } else {
            32 - (v as u32).leading_zeros() + 1
        }
    } else {
        let a = (-v) as u32;
        let bit_len = 32 - a.leading_zeros();
        if a & (a - 1) == 0 {
            bit_len // exact power of two: -2^(b-1) is representable
        } else {
            bit_len + 1
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum PartitionCode {
    Rice(u32),
    Escape(u32),
}

/// Best (code, total bits incl. parameter field) for one Rice partition.
fn best_partition_code(residuals: &[i32]) -> (PartitionCode, u64) {
    let n = residuals.len() as u64;
    if residuals.is_empty() {
        return (PartitionCode::Rice(0), 4);
    }
    let mapped: Vec<u32> = residuals.iter().map(|&v| zigzag(v)).collect();
    let mut best = (PartitionCode::Rice(0), u64::MAX);
    for k in 0..=14u32 {
        let mut cost: u64 = 4;
        for &u in &mapped {
            cost += ((u >> k) as u64) + 1 + k as u64;
        }
        if cost < best.1 {
            best = (PartitionCode::Rice(k), cost);
        }
    }
    let width = residuals
        .iter()
        .map(|&v| signed_bits(v))
        .max()
        .unwrap_or(1)
        .max(1);
    if width <= 31 {
        let escape_cost = 4 + 5 + width as u64 * n;
        if escape_cost < best.1 {
            best = (PartitionCode::Escape(width), escape_cost);
        }
    }
    best
}

fn write_unary(pb: &mut PutBitContext, mut q: u32) {
    while q > 0 {
        let chunk = q.min(32);
        pb.put_bits(chunk as i32, 0);
        q -= chunk;
    }
    pb.put_bits(1, 1);
}

fn write_residuals(pb: &mut PutBitContext, residuals: &[i32], order: usize) {
    let blocksize = residuals.len();
    // Choose Rice partition order (method 0) minimising total coded bits.
    // Constraints mirror the decoder: blocksize must split evenly and the
    // first partition must hold more samples than the predictor order.
    let mut best: Option<(u64, usize, usize)> = None; // (bits, partition_order, samples/part)
    for p in 0..=8usize {
        let nparts = 1usize << p;
        if blocksize % nparts != 0 {
            continue;
        }
        let spp = blocksize / nparts;
        if spp <= order {
            continue;
        }
        let mut total: u64 = 2 + 4;
        for part in 0..nparts {
            let start = if part == 0 { order } else { part * spp };
            let end = (part + 1) * spp;
            total += best_partition_code(&residuals[start..end]).1;
        }
        if best.is_none_or(|(b, _, _)| total < b) {
            best = Some((total, p, spp));
        }
    }
    let (_, p, spp) = best.unwrap_or((0, 0, blocksize.max(1)));
    pb.put_bits(2, 0); // residual coding method 0
    pb.put_bits(4, p as u64);
    for part in 0..(1usize << p) {
        let start = if part == 0 { order } else { part * spp };
        let end = (part + 1) * spp;
        let slice = &residuals[start..end];
        match best_partition_code(slice).0 {
            PartitionCode::Rice(k) => {
                pb.put_bits(4, k as u64);
                let mask: u32 = if k == 0 { 0 } else { (1u32 << k) - 1 };
                for &v in slice {
                    let u = zigzag(v);
                    write_unary(pb, u >> k);
                    if k > 0 {
                        pb.put_bits(k as i32, (u & mask) as u64);
                    }
                }
            }
            PartitionCode::Escape(width) => {
                pb.put_bits(4, RICE_ESCAPE as u64);
                pb.put_bits(5, width as u64);
                for &v in slice {
                    put_signed(pb, width as i32, v);
                }
            }
        }
    }
}

fn extract_planar(frame: &AVFrame, channels: usize) -> Result<Vec<Vec<i16>>, i32> {
    let nsamples = frame.nb_samples.max(0) as usize;
    let mut out: Vec<Vec<i16>> = vec![vec![0i16; nsamples]; channels];
    if nsamples == 0 {
        return Ok(out);
    }
    let sample = |b: &[u8], off: usize| -> i16 {
        let lo = b.get(off).copied().unwrap_or(0);
        let hi = b.get(off + 1).copied().unwrap_or(0);
        i16::from_le_bytes([lo, hi])
    };
    let planar = match frame.format {
        x if x == AV_SAMPLE_FMT_S16P => true,
        x if x == AV_SAMPLE_FMT_S16 => false,
        -1 => {
            channels > 1 && frame.buf[1].is_some() && !frame.plane(1).is_empty()
        }
        _ => return Err(-22),
    };
    // Audio planes are single rows: planar samples are contiguous in each
    // plane (ignoring any trailing linesize padding), packed samples are
    // contiguous interleaved in plane 0.
    if planar {
        for c in 0..channels {
            let plane = frame.plane(c);
            for i in 0..nsamples {
                out[c][i] = sample(plane, i * 2);
            }
        }
    } else {
        let plane = frame.plane(0);
        for i in 0..nsamples {
            for c in 0..channels {
                out[c][i] = sample(plane, (i * channels + c) * 2);
            }
        }
    }
    Ok(out)
}

impl Encoder for FlacEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        match par.format {
            x if x == AV_SAMPLE_FMT_S16P || x == AV_SAMPLE_FMT_S16 || x == -1 => {}
            _ => return Err(-22),
        }
        let nb = par.ch_layout.nb_channels;
        let channels = match nb {
            1 | 2 => nb as usize,
            0 => 1,
            _ => return Err(-22),
        };
        let (sample_rate, sr_explicit) = if par.sample_rate > 0 {
            if par.sample_rate > 1_048_575 {
                return Err(-22);
            }
            (par.sample_rate, true)
        } else {
            (44100, false)
        };
        let mut stored = par.clone();
        stored.bits_per_raw_sample = 16;
        stored.bits_per_coded_sample = 16;
        stored.extradata = stream_header(channels, sample_rate, 0, self.block_size, self.block_size)[8..].to_vec();
        self.par = Some(stored);
        self.channels = channels;
        self.sample_rate = sample_rate;
        self.sr_explicit = sr_explicit;
        self.ensure_pending_channels();
        self.queue.clear();
        self.flushed = false;
        self.header_emitted = false;
        self.frame_index = 0;
        self.emitted_samples = 0;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        let Some(frame) = frame else {
            if self.flushed {
                return Ok(());
            }
            self.flushed = true;
            if !self.header_emitted {
                let total = self.pending.first().map_or(0, Vec::len);
                let mm = if total == 0 {
                    self.block_size
                } else {
                    total.min(self.block_size)
                };
                self.adapter_header(total as u64, mm, mm);
            }
            loop {
                let avail = self.pending.first().map_or(0, Vec::len);
                if avail == 0 {
                    break;
                }
                let n = avail.min(self.block_size);
                let chunk: Vec<Vec<i16>> =
                    self.pending.iter_mut().map(|p| p.drain(..n).collect()).collect();
                self.push_frame_packet(&chunk);
            }
            return Ok(());
        };
        if self.flushed {
            return Err(AVERROR_EOF);
        }
        // Adopt geometry from the first frame if parameters left it unspecified.
        if self.pending.iter().all(Vec::is_empty) && !self.header_emitted {
            if matches!(frame.channels, 1 | 2) {
                self.channels = frame.channels as usize;
                self.ensure_pending_channels();
            }
            if !self.sr_explicit && frame.sample_rate > 0 {
                self.sample_rate = frame.sample_rate;
            }
        }
        let fch = frame.channels;
        if !(1..=2).contains(&fch) || fch as usize != self.channels {
            // Frames with unspecified channel count (0) in a pre-opened
            // stream fall back to the configured channel count.
            if fch != 0 {
                return Err(-22);
            }
        }
        let planes = extract_planar(frame, self.channels)?;
        self.ensure_pending_channels();
        for (c, plane) in planes.iter().enumerate() {
            self.pending[c].extend_from_slice(plane);
        }
        while self.pending.first().map_or(0, Vec::len) >= self.block_size {
            if !self.header_emitted {
                self.adapter_header(0, self.block_size, self.block_size);
            }
            let chunk: Vec<Vec<i16>> = self
                .pending
                .iter_mut()
                .map(|p| p.drain(..self.block_size).collect())
                .collect();
            self.push_frame_packet(&chunk);
        }
        Ok(())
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
        AV_CODEC_ID_FLAC
    }

    fn name(&self) -> &'static str {
        "flac"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_check_values() {
        // CRC-8/ATM and CRC-16/ANSI ("123456789" check values, as in the
        // catalogue of parametrised CRC algorithms).
        assert_eq!(av_crc_with(AvCrcId::Crc8Atm, 0, b"123456789") & 0xFF, 0xF4);
        assert_eq!(crc16_flac(b"123456789"), 0xFEE8);
    }

    #[test]
    fn zigzag_and_signed_bits() {
        let pairs = [(0, 0u32), (1, 2), (-1, 1), (2, 4), (-2, 3)];
        for (v, u) in pairs {
            assert_eq!(zigzag(v), u);
        }
        assert_eq!(signed_bits(0), 1);
        assert_eq!(signed_bits(-1), 1);
        assert_eq!(signed_bits(1), 2);
        assert_eq!(signed_bits(127), 8);
        assert_eq!(signed_bits(128), 9);
        assert_eq!(signed_bits(-128), 8);
        assert_eq!(signed_bits(-129), 9);
    }

    #[test]
    fn header_layout() {
        let h = stream_header(2, 48000, 12345, 4096, 4096);
        assert_eq!(&h[0..4], b"fLaC");
        assert_eq!(h[4], 0x80);
        assert_eq!(&h[5..8], &[0, 0, 34]);
        assert_eq!(u16::from_be_bytes([h[8], h[9]]), 4096);
        let info = crate::flac::flac_parse_streaminfo(&h[8..]).unwrap();
        assert_eq!(info.sample_rate, 48000);
        assert_eq!(info.channels, 2);
        assert_eq!(info.bps, 16);
        assert_eq!(info.total_samples, 12345);
    }

    #[test]
    fn invalid_args_rejected() {
        let enc = FlacEncoder::new();
        assert!(enc.try_encode(&[0; 3], 2, 44100).is_err());
        assert!(enc.try_encode(&[0; 4], 3, 44100).is_err());
        assert!(enc.try_encode(&[0; 4], 1, 0).is_err());
    }

    #[test]
    fn fixed_residuals_match_scalar_predictor() {
        // residuals_for must equal the plain fixed-predictor formula for
        // every order (the DSP unrolled port is only a speed-up).
        let sig: Vec<i32> = (0..257)
            .map(|i| ((i as i32 * 7919) % 65536) - 32768)
            .collect();
        for order in 0..=4usize {
            let res = residuals_for(&sig, order);
            for i in order..sig.len() {
                let mut pred = 0i32;
                for (j, &c) in FIXED_COEFFS[order].iter().enumerate() {
                    pred = pred.wrapping_add(c.wrapping_mul(sig[i - 1 - j]));
                }
                assert_eq!(res[i], sig[i].wrapping_sub(pred), "order {order} i {i}");
            }
        }
    }
}
