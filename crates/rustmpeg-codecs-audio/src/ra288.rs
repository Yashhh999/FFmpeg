//! RealAudio 2.0 (28.8K) decoder - port of ra288.c + g728_template.c
//! (do_hybrid_window/convolve) + lpc_functions.h (compute_lpc_coefs) +
//! celp_filters.c (ff_celp_lp_synthesis_filterf) from release/9.1.
//!
//! Output is `AV_SAMPLE_FMT_FLT` (packed float, mono), 160 samples per
//! 38-byte packet, exactly like the C decoder.

use crate::ra288_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RA_288;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
    AV_SAMPLE_FMT_FLT,
};
use std::collections::VecDeque;

const MAX_BACKWARD_FILTER_ORDER: usize = 36;
const MAX_BACKWARD_FILTER_LEN: usize = 40;
const MAX_BACKWARD_FILTER_NONREC: usize = 35;

const RA288_BLOCK_SIZE: usize = 5;
const RA288_BLOCKS_PER_FRAME: usize = 32;
/// `avctx->block_align` required by `ra288_decode_init`.
pub const RA288_BLOCK_ALIGN: usize = 38;

/// `vector_fmul_c` (libavutil/float_dsp.c).
fn vector_fmul(dst: &mut [f32], src0: &[f32], src1: &[f32], len: usize) {
    for i in 0..len {
        dst[i] = src0[i] * src1[i];
    }
}

/// `ff_scalarproduct_float_c` (sequential float accumulation).
fn scalarproduct_float(v1: &[f32], v2: &[f32], len: usize) -> f32 {
    let mut p = 0.0f32;
    for i in 0..len {
        p += v1[i] * v2[i];
    }
    p
}

/// `convolve()` from g728_template.c: `tgt[n] = dot(src, src - n, len)` with
/// `src = work + base`. Accumulation order is k ascending (float).
fn convolve(tgt: &mut [f32], work: &[f32], base: usize, len: usize, order: usize) {
    let mut n = order as i32;
    while n >= 0 {
        let mut acc = 0.0f32;
        for k in 0..len {
            let a = work[base + k];
            let b = work[base + k - n as usize];
            acc += a * b;
        }
        tgt[n as usize] = acc;
        n -= 1;
    }
}

/// `do_hybrid_window()` (g728_template.c) for ra288's call shape
/// (`vector_fmul` is the C path, `out2` is the recursive autocorrelation).
fn do_hybrid_window(
    order: usize,
    n: usize,
    non_rec: usize,
    out: &mut [f32],
    hist: &[f32],
    out2: &mut [f32],
    window: &[f32],
) {
    let total = order + n + non_rec;
    let aligned = (total + 15) & !15;
    let mut work = vec![0.0f32; aligned];
    // C reads FFALIGN(...) elements from both tables; the tail beyond the
    // initialized table entries is zero in the padded C arrays (or unused),
    // so only the initialized prefix participates.
    let lim = aligned.min(window.len()).min(hist.len());
    vector_fmul(&mut work[..lim], &window[..lim], &hist[..lim], lim);

    let mut buffer1 = [0.0f32; MAX_BACKWARD_FILTER_ORDER + 1];
    let mut buffer2 = [0.0f32; MAX_BACKWARD_FILTER_ORDER + 1];
    convolve(&mut buffer1, &work, order, n, order);
    convolve(&mut buffer2, &work, order + n, non_rec, order);

    for i in 0..=order {
        // C: out2[i] * ATTEN + buffer1[i] with ATTEN a double literal, so the
        // expression is evaluated in double and rounded once on assignment.
        out2[i] = ((out2[i] as f64) * 0.5625 + buffer1[i] as f64) as f32;
        out[i] = out2[i] + buffer2[i];
    }

    // Multiply by the white noise correcting factor (WNCF).
    out[0] *= 257.0 / 256.0;
}

/// `compute_lpc_coefs()` (lpc_functions.h) for the ra288 call shape
/// `compute_lpc_coefs(temp, 0, order, lpc, 0, 1, 1, NULL)`: normalize=1,
/// fail=1, stride 0, no error pointer. Returns true on success (C: 0).
fn compute_lpc_coefs(autoc: &[f32], max_order: usize, lpc: &mut [f32]) -> bool {
    // C: normalize=1, i==0 -> `err = *autoc++` (pointer advanced by one).
    let auto_off = 1usize;
    let mut err = autoc[0];

    // C: `if (fail && (autoc[max_order - 1] == 0 || err <= 0)) return -1;`
    if autoc[auto_off + max_order - 1] == 0.0 || err <= 0.0 {
        return false;
    }

    // lpc_stride is 0 for ra288: lpc_last always aliases lpc.
    for i in 0..max_order {
        let mut r = -autoc[auto_off + i];

        for j in 0..i {
            r -= lpc[j] * autoc[auto_off + i - j - 1];
        }

        if err != 0.0 {
            r /= err;
        }
        err *= 1.0 - r * r;

        lpc[i] = r;

        for j in 0..(i + 1) >> 1 {
            let f = lpc[j];
            let b = lpc[i - 1 - j];
            lpc[j] = f + r * b;
            lpc[i - 1 - j] = b + r * f;
        }

        if err < 0.0 {
            return false;
        }
    }

    true
}

/// `backward_filter()` (ra288.c).
#[allow(clippy::too_many_arguments)]
fn backward_filter(
    hist: &mut [f32],
    rec: &mut [f32],
    window: &[f32],
    lpc: &mut [f32],
    tab: &[f32],
    order: usize,
    n: usize,
    non_rec: usize,
    move_size: usize,
) {
    let mut temp = [0.0f32; MAX_BACKWARD_FILTER_ORDER + 1];

    do_hybrid_window(order, n, non_rec, &mut temp[..=order], hist, rec, window);

    if compute_lpc_coefs(&temp[..=order], order, lpc) {
        // C: vector_fmul(lpc, lpc, tab, FFALIGN(order, 16)). Only the first
        // `order` entries are ever read afterwards (the C tail is an
        // out-of-bounds read of `tab` with no observable effect).
        for i in 0..order {
            lpc[i] *= tab[i];
        }
    }

    hist.copy_within(n..n + move_size, 0);
}

/// `ff_celp_lp_synthesis_filterf()` (celp_filters.c), the active unrolled
/// implementation. `hist` holds the whole history buffer and `start` is the
/// position of `out[0]`; `out[-i]` maps to `hist[start - i]`.
fn celp_lp_synthesis_filterf(
    hist: &mut [f32],
    start: usize,
    filter_coeffs: &[f32],
    input: &[f32],
    buffer_length: usize,
    filter_length: usize,
) {
    let a = filter_coeffs[0];
    let mut b = filter_coeffs[1];
    let mut c = filter_coeffs[2];
    b -= filter_coeffs[0] * filter_coeffs[0];
    c -= filter_coeffs[1] * filter_coeffs[0];
    c -= filter_coeffs[0] * b;

    let mut old_out0 = hist[start - 4];
    let mut old_out1 = hist[start - 3];
    let mut old_out2 = hist[start - 2];
    let mut old_out3 = hist[start - 1];

    let mut n = 0usize;
    while n + 4 <= buffer_length {
        let mut out0 = input[n];
        let mut out1 = input[n + 1];
        let mut out2 = input[n + 2];
        let mut out3 = input[n + 3];

        out0 -= filter_coeffs[2] * old_out1;
        out1 -= filter_coeffs[2] * old_out2;
        out2 -= filter_coeffs[2] * old_out3;

        out0 -= filter_coeffs[1] * old_out2;
        out1 -= filter_coeffs[1] * old_out3;

        out0 -= filter_coeffs[0] * old_out3;

        let mut val = filter_coeffs[3];

        out0 -= val * old_out0;
        out1 -= val * old_out1;
        out2 -= val * old_out2;
        out3 -= val * old_out3;

        // C indexes out[-i] on the current (advanced) output pointer.
        let base = start + n;
        let mut i = 5;
        while i < filter_length {
            old_out3 = hist[base - i];
            val = filter_coeffs[i - 1];

            out0 -= val * old_out3;
            out1 -= val * old_out0;
            out2 -= val * old_out1;
            out3 -= val * old_out2;

            old_out2 = hist[base - i - 1];

            val = filter_coeffs[i];

            out0 -= val * old_out2;
            out1 -= val * old_out3;
            out2 -= val * old_out0;
            out3 -= val * old_out1;

            std::mem::swap(&mut old_out0, &mut old_out2);
            old_out1 = old_out3;

            i += 2;
        }

        let tmp0 = out0;
        let tmp1 = out1;
        let tmp2 = out2;

        out3 -= a * tmp2;
        out2 -= a * tmp1;
        out1 -= a * tmp0;

        out3 -= b * tmp1;
        out2 -= b * tmp0;

        out3 -= c * tmp0;

        hist[base] = out0;
        hist[base + 1] = out1;
        hist[base + 2] = out2;
        hist[base + 3] = out3;

        old_out0 = out0;
        old_out1 = out1;
        old_out2 = out2;
        old_out3 = out3;

        n += 4;
    }

    // C: out -= n; in -= n; then the plain recursion for the tail.
    let mut nn = n;
    while nn < buffer_length {
        let mut v = input[nn];
        for i in 1..=filter_length {
            v -= filter_coeffs[i - 1] * hist[start + nn - i];
        }
        hist[start + nn] = v;
        nn += 1;
    }
}

/// `av_clipf` (libavutil/common.h): NaN passes through.
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `RA288Context`.
#[derive(Debug)]
pub struct Ra288Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    block_align: i32,
    sample_rate: i32,

    sp_lpc: [f32; MAX_BACKWARD_FILTER_ORDER],
    gain_lpc: [f32; 10],

    sp_hist: [f32; 111],
    sp_rec: [f32; 37],

    gain_hist: [f32; 38],
    gain_rec: [f32; 11],
}

impl Default for Ra288Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            block_align: 0,
            sample_rate: 8000,
            sp_lpc: [0.0; MAX_BACKWARD_FILTER_ORDER],
            gain_lpc: [0.0; 10],
            sp_hist: [0.0; 111],
            sp_rec: [0.0; 37],
            gain_hist: [0.0; 38],
            gain_rec: [0.0; 11],
        }
    }
}

impl Ra288Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `decode()` (ra288.c): one 5-sample block.
    fn decode_block(&mut self, gain: f32, cb_coef: usize) {
        let block = 70 + 36; // sp_hist + 70 + 36
        let gain_block = 28; // gain_hist + 28

        self.sp_hist.copy_within(75..75 + 36, 70);

        // Block 46 of G.728 spec.
        let mut sum = 32.0f32;
        for i in 0..10 {
            sum -= self.gain_hist[gain_block + 9 - i] * self.gain_lpc[i];
        }

        // Block 47 of the G.728 spec.
        sum = av_clipf(sum, 0.0, 60.0);

        // Block 48 of the G.728 spec.
        // exp(sum * 0.1151292546497) == pow(10.0, sum / 20)
        let sumsum = (sum as f64 * 0.1151292546497).exp()
            * gain as f64
            * (1.0 / ((1u32 << 23) as f64));

        let mut buffer = [0.0f32; 5];
        for i in 0..5 {
            buffer[i] = (RA288_CODETABLE[cb_coef][i] as f64 * sumsum) as f32;
        }

        let dot = scalarproduct_float(&buffer, &buffer, 5);
        let floor = 5.0 / ((1u32 << 24) as f64);
        let sum = if dot as f64 > floor { dot } else { floor as f32 };

        // Shift and store.
        self.gain_hist.copy_within(gain_block + 1..gain_block + 10, gain_block);
        self.gain_hist[gain_block + 9] =
            (10.0 * (sum as f64).log10() + (10.0 * (((1u32 << 24) as f64) / 5.0).log10() - 32.0))
                as f32;

        celp_lp_synthesis_filterf(
            &mut self.sp_hist,
            block,
            &self.sp_lpc,
            &buffer,
            RA288_BLOCK_SIZE,
            MAX_BACKWARD_FILTER_ORDER,
        );
    }

    /// `ra288_decode_frame()`: one packet -> 160 float samples.
    fn decode_frame(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let block_align = self.block_align.max(0) as usize;
        if data.len() < block_align {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = GetBitContext::init_get_bits(&data[..block_align]);

        let mut out = Vec::with_capacity(RA288_BLOCK_SIZE * RA288_BLOCKS_PER_FRAME);

        for i in 0..RA288_BLOCKS_PER_FRAME {
            // ra288.c defines BITSTREAM_READER_LE: get_bits is get_bits_le.
            let gain = RA288_AMPTABLE[gb.get_bits_le(3) as usize];
            let cb_coef = gb.get_bits_le(6 + (i & 1) as i32) as usize;

            self.decode_block(gain, cb_coef);

            out.extend_from_slice(&self.sp_hist[70 + 36..70 + 36 + RA288_BLOCK_SIZE]);

            if (i & 7) == 3 {
                backward_filter(
                    &mut self.sp_hist,
                    &mut self.sp_rec,
                    &RA288_SYN_WINDOW,
                    &mut self.sp_lpc,
                    &RA288_SYN_BW_TAB,
                    MAX_BACKWARD_FILTER_ORDER,
                    MAX_BACKWARD_FILTER_LEN,
                    MAX_BACKWARD_FILTER_NONREC,
                    70,
                );

                backward_filter(
                    &mut self.gain_hist,
                    &mut self.gain_rec,
                    &RA288_GAIN_WINDOW,
                    &mut self.gain_lpc,
                    &RA288_GAIN_BW_TAB,
                    10,
                    8,
                    20,
                    28,
                );
            }
        }

        let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLT;
        frame.nb_samples = out.len() as i32;
        frame.channels = 1;
        frame.channel_layout = 1; // AV_CH_LAYOUT_MONO
        frame.sample_rate = self.sample_rate;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        Ok(frame)
    }
}

impl Decoder for Ra288Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.block_align != RA288_BLOCK_ALIGN as i32 {
            return Err(AVERROR_PATCHWELCOME);
        }
        self.block_align = par.block_align;
        if par.sample_rate != 0 {
            self.sample_rate = par.sample_rate;
        }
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
                let frame = self.decode_frame(pkt.data())?;
                self.queue.push_back(frame);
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

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_RA_288
    }

    fn name(&self) -> &'static str {
        "real_288"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_align_check() {
        let mut d = Ra288Decoder::new();
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_RA_288);
        par.block_align = 0;
        assert_eq!(d.open(&par), Err(AVERROR_PATCHWELCOME));
        par.block_align = RA288_BLOCK_ALIGN as i32;
        assert!(d.open(&par).is_ok());
    }

    #[test]
    fn garbage_never_panics() {
        let mut d = Ra288Decoder::new();
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_RA_288);
        par.block_align = RA288_BLOCK_ALIGN as i32;
        d.open(&par).unwrap();
        // deterministic pseudo-random garbage, also short packets
        let mut x = 0x1234_5678u32;
        for len in [0usize, 1, 5, 37, 38, 39, 76] {
            let data: Vec<u8> = (0..len)
                .map(|_| {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    (x >> 24) as u8
                })
                .collect();
            let _ = d.send_packet(Some(&AVPacket::new(&data)));
            while d.receive_frame().is_ok() {}
        }
    }
}
