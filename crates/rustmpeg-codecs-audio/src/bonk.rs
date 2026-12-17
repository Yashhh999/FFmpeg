//! Bonk audio decoder - port of bonk.c (release/9.1).
//!
//! Output is `AV_SAMPLE_FMT_S16P` (planar signed 16-bit) at the rate carried
//! in the 17-byte extradata. The decoder is a bitstream-buffering packet
//! decoder: packets are accumulated until a whole frame's worth of bits is
//! available, and leftover bits carry into the next frame (frames are not
//! byte-aligned).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_BONK;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AV_SAMPLE_FMT_S16P,
};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `AV_INPUT_BUFFER_PADDING_SIZE`.
const INPUT_BUFFER_PADDING_SIZE: usize = 64;

const SAMPLE_SHIFT: u32 = 4;
const SAMPLE_FACTOR: i32 = 1 << SAMPLE_SHIFT;
const LATTICE_SHIFT: u32 = 10;

#[derive(Clone, Copy, Debug, Default)]
struct BitCount {
    bit: u8,
    count: u32,
}

#[inline]
fn shift_down(a: i32, b: u32) -> i32 {
    (a >> b) + i32::from(a < 0)
}

#[inline]
fn shift(a: i32, b: u32) -> i32 {
    (a.wrapping_add(1 << (b - 1))) >> b
}

/// `predictor_calc_error()`.
fn predictor_calc_error(k: &[i32], state: &mut [i32], order: usize, error: i32) -> i32 {
    let mut x = error.wrapping_sub(shift_down(
        k[order - 1].wrapping_mul(state[order - 1]),
        LATTICE_SHIFT,
    ));

    for i in (0..order - 1).rev() {
        let k_value = k[i];
        let state_value = state[i];

        x = x.wrapping_sub(shift_down(k_value.wrapping_mul(state_value), LATTICE_SHIFT));
        state[i + 1] = state_value.wrapping_add(shift_down(
            k_value.wrapping_mul(x),
            LATTICE_SHIFT,
        ));
    }

    // don't drift too far, to avoid overflows
    x = x.clamp(-(SAMPLE_FACTOR << 16), SAMPLE_FACTOR << 16);

    state[0] = x;

    x
}

/// `predictor_init_state()`.
fn predictor_init_state(k: &[i32], state: &mut [i32], order: usize) {
    for i in (0..order - 1).rev() {
        let mut x = state[i];

        let mut j = 0usize;
        let mut p = i + 1;
        while p < order {
            let tmp = x.wrapping_add(shift_down(k[j].wrapping_mul(state[p]), LATTICE_SHIFT));

            state[p] = state[p].wrapping_add(shift_down(k[j].wrapping_mul(x), LATTICE_SHIFT));
            x = tmp;
            j += 1;
            p += 1;
        }
    }
}

/// `read_uint_max()`.
fn read_uint_max(gb: &mut GetBitContext, max: u32) -> u32 {
    let mut value = 0u32;

    if max == 0 {
        return 0;
    }

    debug_assert!(max >> 31 == 0);

    let mut i = 1u32;
    while i <= max.wrapping_sub(value) {
        if gb.get_bits_le(1) != 0 {
            value = value.wrapping_add(i);
        }
        i += i;
    }

    value
}

/// `intlist_read()`. On success returns 0 (the decoded list is in `buf`).
fn intlist_read(
    gb: &mut GetBitContext,
    bits: &mut [BitCount],
    buf: &mut [i32],
    entries: usize,
    base_2_part: bool,
) -> Result<(), ()> {
    let mut low_bits = 0i32;
    let mut x = 0usize;
    let mut n_zeros = 0i32;
    let mut step: i32 = 256;
    let mut dominant = 0u8;
    let mut pos = 0usize;
    let mut level = 0i32;
    let mut passes = 1i32;

    buf[..entries].fill(0);
    if base_2_part {
        low_bits = gb.get_bits_le(4) as i32;

        if low_bits != 0 {
            for v in buf[..entries].iter_mut() {
                *v = gb.get_bits_le(low_bits) as i32;
            }
        }
    }

    while n_zeros < entries as i32 {
        let steplet = step >> 8;

        if gb.bits_left() <= 0 {
            return Err(());
        }

        if gb.get_bits_le(1) == 0 {
            debug_assert!(steplet >= 0);

            if steplet > 0 {
                bits[x].bit = dominant;
                bits[x].count = steplet as u32;
                x += 1;
            }

            if dominant == 0 {
                n_zeros += steplet;
            }

            if i64::from(step) > i64::from(i32::MAX) * 8 / 9 + 1 {
                return Err(());
            }
            step += step / 8;
        } else if steplet > 0 {
            let actual_run = read_uint_max(gb, (steplet - 1) as u32) as i32;

            debug_assert!(actual_run >= 0);

            if actual_run > 0 {
                bits[x].bit = dominant;
                bits[x].count = actual_run as u32;
                x += 1;
            }

            bits[x].bit = u8::from(dominant == 0);
            bits[x].count = 1;
            x += 1;

            if dominant == 0 {
                n_zeros += actual_run;
            } else {
                n_zeros += 1;
            }

            step -= step / 8;
        }

        if step < 256 {
            step = 65536 / step;
            dominant = u8::from(dominant == 0);
        }
    }

    let max_x = x;
    x = 0;
    n_zeros = 0;
    let mut i = 0usize;
    while n_zeros < entries as i32 {
        if x >= max_x || x >= bits.len() {
            return Err(());
        }

        if pos >= entries {
            pos = 0;
            level = level.wrapping_add(passes.wrapping_shl(low_bits as u32));
            passes = 1;
            if bits[x].bit != 0 && bits[x].count > (entries as i32 - n_zeros) as u32 {
                passes = (bits[x].count / (entries as i32 - n_zeros) as u32) as i32;
            }
        }

        if level > 1 << 16 {
            return Err(());
        }

        if buf[pos] >= level {
            if bits[x].bit != 0 {
                buf[pos] = buf[pos].wrapping_add(passes.wrapping_shl(low_bits as u32));
            } else {
                n_zeros += 1;
            }

            // C: av_assert1(bits[x].count >= passes); count is unsigned and
            // wraps in release builds.
            bits[x].count = bits[x].count.wrapping_sub(passes as u32);
            if bits[x].count == 0 {
                x += 1;
            }
        }

        pos += 1;
        i += 1;
        let _ = i;
    }

    for v in buf[..entries].iter_mut() {
        if *v != 0 && gb.get_bits_le(1) != 0 {
            *v = -*v;
        }
    }

    Ok(())
}

/// `BonkContext`.
#[derive(Debug)]
pub struct BonkDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    skip: i32,

    bitstream: Vec<u8>,
    max_framesize: i64,
    bitstream_size: i32,
    bitstream_index: i32,

    nb_samples: u64,
    lossless: bool,
    mid_side: bool,
    n_taps: usize,
    down_sampling: usize,
    samples_per_packet: usize,
    channels: usize,
    sample_rate: i32,
    channel_mask: u64,

    state: [[i32; 2048]; 2],
    k: [i32; 2048],
    samples: [Vec<i32>; 2],
    input_samples: Vec<i32>,
    quant: [u8; 2048],
    bits: Vec<BitCount>,
}

impl Default for BonkDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            skip: 0,
            bitstream: Vec::new(),
            max_framesize: 0,
            bitstream_size: 0,
            bitstream_index: 0,
            nb_samples: 0,
            lossless: false,
            mid_side: false,
            n_taps: 0,
            down_sampling: 0,
            samples_per_packet: 0,
            channels: 0,
            sample_rate: 0,
            channel_mask: 0,
            state: [[0; 2048]; 2],
            k: [0; 2048],
            samples: [Vec::new(), Vec::new()],
            input_samples: Vec::new(),
            quant: [0; 2048],
            bits: Vec::new(),
        }
    }
}

fn rl32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn rl16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

impl BonkDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `bonk_init()`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let extra = &par.extradata;
        if extra.len() < 17 {
            return Err(AVERROR_EINVAL);
        }

        if extra[0] != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let channels = par.ch_layout.nb_channels;
        if !(1..=2).contains(&channels) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.channels = channels as usize;
        self.sample_rate = par.sample_rate;
        self.channel_mask = par.ch_layout.mask;

        self.nb_samples = u64::from(rl32(&extra[1..5]) / channels as u32);
        if self.nb_samples == 0 {
            self.nb_samples = u64::MAX;
        }
        self.lossless = extra[10] != 0;
        self.mid_side = extra[11] != 0;
        self.n_taps = rl16(&extra[12..14]) as usize;
        if self.n_taps == 0 || self.n_taps > 2048 {
            return Err(AVERROR_EINVAL);
        }

        self.down_sampling = extra[14] as usize;
        if self.down_sampling == 0 {
            return Err(AVERROR_EINVAL);
        }

        self.samples_per_packet = rl16(&extra[15..17]) as usize;
        if self.samples_per_packet == 0 {
            return Err(AVERROR_EINVAL);
        }

        if self.down_sampling * self.samples_per_packet < self.n_taps {
            return Err(AVERROR_INVALIDDATA);
        }

        self.max_framesize =
            (self.samples_per_packet * self.channels * self.down_sampling) as i64 * 16;
        if self.max_framesize > (i64::from(i32::MAX) - INPUT_BUFFER_PADDING_SIZE as i64) / 8 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.bitstream = vec![0u8; self.max_framesize as usize + INPUT_BUFFER_PADDING_SIZE];
        self.input_samples = vec![0i32; self.samples_per_packet];
        self.samples = [
            vec![0i32; self.samples_per_packet * self.down_sampling],
            vec![0i32; self.samples_per_packet * self.down_sampling],
        ];
        self.bits = vec![BitCount::default(); self.max_framesize as usize * 8];

        for (i, q) in self.quant.iter_mut().take(512).enumerate() {
            *q = ((i + 1) as f64).sqrt() as u8;
        }

        self.opened = true;
        Ok(())
    }

    /// One `bonk_decode()` iteration over the buffered bitstream.
    /// Returns `(frame, bits_consumed)` or an error code. Like C's `fail:`
    /// label, any error resets the bitstream buffer.
    fn decode_buffered(&mut self, buf_size: i32) -> Result<(AVFrame, i32), i32> {
        let ret = self.decode_buffered_inner(buf_size);
        if ret.is_err() {
            self.bitstream_size = 0;
            self.bitstream_index = 0;
        }
        ret
    }

    fn decode_buffered_inner(&mut self, buf_size: i32) -> Result<(AVFrame, i32), i32> {
        let start = self.bitstream_index as usize;
        let data: Vec<u8> = self.bitstream[start..start + buf_size as usize].to_vec();
        let mut gb = GetBitContext::init_get_bits(&data);

        gb.skip_bits(self.skip);

        intlist_read(&mut gb, &mut self.bits, &mut self.k, self.n_taps, false)
            .map_err(|()| AVERROR_INVALIDDATA)?;

        for i in 0..self.n_taps {
            self.k[i] = self.k[i].wrapping_mul(i32::from(self.quant[i]));
        }
        let quant = if self.lossless {
            1
        } else {
            gb.get_bits_le(16) as i32 * SAMPLE_FACTOR
        };

        let nb_samples = (self.samples_per_packet * self.down_sampling) as u64;
        let nb_samples = nb_samples.min(self.nb_samples) as i32;

        for ch in 0..self.channels {
            let samples_per_packet = self.samples_per_packet;
            let down_sampling = self.down_sampling;
            let offset = samples_per_packet * down_sampling - 1;
            let state = &mut self.state[ch];
            let sample = &mut self.samples[ch];

            predictor_init_state(&self.k, state, self.n_taps);

            intlist_read(
                &mut gb,
                &mut self.bits,
                &mut self.input_samples,
                samples_per_packet,
                true,
            )
            .map_err(|()| AVERROR_INVALIDDATA)?;

            let mut idx = 0usize;
            for i in 0..samples_per_packet {
                for _ in 0..down_sampling - 1 {
                    sample[idx] = predictor_calc_error(&self.k, state, self.n_taps, 0);
                    idx += 1;
                }

                let err = (self.input_samples[i] as u32).wrapping_mul(quant as u32) as i32;
                sample[idx] = predictor_calc_error(&self.k, state, self.n_taps, err);
                idx += 1;
            }

            for i in 0..self.n_taps {
                state[i] = sample[offset - i];
            }
        }

        if self.mid_side && self.channels == 2 {
            for i in 0..nb_samples as usize {
                self.samples[1][i] = self.samples[1][i].wrapping_add(shift(self.samples[0][i], 1));
                self.samples[0][i] = self.samples[0][i].wrapping_sub(self.samples[1][i]);
            }
        }

        if !self.lossless {
            for ch in 0..self.channels {
                for v in self.samples[ch].iter_mut().take(nb_samples as usize) {
                    *v = shift(*v, 4);
                }
            }
        }

        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_S16P;
        frame.nb_samples = nb_samples;
        frame.channels = self.channels as i32;
        frame.channel_layout = self.channel_mask;
        frame.sample_rate = self.sample_rate;
        for ch in 0..self.channels {
            let bytes: Vec<u8> = self.samples[ch][..nb_samples as usize]
                .iter()
                .flat_map(|&v| (v.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16).to_le_bytes())
                .collect();
            frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
            frame.linesize[ch] = bytes.len() as i32;
        }

        self.nb_samples = self.nb_samples.wrapping_sub(nb_samples as u64);

        self.skip = gb.get_bits_count() - 8 * (gb.get_bits_count() / 8);
        let n = gb.get_bits_count() / 8;

        if n > buf_size {
            return Err(AVERROR_INVALIDDATA);
        }

        Ok((frame, n))
    }

    /// Feed one packet (or the flush packet) exactly like `bonk_decode()`.
    /// Returns the number of bytes of `data` consumed by this iteration
    /// (C's return value).
    fn feed_once(&mut self, data: &[u8]) -> Result<i32, i32> {
        let pkt_size = data.len() as i32;

        if (data.is_empty() && self.bitstream_size == 0) || self.nb_samples == 0 {
            return Ok(pkt_size);
        }

        let mut buf_size = pkt_size.min((self.max_framesize - i64::from(self.bitstream_size)) as i32);
        let input_buf_size = buf_size;
        if i64::from(self.bitstream_index)
            + i64::from(self.bitstream_size)
            + i64::from(buf_size)
            + INPUT_BUFFER_PADDING_SIZE as i64
            > self.max_framesize
        {
            let idx = self.bitstream_index as usize;
            let size = self.bitstream_size as usize;
            self.bitstream.copy_within(idx..idx + size, 0);
            self.bitstream_index = 0;
        }
        if !data.is_empty() {
            let dst = (self.bitstream_index + self.bitstream_size) as usize;
            self.bitstream[dst..dst + buf_size as usize].copy_from_slice(&data[..buf_size as usize]);
        }
        buf_size += self.bitstream_size;
        self.bitstream_size = buf_size;
        if buf_size < self.max_framesize as i32 && !data.is_empty() {
            return Ok(input_buf_size);
        }

        match self.decode_buffered(buf_size) {
            Ok((frame, n)) => {
                self.queue.push_back(frame);
                if self.bitstream_size != 0 {
                    self.bitstream_index += n;
                    self.bitstream_size -= n;
                    Ok(input_buf_size)
                } else {
                    Ok(n)
                }
            }
            Err(e) => Err(e),
        }
    }

    /// Drive `feed_once()` over a whole packet like the generic decode
    /// wrapper does with the returned byte count.
    fn feed(&mut self, data: &[u8]) -> Result<(), i32> {
        let mut off = 0usize;
        while off < data.len() {
            let consumed = self.feed_once(&data[off..])?;
            if consumed <= 0 {
                break;
            }
            off += consumed as usize;
        }
        Ok(())
    }
}

impl Decoder for BonkDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init(par)
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        match packet {
            None => {
                self.flushed = true;
                // C can still decode a buffered frame from leftover bits on
                // flush; drain while frames are produced.
                while self.bitstream_size > 0 && self.nb_samples != 0 {
                    let buf_size = self.bitstream_size;
                    match self.decode_buffered(buf_size) {
                        Ok((frame, n)) => {
                            self.queue.push_back(frame);
                            self.bitstream_index += n;
                            self.bitstream_size -= n;
                            if n == 0 {
                                self.bitstream_size = 0;
                                self.bitstream_index = 0;
                            }
                        }
                        Err(_) => break,
                    }
                }
                Ok(())
            }
            Some(pkt) => self.feed(pkt.data()),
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
        self.bitstream_size = 0;
        self.bitstream_index = 0;
        self.skip = 0;
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_BONK
    }

    fn name(&self) -> &'static str {
        "bonk"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_extradata() {
        let mut d = BonkDecoder::new();
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_BONK);
        assert_eq!(d.open(&par), Err(AVERROR_EINVAL));
        par.extradata = vec![0u8; 17];
        par.ch_layout.nb_channels = 1;
        par.ch_layout.mask = 1;
        assert_eq!(d.open(&par), Err(AVERROR_EINVAL)); // n_taps == 0
        par.extradata[12] = 1;
        par.extradata[14] = 1;
        par.extradata[15] = 2;
        assert!(d.open(&par).is_ok());
    }

    #[test]
    fn garbage_never_panics() {
        let mut d = BonkDecoder::new();
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_BONK);
        par.ch_layout.nb_channels = 1;
        par.ch_layout.mask = 1;
        par.extradata = vec![0u8; 17];
        par.extradata[12] = 2; // n_taps
        par.extradata[14] = 1; // down_sampling
        par.extradata[15] = 2; // samples_per_packet
        d.open(&par).unwrap();
        let mut x = 0xdead_beefu32;
        for len in [0usize, 1, 3, 31, 64, 65, 129, 1000] {
            let data: Vec<u8> = (0..len)
                .map(|_| {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    (x >> 24) as u8
                })
                .collect();
            let _ = d.send_packet(Some(&AVPacket::new(&data)));
            while d.receive_frame().is_ok() {}
        }
        let _ = d.send_packet(None);
        while d.receive_frame().is_ok() {}
    }
}
