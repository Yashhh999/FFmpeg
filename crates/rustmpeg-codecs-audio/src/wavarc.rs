//! WavArc audio decoder - literal port of `libavcodec/wavarc.c`.
//!
//! WavArc is a family of 8/16-bit lossless-ish audio codecs (tags `0CPY`,
//! `1DIF`, `2SLP`/`3NLP`/`4ALP`, `5ELP`) feeding a byte-oriented bitstream
//! reader. Everything is integer arithmetic; the port keeps C's signed
//! overflow behaviour by doing the mixed signed/unsigned expressions in
//! `u32` and wrapping, exactly like the generated code on two's complement.
//!
//! The decoder is packet-oriented: the C decoder buffers up to
//! `max_framesize = nb_samples * 16` bytes of a packet stream and decodes one
//! frame per call, keeping the leftover bytes. [`WavArcDecoder::send_packet`]
//! reproduces that loop so output frames are identical regardless of packet
//! chunking.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::manual_range_contains,
    clippy::match_same_arms,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref
)]

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_WAVARC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AVBuffer, AVChannelLayout, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA,
    AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_U8P,
};
use std::collections::VecDeque;

const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `MKTAG(a,b,c,d)`.
const fn mktag(tag: &[u8; 4]) -> u32 {
    (tag[0] as u32) | ((tag[1] as u32) << 8) | ((tag[2] as u32) << 16) | ((tag[3] as u32) << 24)
}

const TAG_0CPY: u32 = mktag(b"0CPY");
const TAG_1DIF: u32 = mktag(b"1DIF");
const TAG_2SLP: u32 = mktag(b"2SLP");
const TAG_3NLP: u32 = mktag(b"3NLP");
const TAG_4ALP: u32 = mktag(b"4ALP");
const TAG_5ELP: u32 = mktag(b"5ELP");

/// `get_unary` (unary.h): count bits until `stop`, at most `len`.
fn get_unary(gb: &mut GetBitContext, stop: u32, len: i32) -> u32 {
    let mut i = 0u32;
    while (i as i32) < len && gb.get_bits1() != stop {
        i += 1;
    }
    i
}

/// `get_urice`.
fn get_urice(gb: &mut GetBitContext, k: i32) -> u32 {
    let x = get_unary(gb, 1, gb.bits_left());
    let y = gb.get_bits_long(k);
    (x << k) | y
}

/// `get_srice`.
fn get_srice(gb: &mut GetBitContext, k: i32) -> i32 {
    let z = get_urice(gb, k);
    if z & 1 != 0 {
        !(z >> 1) as i32
    } else {
        (z >> 1) as i32
    }
}

/// `sign_extend` (mathops.h).
fn sign_extend(v: i32, bits: u32) -> i32 {
    (v << (32 - bits)) >> (32 - bits)
}

/// `av_bswap16`.
fn bswap16(v: u32) -> u32 {
    u32::from((v as u16).swap_bytes())
}

/// WavArc decoder (`ff_wavarc_decoder`).
pub struct WavArcDecoder {
    // Set at open() from AVCodecParameters.
    channels: usize,
    sample_rate: i32,
    sample_fmt: i32,
    codec_tag: u32,

    shift: i32,
    nb_samples: i32,
    offset: i32,
    align: i32,

    eof: bool,
    skip: i32,
    bitstream: Vec<u8>,
    max_framesize: i32,
    bitstream_size: i32,
    bitstream_index: i32,

    pred: [[i32; 70]; 2],
    filter: [[i32; 70]; 2],
    samples: [[i32; 640]; 2],
    model: [u8; 256],
    freqs: [u16; 257],
    ac_value: u16,
    ac_low: u16,
    ac_high: u16,
    range_high: u16,
    range_low: u16,
    freq_range: u16,
    ac_pred: [i32; 70],
    ac_out: [i32; 570],

    queue: VecDeque<AVFrame>,
    opened: bool,
    flushed: bool,
}

impl Default for WavArcDecoder {
    fn default() -> Self {
        Self {
            channels: 0,
            sample_rate: 0,
            sample_fmt: -1,
            codec_tag: 0,
            shift: 0,
            nb_samples: 0,
            offset: 0,
            align: 0,
            eof: false,
            skip: 0,
            bitstream: Vec::new(),
            max_framesize: 0,
            bitstream_size: 0,
            bitstream_index: 0,
            pred: [[0; 70]; 2],
            filter: [[0; 70]; 2],
            samples: [[0; 640]; 2],
            model: [0; 256],
            freqs: [0; 257],
            ac_value: 0,
            ac_low: 0,
            ac_high: 0,
            range_high: 0,
            range_low: 0,
            freq_range: 0,
            ac_pred: [0; 70],
            ac_out: [0; 570],
            queue: VecDeque::new(),
            opened: false,
            flushed: false,
        }
    }
}

fn rl16(p: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([p[off], p[off + 1]])
}

fn rl32(p: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([p[off], p[off + 1], p[off + 2], p[off + 3]])
}

impl WavArcDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `wavarc_init`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let extradata = &par.extradata;
        if extradata.len() < 52 {
            return Err(AVERROR_INVALIDDATA);
        }
        if rl32(extradata, 16) != mktag(b"RIFF") {
            return Err(AVERROR_INVALIDDATA);
        }
        if rl32(extradata, 24) != mktag(b"WAVE") {
            return Err(AVERROR_INVALIDDATA);
        }
        if rl32(extradata, 28) != mktag(b"fmt ") {
            return Err(AVERROR_INVALIDDATA);
        }
        if rl16(extradata, 38) != 1 && rl16(extradata, 38) != 2 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.channels = rl16(extradata, 38) as usize;
        self.sample_rate = rl32(extradata, 40) as i32;
        self.codec_tag = par.codec_tag;

        self.align = self.channels as i32;

        match rl16(extradata, 50) {
            8 => self.sample_fmt = AV_SAMPLE_FMT_U8P,
            16 => {
                self.align *= 2;
                self.sample_fmt = AV_SAMPLE_FMT_S16P;
            }
            _ => {}
        }

        self.shift = 0;
        match par.codec_tag {
            TAG_0CPY => {
                self.nb_samples = 640;
                self.offset = 0;
            }
            TAG_1DIF => {
                self.nb_samples = 256;
                self.offset = 4;
            }
            TAG_2SLP | TAG_3NLP | TAG_4ALP => {
                self.nb_samples = 570;
                self.offset = 70;
            }
            TAG_5ELP => {
                self.nb_samples = 570;
                self.offset = 70;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }

        self.max_framesize = self.nb_samples * 16;
        self.bitstream = vec![0u8; self.max_framesize as usize + AV_INPUT_BUFFER_PADDING_SIZE];
        self.bitstream_size = 0;
        self.bitstream_index = 0;
        self.eof = false;
        self.skip = 0;

        Ok(())
    }

    /// `do_stereo`.
    fn do_stereo(&mut self, ch: usize, correlated: bool, len: usize) {
        let nb_samples = self.nb_samples as usize;
        let shift = self.shift;

        if ch == 0 {
            if correlated {
                for n in 0..len {
                    self.samples[0][n] = self.samples[0][nb_samples + n] >> shift;
                    self.samples[1][n] = self.pred[1][n] >> shift;
                }
            } else {
                for n in 0..len {
                    self.samples[0][n] = self.samples[0][nb_samples + n] >> shift;
                    self.samples[1][n] = self.pred[0][n] >> shift;
                }
            }
        } else {
            if correlated {
                for n in 0..nb_samples {
                    self.samples[1][n + len] = (self.samples[1][n + len] as u32)
                        .wrapping_add(self.samples[0][n + len] as u32)
                        as i32;
                }
            }
            for n in 0..len {
                self.pred[0][n] = self.samples[1][nb_samples + n];
                self.pred[1][n] = (self.pred[0][n] as u32)
                    .wrapping_sub(self.samples[0][nb_samples + n] as u32)
                    as i32;
            }
        }
    }

    /// `decode_0cpy`.
    fn decode_0cpy(&mut self, gb: &mut GetBitContext) -> i32 {
        let bits = self.align * 8;
        self.nb_samples = 640.min(gb.bits_left() / bits);

        match self.sample_fmt {
            AV_SAMPLE_FMT_U8P => {
                for n in 0..self.nb_samples.max(0) as usize {
                    for ch in 0..self.channels {
                        self.samples[ch][n] = gb.get_bits(8) as i32 - 0x80;
                    }
                }
            }
            AV_SAMPLE_FMT_S16P => {
                for n in 0..self.nb_samples.max(0) as usize {
                    for ch in 0..self.channels {
                        self.samples[ch][n] = sign_extend(bswap16(gb.get_bits(16)) as i32, 16);
                    }
                }
            }
            _ => {}
        }
        0
    }

    /// `decode_1dif`.
    fn decode_1dif(&mut self, gb: &mut GetBitContext) -> i32 {
        let mut ch = 0usize;
        let mut finished = false;
        let mut correlated = false;

        while !finished {
            if gb.bits_left() <= 0 {
                return AVERROR_INVALIDDATA;
            }

            let block_type = get_urice(gb, 1) as i32;
            let mut k = 0i32;
            if block_type < 4 && block_type >= 0 {
                let k0 = 1 + i32::from(self.sample_fmt == AV_SAMPLE_FMT_S16P);
                k = (get_urice(gb, k0) as i32).wrapping_add(1);
                if !(1..32).contains(&k) {
                    return AVERROR_INVALIDDATA;
                }
            }

            match block_type {
                8 => {
                    self.eof = true;
                    return AVERROR_EOF;
                }
                7 => {
                    self.nb_samples = gb.get_bits(8) as i32;
                    continue;
                }
                6 => {
                    self.shift = get_urice(gb, 2) as i32;
                    if self.shift as u32 > 31 {
                        self.shift = 0;
                        return AVERROR_INVALIDDATA;
                    }
                    continue;
                }
                5 => {
                    let fill = if self.sample_fmt == AV_SAMPLE_FMT_U8P {
                        gb.get_bits(8) as u8 as i8 as i32 - 0x80
                    } else {
                        gb.get_bits(16) as u16 as i16 as i32 - 0x8000
                    };
                    for n in 0..self.nb_samples.max(0) as usize {
                        self.samples[ch][n + 4] = fill;
                    }
                    finished = true;
                }
                4 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        self.samples[ch][n + 4] = 0;
                    }
                    finished = true;
                }
                3 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        let s = self.samples[ch];
                        let pred = (s[n + 3] as u32)
                            .wrapping_sub(s[n + 2] as u32)
                            .wrapping_mul(3)
                            .wrapping_add(s[n + 1] as u32);
                        self.samples[ch][n + 4] =
                            (get_srice(gb, k) as u32).wrapping_add(pred) as i32;
                    }
                    finished = true;
                }
                2 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        let s = self.samples[ch];
                        let pred = (s[n + 3] as u32)
                            .wrapping_mul(2)
                            .wrapping_sub(s[n + 2] as u32);
                        self.samples[ch][n + 4] =
                            (get_srice(gb, k) as u32).wrapping_add(pred) as i32;
                    }
                    finished = true;
                }
                1 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        let prev = self.samples[ch][n + 3];
                        self.samples[ch][n + 4] =
                            (get_srice(gb, k) as u32).wrapping_add(prev as u32) as i32;
                    }
                    finished = true;
                }
                0 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        self.samples[ch][n + 4] = get_srice(gb, k);
                    }
                    finished = true;
                }
                _ => return AVERROR_INVALIDDATA,
            }

            if finished && self.channels == 2 {
                if ch == 0 {
                    correlated = gb.get_bits1() != 0;
                }
                finished = ch != 0;
                self.do_stereo(ch, correlated, 4);
                ch = 1;
            }
        }

        if self.channels == 1 {
            for n in 0..4 {
                self.samples[0][n] = self.samples[0][self.nb_samples as usize + n];
            }
        }

        0
    }

    /// `decode_2slp`.
    fn decode_2slp(&mut self, gb: &mut GetBitContext) -> i32 {
        let mut ch = 0usize;
        let mut finished = false;
        let mut correlated = false;

        while !finished {
            if gb.bits_left() <= 0 {
                return AVERROR_INVALIDDATA;
            }

            let block_type = get_urice(gb, 1) as i32;
            let mut k = 0i32;
            if block_type < 5 && block_type >= 0 {
                let k0 = 1 + i32::from(self.sample_fmt == AV_SAMPLE_FMT_S16P);
                k = (get_urice(gb, k0) as i32).wrapping_add(1);
                if !(1..32).contains(&k) {
                    return AVERROR_INVALIDDATA;
                }
            }

            match block_type {
                9 => {
                    self.eof = true;
                    return AVERROR_EOF;
                }
                8 => {
                    let v = get_urice(gb, 8);
                    self.nb_samples = v as i32;
                    if v > 570 {
                        self.nb_samples = 570;
                        return AVERROR_INVALIDDATA;
                    }
                    continue;
                }
                7 => {
                    self.shift = get_urice(gb, 2) as i32;
                    if self.shift as u32 > 31 {
                        self.shift = 0;
                        return AVERROR_INVALIDDATA;
                    }
                    continue;
                }
                6 => {
                    let fill = if self.sample_fmt == AV_SAMPLE_FMT_U8P {
                        gb.get_bits(8) as u8 as i8 as i32 - 0x80
                    } else {
                        gb.get_bits(16) as u16 as i16 as i32 - 0x8000
                    };
                    for n in 0..self.nb_samples.max(0) as usize {
                        self.samples[ch][n + 70] = fill;
                    }
                    finished = true;
                }
                5 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        self.samples[ch][n + 70] = 0;
                    }
                    finished = true;
                }
                4 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        let s = self.samples[ch];
                        let pred = (s[n + 69] as u32)
                            .wrapping_sub(s[n + 68] as u32)
                            .wrapping_mul(3)
                            .wrapping_add(s[n + 67] as u32);
                        self.samples[ch][n + 70] =
                            (get_srice(gb, k) as u32).wrapping_add(pred) as i32;
                    }
                    finished = true;
                }
                3 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        let s = self.samples[ch];
                        let pred = (s[n + 69] as u32)
                            .wrapping_mul(2)
                            .wrapping_sub(s[n + 68] as u32);
                        self.samples[ch][n + 70] =
                            (get_srice(gb, k) as u32).wrapping_add(pred) as i32;
                    }
                    finished = true;
                }
                2 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        self.samples[ch][n + 70] = get_srice(gb, k);
                    }
                    finished = true;
                }
                1 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        let prev = self.samples[ch][n + 69];
                        self.samples[ch][n + 70] =
                            (get_srice(gb, k) as u32).wrapping_add(prev as u32) as i32;
                    }
                    finished = true;
                }
                0 => {
                    let order = get_urice(gb, 2) as usize;
                    if order > self.filter[ch].len() {
                        return AVERROR_INVALIDDATA;
                    }
                    for o in 0..order {
                        self.filter[ch][o] = get_srice(gb, 2);
                    }
                    for n in 0..self.nb_samples.max(0) as usize {
                        let mut sum = 15u32;
                        for o in 0..order {
                            sum = sum.wrapping_add(
                                (self.filter[ch][o] as u32)
                                    .wrapping_mul(self.samples[ch][n + 70 - o - 1] as u32),
                            );
                        }
                        self.samples[ch][n + 70] = (get_srice(gb, k) as u32)
                            .wrapping_add(((sum as i32) >> 4) as u32)
                            as i32;
                    }
                    finished = true;
                }
                _ => return AVERROR_INVALIDDATA,
            }

            if finished && self.channels == 2 {
                if ch == 0 {
                    correlated = gb.get_bits1() != 0;
                }
                finished = ch != 0;
                self.do_stereo(ch, correlated, 70);
                ch = 1;
            }
        }

        if self.channels == 1 {
            for n in 0..70 {
                self.samples[0][n] = self.samples[0][self.nb_samples as usize + n];
            }
        }

        0
    }

    /// `ac_init`.
    fn ac_init(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        self.ac_low = 0;
        self.ac_high = 0xffff;
        self.ac_value = gb.get_bits(16) as u16;

        self.freq_range = self.freqs[256];
        if self.freq_range == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    /// `ac_get_prob`.
    fn ac_get_prob(&self) -> u16 {
        let num = (self.freq_range as u32).wrapping_sub(1).wrapping_add(
            (self.ac_value as u32)
                .wrapping_sub(self.ac_low as u32)
                .wrapping_mul(self.freq_range as u32),
        );
        let den = (self.ac_high as u32)
            .wrapping_sub(self.ac_low as u32)
            .wrapping_add(1);
        (num / den) as u16
    }

    /// `ac_map_symbol`.
    fn ac_map_symbol(&mut self, prob: u16) -> u8 {
        let mut idx = 255usize;
        while prob < self.freqs[idx] {
            idx -= 1;
        }
        self.range_high = self.freqs[idx + 1];
        self.range_low = self.freqs[idx];
        idx as u8
    }

    /// `ac_normalize`.
    fn ac_normalize(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        if self.ac_high < self.ac_low {
            return Err(AVERROR_INVALIDDATA);
        }
        let range = (self.ac_high as u32)
            .wrapping_sub(self.ac_low as u32)
            .wrapping_add(1);
        self.ac_high = ((range.wrapping_mul(self.range_high as u32) / self.freq_range as u32)
            .wrapping_add(self.ac_low as u32)
            .wrapping_sub(1)) as u16;
        self.ac_low = (self.ac_low as u32)
            .wrapping_add(range.wrapping_mul(self.range_low as u32) / self.freq_range as u32)
            as u16;

        if self.ac_high < self.ac_low {
            return Err(AVERROR_INVALIDDATA);
        }

        loop {
            if (self.ac_high & 0x8000) != (self.ac_low & 0x8000) {
                if (self.ac_low & 0x4000) == 0 || (self.ac_high & 0x4000) != 0 {
                    return Ok(());
                }
                self.ac_value ^= 0x4000;
                self.ac_low &= 0x3fff;
                self.ac_high |= 0x4000;
            }

            self.ac_low = self.ac_low.wrapping_mul(2);
            self.ac_high = self.ac_high.wrapping_mul(2) | 1;
            if self.ac_high < self.ac_low {
                return Err(AVERROR_INVALIDDATA);
            }

            if gb.bits_left() <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }

            self.ac_value = self
                .ac_value
                .wrapping_mul(2)
                .wrapping_add(gb.get_bits1() as u16);
            if self.ac_low > self.ac_value || self.ac_high < self.ac_value {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    }

    /// `ac_init_model`.
    fn ac_init_model(&mut self) {
        self.freqs = [0; 257];
        for n in 0..256 {
            self.freqs[n + 1] = (self.model[n] as u16).wrapping_add(self.freqs[n]);
        }
    }

    /// `ac_read_model`.
    fn ac_read_model(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        self.model = [0; 256];

        let mut start = gb.get_bits(8) as usize;
        let mut end = gb.get_bits(8) as usize;

        loop {
            while start <= end {
                if gb.bits_left() < 8 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.model[start] = gb.get_bits(8) as u8;
                start += 1;
            }

            if gb.bits_left() < 8 {
                return Err(AVERROR_INVALIDDATA);
            }

            start = gb.get_bits(8) as usize;
            if start == 0 {
                break;
            }

            end = gb.get_bits(8) as usize;
        }

        self.ac_init_model();

        Ok(())
    }

    /// `decode_5elp`.
    fn decode_5elp(&mut self, gb: &mut GetBitContext) -> i32 {
        let mut ch = 0usize;
        let mut finished = false;
        let mut correlated = false;
        let mut order = 0usize;

        while !finished {
            if gb.bits_left() <= 0 {
                return AVERROR_INVALIDDATA;
            }

            self.ac_out = [0; 570];

            let block_type = get_urice(gb, 1) as i32;

            let mut k = 0i32;
            if (0..=7).contains(&block_type) {
                let k0 = 1 + i32::from(self.sample_fmt == AV_SAMPLE_FMT_S16P);
                k = (get_urice(gb, k0) as i32).wrapping_add(1);
                if !(1..32).contains(&k) {
                    return AVERROR_INVALIDDATA;
                }
            }

            if block_type <= 2
                || block_type == 6
                || block_type == 13
                || block_type == 14
                || block_type == 15
                || block_type == 19
            {
                order = get_urice(gb, 2) as usize;
                if order > self.filter[ch].len() {
                    return AVERROR_INVALIDDATA;
                }
                for o in 0..order {
                    self.filter[ch][o] = get_srice(gb, 2);
                }
            }

            if (0..=7).contains(&block_type) {
                for n in 0..self.nb_samples.max(0) as usize {
                    self.samples[ch][n + 70] = get_srice(gb, k);
                }
            } else {
                for n in 0..self.nb_samples.max(0) as usize {
                    self.samples[ch][n + 70] = 0;
                }
            }

            if (13..=20).contains(&block_type) {
                let ac_size = gb.get_bits(12) as i32;
                let ac_pos = gb.get_bits_count();
                let mut ac_gb = gb.clone_ctx();
                gb.skip_bits_long(ac_size);
                if let Err(ret) = self.ac_read_model(&mut ac_gb) {
                    return ret;
                }
                if let Err(ret) = self.ac_init(&mut ac_gb) {
                    return ret;
                }

                for n in 0..self.nb_samples.max(0) as usize {
                    let prob = self.ac_get_prob();
                    let ac = self.ac_map_symbol(prob) as i32;
                    self.ac_out[n] = ac - 0x80;
                    if let Err(ret) = self.ac_normalize(&mut ac_gb) {
                        return ret;
                    }
                }

                // Under/over-read is only logged in C.
                let _ = ac_pos + ac_size - ac_gb.get_bits_count();
            }

            match block_type {
                12 => {
                    self.eof = true;
                    return AVERROR_EOF;
                }
                11 => {
                    let v = get_urice(gb, 8);
                    self.nb_samples = v as i32;
                    if v > 570 {
                        self.nb_samples = 570;
                        return AVERROR_INVALIDDATA;
                    }
                    continue;
                }
                10 => {
                    self.shift = get_urice(gb, 2) as i32;
                    if self.shift as u32 > 31 {
                        self.shift = 0;
                        return AVERROR_INVALIDDATA;
                    }
                    continue;
                }
                9 => {
                    let fill = if self.sample_fmt == AV_SAMPLE_FMT_U8P {
                        gb.get_bits(8) as u8 as i8 as i32 - 0x80
                    } else {
                        gb.get_bits(16) as u16 as i16 as i32 - 0x8000
                    };
                    for n in 0..self.nb_samples.max(0) as usize {
                        self.samples[ch][n + 70] = fill;
                    }
                    finished = true;
                }
                8 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        self.samples[ch][n + 70] = 0;
                    }
                    finished = true;
                }
                20 | 7 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        let s = self.samples[ch];
                        let v = (s[n + 69] as u32)
                            .wrapping_mul(3)
                            .wrapping_sub((s[n + 68] as u32).wrapping_mul(3))
                            .wrapping_add(s[n + 67] as u32);
                        self.samples[ch][n + 70] = (self.samples[ch][n + 70] as u32)
                            .wrapping_add(self.ac_out[n] as u32)
                            .wrapping_add(v)
                            as i32;
                    }
                    finished = true;
                }
                19 | 6 => {
                    for n in 0..70 {
                        self.ac_pred[n] = self.samples[ch][n];
                        self.samples[ch][n] = 0;
                    }
                    for n in 0..self.nb_samples.max(0) as usize {
                        let mut sum = 15u32;
                        for o in 0..order {
                            sum = sum.wrapping_add(
                                (self.filter[ch][o] as u32)
                                    .wrapping_mul(self.samples[ch][n + 70 - o - 1] as u32),
                            );
                        }
                        self.samples[ch][n + 70] = (self.samples[ch][n + 70] as u32)
                            .wrapping_add(self.ac_out[n] as u32)
                            .wrapping_add(((sum as i32) >> 4) as u32)
                            as i32;
                    }
                    for n in 0..70 {
                        self.samples[ch][n] = self.ac_pred[n];
                    }
                    for n in 0..self.nb_samples.max(0) as usize {
                        let s = self.samples[ch];
                        let v = (s[n + 69] as u32)
                            .wrapping_mul(3)
                            .wrapping_sub((s[n + 68] as u32).wrapping_mul(3))
                            .wrapping_add(s[n + 67] as u32);
                        self.samples[ch][n + 70] = (self.samples[ch][n + 70] as u32)
                            .wrapping_add(self.ac_out[n] as u32)
                            .wrapping_add(v)
                            as i32;
                    }
                    finished = true;
                }
                18 | 5 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        let s = self.samples[ch];
                        let v = (s[n + 69] as u32)
                            .wrapping_mul(2)
                            .wrapping_sub(s[n + 68] as u32);
                        self.samples[ch][n + 70] = (self.samples[ch][n + 70] as u32)
                            .wrapping_add(self.ac_out[n] as u32)
                            .wrapping_add(v)
                            as i32;
                    }
                    finished = true;
                }
                17 | 4 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        self.samples[ch][n + 70] = (self.samples[ch][n + 70] as u32)
                            .wrapping_add(self.ac_out[n] as u32)
                            as i32;
                    }
                    finished = true;
                }
                16 | 3 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        let prev = self.samples[ch][n + 69];
                        self.samples[ch][n + 70] = (self.samples[ch][n + 70] as u32)
                            .wrapping_add(self.ac_out[n] as u32)
                            .wrapping_add(prev as u32)
                            as i32;
                    }
                    finished = true;
                }
                15 | 2 => {
                    for n in 0..70 {
                        self.ac_pred[n] = self.samples[ch][n];
                        self.samples[ch][n] = 0;
                    }
                    for n in 0..self.nb_samples.max(0) as usize {
                        let mut sum = 15u32;
                        for o in 0..order {
                            sum = sum.wrapping_add(
                                (self.filter[ch][o] as u32)
                                    .wrapping_mul(self.samples[ch][n + 70 - o - 1] as u32),
                            );
                        }
                        self.samples[ch][n + 70] = (self.samples[ch][n + 70] as u32)
                            .wrapping_add(self.ac_out[n] as u32)
                            .wrapping_add(((sum as i32) >> 4) as u32)
                            as i32;
                    }
                    for n in 0..70 {
                        self.samples[ch][n] = self.ac_pred[n];
                    }
                    for n in 0..self.nb_samples.max(0) as usize {
                        let s = self.samples[ch];
                        let v = (s[n + 69] as u32)
                            .wrapping_mul(2)
                            .wrapping_sub(s[n + 68] as u32);
                        self.samples[ch][n + 70] =
                            (self.samples[ch][n + 70] as u32).wrapping_add(v) as i32;
                    }
                    finished = true;
                }
                14 | 1 => {
                    for n in 0..70 {
                        self.ac_pred[n] = self.samples[ch][n];
                        self.samples[ch][n] = 0;
                    }
                    for n in 0..self.nb_samples.max(0) as usize {
                        let mut sum = 15u32;
                        for o in 0..order {
                            sum = sum.wrapping_add(
                                (self.filter[ch][o] as u32)
                                    .wrapping_mul(self.samples[ch][n + 70 - o - 1] as u32),
                            );
                        }
                        self.samples[ch][n + 70] = (self.samples[ch][n + 70] as u32)
                            .wrapping_add(self.ac_out[n] as u32)
                            .wrapping_add(((sum as i32) >> 4) as u32)
                            as i32;
                    }
                    for n in 0..70 {
                        self.samples[ch][n] = self.ac_pred[n];
                    }
                    for n in 0..self.nb_samples.max(0) as usize {
                        let prev = self.samples[ch][n + 69];
                        self.samples[ch][n + 70] =
                            (self.samples[ch][n + 70] as u32).wrapping_add(prev as u32) as i32;
                    }
                    finished = true;
                }
                13 | 0 => {
                    for n in 0..self.nb_samples.max(0) as usize {
                        let mut sum = 15u32;
                        for o in 0..order {
                            sum = sum.wrapping_add(
                                (self.filter[ch][o] as u32)
                                    .wrapping_mul(self.samples[ch][n + 70 - o - 1] as u32),
                            );
                        }
                        self.samples[ch][n + 70] = (self.samples[ch][n + 70] as u32)
                            .wrapping_add(self.ac_out[n] as u32)
                            .wrapping_add(((sum as i32) >> 4) as u32)
                            as i32;
                    }
                    finished = true;
                }
                _ => return AVERROR_INVALIDDATA,
            }

            if finished && self.channels == 2 {
                if ch == 0 {
                    correlated = gb.get_bits1() != 0;
                }
                finished = ch != 0;
                self.do_stereo(ch, correlated, 70);
                ch = 1;
            }
        }

        if self.channels == 1 {
            for n in 0..70 {
                self.samples[0][n] = self.samples[0][self.nb_samples as usize + n];
            }
        }

        0
    }

    /// Build the output frame from `samples[ch][offset..]`.
    fn make_frame(&self) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.nb_samples = self.nb_samples;
        frame.format = self.sample_fmt;
        frame.sample_rate = self.sample_rate;
        frame.channels = self.channels as i32;
        frame.ch_layout = AVChannelLayout {
            order: 1, // AV_CHANNEL_ORDER_NATIVE
            nb_channels: self.channels as i32,
            mask: if self.channels == 1 { 0x4 } else { 0x3 },
            map: Vec::new(),
        };

        let n = self.nb_samples.max(0) as usize;
        let shift = self.shift;
        for ch in 0..self.channels {
            let src = &self.samples[ch];
            match self.sample_fmt {
                AV_SAMPLE_FMT_U8P => {
                    let mut dst = Vec::with_capacity(n);
                    for i in 0..n {
                        let s = src[self.offset as usize + i];
                        dst.push(
                            (s as u32)
                                .wrapping_mul(1u32.wrapping_shl(shift as u32))
                                .wrapping_add(0x80) as u8,
                        );
                    }
                    frame.buf[ch] = Some(AVBuffer::from_bytes(&dst));
                    frame.linesize[ch] = n as i32;
                }
                AV_SAMPLE_FMT_S16P => {
                    let mut dst = Vec::with_capacity(n * 2);
                    for i in 0..n {
                        let s = src[self.offset as usize + i];
                        let v =
                            (s as u32).wrapping_mul(1u32.wrapping_shl(shift as u32)) as u16 as i16;
                        dst.extend_from_slice(&v.to_le_bytes());
                    }
                    frame.buf[ch] = Some(AVBuffer::from_bytes(&dst));
                    frame.linesize[ch] = (n * 2) as i32;
                }
                _ => {}
            }
        }
        frame
    }

    /// One `wavarc_decode` call: `pkt` is the (possibly partial) packet
    /// payload, `flush` marks the NULL packet used while draining.
    fn decode_step(&mut self, pkt: &[u8], flush: bool) -> i32 {
        if (pkt.is_empty() && self.bitstream_size == 0) || self.nb_samples == 0 || self.eof {
            return pkt.len() as i32;
        }

        let mut buf_size = (pkt.len() as i32).min(self.max_framesize - self.bitstream_size);
        if buf_size < 0 {
            buf_size = 0;
        }
        let input_buf_size = buf_size;

        if self.bitstream_index
            + self.bitstream_size
            + buf_size
            + AV_INPUT_BUFFER_PADDING_SIZE as i32
            > self.max_framesize
        {
            let idx = self.bitstream_index as usize;
            let sz = self.bitstream_size as usize;
            self.bitstream.copy_within(idx..idx + sz, 0);
            self.bitstream_index = 0;
        }
        if !pkt.is_empty() {
            let dst = (self.bitstream_index + self.bitstream_size) as usize;
            self.bitstream[dst..dst + buf_size as usize].copy_from_slice(&pkt[..buf_size as usize]);
        }
        let start = self.bitstream_index as usize;
        let total = buf_size + self.bitstream_size;
        self.bitstream_size = total;

        if total < self.max_framesize && !flush {
            return input_buf_size;
        }

        // Copy the region so the bit reader does not borrow `self`.
        let buf: Vec<u8> = self.bitstream[start..start + total as usize].to_vec();
        let mut gb = GetBitContext::init_get_bits(&buf);
        gb.skip_bits(self.skip);

        let ret = match self.codec_tag {
            TAG_0CPY => self.decode_0cpy(&mut gb),
            TAG_1DIF => self.decode_1dif(&mut gb),
            TAG_2SLP | TAG_3NLP | TAG_4ALP => self.decode_2slp(&mut gb),
            TAG_5ELP => self.decode_5elp(&mut gb),
            _ => AVERROR_INVALIDDATA,
        };

        if ret < 0 {
            self.bitstream_size = 0;
            self.bitstream_index = 0;
            if ret == AVERROR_EOF {
                return 0;
            }
            return AVERROR_INVALIDDATA;
        }

        self.skip = gb.get_bits_count() % 8;
        let n = gb.get_bits_count() / 8;

        if n > total {
            self.bitstream_size = 0;
            self.bitstream_index = 0;
            return AVERROR_INVALIDDATA;
        }

        // ff_get_buffer() rejects audio frames with no samples; mirror that
        // error path instead of emitting an empty frame.
        if self.nb_samples <= 0 {
            self.bitstream_size = 0;
            self.bitstream_index = 0;
            return AVERROR_INVALIDDATA;
        }

        let frame = self.make_frame();
        self.queue.push_back(frame);

        if self.bitstream_size != 0 {
            self.bitstream_index += n;
            self.bitstream_size -= n;
            return input_buf_size;
        }

        n
    }

    /// Feed every byte of a packet through `decode_step`, like decode.c
    /// re-invoking the decoder with the unconsumed tail.
    fn decode_packet(&mut self, data: &[u8]) {
        let mut pos = 0usize;
        // A step may return 0 consumed right after emitting a frame; C then
        // retries with the same tail. Bound the retries so malformed input
        // can never loop forever.
        let mut guard = data.len() * 8 + 64;
        while pos < data.len() && guard > 0 {
            guard -= 1;
            let queued = self.queue.len();
            let consumed = self.decode_step(&data[pos..], false);
            if consumed < 0 {
                return;
            }
            let adv = (consumed as usize).min(data.len() - pos);
            if adv > 0 {
                pos += adv;
            } else if self.queue.len() == queued {
                break;
            }
        }
    }

    /// Drain the buffered bitstream (NULL packet).
    fn decode_flush(&mut self) {
        // A step may legally consume no whole byte while emitting a frame;
        // the guard bounds malformed streams.
        let mut guard = self.bitstream_size + 1;
        while self.bitstream_size > 0 && guard > 0 {
            guard -= 1;
            let before = self.bitstream_size;
            let queued = self.queue.len();
            let consumed = self.decode_step(&[], true);
            if consumed < 0 {
                break;
            }
            if self.bitstream_size < before {
                continue;
            }
            if self.queue.len() == queued {
                break;
            }
        }
    }
}

impl Decoder for WavArcDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init(par)?;
        self.queue.clear();
        self.opened = true;
        self.flushed = false;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        match packet {
            None => {
                if self.flushed {
                    return Ok(());
                }
                self.decode_flush();
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                self.decode_packet(pkt.data());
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
        self.bitstream_size = 0;
        self.bitstream_index = 0;
        self.eof = false;
        self.skip = 0;
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_WAVARC
    }

    fn name(&self) -> &'static str {
        "wavarc"
    }
}
