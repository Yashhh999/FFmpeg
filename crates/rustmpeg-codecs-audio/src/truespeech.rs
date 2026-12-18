//! TrueSpeech decoder - literal port of `libavcodec/truespeech.c`.
//!
//! This is the FFmpeg 9.1 release code (the oracle). Two later upstream
//! commits fixed `truespeech_filters_merge` (second half from `cvector`, and
//! swapped mix weights) and `truespeech_update_filters` (`out[i] >> 3`
//! instead of `newvec[i] >> 3`); those fixes are intentionally not applied so
//! the port stays bit-exact with the 9.1 binary.
//!
//! TrueSpeech is a 32-byte-per-block speech codec (240 samples per block,
//! mono s16). The port keeps C's exact integer semantics: every assignment
//! into an `int16_t` truncates, and the accumulator sums that overflow `int`
//! in C are reproduced with wrapping 32-bit arithmetic (the C build wraps on
//! x86-64, which is what the oracle binary does).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TRUESPEECH;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AVBuffer, AVChannelLayout, AVERROR_EOF, AVERROR_INVALIDDATA,
    AVERROR_PATCHWELCOME, AVFrame, AVPacket,
};
use std::collections::VecDeque;

/// `truespeech_data.h` tables.
mod ts_data {
    #![allow(clippy::unreadable_literal)]

    pub const TS_CB_0: [i16; 32] = [
        0x8240u16 as i16,
        0x8364u16 as i16,
        0x84CEu16 as i16,
        0x865Du16 as i16,
        0x8805u16 as i16,
        0x89DEu16 as i16,
        0x8BD7u16 as i16,
        0x8DF4u16 as i16,
        0x9051u16 as i16,
        0x92E2u16 as i16,
        0x95DEu16 as i16,
        0x990Fu16 as i16,
        0x9C81u16 as i16,
        0xA079u16 as i16,
        0xA54Cu16 as i16,
        0xAAD2u16 as i16,
        0xB18Au16 as i16,
        0xB90Au16 as i16,
        0xC124u16 as i16,
        0xC9CCu16 as i16,
        0xD339u16 as i16,
        0xDDD3u16 as i16,
        0xE9D6u16 as i16,
        0xF893u16 as i16,
        0x096F,
        0x1ACA,
        0x29EC,
        0x381F,
        0x45F9,
        0x546A,
        0x63C3,
        0x73B5,
    ];

    pub const TS_CB_1: [i16; 32] = [
        0x9F65u16 as i16,
        0xB56Bu16 as i16,
        0xC583u16 as i16,
        0xD371u16 as i16,
        0xE018u16 as i16,
        0xEBB4u16 as i16,
        0xF61Cu16 as i16,
        0xFF59u16 as i16,
        0x085B,
        0x1106,
        0x1952,
        0x214A,
        0x28C9,
        0x2FF8,
        0x36E6,
        0x3D92,
        0x43DF,
        0x49BB,
        0x4F46,
        0x5467,
        0x5930,
        0x5DA3,
        0x61EC,
        0x65F9,
        0x69D4,
        0x6D5A,
        0x709E,
        0x73AD,
        0x766B,
        0x78F0,
        0x7B5A,
        0x7DA5,
    ];

    pub const TS_CB_2: [i16; 16] = [
        0x96F8u16 as i16,
        0xA3B4u16 as i16,
        0xAF45u16 as i16,
        0xBA53u16 as i16,
        0xC4B1u16 as i16,
        0xCECCu16 as i16,
        0xD86Fu16 as i16,
        0xE21Eu16 as i16,
        0xEBF3u16 as i16,
        0xF640u16 as i16,
        0x00F7,
        0x0C20,
        0x1881,
        0x269A,
        0x376B,
        0x4D60,
    ];

    pub const TS_CB_3: [i16; 16] = [
        0xC654u16 as i16,
        0xDEF2u16 as i16,
        0xEFAAu16 as i16,
        0xFD94u16 as i16,
        0x096A,
        0x143F,
        0x1E7B,
        0x282C,
        0x3176,
        0x3A89,
        0x439F,
        0x4CA2,
        0x557F,
        0x5E50,
        0x6718,
        0x6F8D,
    ];

    pub const TS_CB_4: [i16; 16] = [
        0xABE7u16 as i16,
        0xBBA8u16 as i16,
        0xC81Cu16 as i16,
        0xD326u16 as i16,
        0xDD0Eu16 as i16,
        0xE5D4u16 as i16,
        0xEE22u16 as i16,
        0xF618u16 as i16,
        0xFE28u16 as i16,
        0x064F,
        0x0EB7,
        0x17B8,
        0x21AA,
        0x2D8B,
        0x3BA2,
        0x4DF9,
    ];

    pub const TS_CB_5: [i16; 8] = [
        0xD51Bu16 as i16,
        0xF12Eu16 as i16,
        0x042E,
        0x13C7,
        0x2260,
        0x311B,
        0x40DE,
        0x5385,
    ];

    pub const TS_CB_6: [i16; 8] = [
        0xB550u16 as i16,
        0xC825u16 as i16,
        0xD980u16 as i16,
        0xE997u16 as i16,
        0xF883u16 as i16,
        0x0752,
        0x1811,
        0x2E18,
    ];

    pub const TS_CB_7: [i16; 8] = [
        0xCEF0u16 as i16,
        0xE4F9u16 as i16,
        0xF6BBu16 as i16,
        0x0646,
        0x14F5,
        0x23FF,
        0x356F,
        0x4A8D,
    ];

    pub const TS_PULSE_VALUES: [i16; 120] = [
        0x0E46, 0x0CCC, 0x0B6D, 0x0A28, 0x08FC, 0x07E8, 0x06EB, 0x0604, 0x0532, 0x0474, 0x03C9,
        0x0330, 0x02A8, 0x0230, 0x01C7, 0x016C, 0x011E, 0x00DC, 0x00A5, 0x0078, 0x0054, 0x0038,
        0x0023, 0x0014, 0x000A, 0x0004, 0x0001, 0x0000, 0x0000, 0x0000, 0x0196, 0x017A, 0x015F,
        0x0145, 0x012C, 0x0114, 0x00FD, 0x00E7, 0x00D2, 0x00BE, 0x00AB, 0x0099, 0x0088, 0x0078,
        0x0069, 0x005B, 0x004E, 0x0042, 0x0037, 0x002D, 0x0024, 0x001C, 0x0015, 0x000F, 0x000A,
        0x0006, 0x0003, 0x0001, 0x0000, 0x0000, 0x001D, 0x001C, 0x001B, 0x001A, 0x0019, 0x0018,
        0x0017, 0x0016, 0x0015, 0x0014, 0x0013, 0x0012, 0x0011, 0x0010, 0x000F, 0x000E, 0x000D,
        0x000C, 0x000B, 0x000A, 0x0009, 0x0008, 0x0007, 0x0006, 0x0005, 0x0004, 0x0003, 0x0002,
        0x0001, 0x0000, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001,
        0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001,
        0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001,
    ];

    pub const TS_DECAY_994_1000: [i16; 8] = [
        0x7F3B, 0x7E78, 0x7DB6, 0x7CF5, 0x7C35, 0x7B76, 0x7AB8, 0x79FC,
    ];

    pub const TS_ORDER2_COEFFS: [i16; 50] = [
        0xED2Fu16 as i16,
        0x5239,
        0x54F1,
        0xE4A9u16 as i16,
        0x2620,
        0xEE3Eu16 as i16,
        0x09D6,
        0x2C40,
        0xEFB5u16 as i16,
        0x2BE0,
        0x3FE1,
        0x3339,
        0x442F,
        0xE6FEu16 as i16,
        0x4458,
        0xF9DFu16 as i16,
        0xF231u16 as i16,
        0x43DB,
        0x3DB0,
        0xF705u16 as i16,
        0x4F7B,
        0xFEFBu16 as i16,
        0x26AD,
        0x0CDC,
        0x33C2,
        0x0739,
        0x12BE,
        0x43A2,
        0x1BDF,
        0x1F3E,
        0x0211,
        0x0796,
        0x2AEB,
        0x163F,
        0x050D,
        0x3A38,
        0x0D1E,
        0x0D78,
        0x150F,
        0x3346,
        0x38A4,
        0x0B7D,
        0x2D5D,
        0x1FDF,
        0x19B7,
        0x2822,
        0x0D99,
        0x1F12,
        0x194C,
        0x0CE6,
    ];

    pub const TS_PULSE_SCALES: [i16; 64] = [
        0x0002, 0x0006, 0xFFFEu16 as i16, 0xFFFAu16 as i16, 0x0004, 0x000C, 0xFFFCu16 as i16,
        0xFFF4u16 as i16, 0x0006, 0x0012, 0xFFFAu16 as i16, 0xFFEEu16 as i16, 0x000A, 0x001E,
        0xFFF6u16 as i16, 0xFFE2u16 as i16, 0x0010, 0x0030, 0xFFF0u16 as i16, 0xFFD0u16 as i16, 0x0019,
        0x004B, 0xFFE7u16 as i16, 0xFFB5u16 as i16, 0x0028, 0x0078, 0xFFD8u16 as i16, 0xFF88u16 as i16,
        0x0040, 0x00C0, 0xFFC0u16 as i16, 0xFF40u16 as i16, 0x0065, 0x012F, 0xFF9Bu16 as i16,
        0xFED1u16 as i16, 0x00A1, 0x01E3, 0xFF5Fu16 as i16, 0xFE1Du16 as i16, 0x0100, 0x0300,
        0xFF00u16 as i16, 0xFD00u16 as i16, 0x0196, 0x04C2, 0xFE6Au16 as i16, 0xFB3Eu16 as i16, 0x0285,
        0x078F, 0xFD7Bu16 as i16, 0xF871u16 as i16, 0x0400, 0x0C00, 0xFC00u16 as i16, 0xF400u16 as i16,
        0x0659, 0x130B, 0xF9A7u16 as i16, 0xECF5u16 as i16, 0x0A14, 0x1E3C, 0xF5ECu16 as i16,
        0xE1C4u16 as i16,
    ];

    pub const TS_DECAY_35_64: [i16; 8] = [
        0x4666, 0x26B8, 0x154C, 0x0BB6, 0x0671, 0x038B, 0x01F3, 0x0112,
    ];

    pub const TS_DECAY_3_4: [i16; 8] = [
        0x6000, 0x4800, 0x3600, 0x2880, 0x1E60, 0x16C8, 0x1116, 0x0CD1,
    ];
}

use ts_data::*;

/// `av_clip()` for the two constants the decoder uses.
fn av_clip(a: i32, min: i32, max: i32) -> i32 {
    if a < min {
        min
    } else if a > max {
        max
    } else {
        a
    }
}

/// `TSContext`.
#[derive(Debug)]
struct TsContext {
    buffer: [u8; 32],
    vector: [i16; 8],
    offset1: [i32; 2],
    offset2: [i32; 4],
    pulseoff: [i32; 4],
    pulsepos: [i32; 4],
    pulseval: [i32; 4],
    flag: i32,
    filtbuf: [i32; 146],
    prevfilt: [i32; 8],
    tmp1: [i16; 8],
    tmp2: [i16; 8],
    tmp3: [i16; 8],
    cvector: [i16; 8],
    filtval: i32,
    newvec: [i16; 60],
    filters: [i16; 32],
}

impl Default for TsContext {
    fn default() -> Self {
        Self {
            buffer: [0; 32],
            vector: [0; 8],
            offset1: [0; 2],
            offset2: [0; 4],
            pulseoff: [0; 4],
            pulsepos: [0; 4],
            pulseval: [0; 4],
            flag: 0,
            filtbuf: [0; 146],
            prevfilt: [0; 8],
            tmp1: [0; 8],
            tmp2: [0; 8],
            tmp3: [0; 8],
            cvector: [0; 8],
            filtval: 0,
            newvec: [0; 60],
            filters: [0; 32],
        }
    }
}

impl TsContext {
    fn codebook(i: usize) -> &'static [i16] {
        match i {
            0 => &TS_CB_0,
            1 => &TS_CB_1,
            2 => &TS_CB_2,
            3 => &TS_CB_3,
            4 => &TS_CB_4,
            5 => &TS_CB_5,
            6 => &TS_CB_6,
            _ => &TS_CB_7,
        }
    }

    /// `truespeech_read_frame()`: byteswap 32 input bytes into `buffer` and
    /// parse the bit fields.
    fn read_frame(&mut self, input: &[u8]) {
        for i in 0..8 {
            self.buffer[4 * i..4 * i + 4].copy_from_slice(&input[4 * i..4 * i + 4]);
            self.buffer[4 * i..4 * i + 4].reverse();
        }
        let mut gb = GetBitContext::init_get_bits(&self.buffer);
        self.vector[7] = Self::codebook(7)[gb.get_bits(3) as usize];
        self.vector[6] = Self::codebook(6)[gb.get_bits(3) as usize];
        self.vector[5] = Self::codebook(5)[gb.get_bits(3) as usize];
        self.vector[4] = Self::codebook(4)[gb.get_bits(4) as usize];
        self.vector[3] = Self::codebook(3)[gb.get_bits(4) as usize];
        self.vector[2] = Self::codebook(2)[gb.get_bits(4) as usize];
        self.vector[1] = Self::codebook(1)[gb.get_bits(5) as usize];
        self.vector[0] = Self::codebook(0)[gb.get_bits(5) as usize];
        self.flag = gb.get_bits1() as i32;

        self.offset1[0] = (gb.get_bits(4) as i32) << 4;
        self.offset2[3] = gb.get_bits(7) as i32;
        self.offset2[2] = gb.get_bits(7) as i32;
        self.offset2[1] = gb.get_bits(7) as i32;
        self.offset2[0] = gb.get_bits(7) as i32;

        self.offset1[1] = gb.get_bits(4) as i32;
        self.pulseval[1] = gb.get_bits(14) as i32;
        self.pulseval[0] = gb.get_bits(14) as i32;

        self.offset1[1] |= (gb.get_bits(4) as i32) << 4;
        self.pulseval[3] = gb.get_bits(14) as i32;
        self.pulseval[2] = gb.get_bits(14) as i32;

        self.offset1[0] |= gb.get_bits1() as i32;
        self.pulsepos[0] = gb.get_bits_long(27) as i32;
        self.pulseoff[0] = gb.get_bits(4) as i32;

        self.offset1[0] |= (gb.get_bits1() as i32) << 1;
        self.pulsepos[1] = gb.get_bits_long(27) as i32;
        self.pulseoff[1] = gb.get_bits(4) as i32;

        self.offset1[0] |= (gb.get_bits1() as i32) << 2;
        self.pulsepos[2] = gb.get_bits_long(27) as i32;
        self.pulseoff[2] = gb.get_bits(4) as i32;

        self.offset1[0] |= (gb.get_bits1() as i32) << 3;
        self.pulsepos[3] = gb.get_bits_long(27) as i32;
        self.pulseoff[3] = gb.get_bits(4) as i32;
    }

    fn correlate_filter(&mut self) {
        let mut tmp = [0i16; 8];
        for i in 0..8 {
            if i > 0 {
                tmp[..i].copy_from_slice(&self.cvector[..i]);
                for j in 0..i {
                    let v = (tmp[i - j - 1] as i32 * self.vector[i] as i32 + 0x4000) >> 15;
                    self.cvector[j] = self.cvector[j].wrapping_add(v as i16);
                }
            }
            self.cvector[i] = ((8 - self.vector[i] as i32) >> 3) as i16;
        }
        for i in 0..8 {
            self.cvector[i] =
                ((self.cvector[i] as i32 * TS_DECAY_994_1000[i] as i32) >> 15) as i16;
        }
        self.filtval = self.vector[0] as i32;
    }

    fn filters_merge(&mut self) {
        // FFmpeg 9.1 release behaviour (the oracle): for flag == 0 the second
        // half is a copy of prevfilt, and the weighted mix uses
        // cvector*21846 + prevfilt*10923. Later upstream commits fixed this
        // to cvector*10923 + prevfilt*21846 and filters[i+8] = cvector[i];
        // we faithfully reproduce 9.1.
        if self.flag == 0 {
            for i in 0..8 {
                self.filters[i] = self.prevfilt[i] as i16;
                self.filters[i + 8] = self.prevfilt[i] as i16;
            }
        } else {
            for i in 0..8 {
                self.filters[i] = ((self.cvector[i] as i32 * 21846
                    + self.prevfilt[i] * 10923
                    + 16384)
                    >> 15) as i16;
                self.filters[i + 8] = ((self.cvector[i] as i32 * 10923
                    + self.prevfilt[i] * 21846
                    + 16384)
                    >> 15) as i16;
            }
        }
        for i in 0..8 {
            self.filters[i + 16] = self.cvector[i];
            self.filters[i + 24] = self.cvector[i];
        }
    }

    fn apply_twopoint_filter(&mut self, quart: usize) {
        let t = self.offset2[quart];
        if t == 127 {
            self.newvec = [0; 60];
            return;
        }
        let mut tmp = [0i16; 146 + 60];
        for i in 0..146 {
            tmp[i] = self.filtbuf[i] as i16;
        }
        let mut off = (t / 25) + self.offset1[quart >> 1] + 18;
        off = av_clip(off, 0, 145);
        let mut p0 = (145 - off) as usize;
        let mut p1 = 146usize;
        let f = (t % 25) as usize * 2;
        for i in 0..60 {
            let val = ((tmp[p0] as i32 * TS_ORDER2_COEFFS[f] as i32
                + tmp[p0 + 1] as i32 * TS_ORDER2_COEFFS[f + 1] as i32
                + 0x2000)
                >> 14) as i16;
            p0 += 1;
            self.newvec[i] = val;
            tmp[p1] = val;
            p1 += 1;
        }
    }

    fn place_pulses(&mut self, out: &mut [i16; 60], quart: usize) {
        let mut tmp = [0i16; 7];
        out.fill(0);
        for i in 0..7 {
            let t = self.pulseval[quart] & 3;
            self.pulseval[quart] >>= 2;
            tmp[6 - i] = TS_PULSE_SCALES[(self.pulseoff[quart] * 4 + t) as usize];
        }

        let mut coef = self.pulsepos[quart] >> 15;
        let mut p1 = 30usize;
        let mut p2 = 0usize;
        let mut i = 0usize;
        let mut j = 3i32;
        while i < 30 && j > 0 {
            let t = TS_PULSE_VALUES[p1] as i32;
            p1 += 1;
            if coef >= t {
                coef -= t;
            } else {
                out[i] = tmp[p2];
                p2 += 1;
                p1 += 30;
                j -= 1;
            }
            i += 1;
        }
        coef = self.pulsepos[quart] & 0x7FFF;
        p1 = 0;
        i = 30;
        j = 4;
        while i < 60 && j > 0 {
            let t = TS_PULSE_VALUES[p1] as i32;
            p1 += 1;
            if coef >= t {
                coef -= t;
            } else {
                out[i] = tmp[p2];
                p2 += 1;
                p1 += 30;
                j -= 1;
            }
            i += 1;
        }
    }

    fn update_filters(&mut self, out: &mut [i16; 60]) {
        self.filtbuf.copy_within(60..146, 0);
        for i in 0..60 {
            // 9.1 release uses newvec[i] >> 3 (fixed later to out[i] >> 3).
            self.filtbuf[i + 86] =
                out[i] as i32 + self.newvec[i] as i32 - (self.newvec[i] as i32 >> 3);
            out[i] = out[i].wrapping_add(self.newvec[i]);
        }
    }

    fn synth(&mut self, out: &mut [i16; 60], quart: usize) {
        let mut f8 = [0i16; 8];
        f8.copy_from_slice(&self.filters[quart * 8..quart * 8 + 8]);

        // First stage: sum accumulated as unsigned in C (`sum += ptr0[k] *
        // (unsigned)ptr1[k]`), then reinterpreted as int.
        for i in 0..60 {
            let mut sum: u32 = 0;
            for k in 0..8 {
                sum = sum.wrapping_add(
                    (self.tmp1[k] as i32 as u32).wrapping_mul(f8[k] as i32 as u32),
                );
            }
            let sum = sum as i32;
            let s = out[i] as i32 + (((sum as u32).wrapping_add(0x800) as i32) >> 12);
            out[i] = av_clip(s, -0x7FFE, 0x7FFE) as i16;
            self.tmp1.copy_within(0..7, 1);
            self.tmp1[0] = out[i];
        }

        let mut t = [0i32; 8];
        for i in 0..8 {
            t[i] = (TS_DECAY_35_64[i] as i32 * f8[i] as i32) >> 15;
        }
        for i in 0..60 {
            let mut sum: i32 = 0;
            for k in 0..8 {
                sum = sum.wrapping_add(self.tmp2[k] as i32 * t[k]);
            }
            self.tmp2.copy_within(0..7, 1);
            self.tmp2[0] = out[i];
            out[i] = out[i].wrapping_add((sum.wrapping_neg() >> 12) as i16);
        }

        for i in 0..8 {
            t[i] = (TS_DECAY_3_4[i] as i32 * f8[i] as i32) >> 15;
        }
        for i in 0..60 {
            let mut sum: i32 = (out[i] as i32).wrapping_mul(1 << 12);
            for k in 0..8 {
                sum = sum.wrapping_add(self.tmp3[k] as i32 * t[k]);
            }
            self.tmp3.copy_within(0..7, 1);
            self.tmp3[0] = av_clip(sum.wrapping_add(0x800) >> 12, -0x7FFE, 0x7FFE) as i16;
            let extra = (self.tmp3[1] as i32)
                .wrapping_mul(self.filtval - (self.filtval >> 2))
                >> 4;
            sum = sum.wrapping_add(extra);
            sum = sum.wrapping_sub(sum >> 3);
            out[i] = av_clip(sum.wrapping_add(0x800) >> 12, -0x7FFE, 0x7FFE) as i16;
        }
    }

    fn save_prevvec(&mut self) {
        for i in 0..8 {
            self.prevfilt[i] = self.cvector[i] as i32;
        }
    }
}

/// TrueSpeech decoder (`ff_truespeech_decoder`).
#[derive(Debug)]
pub struct TruespeechDecoder {
    ctx: TsContext,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for TruespeechDecoder {
    fn default() -> Self {
        Self {
            ctx: TsContext::default(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl TruespeechDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let iterations = (data.len() / 32) as i64;
        if iterations == 0 {
            // C returns plain -1 here.
            return Err(-1);
        }
        if iterations > i32::MAX as i64 / 240 {
            return Err(AVERROR_INVALIDDATA);
        }
        let iterations = iterations as usize;
        let mut samples = vec![0i16; iterations * 240];
        for j in 0..iterations {
            let input = &data[j * 32..j * 32 + 32];
            self.ctx.read_frame(input);
            self.ctx.correlate_filter();
            self.ctx.filters_merge();
            for i in 0..4 {
                let base = (j * 4 + i) * 60;
                self.ctx.apply_twopoint_filter(i);
                let mut block = [0i16; 60];
                self.ctx.place_pulses(&mut block, i);
                self.ctx.update_filters(&mut block);
                self.ctx.synth(&mut block, i);
                samples[base..base + 60].copy_from_slice(&block);
            }
            self.ctx.save_prevvec();
        }
        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_S16;
        frame.nb_samples = samples.len() as i32;
        frame.ch_layout = AVChannelLayout {
            order: 1,
            nb_channels: 1,
            mask: 4,
            map: Vec::new(),
        };
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        Ok(frame)
    }
}

impl Decoder for TruespeechDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.ch_layout.nb_channels != 1 {
            return Err(AVERROR_PATCHWELCOME);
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
                let f = self.decode(pkt.data())?;
                self.queue.push_back(f);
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
        self.ctx = TsContext::default();
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_TRUESPEECH
    }

    fn name(&self) -> &'static str {
        "truespeech"
    }
}
