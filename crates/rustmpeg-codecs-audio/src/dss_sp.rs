//! Digital Speech Standard - Standard Play (DSS SP) decoder - literal port of
//! `libavcodec/dss_sp.c`.
//!
//! Fixed-point MP-MLQ style speech codec: 42-byte frames -> 264 s16 samples.
//! Upstream synthesises at 12 kHz and decimates 11:12, hence 264 samples per
//! 24 ms frame. C's mixed signed/unsigned integer expressions are reproduced
//! with explicit wrapping operations (the oracle build wraps on x86-64).
//!
//! Variable-rate SP frames (extradata byte 0x01, short noise-only frames)
//! follow the pinned upstream source. The FFmpeg 9.1 oracle binary's DSS
//! demuxer rejects codec-1 files ("Not yet implemented"), so that path is
//! exercised only by never-panic tests; every 9.1-decodable vector is
//! sample-exact.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DSS_SP;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AVChannelLayout, AVFrame, AVPacket, AV_SAMPLE_FMT_S16, AVBuffer, AVERROR_EOF,
    AVERROR_INVALIDDATA,
};
use std::collections::VecDeque;

use dss_data::*;

const SUBFRAMES: usize = 4;
const PULSE_MAX: usize = 8;
const DSS_SP_FRAME_SIZE: usize = 42;
const DSS_SP_SAMPLE_COUNT: usize = 66 * SUBFRAMES;
const DSS_ACODEC_DSS_SP_VR: u8 = 0x1;

/// `DSS_SP_FORMULA(a, b, c)`:
/// `(int)((((a) * (1 << 15)) + (b) * (unsigned)(c)) + 0x4000) >> 15`
#[inline]
fn dss_sp_formula(a: i32, b: i32, c: i32) -> i32 {
    let v = (a.wrapping_mul(1 << 15) as u32)
        .wrapping_add((b as u32).wrapping_mul(c as u32))
        .wrapping_add(0x4000);
    // The C macro casts the unsigned sum to int *before* the shift.
    (v as i32) >> 15
}

#[inline]
fn clip_int16(a: i32) -> i32 {
    a.clamp(i16::MIN as i32, i16::MAX as i32)
}

#[derive(Clone, Copy, Default, Debug)]
struct DssSpSubframe {
    gain: i16,
    combined_pulse_pos: i32,
    pulse_pos: [i16; 7],
    pulse_val: [i16; 7],
}

#[derive(Clone, Copy, Default, Debug)]
struct DssSpFrame {
    filter_idx: [i16; 14],
    sf_adaptive_gain: [i16; SUBFRAMES],
    pitch_lag: [i16; SUBFRAMES],
    sf: [DssSpSubframe; SUBFRAMES],
}

/// `DssSpContext` (codec state).
#[derive(Debug)]
struct DssSpContext {
    excitation: [i32; 288 + 6],
    history: [i32; 187],
    fparam: DssSpFrame,
    working_buffer: [[i32; 72]; SUBFRAMES],
    audio_buf: [i32; 15],
    err_buf1: [i32; 15],
    lpc_filter: [i32; 14],
    filter: [i32; 15],
    vector_buf: [i32; 72],
    noise_state: i32,
    err_buf2: [i32; 15],
    pulse_dec_mode: i32,
    variable_rate: bool,
    noise_frame: bool,
    noise_seed: u16,
    bits: [u8; DSS_SP_FRAME_SIZE],
}

impl Default for DssSpContext {
    fn default() -> Self {
        Self {
            excitation: [0; 288 + 6],
            history: [0; 187],
            fparam: DssSpFrame::default(),
            working_buffer: [[0; 72]; SUBFRAMES],
            audio_buf: [0; 15],
            err_buf1: [0; 15],
            lpc_filter: [0; 14],
            filter: [0; 15],
            vector_buf: [0; 72],
            noise_state: 0,
            err_buf2: [0; 15],
            pulse_dec_mode: 1,
            variable_rate: false,
            noise_frame: false,
            noise_seed: 0,
            bits: [0; DSS_SP_FRAME_SIZE],
        }
    }
}

impl DssSpContext {
    /// `dss_sp_reset()`: zero the codec state, keep the extradata-derived mode.
    fn reset(&mut self, variable_rate: bool) {
        *self = Self {
            variable_rate,
            ..Self::default()
        };
    }

    fn unpack_coeffs(&mut self, src: &[u8]) {
        for i in (0..DSS_SP_FRAME_SIZE).step_by(2) {
            self.bits[i] = src[i + 1];
            self.bits[i + 1] = src[i];
        }
        let mut gb = GetBitContext::init_get_bits(&self.bits);
        let f = &mut self.fparam;

        // Variable-rate frames start with a type bit; 0 = short noise frame.
        self.noise_frame = self.variable_rate && gb.get_bits1() == 0;

        let mut i = 0usize;
        for _ in 0..2 {
            f.filter_idx[i] = gb.get_bits(5) as i16;
            i += 1;
        }
        for _ in i..8 {
            f.filter_idx[i] = gb.get_bits(4) as i16;
            i += 1;
        }
        for _ in i..13 {
            f.filter_idx[i] = gb.get_bits(3) as i16;
            i += 1;
        }
        f.filter_idx[13] = gb.get_bits(if self.variable_rate { 2 } else { 3 }) as i16;

        if self.noise_frame {
            for sub in 0..SUBFRAMES {
                f.sf_adaptive_gain[sub] = gb.get_bits(5) as i16;
            }
            return;
        }

        for sub in 0..SUBFRAMES {
            f.sf_adaptive_gain[sub] = gb.get_bits(5) as i16;
            f.sf[sub].combined_pulse_pos = gb.get_bits_long(31) as i32;
            f.sf[sub].gain = gb.get_bits(6) as i16;
            for i in 0..7 {
                f.sf[sub].pulse_val[i] = gb.get_bits(3) as i16;
            }
        }

        for sub in 0..SUBFRAMES {
            let mut c72: [u32; PULSE_MAX] = [
                72, 2556, 59640, 1028790, 13991544, 156238908, 1473109704, 3379081753,
            ];
            let mut combined_pulse_pos = f.sf[sub].combined_pulse_pos as u32;
            let mut index: i32 = 6;

            if combined_pulse_pos < c72[PULSE_MAX - 1] {
                if self.pulse_dec_mode != 0 {
                    let mut pulse: i32 = PULSE_MAX as i32 - 1;
                    let mut pulse_idx: i32 = 71;
                    for i in 0..7 {
                        while combined_pulse_pos < DSS_SP_COMBINATORIAL_TABLE[pulse as usize]
                            [pulse_idx as usize]
                        {
                            pulse_idx -= 1;
                        }
                        combined_pulse_pos -= DSS_SP_COMBINATORIAL_TABLE[pulse as usize]
                            [pulse_idx as usize];
                        pulse -= 1;
                        f.sf[sub].pulse_pos[i] = pulse_idx as i16;
                    }
                }
            } else {
                self.pulse_dec_mode = 0;
                f.sf[sub].pulse_pos[6] = 0;
                let mut i: i32 = 71;
                while i >= 0 {
                    if c72[index as usize] <= combined_pulse_pos {
                        combined_pulse_pos -= c72[index as usize];
                        f.sf[sub].pulse_pos[(6 - index) as usize] = i as i16;
                        if index == 0 {
                            break;
                        }
                        index -= 1;
                    }
                    c72[0] = c72[0].wrapping_sub(1);
                    if index != 0 {
                        for a in 0..index as usize {
                            c72[a + 1] = c72[a + 1].wrapping_sub(c72[a]);
                        }
                    }
                    i -= 1;
                }
            }
        }

        let mut combined_pitch = gb.get_bits(24);
        f.pitch_lag[0] = (combined_pitch % 151) as i16 + 36;
        combined_pitch /= 151;
        let mut i = 1usize;
        while i < SUBFRAMES - 1 {
            f.pitch_lag[i] = (combined_pitch % 48) as i16;
            combined_pitch /= 48;
            i += 1;
        }
        if combined_pitch > 47 {
            combined_pitch = 0;
        }
        f.pitch_lag[i] = combined_pitch as i16;

        let mut pitch_lag = f.pitch_lag[0] as u32;
        for i in 1..SUBFRAMES {
            if pitch_lag > 162 {
                f.pitch_lag[i] = f.pitch_lag[i].wrapping_add(162 - 23);
            } else {
                let mut tmp = pitch_lag.wrapping_sub(23);
                if tmp < 36 {
                    tmp = 36;
                }
                f.pitch_lag[i] = f.pitch_lag[i].wrapping_add(tmp as i16);
            }
            pitch_lag = f.pitch_lag[i] as u32;
        }
    }

    fn unpack_filter(&mut self) {
        for i in 0..14 {
            self.lpc_filter[i] = DSS_SP_FILTER_CB[i][self.fparam.filter_idx[i] as usize] as i32;
        }
        if self.variable_rate {
            self.lpc_filter[13] =
                DSS_SP_VR_FILTER_CB13[self.fparam.filter_idx[13] as usize] as i32;
        }
    }

    fn convert_coeffs(lpc_filter: &[i32; 14], coeffs: &mut [i32; 15]) {
        coeffs[0] = 0x2000;
        for a in 0..14 {
            let a_plus = a + 1;
            coeffs[a_plus] = lpc_filter[a] >> 2;
            if a_plus / 2 >= 1 {
                for i in 1..=a_plus / 2 {
                    let coeff_1 = coeffs[i];
                    let coeff_2 = coeffs[a_plus - i];
                    let tmp = dss_sp_formula(coeff_1, lpc_filter[a], coeff_2);
                    coeffs[i] = clip_int16(tmp);
                    let tmp = dss_sp_formula(coeff_2, lpc_filter[a], coeff_1);
                    coeffs[a_plus - i] = clip_int16(tmp);
                }
            }
        }
    }

    fn add_pulses(vector_buf: &mut [i32; 72], sf: &DssSpSubframe) {
        for i in 0..7 {
            let v = (DSS_SP_FIXED_CB_GAIN[sf.gain as usize] as i32
                * DSS_SP_PULSE_VAL[sf.pulse_val[i] as usize] as i32
                + 0x4000)
                >> 15;
            vector_buf[sf.pulse_pos[i] as usize] = vector_buf[sf.pulse_pos[i] as usize]
                .wrapping_add(v);
        }
    }

    fn gen_noise(noise_seed: &mut u16, vector: &mut [i32; 72], gain: i32) {
        for v in vector.iter_mut() {
            *noise_seed = noise_seed.wrapping_mul(0x209).wrapping_add(0x103);
            *v = (*noise_seed as i16 as i32).wrapping_mul(gain) >> 14;
        }
    }

    fn gen_exc(vector: &mut [i32; 72], prev_exc: &[i32; 187], pitch_lag: i32, gain: i32) {
        if pitch_lag < 72 {
            for i in 0..72 {
                vector[i] = prev_exc[(pitch_lag - i as i32 % pitch_lag) as usize];
            }
        } else {
            for i in 0..72 {
                vector[i] = prev_exc[(pitch_lag - i as i32) as usize];
            }
        }
        for v in vector.iter_mut() {
            *v = clip_int16(gain.wrapping_mul(*v) >> 11);
        }
    }

    fn scale_vector(vec: &mut [i32], bits: i32, size: usize) {
        if bits < 0 {
            for v in vec.iter_mut().take(size) {
                *v >>= -bits;
            }
        } else {
            for v in vec.iter_mut().take(size) {
                *v = v.wrapping_mul(1 << bits);
            }
        }
    }

    fn update_buf(hist: &mut [i32; 72], vector: &mut [i32; 187]) {
        for i in (1..=114).rev() {
            vector[i + 72] = vector[i];
        }
        for i in 0..72 {
            vector[72 - i] = hist[i];
        }
    }

    fn shift_sq_sub(filter_buf: &[i32; 15], error_buf: &mut [i32; 15], dst: &mut [i32; 72]) {
        for a in 0..72 {
            let mut tmp: u32 = dst[a].wrapping_mul(filter_buf[0]) as u32;
            for i in (1..=14).rev() {
                tmp = tmp.wrapping_sub((error_buf[i] as u32).wrapping_mul(filter_buf[i] as u32));
            }
            for i in (1..=14).rev() {
                error_buf[i] = error_buf[i - 1];
            }
            let tmp = ((tmp.wrapping_add(4096)) as i32) >> 13;
            error_buf[1] = tmp;
            dst[a] = clip_int16(tmp);
        }
    }

    fn shift_sq_add(filter_buf: &[i32; 15], audio_buf: &mut [i32; 15], dst: &mut [i32; 72]) {
        for a in 0..72 {
            let mut tmp: i32 = 0;
            audio_buf[0] = dst[a];
            for i in (0..=14).rev() {
                tmp = tmp.wrapping_add(audio_buf[i].wrapping_mul(filter_buf[i]));
            }
            for i in (1..=14).rev() {
                audio_buf[i] = audio_buf[i - 1];
            }
            tmp = tmp.wrapping_add(4096) >> 13;
            dst[a] = clip_int16(tmp);
        }
    }

    fn vec_mult(src: &[i32; 15], dst: &mut [i32; 15], mult: &[u16; 15]) {
        dst[0] = src[0];
        for i in 1..15 {
            dst[i] = (src[i].wrapping_mul(mult[i] as i32).wrapping_add(0x4000)) >> 15;
        }
    }

    fn get_normalize_bits(vector_buf: &[i32; 72], size: i16) -> i32 {
        let mut val: u32 = 1;
        for v in vector_buf.iter().take(size as usize) {
            val |= v.wrapping_abs() as u32;
        }
        let mut max_val: i32 = 0;
        while val <= 0x4000 {
            max_val += 1;
            val = val.wrapping_mul(2);
        }
        max_val
    }

    fn vector_sum(&self, size: usize) -> i32 {
        let mut sum: i32 = 0;
        for v in self.vector_buf.iter().take(size) {
            sum = sum.wrapping_add(v.wrapping_abs());
        }
        sum
    }

    fn sf_synthesis(&mut self, mut lpc_filter: i32, dst: &mut [i32], size: usize) {
        let mut tmp_buf = [0i32; 15];
        let mut noise = [0i32; 72];
        let mut vsum_2: i32 = 0;
        let mut vsum_1: i32 = 0;

        if size > 0 {
            vsum_1 = self.vector_sum(size);
            if vsum_1 > 0xFFFFF {
                vsum_1 = 0xFFFFF;
            }
        }

        let normalize_bits = Self::get_normalize_bits(&self.vector_buf, size as i16);

        Self::scale_vector(&mut self.vector_buf, normalize_bits - 3, size);
        Self::scale_vector(&mut self.audio_buf, normalize_bits, 15);
        Self::scale_vector(&mut self.err_buf1, normalize_bits, 15);

        let v36 = self.err_buf1[1];

        Self::vec_mult(&self.filter, &mut tmp_buf, &BINARY_DECREASING_ARRAY);
        Self::shift_sq_add(&tmp_buf, &mut self.audio_buf, &mut self.vector_buf);

        Self::vec_mult(&self.filter, &mut tmp_buf, &DSS_SP_UNC_DECREASING_ARRAY);
        Self::shift_sq_sub(&tmp_buf, &mut self.err_buf1, &mut self.vector_buf);

        lpc_filter >>= 1;
        if lpc_filter >= 0 {
            lpc_filter = 0;
        }
        if size > 1 {
            for i in (1..size).rev() {
                let tmp = dss_sp_formula(self.vector_buf[i], lpc_filter, self.vector_buf[i - 1]);
                self.vector_buf[i] = clip_int16(tmp);
            }
        }
        let tmp = dss_sp_formula(self.vector_buf[0], lpc_filter, v36);
        self.vector_buf[0] = clip_int16(tmp);

        Self::scale_vector(&mut self.vector_buf, -normalize_bits, size);
        Self::scale_vector(&mut self.audio_buf, -normalize_bits, 15);
        Self::scale_vector(&mut self.err_buf1, -normalize_bits, 15);

        if size > 0 {
            vsum_2 = self.vector_sum(size);
        }

        let mut tmp = if vsum_2 >= 0x40 {
            (vsum_1 << 11).wrapping_div(vsum_2)
        } else {
            1
        };

        let bias = ((409i32.wrapping_mul(tmp)) >> 15).wrapping_shl(15);
        tmp = (bias.wrapping_add(32358i32.wrapping_mul(self.noise_state))) >> 15;
        noise[0] = clip_int16(tmp);
        for i in 1..size {
            tmp = (bias.wrapping_add(32358i32.wrapping_mul(noise[i - 1]))) >> 15;
            noise[i] = clip_int16(tmp);
        }

        self.noise_state = noise[size - 1];
        for i in 0..size {
            let tmp = self.vector_buf[i].wrapping_mul(noise[i]) >> 11;
            dst[i] = clip_int16(tmp);
        }
    }

    fn update_state(&mut self, dst: &mut [i32]) {
        let mut offset: usize = 6;
        let mut counter = 0usize;
        let mut a = 0usize;

        for i in 0..6 {
            self.excitation[i] = self.excitation[288 + i];
        }
        for i in 0..72 * SUBFRAMES {
            self.excitation[6 + i] = dst[i];
        }

        loop {
            let mut tmp: i32 = 0;
            for i in 0..6 {
                tmp = tmp.wrapping_add(
                    self.excitation[offset].wrapping_mul(DSS_SP_SINC[a + i * 11]),
                );
                offset = offset.wrapping_sub(1);
            }
            offset += 7;
            tmp >>= 15;
            dst[counter] = clip_int16(tmp);
            counter += 1;
            a = (a + 1) % 11;
            if a == 0 {
                offset += 1;
            }
            if offset >= self.excitation.len() {
                break;
            }
        }
    }

    fn decode_one_frame(&mut self, dst: &mut [i16; DSS_SP_SAMPLE_COUNT], src: &[u8]) {
        self.unpack_coeffs(src);
        self.unpack_filter();
        Self::convert_coeffs(&self.lpc_filter, &mut self.filter);

        for j in 0..SUBFRAMES {
            if self.noise_frame {
                let gain = DSS_SP_NOISE_GAIN[self.fparam.sf_adaptive_gain[j] as usize] as i32;
                Self::gen_noise(&mut self.noise_seed, &mut self.vector_buf, gain);
            } else {
                let lag = self.fparam.pitch_lag[j] as i32;
                let gain =
                    DSS_SP_ADAPTIVE_GAIN[self.fparam.sf_adaptive_gain[j] as usize] as i32;
                Self::gen_exc(&mut self.vector_buf, &self.history, lag, gain);
                Self::add_pulses(&mut self.vector_buf, &self.fparam.sf[j]);
                Self::update_buf(&mut self.vector_buf, &mut self.history);
                for i in 0..72 {
                    self.vector_buf[i] = self.history[72 - i];
                }
            }

            Self::shift_sq_sub(&self.filter, &mut self.err_buf2, &mut self.vector_buf);

            let lpc0 = self.lpc_filter[0];
            let mut wb = self.working_buffer[j];
            self.sf_synthesis(lpc0, &mut wb, 72);
            self.working_buffer[j] = wb;
        }

        let mut flat = [0i32; 72 * SUBFRAMES];
        for (j, wb) in self.working_buffer.iter().enumerate() {
            flat[j * 72..j * 72 + 72].copy_from_slice(wb);
        }
        self.update_state(&mut flat);
        for i in 0..DSS_SP_SAMPLE_COUNT {
            dst[i] = clip_int16(flat[i]) as i16;
        }
    }
}

/// DSS SP decoder (`ff_dss_sp_decoder`).
#[derive(Debug)]
pub struct DssSpDecoder {
    ctx: DssSpContext,
    extradata: Vec<u8>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for DssSpDecoder {
    fn default() -> Self {
        Self {
            ctx: DssSpContext::default(),
            extradata: Vec::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl DssSpDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn variable_rate(&self) -> bool {
        !self.extradata.is_empty() && self.extradata[0] == DSS_ACODEC_DSS_SP_VR
    }
}

impl Decoder for DssSpDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.extradata = par.extradata.clone();
        let vr = self.variable_rate();
        self.ctx.reset(vr);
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
                let data = pkt.data();
                if data.len() < DSS_SP_FRAME_SIZE {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut samples = [0i16; DSS_SP_SAMPLE_COUNT];
                self.ctx.decode_one_frame(&mut samples, data);
                let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
                let mut frame = AVFrame::new();
                frame.format = AV_SAMPLE_FMT_S16;
                frame.nb_samples = DSS_SP_SAMPLE_COUNT as i32;
                frame.ch_layout = AVChannelLayout {
                    order: 1,
                    nb_channels: 1,
                    mask: 4,
                    map: Vec::new(),
                };
                frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
                frame.linesize[0] = bytes.len() as i32;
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

    fn flush(&mut self) {
        let vr = self.variable_rate();
        self.ctx.reset(vr);
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DSS_SP
    }

    fn name(&self) -> &'static str {
        "dss_sp"
    }
}

mod dss_data {
    #![allow(clippy::unreadable_literal)]

    pub const DSS_SP_COMBINATORIAL_TABLE: [[u32; 72]; 8] = [
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71],
        [0, 0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120, 136, 153, 171, 190, 210, 231, 253, 276, 300, 325, 351, 378, 406, 435, 465, 496, 528, 561, 595, 630, 666, 703, 741, 780, 820, 861, 903, 946, 990, 1035, 1081, 1128, 1176, 1225, 1275, 1326, 1378, 1431, 1485, 1540, 1596, 1653, 1711, 1770, 1830, 1891, 1953, 2016, 2080, 2145, 2211, 2278, 2346, 2415, 2485],
        [0, 0, 0, 1, 4, 10, 20, 35, 56, 84, 120, 165, 220, 286, 364, 455, 560, 680, 816, 969, 1140, 1330, 1540, 1771, 2024, 2300, 2600, 2925, 3276, 3654, 4060, 4495, 4960, 5456, 5984, 6545, 7140, 7770, 8436, 9139, 9880, 10660, 11480, 12341, 13244, 14190, 15180, 16215, 17296, 18424, 19600, 20825, 22100, 23426, 24804, 26235, 27720, 29260, 30856, 32509, 34220, 35990, 37820, 39711, 41664, 43680, 45760, 47905, 50116, 52394, 54740, 57155],
        [0, 0, 0, 0, 1, 5, 15, 35, 70, 126, 210, 330, 495, 715, 1001, 1365, 1820, 2380, 3060, 3876, 4845, 5985, 7315, 8855, 10626, 12650, 14950, 17550, 20475, 23751, 27405, 31465, 35960, 40920, 46376, 52360, 58905, 66045, 73815, 82251, 91390, 101270, 111930, 123410, 135751, 148995, 163185, 178365, 194580, 211876, 230300, 249900, 270725, 292825, 316251, 341055, 367290, 395010, 424270, 455126, 487635, 521855, 557845, 595665, 635376, 677040, 720720, 766480, 814385, 864501, 916895, 971635],
        [0, 0, 0, 0, 0, 1, 6, 21, 56, 126, 252, 462, 792, 1287, 2002, 3003, 4368, 6188, 8568, 11628, 15504, 20349, 26334, 33649, 42504, 53130, 65780, 80730, 98280, 118755, 142506, 169911, 201376, 237336, 278256, 324632, 376992, 435897, 501942, 575757, 658008, 749398, 850668, 962598, 1086008, 1221759, 1370754, 1533939, 1712304, 1906884, 2118760, 2349060, 2598960, 2869685, 3162510, 3478761, 3819816, 4187106, 4582116, 5006386, 5461512, 5949147, 6471002, 7028847, 7624512, 8259888, 8936928, 9657648, 10424128, 11238513, 12103014, 13019909],
        [0, 0, 0, 0, 0, 0, 1, 7, 28, 84, 210, 462, 924, 1716, 3003, 5005, 8008, 12376, 18564, 27132, 38760, 54264, 74613, 100947, 134596, 177100, 230230, 296010, 376740, 475020, 593775, 736281, 906192, 1107568, 1344904, 1623160, 1947792, 2324784, 2760681, 3262623, 3838380, 4496388, 5245786, 6096454, 7059052, 8145060, 9366819, 10737573, 12271512, 13983816, 15890700, 18009460, 20358520, 22957480, 25827165, 28989675, 32468436, 36288252, 40475358, 45057474, 50063860, 55525372, 61474519, 67945521, 74974368, 82598880, 90858768, 99795696, 109453344, 119877472, 131115985, 143218999],
        [0, 0, 0, 0, 0, 0, 0, 1, 8, 36, 120, 330, 792, 1716, 3432, 6435, 11440, 19448, 31824, 50388, 77520, 116280, 170544, 245157, 346104, 480700, 657800, 888030, 1184040, 1560780, 2035800, 2629575, 3365856, 4272048, 5379616, 6724520, 8347680, 10295472, 12620256, 15380937, 18643560, 22481940, 26978328, 32224114, 38320568, 45379620, 53524680, 62891499, 73629072, 85900584, 99884400, 115775100, 133784560, 154143080, 177100560, 202927725, 231917400, 264385836, 300674088, 341149446, 386206920, 436270780, 491796152, 553270671, 621216192, 696190560, 778789440, 869648208, 969443904, 1078897248, 1198774720, 1329890705],
    ];
    pub const DSS_SP_FILTER_CB: [[i16; 32]; 14] = [
        [-32653, -32587, -32515, -32438, -32341, -32216, -32062, -31881, -31665, -31398, -31080, -30724, -30299, -29813, -29248, -28572, -27674, -26439, -24666, -22466, -19433, -16133, -12218, -7783, -2834, 1819, 6544, 11260, 16050, 20220, 24774, 28120],
        [-27503, -24509, -20644, -17496, -14187, -11277, -8420, -5595, -3013, -624, 1711, 3880, 5844, 7774, 9739, 11592, 13364, 14903, 16426, 17900, 19250, 20586, 21803, 23006, 24142, 25249, 26275, 27300, 28359, 29249, 30118, 31183],
        [-27827, -24208, -20943, -17781, -14843, -11848, -9066, -6297, -3660, -910, 1918, 5025, 8223, 11649, 15086, 18423, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [-17128, -11975, -8270, -5123, -2296, 183, 2503, 4707, 6798, 8945, 11045, 13239, 15528, 18248, 21115, 24785, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [-21557, -17280, -14286, -11644, -9268, -7087, -4939, -2831, -691, 1407, 3536, 5721, 8125, 10677, 13721, 17731, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [-15030, -10377, -7034, -4327, -1900, 364, 2458, 4450, 6422, 8374, 10374, 12486, 14714, 16997, 19626, 22954, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [-16155, -12362, -9698, -7460, -5258, -3359, -1547, 219, 1916, 3599, 5299, 6994, 8963, 11226, 13716, 16982, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [-14742, -9848, -6921, -4648, -2769, -1065, 499, 2083, 3633, 5219, 6857, 8580, 10410, 12672, 15561, 20101, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [-11099, -7014, -3855, -1025, 1680, 4544, 7807, 11932, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [-9060, -4570, -1381, 1419, 4034, 6728, 9865, 14149, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [-12450, -7985, -4596, -1734, 961, 3629, 6865, 11142, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [-11831, -7404, -4010, -1096, 1606, 4291, 7386, 11482, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [-13404, -9250, -5995, -3312, -890, 1594, 4464, 8198, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [-11239, -7220, -4040, -1406, 971, 3321, 6006, 9697, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ];
    pub const DSS_SP_FIXED_CB_GAIN: [u16; 64] = [
        0, 4, 8, 13, 17, 22, 26, 31,
        35, 40, 44, 48, 53, 58, 63, 69,
        76, 83, 91, 99, 109, 119, 130, 142,
        155, 170, 185, 203, 222, 242, 265, 290,
        317, 346, 378, 414, 452, 494, 540, 591,
        646, 706, 771, 843, 922, 1007, 1101, 1204,
        1316, 1438, 1572, 1719, 1879, 2053, 2244, 2453,
        2682, 2931, 3204, 3502, 3828, 4184, 4574, 5000,
    ];
    pub const DSS_SP_PULSE_VAL: [i16; 8] = [
        -31182, -22273, -13364, -4455, 4455, 13364, 22273, 31182,
    ];
    pub const BINARY_DECREASING_ARRAY: [u16; 15] = [
        32767, 16384, 8192, 4096, 2048, 1024, 512, 256,
        128, 64, 32, 16, 8, 4, 2,
    ];
    pub const DSS_SP_UNC_DECREASING_ARRAY: [u16; 15] = [
        32767, 26214, 20972, 16777, 13422, 10737, 8590, 6872,
        5498, 4398, 3518, 2815, 2252, 1801, 1441,
    ];
    pub const DSS_SP_ADAPTIVE_GAIN: [u16; 32] = [
        102, 231, 360, 488, 617, 746, 875, 1004,
        1133, 1261, 1390, 1519, 1648, 1777, 1905, 2034,
        2163, 2292, 2421, 2550, 2678, 2807, 2936, 3065,
        3194, 3323, 3451, 3580, 3709, 3838, 3967, 4096,
    ];
    pub const DSS_SP_VR_FILTER_CB13: [i16; 4] = [
        -8166, -2419, 1997, 6705,
    ];
    pub const DSS_SP_NOISE_GAIN: [u8; 32] = [
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 20, 22, 24, 26, 28,
        30, 34, 40, 46, 52, 60, 72, 84,
    ];
    pub const DSS_SP_SINC: [i32; 67] = [
        262, 293, 323, 348, 356, 336, 269, 139,
        -67, -358, -733, -1178, -1668, -2162, -2607, -2940,
        -3090, -2986, -2562, -1760, -541, 1110, 3187, 5651,
        8435, 11446, 14568, 17670, 20611, 23251, 25460, 27125,
        28160, 28512, 28160, 27125, 25460, 23251, 20611, 17670,
        14568, 11446, 8435, 5651, 3187, 1110, -541, -1760,
        -2562, -2986, -3090, -2940, -2607, -2162, -1668, -1178,
        -733, -358, -67, 139, 269, 336, 356, 348,
        323, 293, 262,
    ];
}
