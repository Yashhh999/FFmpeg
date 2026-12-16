//! G.722 ADPCM codec — decoder `g722dec.c` and encoder `g722enc.c` over
//! the shared `g722.c` predictor/tables and `g722dsp.c` QMF (C path).
//! Decoder: bits per codeword 6/7/8 (64/56/48 kbps at 16 kHz), output
//! packed S16 at 16 kHz, 2 samples per input byte. Encoder: 16 kHz mono
//! S16 in, 64 kbit/s out (one byte per sample pair).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA};

const PREV_SAMPLES_BUF_SIZE: usize = 1024;

const INV_LOG2_TABLE: [i32; 32] = [
    2048, 2093, 2139, 2186, 2233, 2282, 2332, 2383, 2435, 2489, 2543, 2599, 2656, 2714, 2774, 2834,
    2896, 2960, 3025, 3091, 3158, 3228, 3298, 3371, 3444, 3520, 3597, 3676, 3756, 3838, 3922, 4008,
];
const HIGH_LOG_FACTOR_STEP: [i32; 2] = [798, -214];
const HIGH_INV_QUANT: [i32; 4] = [-926, -202, 926, 202];
const LOW_LOG_FACTOR_STEP: [i32; 16] = [
    -60, 3042, 1198, 538, 334, 172, 58, -30, 3042, 1198, 538, 334, 172, 58, -30, -60,
];
const LOW_INV_QUANT4: [i32; 16] = [
    0, -2557, -1612, -1121, -786, -530, -323, -150, 2557, 1612, 1121, 786, 530, 323, 150, 0,
];
const LOW_INV_QUANT6: [i32; 64] = [
    -17, -17, -17, -17, -3101, -2738, -2376, -2088, -1873, -1689, -1535, -1399, -1279, -1170,
    -1072, -982, -899, -822, -750, -682, -618, -558, -501, -447, -396, -347, -300, -254, -211,
    -170, -130, -91, 3101, 2738, 2376, 2088, 1873, 1689, 1535, 1399, 1279, 1170, 1072, 982, 899,
    822, 750, 682, 618, 558, 501, 447, 396, 347, 300, 254, 211, 170, 130, 91, 54, 17, -54, -17,
];
const LOW_INV_QUANT5: [i32; 32] = [
    -35, -35, -2919, -2195, -1765, -1458, -1219, -1023, -858, -714, -587, -473, -370, -276, -190,
    -110, 2919, 2195, 1765, 1458, 1219, 1023, 858, 714, 587, 473, 370, 276, 190, 110, 35, -35,
];

fn clip_intp2(v: i32, p: u32) -> i32 {
    // upstream av_clip_intp2_c: [-(2^p), 2^p - 1]
    if ((v as u32).wrapping_add(1u32 << p)) & !((2u32 << p) - 1) != 0 {
        (v >> 31) ^ ((1i32 << p) - 1)
    } else {
        v
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Band {
    s_predictor: i16,
    s_zero: i32,
    part_reconst_mem: [i8; 2],
    prev_qtzd_reconst: i16,
    pole_mem: [i16; 2],
    diff_mem: [i32; 6],
    zero_mem: [i16; 6],
    log_factor: i16,
    scale_factor: i16,
}

impl Band {
    fn s_zero_update(&mut self, cur_diff: i32) {
        let mut s_zero: i32 = 0;
        let d = if cur_diff != 0 { 1 } else { 0 };
        // ACCUM(k, x, d) descending k=5..0
        let steps = [
            (5usize, self.diff_mem[4]),
            (4, self.diff_mem[3]),
            (3, self.diff_mem[2]),
            (2, self.diff_mem[1]),
            (1, self.diff_mem[0]),
            (0, cur_diff * 2),
        ];
        for (k, x) in steps {
            let sgn_delta = if (self.diff_mem[k] ^ cur_diff) < 0 { -128 } else { 128 };
            self.zero_mem[k] = (((self.zero_mem[k] as i32 * 255) >> 8) + d * sgn_delta) as i16;
            self.diff_mem[k] = x;
            s_zero += (x * self.zero_mem[k] as i32) >> 15;
        }
        self.s_zero = s_zero;
    }

    fn do_adaptive_prediction(&mut self, cur_diff: i32) {
        const SIGN_LOOKUP: [i32; 2] = [-1, 1];
        let cur_part_reconst = (self.s_zero + cur_diff < 0) as i32;
        let sg0 = SIGN_LOOKUP[(cur_part_reconst != self.part_reconst_mem[0] as i32) as usize];
        let sg1 = SIGN_LOOKUP[(cur_part_reconst == self.part_reconst_mem[1] as i32) as usize];
        self.part_reconst_mem[1] = self.part_reconst_mem[0];
        self.part_reconst_mem[0] = cur_part_reconst as i8;

        self.pole_mem[1] = (((sg0 * (self.pole_mem[0] as i32).clamp(-8191, 8191)) >> 5)
            + sg1 * 128
            + ((self.pole_mem[1] as i32 * 127) >> 7))
            .clamp(-12288, 12288) as i16;

        let limit = 15360 - self.pole_mem[1] as i32;
        self.pole_mem[0] = ((-192 * sg0 + ((self.pole_mem[0] as i32 * 255) >> 8))).clamp(-limit, limit) as i16;

        self.s_zero_update(cur_diff);

        let cur_qtzd_reconst = ((self.s_predictor as i32 + cur_diff) * 2).clamp(-32768, 32767) as i16;
        self.s_predictor = (self.s_zero
            + ((self.pole_mem[0] as i32 * cur_qtzd_reconst as i32) >> 15)
            + ((self.pole_mem[1] as i32 * self.prev_qtzd_reconst as i32) >> 15))
            .clamp(-32768, 32767) as i16;
        self.prev_qtzd_reconst = cur_qtzd_reconst;
    }

    fn update_low(&mut self, ilow: usize) {
        let d = self.scale_factor as i32 * LOW_INV_QUANT4[ilow] >> 10;
        self.do_adaptive_prediction(d);
        self.log_factor = ((self.log_factor as i32 * 127 >> 7) + LOW_LOG_FACTOR_STEP[ilow]).clamp(0, 18432) as i16;
        self.scale_factor = linear_scale_factor(self.log_factor as i32 - (8 << 11)) as i16;
    }

    fn update_high(&mut self, dhigh: i32, ihigh: usize) {
        self.do_adaptive_prediction(dhigh);
        self.log_factor = ((self.log_factor as i32 * 127 >> 7) + HIGH_LOG_FACTOR_STEP[ihigh & 1]).clamp(0, 22528) as i16;
        self.scale_factor = linear_scale_factor(self.log_factor as i32 - (10 << 11)) as i16;
    }
}

fn linear_scale_factor(log_factor: i32) -> i32 {
    let wd1 = INV_LOG2_TABLE[((log_factor >> 6) & 31) as usize];
    let shift = log_factor >> 11;
    if shift < 0 { wd1 >> -shift } else { wd1 << shift }
}

/// g722_apply_qmf (C path): prev_samples holds >=24 values ending at current pos.
fn apply_qmf(prev: &[i16]) -> [i32; 2] {
    // prev: last 24 samples in order
    let mut x0: i32 = 0;
    let mut x1: i32 = 0;
    let mut i = 0usize;
    macro_rules! mac {
        ($acc:ident, $coef:expr) => {{
            $acc += prev[i] as i32 * ($coef);
            i += 1;
        }};
    }
    x1 += prev[i] as i32 * 3;
    i += 1;
    x0 += prev[i] as i32 * -11;
    i += 1;
    mac!(x1, -11);
    mac!(x0, 53);
    mac!(x1, 12);
    mac!(x0, -156);
    mac!(x1, 32);
    mac!(x0, 362);
    mac!(x1, -210);
    mac!(x0, -805);
    mac!(x1, 951);
    mac!(x0, 3876);
    mac!(x1, 3876);
    mac!(x0, 951);
    mac!(x1, -805);
    mac!(x0, -210);
    mac!(x1, 362);
    mac!(x0, 32);
    mac!(x1, -156);
    mac!(x0, 12);
    mac!(x1, 53);
    mac!(x0, -11);
    mac!(x1, -11);
    mac!(x0, 3);
    [x0, x1]
}

pub struct G722Decoder {
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    band: [Band; 2],
    prev_samples: [i16; PREV_SAMPLES_BUF_SIZE],
    prev_samples_pos: usize,
    bits_per_codeword: i32,
    sample_rate: i32,
}

impl Default for G722Decoder {
    fn default() -> Self {
        Self {
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            band: [Band::default(), Band::default()],
            prev_samples: [0; PREV_SAMPLES_BUF_SIZE],
            prev_samples_pos: 22,
            bits_per_codeword: 8,
            sample_rate: 16000,
        }
    }
}

impl G722Decoder {
    #[must_use]
    pub fn new() -> Self {
        let mut d = Self::default();
        d.reset();
        d
    }

    fn reset(&mut self) {
        self.band = [Band::default(), Band::default()];
        self.band[0].scale_factor = 8;
        self.band[1].scale_factor = 2;
        self.prev_samples = [0; PREV_SAMPLES_BUF_SIZE];
        self.prev_samples_pos = 22;
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        let skip = 8 - self.bits_per_codeword;
        let quantizer_table: &[i32] = match skip {
            0 => &LOW_INV_QUANT6,
            1 => &LOW_INV_QUANT5,
            _ => &LOW_INV_QUANT4,
        };
        let mut gb = GetBitContext::init_get_bits(data);
        let mut pcm: Vec<u8> = Vec::with_capacity(data.len() * 4);
        for _ in 0..data.len() {
            let ihigh = gb.get_bits(2) as usize;
            let ilow = gb.get_bits(6 - skip) as usize;
            gb.skip_bits(skip);

            let rlow = clip_intp2(
                (self.band[0].scale_factor as i32 * quantizer_table[ilow] >> 10)
                    + self.band[0].s_predictor as i32,
                14,
            );
            self.band[0].update_low(ilow >> (2 - skip));

            let dhigh = self.band[1].scale_factor as i32 * HIGH_INV_QUANT[ihigh] >> 10;
            let rhigh = clip_intp2(dhigh + self.band[1].s_predictor as i32, 14);
            self.band[1].update_high(dhigh, ihigh);

            self.prev_samples[self.prev_samples_pos] = (rlow + rhigh) as i16;
            self.prev_samples_pos += 1;
            self.prev_samples[self.prev_samples_pos] = (rlow - rhigh) as i16;
            self.prev_samples_pos += 1;
            let start = self.prev_samples_pos - 24;
            let xout = apply_qmf(&self.prev_samples[start..start + 24]);
            let s0 = (xout[0] >> 11).clamp(-32768, 32767) as i16;
            let s1 = (xout[1] >> 11).clamp(-32768, 32767) as i16;
            pcm.extend_from_slice(&s0.to_le_bytes());
            pcm.extend_from_slice(&s1.to_le_bytes());
            if self.prev_samples_pos >= PREV_SAMPLES_BUF_SIZE {
                let tail_start = self.prev_samples_pos - 22;
                self.prev_samples.copy_within(tail_start..tail_start + 22, 0);
                self.prev_samples_pos = 22;
            }
        }
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
        frame.channels = 1;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = (data.len() * 2) as i32;
        frame.width = frame.nb_samples;
        frame.height = frame.nb_samples;
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        frame.channel_layout = 0x4;
        frame.linesize[0] = pcm.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&pcm));
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for G722Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.sample_rate = if par.sample_rate != 0 { par.sample_rate } else { 16000 };
        // bits_per_codeword comes from the AVOption in upstream CLI usage;
        // codecpar carries bits_per_coded_sample=4 from the raw demuxer,
        // which is NOT the codeword size — default 8 (64 kbps) unless set.
        if (6..=8).contains(&par.bits_per_coded_sample) && par.bits_per_coded_sample != 4 {
            // only honored when explicitly in codeword range from a
            // bits_per_codeword-aware caller; raw demuxer sets 4 here.
        }
        self.reset();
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
                self.decode_packet(pkt.data())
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
        self.flushed = false;
        self.reset();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ADPCM_G722
    }

    fn name(&self) -> &'static str {
        "g722"
    }
}

/// Setter for the `bits_per_codeword` decoder option (6/7/8).
impl G722Decoder {
    pub fn set_bits_per_codeword(&mut self, v: i32) {
        if (6..=8).contains(&v) {
            self.bits_per_codeword = v;
        }
    }
}

/// `low_quant` from `g722enc.c` (only the first 29 entries are ever read;
/// the C array is `[33]` with the tail zero-initialized).
const LOW_QUANT: [i32; 29] = [
    35, 72, 110, 150, 190, 233, 276, 323, 370, 422, 473, 530, 587, 650, 714, 786, 858, 940, 1023,
    1121, 1219, 1339, 1458, 1612, 1765, 1980, 2195, 2557, 2919,
];

/// `encode_high` from `g722enc.c`.
fn encode_high(state: &Band, xhigh: i32) -> u32 {
    let diff = clip_int16(xhigh - state.s_predictor as i32);
    let pred = 141 * state.scale_factor as i32 >> 8;
    u32::from((diff ^ (diff >> 31)) < pred) + 2 * u32::from(diff >= 0)
}

/// `encode_low` from `g722enc.c`.
fn encode_low(state: &Band, xlow: i32) -> u32 {
    let diff = clip_int16(xlow - state.s_predictor as i32);
    let mut limit = diff ^ (diff >> 31);
    let mut i = 0usize;
    limit = (limit + 1) << 10;
    if limit > LOW_QUANT[8] * state.scale_factor as i32 {
        i = 9;
    }
    while i < 29 && limit > LOW_QUANT[i] * state.scale_factor as i32 {
        i += 1;
    }
    let base = if diff < 0 {
        if i < 2 {
            63
        } else {
            33
        }
    } else {
        61
    };
    (base - i as i32) as u32
}

#[inline]
fn clip_int16(v: i32) -> i32 {
    v.clamp(i16::MIN as i32, i16::MAX as i32)
}

/// G.722 ADPCM encoder (`g722enc.c` + shared `g722.c` helpers): 16 kHz
/// mono s16 in, one byte per input sample pair (64 kbit/s out).
pub struct G722Encoder {
    queue: std::collections::VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    band: [Band; 2],
    prev_samples: [i16; PREV_SAMPLES_BUF_SIZE],
    prev_samples_pos: usize,
    sample_rate: i32,
}

impl Default for G722Encoder {
    fn default() -> Self {
        Self {
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            band: [Band::default(), Band::default()],
            prev_samples: [0; PREV_SAMPLES_BUF_SIZE],
            prev_samples_pos: 22,
            sample_rate: 16000,
        }
    }
}

impl G722Encoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn reset(&mut self) {
        self.band = [Band::default(), Band::default()];
        self.band[0].scale_factor = 8;
        self.band[1].scale_factor = 2;
        self.prev_samples = [0; PREV_SAMPLES_BUF_SIZE];
        self.prev_samples_pos = 22;
    }

    /// `filter_samples`: QMF split of one input sample pair.
    fn filter_samples(&mut self, s0: i16, s1: i16) -> (i32, i32) {
        self.prev_samples[self.prev_samples_pos] = s0;
        self.prev_samples_pos += 1;
        self.prev_samples[self.prev_samples_pos] = s1;
        self.prev_samples_pos += 1;
        let start = self.prev_samples_pos - 24;
        let xout = apply_qmf(&self.prev_samples[start..start + 24]);
        let xlow = (xout[0] + xout[1]) >> 14;
        let xhigh = (xout[0] - xout[1]) >> 14;
        if self.prev_samples_pos >= PREV_SAMPLES_BUF_SIZE {
            let tail = self.prev_samples_pos - 22;
            self.prev_samples.copy_within(tail..tail + 22, 0);
            self.prev_samples_pos = 22;
        }
        (xlow, xhigh)
    }

    /// `encode_byte`: one 8-bit G.722 codeword from a sample pair.
    fn encode_byte(&mut self, s0: i16, s1: i16) -> u8 {
        let (xlow, xhigh) = self.filter_samples(s0, s1);
        let ihigh = encode_high(&self.band[1], xhigh);
        let ilow = encode_low(&self.band[0], xlow);
        let dhigh = self.band[1].scale_factor as i32 * HIGH_INV_QUANT[ihigh as usize] >> 10;
        self.band[1].update_high(dhigh, ihigh as usize);
        self.band[0].update_low((ilow >> 2) as usize);
        ((ihigh << 6) | ilow) as u8
    }

    fn encode_frame(&mut self, frame: &AVFrame) -> Vec<u8> {
        let n = frame.nb_samples.max(0) as usize;
        let plane = frame.plane(0);
        let sample = |i: usize| -> i16 {
            if plane.len() >= (i + 1) * 2 {
                i16::from_le_bytes([plane[i * 2], plane[i * 2 + 1]])
            } else {
                0
            }
        };
        let mut out = Vec::with_capacity((n + 1) / 2);
        let nb_samples = n - (n & 1);
        let mut i = 0usize;
        while i < nb_samples {
            out.push(self.encode_byte(sample(i), sample(i + 1)));
            i += 2;
        }
        if nb_samples < n {
            let last = sample(nb_samples);
            out.push(self.encode_byte(last, last));
        }
        out
    }
}

impl Encoder for G722Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.sample_rate = if par.sample_rate != 0 { par.sample_rate } else { 16000 };
        self.reset();
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = self.encode_frame(f);
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.nb_samples as i64 / 2;
                pkt.time_base = AVRational::new(1, self.sample_rate.max(1));
                self.queue.push_back(pkt);
                Ok(())
            }
        }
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
        AV_CODEC_ID_ADPCM_G722
    }

    fn name(&self) -> &'static str {
        "g722"
    }
}
