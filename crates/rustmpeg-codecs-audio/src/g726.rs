//! G.726 ADPCM decoder — port of `libavcodec/g726.c` decode path.
//! Mono only, 11-bit float arithmetic reproduced literally with
//! wrapping i32 where C relies on wraparound. Encoder not ported.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA};

#[derive(Debug, Clone, Copy, Default)]
struct Float11 {
    sign: u8,
    exp: u8,
    mant: u8,
}

fn av_log2_16bit(mut v: u32) -> u32 {
    // libavutil/log2_tab: index of highest set bit (v>0 assumed by callers guarding 0)
    if v == 0 {
        return 0;
    }
    let mut n = 0;
    while v > 1 {
        v >>= 1;
        n += 1;
    }
    n
}

fn i2f(i_in: i32, f: &mut Float11) {
    let mut i = i_in;
    f.sign = (i < 0) as u8;
    if f.sign != 0 {
        i = i.wrapping_neg();
    }
    f.exp = (av_log2_16bit(i as u32) + (i != 0) as u32) as u8;
    f.mant = if i != 0 { ((i << 6) >> f.exp) as u8 } else { 1 << 5 };
}

fn mult(f1: &Float11, f2: &Float11) -> i16 {
    let exp = f1.exp as i32 + f2.exp as i32;
    let mut res = (((f1.mant as i32 * f2.mant as i32) + 0x30) >> 4);
    res = if exp > 19 { res << (exp - 19) } else { res >> (19 - exp) };
    (if f1.sign ^ f2.sign != 0 { -res } else { res }) as i16
}

fn sgn(v: i32) -> i32 {
    if v < 0 { -1 } else { 1 }
}

fn clip(v: i32, lo: i32, hi: i32) -> i32 {
    v.clamp(lo, hi)
}
fn clip_intp2(v: i32, bits: u32) -> i32 {
    // upstream av_clip_intp2_c: clip to [-(2^p), 2^p - 1]
    if ((v as u32).wrapping_add(1u32 << bits)) & !((2u32 << bits) - 1) != 0 {
        (v >> 31) ^ ((1i32 << bits) - 1)
    } else {
        v
    }
}

struct Tables {
    quant: &'static [i32],
    iquant: &'static [i16],
    w: &'static [i16],
    f: &'static [u8],
}

const QUANT16: [i32; 2] = [260, i32::MAX];
const IQUANT16: [i16; 4] = [116, 365, 365, 116];
const W16: [i16; 4] = [-22, 439, 439, -22];
const F16: [u8; 4] = [0, 7, 7, 0];

const QUANT24: [i32; 4] = [7, 217, 330, i32::MAX];
const IQUANT24: [i16; 8] = [i16::MIN, 135, 273, 373, 373, 273, 135, i16::MIN];
const W24: [i16; 8] = [-4, 30, 137, 582, 582, 137, 30, -4];
const F24: [u8; 8] = [0, 1, 2, 7, 7, 2, 1, 0];

const QUANT32: [i32; 8] = [-125, 79, 177, 245, 299, 348, 399, i32::MAX];
const IQUANT32: [i16; 16] = [
    i16::MIN, 4, 135, 213, 273, 323, 373, 425, 425, 373, 323, 273, 213, 135, 4, i16::MIN,
];
const W32: [i16; 16] = [
    -12, 18, 41, 64, 112, 198, 355, 1122, 1122, 355, 198, 112, 64, 41, 18, -12,
];
const F32: [u8; 16] = [0, 0, 0, 1, 1, 1, 3, 7, 7, 3, 1, 1, 1, 0, 0, 0];

const QUANT40: [i32; 16] = [
    -122, -16, 67, 138, 197, 249, 297, 338, 377, 412, 444, 474, 501, 527, 552, i32::MAX,
];
const IQUANT40: [i16; 32] = [
    i16::MIN, -66, 28, 104, 169, 224, 274, 318, 358, 395, 429, 459, 488, 514, 539, 566, 566, 539,
    514, 488, 459, 429, 395, 358, 318, 274, 224, 169, 104, 28, -66, i16::MIN,
];
const W40: [i16; 32] = [
    14, 14, 24, 39, 40, 41, 58, 100, 141, 179, 219, 280, 358, 440, 529, 696, 696, 529, 440, 358,
    280, 219, 179, 141, 100, 58, 41, 40, 39, 24, 14, 14,
];
const F40: [u8; 32] = [
    0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 6, 6, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0,
];

const POOL: [Tables; 4] = [
    Tables { quant: &QUANT16, iquant: &IQUANT16, w: &W16, f: &F16 },
    Tables { quant: &QUANT24, iquant: &IQUANT24, w: &W24, f: &F24 },
    Tables { quant: &QUANT32, iquant: &IQUANT32, w: &W32, f: &F32 },
    Tables { quant: &QUANT40, iquant: &IQUANT40, w: &W40, f: &F40 },
];

#[derive(Debug, Clone)]
struct G726State {
    tbls: usize,
    sr: [Float11; 2],
    dq: [Float11; 6],
    a: [i32; 2],
    b: [i32; 6],
    pk: [i32; 2],
    ap: i32,
    yu: i32,
    yl: i32,
    dms: i32,
    dml: i32,
    td: i32,
    se: i32,
    sez: i32,
    y: i32,
    code_size: i32,
    little_endian: bool,
}

impl Default for G726State {
    fn default() -> Self {
        Self {
            tbls: 2,
            sr: [Float11::default(); 2],
            dq: [Float11::default(); 6],
            a: [0; 2],
            b: [0; 6],
            pk: [1; 2],
            ap: 0,
            yu: 544,
            yl: 34816,
            dms: 0,
            dml: 0,
            td: 0,
            se: 0,
            sez: 0,
            y: 544,
            code_size: 4,
            little_endian: false,
        }
    }
}

impl G726State {
    fn reset(&mut self) {
        self.tbls = (self.code_size - 2) as usize;
        for a in &mut self.sr {
            a.mant = 1 << 5;
            a.sign = 0;
            a.exp = 0;
        }
        for a in &mut self.dq {
            a.mant = 1 << 5;
            a.sign = 0;
            a.exp = 0;
        }
        self.pk = [1, 1];
        self.a = [0, 0];
        self.b = [0; 6];
        self.ap = 0;
        self.yu = 544;
        self.yl = 34816;
        self.dms = 0;
        self.dml = 0;
        self.td = 0;
        self.se = 0;
        self.sez = 0;
        self.y = 544;
    }

    fn inverse_quant(&self, i: u8) -> i32 {
        let t = &POOL[self.tbls];
        let dql = t.iquant[i as usize] as i32 + (self.y >> 2);
        let dex = (dql >> 7) & 0xf;
        let dqt = (1 << 7) + (dql & 0x7f);
        if dql < 0 { 0 } else { (dqt << dex) >> 7 }
    }

    fn decode_sample(&mut self, code_in: u8) -> i16 {
        let t = &POOL[self.tbls];
        let cs = self.code_size;
        let i_sig = (code_in >> (cs - 1)) as i32;
        let mut dq = self.inverse_quant(code_in);
        let ylint = self.yl >> 15;
        let ylfrac = (self.yl >> 10) & 0x1f;
        let thr2 = if ylint > 9 { 0x1f << 10 } else { (0x20 + ylfrac) << ylint };
        let tr = self.td == 1 && dq > ((3 * thr2) >> 2);
        if i_sig != 0 {
            dq = -dq;
        }
        let re_signal = (self.se.wrapping_add(dq)) as i16 as i32;

        let pk0 = if self.sez + dq != 0 { sgn(self.sez + dq) } else { 0 };
        let dq0 = if dq != 0 { sgn(dq) } else { 0 };
        if tr {
            self.a = [0, 0];
            self.b = [0; 6];
        } else {
            let fa1 = clip_intp2((-self.a[0] * self.pk[0] * pk0) >> 5, 8);
            self.a[1] += 128 * pk0 * self.pk[1] + fa1 - (self.a[1] >> 7);
            self.a[1] = clip(self.a[1], -12288, 12288);
            self.a[0] += 64 * 3 * pk0 * self.pk[0] - (self.a[0] >> 8);
            let lim = 15360 - self.a[1];
            self.a[0] = clip(self.a[0], -lim, lim);
            for i in 0..6 {
                self.b[i] += 128 * dq0 * sgn(-(self.dq[i].sign as i32)) - (self.b[i] >> 8);
            }
        }

        self.pk[1] = self.pk[0];
        self.pk[0] = if pk0 != 0 { pk0 } else { 1 };
        self.sr[1] = self.sr[0];
        i2f(re_signal, &mut self.sr[0]);
        for i in (1..6).rev() {
            self.dq[i] = self.dq[i - 1];
        }
        i2f(dq, &mut self.dq[0]);
        self.dq[0].sign = i_sig as u8;

        self.td = if self.a[1] < -11776 { 1 } else { 0 };

        let fi = t.f[code_in as usize] as i32;
        self.dms += (fi << 4) + ((-self.dms) >> 5);
        self.dml += (fi << 4) + ((-self.dml) >> 7);
        if tr {
            self.ap = 256;
        } else {
            self.ap += (-self.ap) >> 4;
            if self.y <= 1535 || self.td != 0 || ((self.dms << 2) - self.dml).abs() >= (self.dml >> 3) {
                self.ap += 0x20;
            }
        }

        self.yu = clip(self.y + t.w[code_in as usize] as i32 + ((-self.y) >> 5), 544, 5120);
        self.yl += self.yu + ((-self.yl) >> 6);

        let al = if self.ap >= 256 { 1 << 6 } else { self.ap >> 2 };
        self.y = (self.yl + (self.yu - (self.yl >> 6)) * al) >> 6;

        self.se = 0;
        let mut f = Float11::default();
        for i in 0..6 {
            let bi = self.b[i];
            i2f(bi >> 2, &mut f);
            self.se += mult(&f, &self.dq[i]) as i32;
        }
        self.sez = self.se >> 1;
        for i in 0..2 {
            let ai = self.a[i];
            i2f(ai >> 2, &mut f);
            self.se += mult(&f, &self.sr[i]) as i32;
        }
        self.se >>= 1;

        clip(re_signal * 4, -0xffff, 0xffff) as i16
    }
}

pub struct G726Decoder {
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    state: G726State,
    codec_id: i32,
    sample_rate: i32,
}

impl G726Decoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        let little_endian = codec_id == AV_CODEC_ID_ADPCM_G726LE;
        Self {
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            state: G726State {
                little_endian,
                ..Default::default()
            },
            codec_id,
            sample_rate: 8000,
        }
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        let cs = self.state.code_size;
        let out_samples = (data.len() * 8) / cs as usize;
        let mut gb = GetBitContext::init_get_bits(data);
        let mut pcm: Vec<u8> = Vec::with_capacity(out_samples * 2);
        for _ in 0..out_samples {
            let code = if self.state.little_endian {
                gb.get_bits_le(cs) as u8
            } else {
                gb.get_bits(cs) as u8
            };
            let v = self.state.decode_sample(code);
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
        frame.channels = 1;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = out_samples as i32;
        frame.width = out_samples as i32;
        frame.height = out_samples as i32;
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        frame.channel_layout = 0x4;
        frame.linesize[0] = pcm.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&pcm));
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for G726Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.ch_layout.nb_channels > 1 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let cs = par.bits_per_coded_sample;
        if !(2..=5).contains(&cs) {
            return Err(-22);
        }
        self.state.code_size = cs;
        self.state.reset();
        self.sample_rate = if par.sample_rate != 0 { par.sample_rate } else { 8000 };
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
        self.state.reset();
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        if self.codec_id == AV_CODEC_ID_ADPCM_G726LE {
            "g726le"
        } else {
            "g726"
        }
    }
}
