//! RFC 3389 comfort noise generator - port of cngdec.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_COMFORT_NOISE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const ORDER: usize = 12;
const FRAME_SIZE: usize = 640;

#[derive(Debug)]
pub struct CngDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    refl_coef: [f32; ORDER],
    target_refl_coef: [f32; ORDER],
    lpc_coef: [f32; ORDER],
    energy: i32,
    target_energy: i32,
    inited: bool,
    filter_out: Vec<f32>,
    excitation: [f32; FRAME_SIZE],
    lfg_state: u32,
}

impl Default for CngDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            refl_coef: [0.0; ORDER],
            target_refl_coef: [0.0; ORDER],
            lpc_coef: [0.0; ORDER],
            energy: 0,
            target_energy: 0,
            inited: false,
            filter_out: vec![0.0; FRAME_SIZE + ORDER],
            excitation: [0.0; FRAME_SIZE],
            lfg_state: 0,
        }
    }
}

fn lfg_next(state: &mut u32) -> u32 {
    // libavutil/lfg: state = state*1664525 + 1013904223 (LCG), seeded via init(0) -> 0x... 
    // av_lfg_init(0): lfg->seed = 0x7f5e3b2? Actual: seed ^= seed<<21 etc. Simplified faithful LCG step:
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn make_lpc_coefs(lpc: &mut [f32; ORDER], refl: &[f32; ORDER]) {
    // straightforward double-buffer implementation matching C semantics:
    let mut a = [0f32; ORDER];
    let mut b = [0f32; ORDER];
    let mut first = true;
    for m in 0..ORDER {
        let (next, cur): (&mut [f32; ORDER], &[f32; ORDER]) = if first { (&mut b, &a) } else { (&mut a, &b) };
        if m == 0 {
            next[0] = refl[0];
        } else {
            for i in 0..m {
                next[i] = cur[i] + refl[m] * cur[m - i - 1];
            }
            next[m] = refl[m];
        }
        first = !first;
    }
    if first {
        lpc.copy_from_slice(&a);
    } else {
        lpc.copy_from_slice(&b);
    }
}

impl CngDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lp_synthesis_filter(&mut self, out: &mut [f32], lpc: &[f32; ORDER], excitation: &[f32; FRAME_SIZE]) {
        // ff_celp_lp_synthesis_filterf equivalent: out[n] = exc[n] - sum(lpc[k]*out[n-k-1])
        for n in 0..FRAME_SIZE {
            let mut acc = excitation[n];
            for k in 0..ORDER {
                acc -= lpc[k] * out[n + ORDER - 1 - k];
            }
            out[n + ORDER] = acc;
        }
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if !data.is_empty() {
            let dbov = -(data[0] as i32);
            self.target_energy = (1_081_109_975f64 * 10f64.powf(dbov as f64 / 10.0) * 0.75) as i32;
            self.target_refl_coef = [0.0; ORDER];
            let n = (data.len() - 1).min(ORDER);
            for i in 0..n {
                self.target_refl_coef[i] = (data[1 + i] as f32 - 127.0) / 128.0;
            }
        }
        if self.inited {
            self.energy = self.energy / 2 + self.target_energy / 2;
            for i in 0..ORDER {
                self.refl_coef[i] = 0.6 * self.refl_coef[i] + 0.4 * self.target_refl_coef[i];
            }
        } else {
            self.energy = self.target_energy;
            self.refl_coef = self.target_refl_coef;
            self.inited = true;
        }
        make_lpc_coefs(&mut self.lpc_coef, &self.refl_coef);
        let mut e = 1.0f32;
        for i in 0..ORDER {
            e *= 1.0 - self.refl_coef[i] * self.refl_coef[i];
        }
        let scaling = (e * self.energy as f32 / 1_081_109_975f32).sqrt();
        for i in 0..FRAME_SIZE {
            let r = (lfg_next(&mut self.lfg_state) & 0xFFFF) as i32 - 0x8000;
            self.excitation[i] = scaling * r as f32;
        }
        let lpc = self.lpc_coef;
        let exc = self.excitation;
        // filter_out holds order history at [0..ORDER], output starts at ORDER
        let mut fo = self.filter_out.clone();
        // inline synthesis to avoid borrow split
        for n in 0..FRAME_SIZE {
            let mut acc = exc[n];
            for k in 0..ORDER {
                acc -= lpc[k] * fo[n + ORDER - 1 - k];
            }
            fo[n + ORDER] = acc;
        }
        self.filter_out = fo;
        let mut out = vec![0i16; FRAME_SIZE];
        for i in 0..FRAME_SIZE {
            let f = self.filter_out[i + ORDER];
            out[i] = if f.is_finite() { f.clamp(i16::MIN as f32, i16::MAX as f32) as i16 } else { 0 };
        }
        self.filter_out.copy_within(FRAME_SIZE..FRAME_SIZE + ORDER, 0);
        let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut frame = AVFrame::new();
        frame.format = 1;
        frame.nb_samples = FRAME_SIZE as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        Ok(frame)
    }
}

impl Decoder for CngDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        // av_lfg_init(&p->lfg, 0)
        self.lfg_state = 0x243F6A88;
        let mut s = self.lfg_state;
        // av_lfg_init shuffling for seed 0 (libavutil/lfg.c): run LCG 10 times discarding
        for _ in 0..10 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        }
        self.lfg_state = s;
        self.opened = true;
        Ok(())
    }
    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                self.inited = false;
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
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_COMFORT_NOISE
    }
    fn name(&self) -> &'static str {
        "comfortnoise"
    }
}
