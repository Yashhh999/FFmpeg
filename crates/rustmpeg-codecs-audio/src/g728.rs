//! G.728 decoder - port of g728dec.c + g728_template.c (release/9.1).

use crate::g728_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_G728;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

const IDIM: usize = 5;
const LPC: usize = 50;
const LPCW: usize = 10;
const LPCLG: usize = 10;
const NFRSZ: usize = 20;
const NONR: usize = 35;
const NONRLG: usize = 20;
const NUPDATE: usize = 4;
const NSBSZ: usize = LPC + NONR + NFRSZ;
const NSBGSZ: usize = LPCLG + NONRLG + NUPDATE;
const ATTEN: f32 = 0.75;
const GOFF: f32 = 32.0;

struct Statics {
    gq_db: [f32; 8],
    y_db: [f32; 128],
    wnr_r: [f32; NSBSZ],
    wnrg_r: [f32; NSBGSZ],
    facv_f: [f32; LPC],
}

fn statics() -> &'static Statics {
    static T: OnceLock<Statics> = OnceLock::new();
    T.get_or_init(|| {
        let mut gq_db = [0f32; 8];
        for i in 0..8 {
            gq_db[i] = 10.0 * (G728_AMPTABLE[i] * G728_AMPTABLE[i]).log10();
        }
        let mut y_db = [0f32; 128];
        for i in 0..128 {
            let mut e = 0f32;
            for j in 0..IDIM {
                let v = G728_CODETABLE[i][j] as f32 * (1.0 / 2048.0);
                e += v * v;
            }
            y_db[i] = 10.0 * (e / IDIM as f32).log10();
        }
        let mut wnr_r = [0f32; NSBSZ];
        for i in 0..NSBSZ {
            wnr_r[i] = G728_WNR[NSBSZ - 1 - i] as f32 * (1.0 / 32768.0);
        }
        let mut wnrg_r = [0f32; NSBGSZ];
        for i in 0..NSBGSZ {
            wnrg_r[i] = G728_WNRG[NSBGSZ - 1 - i] as f32 * (1.0 / 32768.0);
        }
        let mut facv_f = [0f32; LPC];
        for i in 0..LPC {
            facv_f[i] = G728_FACV[i] as f32 * (1.0 / 16384.0);
        }
        Statics { gq_db, y_db, wnr_r, wnrg_r, facv_f }
    })
}

fn compute_lpc_coefs(autoc: &[f32], start: i32, max_order: usize, lpc: &mut [f32], normalize: bool, err_ptr: &mut f32) -> bool {
    // Returns true on success (C returns 0); failure -> false.
    let mut err = 0f32;
    if normalize {
        if start == 0 {
            err = autoc[0];
        } else {
            err = *err_ptr;
        }
    }
    if err <= 0.0 && normalize && start == 0 && autoc[0] <= 0.0 {
        // C fail path only when fail flag set; g728 passes fail=1 in some calls via valid checks outside.
    }
    let mut i = start as usize;
    while i < max_order {
        let mut r = -autoc[i];
        // LPC_SRA_R(-autoc,5) with float type: identity (arithmetic shift only for fixed)
        if normalize {
            for j in 0..i {
                r -= lpc[j] * autoc[i - j - 1];
            }
            if err != 0.0 {
                r /= err;
            }
            err *= 1.0 - r * r;
        }
        lpc[i] = r;
        for j in 0..(i + 1) / 2 {
            let f = lpc[j];
            let b = lpc[i - 1 - j];
            lpc[j] = f + r * b;
            lpc[i - 1 - j] = b + r * f;
        }
        if err < 0.0 {
            return false;
        }
        i += 1;
    }
    *err_ptr = err;
    true
}

fn convolve(tgt: &mut [f32], src: &[f32], len: usize, n_incl: i32) {
    // C: for (; n>=0; n--) tgt[n] = scalarproduct(src, src-n, len)
    // src here is work+order pointer; src-n indexes backwards.
    let mut n = n_incl;
    while n >= 0 {
        let base = (n_incl - n) as usize;
        let _ = base;
        let mut acc = 0f32;
        let off = n as i32;
        for k in 0..len {
            let idx = (k as i32 + off) as usize;
            acc += src[k] * src[idx];
        }
        tgt[n as usize] = acc;
        n -= 1;
    }
}

fn hybrid_window(order: usize, n: usize, non_rec: usize, out: &mut [f32], hist: &[f32], out2: &mut [f32], window: &[f32]) -> bool {
    let total = order + n + non_rec;
    let aligned = ((total + 15) / 16) * 16;
    let mut work = vec![0f32; aligned];
    for i in 0..total.min(window.len()).min(hist.len()) {
        work[i] = window[i] * hist[i];
    }
    let mut buffer1 = vec![0f32; order + 1];
    let mut buffer2 = vec![0f32; order + 1];
    // convolve(buffer1, work+order, n, order): tgt[i] = sum_k src[k]*src[k + (order-i)]?? 
    // C convolve(tgt, src, len, n): for(;n>=0;n--) tgt[n]=dot(src, src-n, len) where src points into work+order.
    // dot reads src[0..len] and src[-n..len-n] relative to src pointer: src[-n] = work[order-n+k].
    let conv = |tgt: &mut [f32], base: usize, len: usize, order: usize, work: &[f32]| {
        let mut nn = order as i32;
        while nn >= 0 {
            let nu = nn as usize;
            let mut acc = 0f32;
            for k in 0..len {
                let a = work[base + k];
                let bidx = base as i32 - nn + k as i32;
                let b = if bidx >= 0 { work[bidx as usize] } else { 0.0 };
                acc += a * b;
            }
            tgt[nu] = acc;
            nn -= 1;
        }
    };
    conv(&mut buffer1, order, n, order, &work);
    conv(&mut buffer2, order + n, non_rec, order, &work);
    for i in 0..=order {
        out2[i] = out2[i] * ATTEN + buffer1[i];
        out[i] = out2[i] + buffer2[i];
    }
    out[0] *= 257.0 / 256.0;
    out[order] != 0.0
}

fn lp_synthesis(out_state: &mut [f32], coeffs: &[f32], input: &[f32]) {
    // ff_celp_lp_synthesis_filterf reference path (#if 0): out[n] = in[n] - sum coeffs[i]*out[n-i-1]
    // out_state is the full state buffer; output written at its end segment (caller passes sub-slice offset via separate handling).
    // Here out_state is exactly the output window starting at history; we implement generic recursion in decode loop instead.
    let _ = (out_state, coeffs, input);
}

#[derive(Debug)]
pub struct G728Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    valid: bool,
    a: [f32; LPC],
    sb: Vec<f32>,
    sbg: Vec<f32>,
    gp: [f32; 16],
    atmp: [f32; LPC],
    rexp: [f32; LPC + 1],
    rexpg: [f32; LPCLG + 1],
    r: [f32; LPC + 1],
    alpha: f32,
}

impl Default for G728Decoder {
    fn default() -> Self {
        let mut sbg = vec![0f32; NSBGSZ];
        for i in 0..NUPDATE {
            sbg[NSBGSZ - 1 - i] = -GOFF;
        }
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            valid: false,
            a: [0.0; LPC],
            sb: vec![0.0; NSBSZ],
            sbg,
            gp: [0.0; 16],
            atmp: [0.0; LPC],
            rexp: [0.0; LPC + 1],
            rexpg: [0.0; LPCLG + 1],
            r: [0.0; LPC + 1],
            alpha: 0.0,
        }
    }
}

impl G728Decoder {
    #[must_use]
    pub fn new() -> Self {
        let mut s = Self::default();
        s.gp[0] = -1.0;
        s
    }

    fn decode_frame_inner(&mut self, gb: &mut GetBitContext, dst: &mut [f32]) {
        let st = statics();
        let mut gstate_idx = NSBGSZ - 2;
        for idx in 0..NUPDATE {
            let statelpc_off = NSBSZ - NFRSZ + idx * IDIM;
            let mut gain_db = 0f32;
            for i in 0..LPCLG {
                gain_db -= self.gp[i] * self.sbg[gstate_idx - i];
            }
            gain_db = gain_db.clamp(-GOFF, 28.0);
            let is = gb.get_bits(7) as usize;
            let ig = gb.get_bits(3) as usize;
            let gain = (10f32).powf((gain_db + GOFF) * 0.05) * G728_AMPTABLE[ig] * (1.0 / 2048.0);
            let mut et = [0f32; IDIM];
            for i in 0..IDIM {
                et[i] = G728_CODETABLE[is][i] as f32 * gain;
            }
            // lp synthesis into sb segment statelpc (history already in sb before segment)
            for n in 0..IDIM {
                let mut acc = et[n];
                for k in 0..LPC {
                    acc -= self.a[k] * self.sb[statelpc_off + n - k - 1];
                }
                self.sb[statelpc_off + n] = acc;
            }
            for i in 0..IDIM {
                let v = self.sb[statelpc_off + i].clamp(-4095.0, 4095.0);
                self.sb[statelpc_off + i] = v;
                dst[idx * IDIM + i] = v * (1.0 / 4096.0);
            }
            gstate_idx += 1;
            let nv = (st.gq_db[ig] + st.y_db[is] + gain_db).max(-GOFF);
            self.sbg[gstate_idx] = nv;
            if idx == 0 {
                if self.valid {
                    let mut autoc = vec![0f32; LPC + 1];
                    autoc[0] = self.r[0];
                    for i in 1..=LPC {
                        autoc[i] = self.r[i];
                    }
                    let mut err = self.alpha;
                    let ok = compute_lpc_coefs(&autoc[1..], LPCW as i32, LPC, &mut self.atmp.clone(), true, &mut err);
                    let _ = ok;
                    // compute_lpc_coefs with start=LPCW: autoc offset semantics: C passes r+1 with i=LPCW.
                    let mut atmp2 = self.atmp;
                    let mut err2 = self.alpha;
                    if compute_lpc_coefs(&autoc, LPCW as i32, LPC, &mut atmp2, true, &mut err2) {
                        self.alpha = err2;
                        self.atmp = atmp2;
                        for i in 0..LPC {
                            self.atmp[i] *= st.facv_f[i];
                        }
                        self.valid = true;
                    } else {
                        self.valid = false;
                    }
                }
                let hist = self.sbg.clone();
                let mut out_r = self.r;
                let mut out2 = self.rexpg;
                let hw = hybrid_window(LPCLG, NUPDATE, NONRLG, &mut out_r, &hist, &mut out2, &st.wnrg_r.clone());
                self.r = out_r;
                self.rexpg = out2;
                if hw {
                    let mut gptmp = [0f32; LPCLG];
                    let mut err = self.alpha;
                    if compute_lpc_coefs(&self.r.clone(), 0, LPCLG, &mut gptmp, true, &mut err) {
                        self.alpha = err;
                        for i in 0..LPCLG {
                            self.gp[i] = gptmp[i] * G728_GAIN_BW_TAB[i];
                        }
                    }
                }
                self.sbg.copy_within(NUPDATE..NUPDATE + LPCLG + NONRLG, 0);
                gstate_idx = NSBGSZ - 1 - NUPDATE;
            } else if idx == 1 {
                if self.valid {
                    self.a.copy_from_slice(&self.atmp);
                }
            }
        }
        self.valid = false;
        let hist = self.sb.clone();
        let mut out_r = self.r;
        let mut out2 = self.rexp;
        if hybrid_window(LPC, NFRSZ, NONR, &mut out_r, &hist, &mut out2, &st.wnr_r.clone()) {
            let mut err = self.alpha;
            let mut atmp2 = self.atmp;
            if compute_lpc_coefs(&out_r.clone(), 0, LPCW, &mut atmp2, true, &mut err) {
                self.alpha = err;
                self.atmp = atmp2;
                self.valid = true;
            }
        }
        self.r = out_r;
        self.rexp = out2;
        self.sb.copy_within(NFRSZ..NFRSZ + LPC + NONR, 0);
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let nb_frames = data.len() / 5;
        if nb_frames == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = GetBitContext::init_get_bits(data);
        let mut samples = vec![0f32; nb_frames * 20];
        for i in 0..nb_frames {
            self.decode_frame_inner(&mut gb, &mut samples[i * 20..]);
        }
        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut frame = AVFrame::new();
        frame.format = 4;
        frame.format = rustmpeg_util::av_get_sample_fmt("flt");
        frame.nb_samples = samples.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        Ok(frame)
    }
}

impl Decoder for G728Decoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        let _ = statics();
        self.gp[0] = -1.0;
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
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_G728
    }
    fn name(&self) -> &'static str {
        "g728"
    }
}
