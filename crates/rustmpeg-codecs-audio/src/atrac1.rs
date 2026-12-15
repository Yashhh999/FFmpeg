//! ATRAC1 decoder (atrac1.c + atrac.c iqmf), clean-room port.
//! IMDCT is the direct f64 half-IMDCT (av_tx layout), scale -1/32768.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ATRAC1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const AT1_MAX_BFU: usize = 52;
const AT1_SU_SIZE: usize = 212;
const AT1_SU_SAMPLES: usize = 512;
const SAMPLES_PER_BAND: [usize; 3] = [128, 128, 256];
const MDCT_LONG_NBITS: [i32; 3] = [7, 7, 8];

const BFU_AMOUNT_TAB1: [usize; 8] = [20, 28, 32, 36, 40, 44, 48, 52];
const BFU_AMOUNT_TAB2: [i32; 4] = [0, 112, 176, 208];
const BFU_AMOUNT_TAB3: [i32; 8] = [0, 24, 36, 48, 72, 108, 132, 156];
const BFU_BANDS_T: [usize; 4] = [0, 20, 36, 52];
const SPECS_PER_BFU: [usize; 52] = [
    8, 8, 8, 8, 4, 4, 4, 4, 8, 8, 8, 8, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 7, 7, 7, 7, 9, 9, 9, 9, 10, 10, 10, 10,
    12, 12, 12, 12, 12, 12, 12, 12, 20, 20, 20, 20, 20, 20, 20, 20,
];
const BFU_START_LONG: [usize; 52] = [
    0, 8, 16, 24, 32, 36, 40, 44, 48, 56, 64, 72, 80, 86, 92, 98, 104, 110, 116, 122,
    128, 134, 140, 146, 152, 159, 166, 173, 180, 189, 198, 207, 216, 226, 236, 246,
    256, 268, 280, 292, 304, 316, 328, 340, 352, 372, 392, 412, 432, 452, 472, 492,
];
const BFU_START_SHORT: [usize; 52] = [
    0, 32, 64, 96, 8, 40, 72, 104, 12, 44, 76, 108, 20, 52, 84, 116, 26, 58, 90, 122,
    128, 160, 192, 224, 134, 166, 198, 230, 141, 173, 205, 237, 150, 182, 214, 246,
    256, 288, 320, 352, 384, 416, 448, 480, 268, 300, 332, 364, 396, 428, 460, 492,
];

const QMF_48TAP_HALF: [f32; 24] = [
    -0.00001461907, -0.00009205479, -0.000056157569, 0.00030117269,
    0.0002422519, -0.00085293897, -0.0005205574, 0.0020340169,
    0.00078333891, -0.0042153862, -0.00075614988, 0.0078402944,
    -0.000061169922, -0.01344162, 0.0024626821, 0.021736089,
    -0.007801671, -0.034090221, 0.01880949, 0.054326009,
    -0.043596379, -0.099384367, 0.13207909, 0.46424159,
];

fn sf_table() -> [f32; 64] {
    let mut t = [0f32; 64];
    for i in 0..64 {
        t[i] = (2f64).powf((i as f64 - 15.0) / 3.0) as f32;
    }
    t
}

fn qmf_window() -> [f32; 48] {
    let mut w = [0f32; 48];
    for i in 0..24 {
        let s = QMF_48TAP_HALF[i] * 2.0;
        w[i] = s;
        w[47 - i] = s;
    }
    w
}

fn imdct_half(inp: &[f32], out: &mut [f32], scale: f64) {
    let n = inp.len();
    let half = n / 2;
    let phase = std::f64::consts::PI / (4.0 * n as f64);
    for i in 0..half {
        let i_d = phase * (2.0 * n as f64 - 2.0 * i as f64 - 1.0);
        let i_u = phase * (3.0 * n as f64 + 2.0 * i as f64 + 1.0);
        let mut sd = 0.0f64;
        let mut su = 0.0f64;
        for (j, &x) in inp.iter().enumerate() {
            if x != 0.0 {
                let a = 2.0 * j as f64 + 1.0;
                sd += x as f64 * (a * i_d).cos();
                su += x as f64 * (a * i_u).cos();
            }
        }
        out[i] = (sd * scale) as f32;
        out[half + i] = (-su * scale) as f32;
    }
}

fn sine32() -> [f32; 32] {
    let mut w = [0f32; 32];
    for i in 0..32 {
        w[i] = (((i as f64 + 0.5) * std::f64::consts::PI / 64.0).sin()) as f32;
    }
    w
}

// vector_fmul_window(dst, src0, src1, win, len=16) with win = ff_sine_32
fn fmul_window(dst: &mut [f32], src0: &[f32], src1: &[f32], win: &[f32; 32], len: usize) {
    // C: dst += len; win += len; src0 += len;
    // for i=-len, j=len-1; i<0; i++, j--: dst[i] = s0*wj - s1*wi; dst[j] = s0*wi + s1*wj
    let mut dst_tmp = vec![0f32; 2 * len];
    for (k2, i) in (0..len).enumerate() {
        let ii = i as i32 - len as i32;
        let j = (len - 1 - k2) as i32;
        let s0 = src0[(len as i32 + ii) as usize];
        let s1 = src1[j as usize];
        let wi = win[(len as i32 + ii) as usize];
        let wj = win[(len as i32 + j) as usize]; // C: win advanced by len before loop
        dst_tmp[(len as i32 + ii) as usize] = s0 * wj - s1 * wi;
        dst_tmp[j as usize + len] = s0 * wi + s1 * wj;
    }
    dst[..2 * len].copy_from_slice(&dst_tmp);
}

#[derive(Clone)]
struct SuCtx {
    log2_block_count: [usize; 3],
    num_bfus: usize,
    spectrum: [Vec<f32>; 2],
    fst_qmf_delay: [f32; 46],
    snd_qmf_delay: [f32; 46],
    last_qmf_delay: Vec<f32>,
}

pub struct Atrac1Decoder {
    channels: usize,
    sus: Vec<SuCtx>,
    spec: Vec<f32>,
    bands: Vec<f32>, // [low 256 | mid 256 | high 512] flat, C-style spill semantics
    sf_tab: [f32; 64],
    qmf_win: [f32; 48],
    sine32: [f32; 32],
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    sample_rate: i32,
}

impl Default for Atrac1Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Atrac1Decoder {
    pub fn new() -> Self {
        Atrac1Decoder {
            channels: 0,
            sus: Vec::new(),
            spec: vec![0.0; AT1_SU_SAMPLES],
            bands: vec![0.0; 1024],
            sf_tab: sf_table(),
            qmf_win: qmf_window(),
            sine32: sine32(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            sample_rate: 44100,
        }
    }

    fn imdct_block(&mut self, ch: usize) -> Result<(), i32> {
        let mut ref_pos = 0usize;
        let mut pos = 0usize;
        for band in 0..3usize {
            let band_samples = SAMPLES_PER_BAND[band];
            let log2_block_count = self.sus[ch].log2_block_count[band];
            let num_blocks = 1usize << log2_block_count;
            let (block_size, nbits) = if num_blocks == 1 {
                let bs = band_samples >> log2_block_count;
                let nb = MDCT_LONG_NBITS[band] - log2_block_count as i32;
                if nb != 5 && nb != 7 && nb != 8 {
                    return Err(AVERROR_INVALIDDATA);
                }
                (bs, nb)
            } else {
                (32usize, 5i32)
            };
            let tsize = (1usize << nbits) as usize;
            let mut start_pos = 0usize;
            // prev_buf into spectrum[1]
            let mut prev_off = ref_pos + band_samples - 16;
            let mut prev_is_spec1 = true;
            for j in 0..num_blocks {
                let rev_spec = band == 2; // IDX_HIGH_BAND
                let mut spec_in: Vec<f32> = self.spec[pos..pos + tsize].to_vec();
                if rev_spec {
                    spec_in.reverse();
                }
                let mut out_blk = vec![0f32; tsize];
                imdct_half(&spec_in, &mut out_blk, -1.0 / 32768.0);
                let prev_vals: Vec<f32> = if prev_is_spec1 {
                    self.sus[ch].spectrum[1][prev_off..prev_off + 16].to_vec()
                } else {
                    self.sus[ch].spectrum[0][prev_off..prev_off + 16].to_vec()
                };
                self.sus[ch].spectrum[0][ref_pos + start_pos..ref_pos + start_pos + tsize]
                    .copy_from_slice(&out_blk);
                let cur_vals: Vec<f32> = self.sus[ch].spectrum[0][ref_pos + start_pos..ref_pos + start_pos + 16].to_vec();
                let mut win_out = vec![0f32; 32];
                fmul_window(&mut win_out, &prev_vals, &cur_vals, &self.sine32, 16);
                {
                    let base = [0usize, 256, 512][band];
                    self.bands[base + start_pos..base + start_pos + 32].copy_from_slice(&win_out);
                }
                prev_off = ref_pos + start_pos + 16;
                prev_is_spec1 = false;
                start_pos += block_size;
                pos += block_size;
                let _ = j;
            }
            if num_blocks == 1 {
                let src: Vec<f32> = self.sus[ch].spectrum[0][ref_pos + 16..ref_pos + 16 + 240].to_vec();
                {
                    let base = [0usize, 256, 512][band];
                    self.bands[base + 32..base + 32 + 240].copy_from_slice(&src);
                }
            }
            ref_pos += band_samples;
        }
        self.sus[ch].spectrum.swap(0, 1);
        Ok(())
    }

    fn iqmf(qmf_win: &[f32; 48], inlo: &[f32], inhi: &[f32], n_in: usize, delay: &mut [f32; 46]) -> Vec<f32> {
        let mut temp = vec![0f32; 46 + 2 * n_in];
        temp[..46].copy_from_slice(delay);
        let mut p3 = 46usize;
        let mut i = 0usize;
        while i < n_in {
            temp[p3 + 2 * i] = inlo[i] + inhi[i];
            temp[p3 + 2 * i + 1] = inlo[i] - inhi[i];
            temp[p3 + 2 * i + 2] = inlo[i + 1] + inhi[i + 1];
            temp[p3 + 2 * i + 3] = inlo[i + 1] - inhi[i + 1];
            i += 2;
        }
        let mut out = vec![0f32; 2 * n_in];
        let mut p1 = 0usize;
        let mut o = 0usize;
        for _ in 0..n_in {
            let (mut s1, mut s2) = (0f32, 0f32);
            let mut k = 0usize;
            while k < 48 {
                s1 += temp[p1 + k] * qmf_win[k];
                s2 += temp[p1 + k + 1] * qmf_win[k + 1];
                k += 2;
            }
            out[o] = s2;
            out[o + 1] = s1;
            p1 += 2;
            o += 2;
        }
        delay.copy_from_slice(&temp[n_in * 2..n_in * 2 + 46]);
        out
    }

    fn subband_synthesis(&mut self, ch: usize) -> Vec<f32> {
        let low: Vec<f32> = self.bands[0..128].to_vec();
        let mid: Vec<f32> = self.bands[256..256 + 128].to_vec();
        let high: Vec<f32> = self.bands[512..512 + 256].to_vec();
        let temp = {
            let su = &mut self.sus[ch];
            Self::iqmf(&self.qmf_win, &low, &mid, 128, &mut su.fst_qmf_delay)
        };
        let (delayed_high, ) = {
            let su = &mut self.sus[ch];
            su.last_qmf_delay.copy_within(256..256 + 39, 0);
            su.last_qmf_delay[39..39 + 256].copy_from_slice(&high);
            (su.last_qmf_delay.clone(),)
        };
        let out = {
            let su = &mut self.sus[ch];
            Self::iqmf(&self.qmf_win.clone(), &temp, &delayed_high[..256], 256, &mut su.snd_qmf_delay)
        };
        out
    }

    fn parse_bsm(gb: &mut GetBitContext, out: &mut [usize; 3]) -> Result<(), i32> {
        for i in 0..2 {
            let v = gb.get_bits(2) as i32;
            if v & 1 != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            out[i] = (2 - v) as usize;
        }
        let v = gb.get_bits(2) as i32;
        if v != 0 && v != 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        out[2] = (3 - v) as usize;
        gb.skip_bits(2);
        Ok(())
    }

    fn unpack_dequant(&mut self, gb: &mut GetBitContext, ch: usize) -> Result<(), i32> {
        let su = &mut self.sus[ch];
        su.num_bfus = BFU_AMOUNT_TAB1[gb.get_bits(3) as usize];
        let mut bits_used: i32 = su.num_bfus as i32 * 10 + 32
            + BFU_AMOUNT_TAB2[gb.get_bits(2) as usize]
            + (BFU_AMOUNT_TAB3[gb.get_bits(3) as usize] << 1);
        let mut idwls = [0u8; AT1_MAX_BFU];
        let mut idsfs = [0u8; AT1_MAX_BFU];
        for i in 0..su.num_bfus {
            idwls[i] = gb.get_bits(4) as u8;
        }
        for i in 0..su.num_bfus {
            idsfs[i] = gb.get_bits(6) as u8;
        }
        let log2_block_count = su.log2_block_count;
        let mut spec = vec![0f32; AT1_SU_SAMPLES];
        for band in 0..3 {
            for bfu in BFU_BANDS_T[band]..BFU_BANDS_T[band + 1] {
                let num_specs = SPECS_PER_BFU[bfu];
                let word_len = (idwls[bfu] as i32) * 2;
                let scale_factor = self.sf_tab[idsfs[bfu] as usize];
                bits_used += word_len * num_specs as i32;
                if bits_used > (AT1_SU_SIZE * 8) as i32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let pos = if log2_block_count[band] != 0 {
                    BFU_START_SHORT[bfu]
                } else {
                    BFU_START_LONG[bfu]
                };
                if word_len > 0 {
                    let max_quant = 1.0f32 / ((1 << (word_len - 1)) - 1) as f32;
                    for i in 0..num_specs {
                        let v = gb.get_sbits(word_len) as f32;
                        spec[pos + i] = v * scale_factor * max_quant;
                    }
                } else {
                    for i in 0..num_specs {
                        spec[pos + i] = 0.0;
                    }
                }
            }
        }
        self.spec = spec;
        Ok(())
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        let channels = self.channels;
        if data.len() < AT1_SU_SIZE * channels {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut planes: Vec<Vec<f32>> = Vec::new();
        for ch in 0..channels {
            let mut gb = GetBitContext::init_get_bits(&data[AT1_SU_SIZE * ch..(ch + 1) * AT1_SU_SIZE]);
            let mut lbc = [0usize; 3];
            Self::parse_bsm(&mut gb, &mut lbc)?;
            self.sus[ch].log2_block_count = lbc;
            self.unpack_dequant(&mut gb, ch)?;
            self.imdct_block(ch)?;
            planes.push(self.subband_synthesis(ch));
        }
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::av_get_sample_fmt("fltp");
        frame.nb_samples = AT1_SU_SAMPLES as i32;
        frame.channels = channels as i32;
        frame.sample_rate = self.sample_rate;
        for (i, p) in planes.iter().enumerate() {
            let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
            frame.linesize[i] = bytes.len() as i32;
        }
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for Atrac1Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels;
        if channels < 1 || channels > 8 {
            return Err(-22);
        }
        if par.block_align <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.channels = channels as usize;
        self.sample_rate = if par.sample_rate > 0 { par.sample_rate } else { 44100 };
        self.sus = (0..channels as usize)
            .map(|_| SuCtx {
                log2_block_count: [0; 3],
                num_bfus: 0,
                spectrum: [vec![0.0; AT1_SU_SAMPLES], vec![0.0; AT1_SU_SAMPLES]],
                fst_qmf_delay: [0.0; 46],
                snd_qmf_delay: [0.0; 46],
                last_qmf_delay: vec![0.0; 256 + 39],
            })
            .collect();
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
                let data = pkt.data().to_vec();
                self.decode_packet(&data)
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            return Ok(f);
        }
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ATRAC1
    }

    fn name(&self) -> &'static str {
        "atrac1"
    }
}
