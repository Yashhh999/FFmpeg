//! Wavesynth pseudo-codec - literal port of `libavcodec/ffwavesynth.c`.
//!
//! Extradata defines a set of intervals (sine tones and pink noise) that are
//! summed together; each 12-byte packet requests `[timestamp, duration)`.
//! All arithmetic is integer except the initial sine lookup table
//! (`floor(32767 * sin(2*pi*i/16384))`), exactly like upstream.
//!
//! Output is packed signed 16-bit (`s16`).

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::manual_clamp,
    clippy::needless_range_loop
)]
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FFWAVESYNTH;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AVBuffer, AVChannelLayout, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame,
    AVPacket,
};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)` (`EINVAL` = 22 on the supported platforms).
const AVERROR_EINVAL: i32 = -22;
/// `AVERROR(ENOMEM)` (`ENOMEM` = 12).
const AVERROR_ENOMEM: i32 = -12;

const SIN_BITS: u32 = 14;
const WS_MAX_CHANNELS: usize = 32;
const INF_TS: i64 = 0x7FFF_FFFF_FFFF_FFFF;
const PINK_UNIT: usize = 128;

const LCG_A: u32 = 1_284_865_837;
const LCG_C: u32 = 4_150_755_663;

/// `MKTAG(a, b, c, d)`.
const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

const WS_SINE: u32 = mktag(b'S', b'I', b'N', b'E');
const WS_NOISE: u32 = mktag(b'N', b'O', b'I', b'S');

/// `struct ws_interval`.
#[derive(Clone, Copy, Default)]
struct WsInterval {
    ts_start: i64,
    ts_end: i64,
    phi0: u64,
    dphi0: u64,
    ddphi: u64,
    amp0: u64,
    damp: u64,
    phi: u64,
    dphi: u64,
    amp: u64,
    channels: u32,
    ty: u32,
    next: i32,
}

/// `lcg_next`.
fn lcg_next(s: &mut u32) -> u32 {
    *s = s.wrapping_mul(LCG_A).wrapping_add(LCG_C);
    *s
}

/// `lcg_seek`.
fn lcg_seek(s: &mut u32, mut dt: u32) {
    let mut a = LCG_A;
    let mut c = LCG_C;
    let mut t = *s;
    while dt != 0 {
        if dt & 1 != 0 {
            t = a.wrapping_mul(t).wrapping_add(c);
        }
        c = c.wrapping_mul(a.wrapping_add(1)); // coefficients for a double step
        a = a.wrapping_mul(a);
        dt >>= 1;
    }
    *s = t;
}

/// `frac64`: `(1<<64) * a / b`, without overflow, if a < b.
fn frac64(mut a: u64, b: u64) -> u64 {
    let mut r = 0u64;
    if b < 1u64 << 32 {
        a <<= 32;
        return ((a / b) << 32) | (((a % b) << 32) / b);
    }
    if b < 1u64 << 48 {
        for _ in 0..4 {
            a <<= 16;
            r = (r << 16) | (a / b);
            a %= b;
        }
        return r;
    }
    for i in (0..64).rev() {
        if a >= 1u64 << 63 || a << 1 >= b {
            r |= 1u64 << i;
            a = (a << 1).wrapping_sub(b);
        } else {
            a <<= 1;
        }
    }
    r
}

/// `phi_at`.
fn phi_at(inp: &WsInterval, ts: i64) -> u64 {
    let dt = (ts as u64).wrapping_sub(inp.ts_start as u64);
    let dt2 = if dt & 1 != 0 {
        dt.wrapping_mul((dt.wrapping_sub(1)) >> 1)
    } else {
        (dt >> 1).wrapping_mul(dt.wrapping_sub(1))
    };
    inp.phi0
        .wrapping_add(dt.wrapping_mul(inp.dphi0))
        .wrapping_add(dt2.wrapping_mul(inp.ddphi))
}

/// Position of a "pointer to `next`" in the interval list: `None` is the
/// `cur_inter` head, `Some(i)` is `inter[i].next` (mirrors the C `int *`).
type Link = Option<usize>;

fn set_link(inter: &mut [WsInterval], head: &mut i32, link: Link, value: i32) {
    match link {
        None => *head = value,
        Some(i) => inter[i].next = value,
    }
}

/// Wavesynth decoder (`ff_ffwavesynth_decoder`).
pub struct WavesynthDecoder {
    cur_ts: i64,
    next_ts: i64,
    sin: Vec<i32>,
    inter: Vec<WsInterval>,
    dither_state: u32,
    pink_state: u32,
    pink_pool: [i32; PINK_UNIT],
    pink_need: u32,
    pink_pos: u32,
    cur_inter: i32,
    next_inter: i32,
    sample_rate: i32,
    channels: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for WavesynthDecoder {
    fn default() -> Self {
        Self {
            cur_ts: 0,
            next_ts: 0,
            sin: Vec::new(),
            inter: Vec::new(),
            dither_state: 0,
            pink_state: 0,
            pink_pool: [0; PINK_UNIT],
            pink_need: 0,
            pink_pos: PINK_UNIT as u32,
            cur_inter: -1,
            next_inter: 0,
            sample_rate: 0,
            channels: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl WavesynthDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `pink_fill`.
    fn pink_fill(&mut self) {
        let mut vt = [0i32; 7];
        let mut v = 0i32;

        self.pink_pos = 0;
        if self.pink_need == 0 {
            return;
        }
        for i in 0..PINK_UNIT {
            for j in 0..7 {
                if (i >> j) & 1 != 0 {
                    break;
                }
                v -= vt[j];
                vt[j] = (lcg_next(&mut self.pink_state) as i32) >> 3;
                v += vt[j];
            }
            self.pink_pool[i] = v + ((lcg_next(&mut self.pink_state) as i32) >> 3);
        }
        lcg_next(&mut self.pink_state); // so we use exactly 256 steps
    }

    /// `wavesynth_seek`.
    fn seek(&mut self, ts: i64) {
        let mut last: Link = None;
        let mut i = 0usize;
        while i < self.inter.len() {
            if ts < self.inter[i].ts_start {
                break;
            }
            if ts >= self.inter[i].ts_end {
                i += 1;
                continue;
            }
            set_link(&mut self.inter, &mut self.cur_inter, last, i as i32);
            last = Some(i);
            self.inter[i].phi = phi_at(&self.inter[i], ts);
            self.inter[i].dphi = self.inter[i].dphi0.wrapping_add(
                (ts.wrapping_sub(self.inter[i].ts_start) as u64).wrapping_mul(self.inter[i].ddphi),
            );
            self.inter[i].amp = self.inter[i].amp0.wrapping_add(
                (ts.wrapping_sub(self.inter[i].ts_start) as u64).wrapping_mul(self.inter[i].damp),
            );
            i += 1;
        }
        self.next_inter = i as i32;
        self.next_ts = if i < self.inter.len() {
            self.inter[i].ts_start
        } else {
            INF_TS
        };
        set_link(&mut self.inter, &mut self.cur_inter, last, -1);
        lcg_seek(
            &mut self.dither_state,
            (ts as u32).wrapping_sub(self.cur_ts as u32),
        );
        if self.pink_need != 0 {
            let pink_ts_cur =
                (self.cur_ts as u64).wrapping_add(PINK_UNIT as u64 - 1) & !(PINK_UNIT as u64 - 1);
            let pink_ts_next = (ts as u64) & !(PINK_UNIT as u64 - 1);
            let pos = (ts & (PINK_UNIT as i64 - 1)) as i32;
            lcg_seek(
                &mut self.pink_state,
                (pink_ts_next.wrapping_sub(pink_ts_cur) as u32).wrapping_mul(2),
            );
            if pos != 0 {
                self.pink_fill();
                self.pink_pos = pos as u32;
            } else {
                self.pink_pos = PINK_UNIT as u32;
            }
        }
        self.cur_ts = ts;
    }

    /// `wavesynth_enter_intervals`.
    fn enter_intervals(&mut self, ts: i64) {
        let mut last: Link = None;
        let mut i = self.cur_inter;
        while i >= 0 {
            last = Some(i as usize);
            i = self.inter[i as usize].next;
        }
        let mut i = self.next_inter as usize;
        while i < self.inter.len() {
            if ts < self.inter[i].ts_start {
                break;
            }
            if ts >= self.inter[i].ts_end {
                i += 1;
                continue;
            }
            set_link(&mut self.inter, &mut self.cur_inter, last, i as i32);
            last = Some(i);
            self.inter[i].phi = self.inter[i].phi0;
            self.inter[i].dphi = self.inter[i].dphi0;
            self.inter[i].amp = self.inter[i].amp0;
            i += 1;
        }
        self.next_inter = i as i32;
        self.next_ts = if i < self.inter.len() {
            self.inter[i].ts_start
        } else {
            INF_TS
        };
        set_link(&mut self.inter, &mut self.cur_inter, last, -1);
    }

    /// `wavesynth_synth_sample`.
    fn synth_sample(&mut self, ts: i64, channels: &mut [i32]) {
        let mut all_ch = 0u32;
        let mut i = self.cur_inter;
        let mut last: Link = None;

        if self.pink_pos as usize == PINK_UNIT {
            self.pink_fill();
        }
        let pink = self.pink_pool[self.pink_pos as usize] >> 16;
        self.pink_pos += 1;
        while i >= 0 {
            let idx = i as usize;
            i = self.inter[idx].next;
            if ts >= self.inter[idx].ts_end {
                set_link(&mut self.inter, &mut self.cur_inter, last, i);
                continue;
            }
            last = Some(idx);
            let amp = (self.inter[idx].amp >> 32) as i32;
            self.inter[idx].amp = self.inter[idx].amp.wrapping_add(self.inter[idx].damp);
            let val: u32 = match self.inter[idx].ty {
                WS_SINE => {
                    let s = self.sin[(self.inter[idx].phi >> (64 - SIN_BITS)) as usize];
                    let v = (amp as u32).wrapping_mul(s as u32);
                    self.inter[idx].phi = self.inter[idx].phi.wrapping_add(self.inter[idx].dphi);
                    self.inter[idx].dphi = self.inter[idx].dphi.wrapping_add(self.inter[idx].ddphi);
                    v
                }
                WS_NOISE => (amp as u32).wrapping_mul(pink as u32),
                _ => 0,
            };
            all_ch |= self.inter[idx].channels;
            let mut c = self.inter[idx].channels;
            let mut ch = 0usize;
            while c != 0 {
                if c & 1 != 0 {
                    channels[ch] = channels[ch].wrapping_add(val as i32);
                }
                c >>= 1;
                ch += 1;
            }
        }
        let val = (lcg_next(&mut self.dither_state) as i32) >> 16;
        let mut c = all_ch;
        let mut ch = 0usize;
        while c != 0 {
            if c & 1 != 0 {
                channels[ch] = channels[ch].wrapping_add(val);
            }
            c >>= 1;
            ch += 1;
        }
    }

    /// `wavesynth_parse_extradata`.
    #[allow(clippy::too_many_lines)]
    fn parse_extradata(&mut self, edata_in: &[u8], sample_rate: i32) -> Result<(), i32> {
        if edata_in.len() < 4 {
            return Err(AVERROR_EINVAL);
        }
        let mut pos = 0usize;
        let nb_inter = i32::from_le_bytes([edata_in[0], edata_in[1], edata_in[2], edata_in[3]]);
        pos += 4;
        if nb_inter < 0 || (edata_in.len() - pos) / 24 < nb_inter as usize {
            return Err(AVERROR_EINVAL);
        }
        let mut inter = vec![WsInterval::default(); nb_inter as usize];
        let mut cur_ts: i64 = i64::MIN;
        let rd32 = |p: usize| {
            i32::from_le_bytes([
                edata_in[p],
                edata_in[p + 1],
                edata_in[p + 2],
                edata_in[p + 3],
            ])
        };
        let rd64 = |p: usize| {
            i64::from_le_bytes([
                edata_in[p],
                edata_in[p + 1],
                edata_in[p + 2],
                edata_in[p + 3],
                edata_in[p + 4],
                edata_in[p + 5],
                edata_in[p + 6],
                edata_in[p + 7],
            ])
        };
        for i in 0..nb_inter as usize {
            if edata_in.len() - pos < 24 {
                return Err(AVERROR_EINVAL);
            }
            let ts_start = rd64(pos);
            let ts_end = rd64(pos + 8);
            let ty = rd32(pos + 16) as u32;
            let channels = rd32(pos + 20) as u32;
            pos += 24;
            if ts_start < cur_ts
                || ts_end <= ts_start
                || (ts_end as u64).wrapping_sub(ts_start as u64) > i64::MAX as u64
            {
                return Err(AVERROR_EINVAL);
            }
            cur_ts = ts_start;
            let dt = ts_end - ts_start;
            let mut phi0 = 0u64;
            let mut dphi0 = 0u64;
            let mut ddphi = 0u64;
            let (a1, a2);
            match ty {
                WS_SINE => {
                    if edata_in.len() - pos < 20 || sample_rate <= 0 {
                        return Err(AVERROR_EINVAL);
                    }
                    let f1 = rd32(pos);
                    let f2 = rd32(pos + 4);
                    a1 = rd32(pos + 8);
                    a2 = rd32(pos + 12);
                    let phi = rd32(pos + 16) as u32;
                    pos += 20;
                    let dphi1 = frac64(f1 as i64 as u64, (sample_rate as i64 as u64) << 16);
                    let dphi2 = frac64(f2 as i64 as u64, (sample_rate as i64 as u64) << 16);
                    dphi0 = dphi1;
                    ddphi = (dphi2.wrapping_sub(dphi1) as i64 / dt) as u64;
                    if phi & 0x8000_0000 != 0 {
                        let phi = (phi & !0x8000_0000) as usize;
                        if phi >= i {
                            return Err(AVERROR_EINVAL);
                        }
                        phi0 = phi_at(&inter[phi], ts_start);
                    } else {
                        phi0 = (phi as u64) << 33;
                    }
                }
                WS_NOISE => {
                    if edata_in.len() - pos < 8 {
                        return Err(AVERROR_EINVAL);
                    }
                    a1 = rd32(pos);
                    a2 = rd32(pos + 4);
                    pos += 8;
                }
                _ => return Err(AVERROR_EINVAL),
            }
            let amp0 = (a1 as i64 as u64) << 32;
            let damp = (((a2 as i64 as u64) << 32).wrapping_sub((a1 as i64 as u64) << 32) as i64
                / dt) as u64;
            let in_ = &mut inter[i];
            in_.ts_start = ts_start;
            in_.ts_end = ts_end;
            in_.ty = ty;
            in_.channels = channels;
            in_.phi0 = phi0;
            in_.dphi0 = dphi0;
            in_.ddphi = ddphi;
            in_.amp0 = amp0;
            in_.damp = damp;
        }
        if pos != edata_in.len() {
            return Err(AVERROR_EINVAL);
        }
        self.inter = inter;
        Ok(())
    }

    /// `wavesynth_decode`.
    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() != 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut ts = i64::from_le_bytes([
            data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
        ]);
        if ts != self.cur_ts {
            self.seek(ts);
        }
        let duration = i32::from_le_bytes([data[8], data[9], data[10], data[11]]);
        if duration <= 0 {
            return Err(AVERROR_EINVAL);
        }
        let channels = self.channels as usize;
        let mut pcm: Vec<i16> = Vec::new();
        // Upstream allocates the frame through ff_get_buffer, which reports
        // ENOMEM for absurd durations; try_reserve gives the same answer
        // instead of aborting.
        pcm.try_reserve((duration as usize).saturating_mul(channels))
            .map_err(|_| AVERROR_ENOMEM)?;
        let mut channel_buf = [0i32; WS_MAX_CHANNELS];
        for _ in 0..duration {
            channel_buf[..channels].fill(0);
            if ts >= self.next_ts {
                self.enter_intervals(ts);
            }
            // Upstream passes the full WS_MAX_CHANNELS array; interval channel
            // masks may address entries past nb_channels (values not output).
            self.synth_sample(ts, &mut channel_buf);
            for c in &channel_buf[..channels] {
                pcm.push((c >> 16) as i16);
            }
            ts = ts.wrapping_add(1);
        }
        self.cur_ts = self.cur_ts.wrapping_add(i64::from(duration));

        let mut bytes = Vec::with_capacity(pcm.len() * 2);
        for v in &pcm {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut frame = AVFrame::new();
        frame.nb_samples = duration;
        frame.sample_rate = self.sample_rate;
        frame.channels = self.channels;
        frame.ch_layout = AVChannelLayout {
            order: 1,
            nb_channels: self.channels,
            mask: if self.channels == 2 { 0x3 } else { 0x4 },
            map: Vec::new(),
        };
        frame.format = AV_SAMPLE_FMT_S16;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        Ok(frame)
    }
}

impl Decoder for WavesynthDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.channels = par.ch_layout.nb_channels;
        if self.channels as usize > WS_MAX_CHANNELS {
            return Err(AVERROR_EINVAL);
        }
        self.sample_rate = par.sample_rate;
        self.parse_extradata(&par.extradata, par.sample_rate)?;

        self.sin = Vec::with_capacity(1 << SIN_BITS);
        for i in 0..(1u32 << SIN_BITS) {
            let i_ = f64::from(i);
            self.sin.push(
                (32767.0 * (2.0 * std::f64::consts::PI * i_ / f64::from(1u32 << SIN_BITS)).sin())
                    .floor() as i32,
            );
        }
        self.dither_state = mktag(b'D', b'I', b'T', b'H');
        self.pink_need = self.inter.iter().filter(|x| x.ty == WS_NOISE).count() as u32;
        self.pink_state = mktag(b'P', b'I', b'N', b'K');
        self.pink_pos = PINK_UNIT as u32;
        self.cur_inter = -1;
        self.next_inter = 0;
        self.seek(0);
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
                let frame = self.decode(pkt.data())?;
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
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_FFWAVESYNTH
    }

    fn name(&self) -> &'static str {
        "wavesynth"
    }
}
