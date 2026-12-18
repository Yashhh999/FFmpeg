//! Musepack SV8 decoder - literal port of `libavcodec/mpc8.c`.
//!
//! Uses the shared synthesis core in [`crate::mpc`]. Packets contain a group
//! of `frames` frames; the C decoder returns the number of bytes it consumed
//! and the framework resends the remainder, which is reproduced here by
//! looping inside [`Mpc8Decoder::send_packet`].

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::manual_clamp,
    clippy::needless_range_loop
)]
use crate::mpc::{BANDS, MPC_FRAME_SIZE, MpaDsp, MpcContext, SAMPLES_PER_BAND, make_s16p_frame};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MUSEPACK8;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket};
use std::collections::VecDeque;

include!("mpc8_tables.rs");
include!("mpc8huff_tables.rs");

/// `sign_extend(x, bits)`.
#[inline]
fn sign_extend(x: i32, bits: i32) -> i32 {
    (x.wrapping_shl(32 - bits as u32)) >> (32 - bits)
}

fn build_vlc(codes_counts: &[u8; 16], syms: &[u8], sym_pos: &mut usize, offset: i32) -> VlcTable {
    let mut lens: Vec<i8> = Vec::new();
    let mut num = 0usize;
    for i in (1..=16usize).rev() {
        let tmp = num + codes_counts[i - 1] as usize;
        while num < tmp {
            lens.push(i as i8);
            num += 1;
        }
    }
    let symbols: Vec<i32> = syms[*sym_pos..*sym_pos + num]
        .iter()
        .map(|&s| i32::from(s))
        .collect();
    *sym_pos += num;
    let nb_bits = lens[0].min(9) as i32;
    VlcTable::init_from_lengths(nb_bits, &lens, Some(&symbols), offset).expect("static VLC table")
}

struct Mpc8Vlcs {
    band: VlcTable,
    scfi: [VlcTable; 2],
    dscf: [VlcTable; 2],
    res: [VlcTable; 2],
    q1: VlcTable,
    q2: [VlcTable; 2],
    q3: [VlcTable; 2],
    quant: [[VlcTable; 2]; 4],
    q9up: VlcTable,
}

impl Mpc8Vlcs {
    fn new() -> Self {
        let mut q_pos = 0usize;
        let mut bands_pos = 0usize;
        let mut res_pos = 0usize;
        let mut scfi_pos = 0usize;
        let mut dscf_pos = 0usize;

        let band = build_vlc(&mpc8_bands_len_counts, &mpc8_bands_syms, &mut bands_pos, 0);
        let q1 = build_vlc(&mpc8_q1_len_counts, &mpc8_q_syms, &mut q_pos, 0);
        let q9up = build_vlc(&mpc8_q9up_len_counts, &mpc8_q_syms, &mut q_pos, 0);

        let mut scfi = Vec::new();
        let mut dscf = Vec::new();
        let mut res = Vec::new();
        let mut q2 = Vec::new();
        let mut q3 = Vec::new();
        let mut quant_rows: [Vec<VlcTable>; 4] = std::array::from_fn(|_| Vec::new());
        for i in 0..2usize {
            scfi.push(build_vlc(
                &mpc8_scfi_len_counts[i],
                &mpc8_scfi_syms,
                &mut scfi_pos,
                0,
            ));
            dscf.push(build_vlc(
                &mpc8_dscf_len_counts[i],
                &mpc8_dscf_syms,
                &mut dscf_pos,
                0,
            ));
            res.push(build_vlc(
                &mpc8_res_len_counts[i],
                &mpc8_res_syms,
                &mut res_pos,
                0,
            ));
            q2.push(build_vlc(
                &mpc8_q2_len_counts[i],
                &mpc8_q_syms,
                &mut q_pos,
                0,
            ));
            q3.push(build_vlc(
                &mpc8_q34_len_counts[i],
                &mpc8_q_syms,
                &mut q_pos,
                -48 - 16 * i as i32,
            ));
            for j in 0..4usize {
                quant_rows[j].push(build_vlc(
                    &mpc8_q5_8_len_counts[i][j],
                    &mpc8_q_syms,
                    &mut q_pos,
                    -((8 << j) - 1),
                ));
            }
        }
        Self {
            band,
            scfi: scfi.try_into().expect("two scfi tables"),
            dscf: dscf.try_into().expect("two dscf tables"),
            res: res.try_into().expect("two res tables"),
            q1,
            q2: q2.try_into().expect("two q2 tables"),
            q3: q3.try_into().expect("two q3 tables"),
            quant: quant_rows.map(|v| v.try_into().expect("two quant tables")),
            q9up,
        }
    }
}

/// `mpc8_dec_base`.
fn dec_base(gb: &mut GetBitContext, k: usize, n: usize) -> i32 {
    let len = i32::from(mpc8_cnk_len[k - 1][n - 1]) - 1;
    let mut code = if len != 0 {
        gb.get_bits_long(len) as i32
    } else {
        0
    };
    let lost = mpc8_cnk_lost[k - 1][n - 1] as i32;
    if code >= lost {
        code = (((code as u32) << 1) | gb.get_bits1()).wrapping_sub(lost as u32) as i32;
    }
    code
}

/// `mpc8_dec_enum`.
fn dec_enum(gb: &mut GetBitContext, k: usize, n: usize) -> i32 {
    let mut bits = 0u32;
    let mut code = dec_base(gb, k, n);
    let mut c_row = k - 1;
    let mut k = k;
    let mut n = n;
    loop {
        n -= 1;
        if code >= mpc8_cnk[c_row][n] as i32 {
            bits |= 1u32 << n;
            code -= mpc8_cnk[c_row][n] as i32;
            k -= 1;
            if k == 0 {
                break;
            }
            c_row -= 1;
        }
    }
    bits as i32
}

/// `mpc8_get_mod_golomb`.
fn get_mod_golomb(gb: &mut GetBitContext, m: usize) -> i32 {
    if mpc8_cnk_len[0][m] < 1 {
        return 0;
    }
    dec_base(gb, 1, m + 1)
}

/// `mpc8_get_mask`.
fn get_mask(gb: &mut GetBitContext, size: usize, t: i32) -> i32 {
    let mut mask = 0i32;
    if t != 0 && t as usize != size {
        mask = dec_enum(gb, (t as usize).min(size - t as usize), size);
    }
    if (t << 1) > size as i32 {
        mask = !mask;
    }
    mask
}

/// Musepack SV8 decoder (`ff_mpc8_decoder`).
pub struct Mpc8Decoder {
    mpc: MpcContext,
    vlcs: Option<Mpc8Vlcs>,
    dsp: MpaDsp,
    sample_rate: i32,
    channels: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for Mpc8Decoder {
    fn default() -> Self {
        Self {
            mpc: MpcContext::new(),
            vlcs: None,
            dsp: MpaDsp::new(),
            sample_rate: 0,
            channels: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl Mpc8Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// One `mpc8_decode_frame()` call: returns `(bytes consumed, frame)`.
    #[allow(clippy::too_many_lines)]
    fn decode_one(&mut self, data: &[u8]) -> Result<(i32, Option<AVFrame>), i32> {
        let keyframe = self.mpc.cur_frame == 0;
        if keyframe {
            for q in &mut self.mpc.q {
                q.fill(0);
            }
            self.mpc.last_bits_used = 0;
        }
        let mut gb = GetBitContext::init_get_bits(data);
        gb.skip_bits(self.mpc.last_bits_used & 7);

        let maxband = if keyframe {
            get_mod_golomb(&mut gb, self.mpc.maxbands as usize + 1)
        } else {
            let mut m = self.mpc.last_max_band
                + self.vlcs.as_ref().expect("vlcs").band.get_vlc2(&mut gb, 2);
            if m > 32 {
                m -= 33;
            }
            m
        };

        if gb.bits_left() < 0 {
            return Ok((data.len() as i32, None));
        }

        if maxband > self.mpc.maxbands + 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.mpc.last_max_band = maxband;

        if maxband != 0 {
            let mut last = [0i32; 2];
            let mut i = maxband.saturating_sub(1);
            while i >= 0 {
                for ch in 0..2usize {
                    let vlcs = self.vlcs.as_ref().expect("vlcs");
                    last[ch] = vlcs.res[(last[ch] > 2) as usize].get_vlc2(&mut gb, 2) + last[ch];
                    if last[ch] > 15 {
                        last[ch] -= 17;
                    }
                    self.mpc.bands[i as usize].res[ch] = last[ch];
                }
                i -= 1;
            }
            if self.mpc.mss != 0 {
                let mut cnt = 0usize;
                for i in 0..maxband.max(0) as usize {
                    if self.mpc.bands[i].res[0] != 0 || self.mpc.bands[i].res[1] != 0 {
                        cnt += 1;
                    }
                }
                let t = get_mod_golomb(&mut gb, cnt);
                let mut mask = get_mask(&mut gb, cnt, t);
                let mut i = maxband.saturating_sub(1);
                while i >= 0 {
                    if self.mpc.bands[i as usize].res[0] != 0
                        || self.mpc.bands[i as usize].res[1] != 0
                    {
                        self.mpc.bands[i as usize].msf = mask & 1;
                        mask >>= 1;
                    }
                    i -= 1;
                }
            }
        }
        let mut i = maxband.max(0) as usize;
        while i < self.mpc.maxbands as usize {
            self.mpc.bands[i].res = [0; 2];
            i += 1;
        }

        if keyframe {
            for i in 0..32usize {
                self.mpc.old_dscf[0][i] = 1;
                self.mpc.old_dscf[1][i] = 1;
            }
        }

        for i in 0..maxband.max(0) as usize {
            if self.mpc.bands[i].res[0] != 0 || self.mpc.bands[i].res[1] != 0 {
                let cnt = i32::from(self.mpc.bands[i].res[0] != 0)
                    + i32::from(self.mpc.bands[i].res[1] != 0)
                    - 1;
                if cnt >= 0 {
                    let vlcs = self.vlcs.as_ref().expect("vlcs");
                    let t = vlcs.scfi[cnt as usize].get_vlc2(&mut gb, 1);
                    if self.mpc.bands[i].res[0] != 0 {
                        self.mpc.bands[i].scfi[0] = t >> (2 * cnt);
                    }
                    if self.mpc.bands[i].res[1] != 0 {
                        self.mpc.bands[i].scfi[1] = t & 3;
                    }
                }
            }
        }

        for i in 0..maxband.max(0) as usize {
            for ch in 0..2usize {
                if self.mpc.bands[i].res[ch] == 0 {
                    continue;
                }
                if self.mpc.old_dscf[ch][i] != 0 {
                    self.mpc.bands[i].scf_idx[ch][0] = gb.get_bits(7) as i32 - 6;
                    self.mpc.old_dscf[ch][i] = 0;
                } else {
                    let vlcs = self.vlcs.as_ref().expect("vlcs");
                    let mut t = vlcs.dscf[1].get_vlc2(&mut gb, 2);
                    if t == 64 {
                        t += gb.get_bits(6) as i32;
                    }
                    self.mpc.bands[i].scf_idx[ch][0] =
                        ((self.mpc.bands[i].scf_idx[ch][2] + t - 25) & 0x7F) - 6;
                }
                for j in 0..2usize {
                    if (self.mpc.bands[i].scfi[ch] << j) & 2 != 0 {
                        self.mpc.bands[i].scf_idx[ch][j + 1] = self.mpc.bands[i].scf_idx[ch][j];
                    } else {
                        let vlcs = self.vlcs.as_ref().expect("vlcs");
                        let mut t = vlcs.dscf[0].get_vlc2(&mut gb, 2);
                        if t == 31 {
                            t = 64 + gb.get_bits(6) as i32;
                        }
                        self.mpc.bands[i].scf_idx[ch][j + 1] =
                            ((self.mpc.bands[i].scf_idx[ch][j] + t - 25) & 0x7F) - 6;
                    }
                }
            }
        }

        let mut off = 0usize;
        for i in 0..maxband.max(0) as usize {
            for ch in 0..2usize {
                let res = self.mpc.bands[i].res[ch];
                let q = &mut self.mpc.q[ch][off..off + SAMPLES_PER_BAND];
                let vlcs = self.vlcs.as_ref().expect("vlcs");
                match res {
                    -1 => {
                        for v in q.iter_mut() {
                            *v = (self.mpc.rnd.get() & 0x3FC) as i32 - 510;
                        }
                    }
                    0 => {}
                    1 => {
                        let mut j = 0usize;
                        while j < SAMPLES_PER_BAND {
                            let cnt = vlcs.q1.get_vlc2(&mut gb, 2);
                            let t = get_mask(&mut gb, 18, cnt);
                            for k in 0..SAMPLES_PER_BAND / 2 {
                                q[j + k] = if t & (1 << (SAMPLES_PER_BAND / 2 - k - 1)) != 0 {
                                    (gb.get_bits1() as i32) * 2 - 1
                                } else {
                                    0
                                };
                            }
                            j += SAMPLES_PER_BAND / 2;
                        }
                    }
                    2 => {
                        let mut cnt = 6i32;
                        let mut j = 0usize;
                        while j < SAMPLES_PER_BAND {
                            let t = vlcs.q2[(cnt > 3) as usize].get_vlc2(&mut gb, 2) as usize;
                            q[j] = i32::from(mpc8_idx50[t]);
                            q[j + 1] = i32::from(mpc8_idx51[t]);
                            q[j + 2] = i32::from(mpc8_idx52[t]);
                            cnt = (cnt >> 1) + i32::from(mpc8_huffq2[t]);
                            j += 3;
                        }
                    }
                    3 | 4 => {
                        let mut j = 0usize;
                        while j < SAMPLES_PER_BAND {
                            let t = vlcs.q3[(res - 3) as usize].get_vlc2(&mut gb, 2);
                            q[j + 1] = t >> 4;
                            q[j] = sign_extend(t, 4);
                            j += 2;
                        }
                    }
                    5..=8 => {
                        let mut cnt = 2 * mpc8_thres[res as usize] as i32;
                        for v in q.iter_mut() {
                            let vlc = &vlcs.quant[(res - 5) as usize]
                                [(cnt > mpc8_thres[res as usize] as i32) as usize];
                            *v = vlc.get_vlc2(&mut gb, 2);
                            cnt = (cnt >> 1) + v.abs();
                        }
                    }
                    _ => {
                        for v in q.iter_mut() {
                            *v = vlcs.q9up.get_vlc2(&mut gb, 2);
                            if res >= 9 {
                                if res != 9 {
                                    *v = v.wrapping_shl((res - 9) as u32);
                                    *v |= gb.get_bits(res - 9) as i32;
                                }
                                *v = v.wrapping_sub(
                                    (1i32.wrapping_shl((res - 2) as u32)).wrapping_sub(1),
                                );
                            }
                        }
                    }
                }
            }
            off += SAMPLES_PER_BAND;
        }

        let mut planes = vec![vec![0i16; MPC_FRAME_SIZE]; self.channels as usize];
        self.mpc.dequantize_and_synth(
            &self.dsp,
            maxband.saturating_sub(1),
            &mut planes,
            self.channels as usize,
        );

        self.mpc.cur_frame += 1;
        self.mpc.last_bits_used = gb.get_bits_count();
        if self.mpc.cur_frame >= self.mpc.frames {
            self.mpc.cur_frame = 0;
        }
        if gb.bits_left() < 0 || (self.mpc.cur_frame == 0 && gb.bits_left() < 8) {
            self.mpc.last_bits_used = (data.len() * 8) as i32;
        }

        let frame = make_s16p_frame(&planes, MPC_FRAME_SIZE as i32, self.sample_rate);
        let consumed = if self.mpc.cur_frame != 0 {
            self.mpc.last_bits_used >> 3
        } else {
            data.len() as i32
        };
        Ok((consumed, Some(frame)))
    }
}

impl Decoder for Mpc8Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.extradata.len() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.mpc.old_dscf = [[0; BANDS]; 2];
        self.mpc.rnd = crate::mpc::Lfg::new(0xDEAD_BEEF);

        let mut gb = GetBitContext::init_get_bits(&par.extradata[..2]);
        let sample_rate_idx = gb.get_bits(3);
        let sample_rates = [44100, 48000, 37800, 32000];
        if sample_rate_idx as usize >= sample_rates.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        self.sample_rate = sample_rates[sample_rate_idx as usize];
        self.mpc.maxbands = gb.get_bits(5) as i32 + 1;
        if self.mpc.maxbands >= BANDS as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.channels = gb.get_bits(4) as i32 + 1;
        if self.channels > 2 {
            return Err(AVERROR_PATCHWELCOME);
        }
        self.mpc.mss = gb.get_bits1() as i32;
        self.mpc.frames = 1 << (gb.get_bits(3) * 2);
        self.vlcs = Some(Mpc8Vlcs::new());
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
                let mut pos = 0usize;
                while pos < data.len() {
                    let (consumed, frame) = self.decode_one(&data[pos..])?;
                    if let Some(f) = frame {
                        self.queue.push_back(f);
                    }
                    pos += consumed as usize;
                }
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
        self.mpc.cur_frame = 0;
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MUSEPACK8
    }

    fn name(&self) -> &'static str {
        "mpc8"
    }
}
