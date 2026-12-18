//! Musepack SV7 decoder - literal port of `libavcodec/mpc7.c`.
//!
//! Uses the shared synthesis core in [`crate::mpc`] (upstream `mpc.c` +
//! `mpegaudiodsp_template.c` fixed path).
//!
//! Output is planar signed 16-bit (`s16p`), stereo only (SV7 is always
//! stereo). Packets carry a 4-byte header: `[skip_bits, last_frame, 0, 0]`,
//! followed by 32-bit byte-swapped bitstream words.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::manual_clamp,
    clippy::needless_range_loop
)]
use crate::mpc::{
    BANDS, Band, MPC_FRAME_SIZE, MpaDsp, MpcContext, SAMPLES_PER_BAND, make_s16p_frame,
};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MUSEPACK7;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket};
use std::collections::VecDeque;

include!("mpc7_tables.rs");

/// `vlc_init` helper for the `(symbol, length)` pair arrays.
fn pairs_to_vlc(pairs: &[u8], nb_bits: i32, offset: i32) -> VlcTable {
    let n = pairs.len() / 2;
    let mut lens = Vec::with_capacity(n);
    let mut syms = Vec::with_capacity(n);
    for i in 0..n {
        lens.push(pairs[2 * i + 1] as i8);
        syms.push(i32::from(pairs[2 * i]));
    }
    VlcTable::init_from_lengths(nb_bits, &lens, Some(&syms), offset).expect("static VLC table")
}

struct Mpc7Vlcs {
    scfi: VlcTable,
    dscf: VlcTable,
    hdr: VlcTable,
    quant: [[VlcTable; 2]; 7],
}

impl Mpc7Vlcs {
    fn new() -> Self {
        let mut quant = Vec::with_capacity(7);
        let mut raw = 0usize;
        for i in 0..7usize {
            let size = mpc7_quant_vlc_sizes[i] as usize;
            let mut pair = Vec::with_capacity(2);
            for _ in 0..2 {
                let slice = &mpc7_quant_vlcs[raw..raw + 2 * size];
                pair.push(pairs_to_vlc(slice, 9, i32::from(mpc7_quant_vlc_off[i])));
                raw += 2 * size;
            }
            quant.push(<[VlcTable; 2]>::try_from(pair).expect("two quant tables"));
        }
        Self {
            scfi: pairs_to_vlc(&mpc7_scfi, 3, 0),
            dscf: pairs_to_vlc(&mpc7_dscf, 6, -7),
            hdr: pairs_to_vlc(&mpc7_hdr, 9, -5),
            quant: quant.try_into().expect("seven quant tables"),
        }
    }
}

/// Musepack SV7 decoder (`ff_mpc7_decoder`).
pub struct Mpc7Decoder {
    mpc: MpcContext,
    vlcs: Option<Mpc7Vlcs>,
    dsp: MpaDsp,
    is: i32,
    gapless: i32,
    sample_rate: i32,
    lastframelen: i32,
    frames_to_skip: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for Mpc7Decoder {
    fn default() -> Self {
        Self {
            mpc: MpcContext::new(),
            vlcs: None,
            dsp: MpaDsp::new(),
            is: 0,
            gapless: 0,
            sample_rate: 0,
            lastframelen: 0,
            frames_to_skip: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl Mpc7Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `idx_to_quant()`: fill one subband of `dst`.
    fn idx_to_quant(&mut self, gb: &mut GetBitContext, idx: i32, dst: &mut [i32]) {
        let vlcs = self.vlcs.as_ref().expect("vlcs built on open");
        match idx {
            -1 => {
                for d in dst.iter_mut().take(SAMPLES_PER_BAND) {
                    *d = (self.mpc.rnd.get() & 0x3FC) as i32 - 510;
                }
            }
            1 => {
                let i1 = gb.get_bits1() as usize;
                for i in 0..SAMPLES_PER_BAND / 3 {
                    let t = vlcs.quant[0][i1].get_vlc2(gb, 2).max(0) as usize;
                    dst[3 * i] = i32::from(mpc7_idx30[t]);
                    dst[3 * i + 1] = i32::from(mpc7_idx31[t]);
                    dst[3 * i + 2] = i32::from(mpc7_idx32[t]);
                }
            }
            2 => {
                let i1 = gb.get_bits1() as usize;
                for i in 0..SAMPLES_PER_BAND / 2 {
                    let t = vlcs.quant[1][i1].get_vlc2(gb, 2).max(0) as usize;
                    dst[2 * i] = i32::from(mpc7_idx50[t]);
                    dst[2 * i + 1] = i32::from(mpc7_idx51[t]);
                }
            }
            3..=7 => {
                let i1 = gb.get_bits1() as usize;
                for d in dst.iter_mut().take(SAMPLES_PER_BAND) {
                    // Upstream indexes its tables with the raw (possibly -1)
                    // VLC result; clamp so malformed streams stay in bounds.
                    *d = vlcs.quant[(idx - 1) as usize][i1].get_vlc2(gb, 2);
                }
            }
            8..=17 => {
                let t = (1i32 << (idx - 2)) - 1;
                for d in dst.iter_mut().take(SAMPLES_PER_BAND) {
                    *d = gb.get_bits(idx - 1) as i32 - t;
                }
            }
            _ => {}
        }
    }

    /// `get_scale_idx()`.
    fn get_scale_idx(&self, gb: &mut GetBitContext, reference: i32) -> i32 {
        let t = self.vlcs.as_ref().expect("vlcs").dscf.get_vlc2(gb, 1);
        if t == 8 {
            return gb.get_bits(6) as i32;
        }
        reference + t
    }

    /// `mpc7_decode_frame()`.
    #[allow(clippy::too_many_lines)]
    fn decode_packet(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        let maxbands = self.mpc.maxbands;
        for b in self.mpc.bands.iter_mut().take(maxbands as usize + 1) {
            *b = Band::default();
        }

        let buf_size = (data.len() & !3) as i32;
        if buf_size <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let skip = data[0];
        let last_frame = data[1];
        let payload = &data[4..buf_size as usize];

        // bswap_buf(): byte-swap each 32-bit word (big-endian bit order).
        let mut bits = vec![0u8; payload.len()];
        for (dst, src) in bits.chunks_exact_mut(4).zip(payload.chunks_exact(4)) {
            dst[0] = src[3];
            dst[1] = src[2];
            dst[2] = src[1];
            dst[3] = src[0];
        }
        let mut gb = GetBitContext::init_get_bits(&bits);
        gb.skip_bits_long(i32::from(skip));

        let mut mb: i32 = -1;
        for i in 0..=maxbands as usize {
            for ch in 0..2usize {
                let t = if i > 0 {
                    self.vlcs.as_ref().expect("vlcs").hdr.get_vlc2(&mut gb, 1)
                } else {
                    4
                };
                self.mpc.bands[i].res[ch] = if t == 4 {
                    gb.get_bits(4) as i32
                } else {
                    self.mpc.bands[i - 1].res[ch] + t
                };
                let res = self.mpc.bands[i].res[ch];
                if !(-1..=17).contains(&res) {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            if self.mpc.bands[i].res[0] != 0 || self.mpc.bands[i].res[1] != 0 {
                mb = i as i32;
                if self.mpc.mss != 0 {
                    self.mpc.bands[i].msf = gb.get_bits1() as i32;
                }
            }
        }

        // scale index coding method
        let mut i = 0i32;
        while i <= mb {
            for ch in 0..2usize {
                if self.mpc.bands[i as usize].res[ch] != 0 {
                    self.mpc.bands[i as usize].scfi[ch] =
                        self.vlcs.as_ref().expect("vlcs").scfi.get_vlc2(&mut gb, 1);
                }
            }
            i += 1;
        }

        // scale indexes
        let mut i = 0i32;
        while i <= mb {
            for ch in 0..2usize {
                if self.mpc.bands[i as usize].res[ch] != 0 {
                    let old = self.mpc.old_dscf[ch][i as usize];
                    self.mpc.bands[i as usize].scf_idx[ch][2] = old;
                    let s0 = self.get_scale_idx(&mut gb, old);
                    self.mpc.bands[i as usize].scf_idx[ch][0] = s0;
                    match self.mpc.bands[i as usize].scfi[ch] {
                        0 => {
                            let s1 = self.get_scale_idx(&mut gb, s0);
                            self.mpc.bands[i as usize].scf_idx[ch][1] = s1;
                            let s2 = self.get_scale_idx(&mut gb, s1);
                            self.mpc.bands[i as usize].scf_idx[ch][2] = s2;
                        }
                        1 => {
                            let s1 = self.get_scale_idx(&mut gb, s0);
                            self.mpc.bands[i as usize].scf_idx[ch][1] = s1;
                            self.mpc.bands[i as usize].scf_idx[ch][2] = s1;
                        }
                        2 => {
                            self.mpc.bands[i as usize].scf_idx[ch][1] = s0;
                            let s2 = self.get_scale_idx(&mut gb, s0);
                            self.mpc.bands[i as usize].scf_idx[ch][2] = s2;
                        }
                        _ => {
                            self.mpc.bands[i as usize].scf_idx[ch][2] = s0;
                            self.mpc.bands[i as usize].scf_idx[ch][1] = s0;
                        }
                    }
                    self.mpc.old_dscf[ch][i as usize] = self.mpc.bands[i as usize].scf_idx[ch][2];
                }
            }
            i += 1;
        }

        // quantizers
        for q in &mut self.mpc.q {
            q.fill(0);
        }
        let mut off = 0usize;
        for i in 0..BANDS {
            for ch in 0..2usize {
                let res = self.mpc.bands[i].res[ch];
                let mut dst = [0i32; SAMPLES_PER_BAND];
                self.idx_to_quant(&mut gb, res, &mut dst);
                self.mpc.q[ch][off..off + SAMPLES_PER_BAND].copy_from_slice(&dst);
            }
            off += SAMPLES_PER_BAND;
        }

        let mut planes = vec![vec![0i16; MPC_FRAME_SIZE]; 2];
        self.mpc.dequantize_and_synth(&self.dsp, mb, &mut planes, 2);

        let mut nb_samples = MPC_FRAME_SIZE as i32;
        if last_frame != 0 {
            nb_samples = self.lastframelen;
        }

        let bits_used = gb.get_bits_count();
        let bits_avail = (payload.len() * 8) as i32;
        if last_frame == 0 && (bits_avail < bits_used || bits_used + 32 <= bits_avail) {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.frames_to_skip != 0 {
            self.frames_to_skip -= 1;
            return Ok(None);
        }

        for p in &mut planes {
            p.truncate(nb_samples.max(0) as usize);
        }
        Ok(Some(make_s16p_frame(&planes, nb_samples, self.sample_rate)))
    }
}

impl Decoder for Mpc7Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.ch_layout.nb_channels != 2 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if par.extradata.len() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.mpc.old_dscf = [[0; BANDS]; 2];
        self.mpc.rnd = crate::mpc::Lfg::new(0xDEAD_BEEF);

        let mut buf = [0u8; 16];
        for i in 0..4 {
            buf[4 * i..4 * i + 4].copy_from_slice(&par.extradata[4 * i..4 * i + 4]);
            buf[4 * i..4 * i + 4].reverse();
        }
        let mut gb = GetBitContext::init_get_bits(&buf);
        self.is = gb.get_bits1() as i32;
        self.mpc.mss = gb.get_bits1() as i32;
        self.mpc.maxbands = gb.get_bits(6) as i32;
        if self.mpc.maxbands >= BANDS as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip_bits_long(88);
        self.gapless = gb.get_bits1() as i32;
        self.lastframelen = gb.get_bits(11) as i32;
        if self.lastframelen > MPC_FRAME_SIZE as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.sample_rate = par.sample_rate;
        self.frames_to_skip = 0;
        self.vlcs = Some(Mpc7Vlcs::new());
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
                if let Some(frame) = self.decode_packet(pkt.data())? {
                    self.queue.push_back(frame);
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
        self.mpc.old_dscf = [[0; BANDS]; 2];
        self.frames_to_skip = 32;
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MUSEPACK7
    }

    fn name(&self) -> &'static str {
        "mpc7"
    }
}
