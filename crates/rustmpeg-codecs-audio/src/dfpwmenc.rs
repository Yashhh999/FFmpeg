//! `DFPWM1a` encoder - literal port of `libavcodec/dfpwmenc.c`.
//!
//! Pairs with the decoder in [`crate::dfpwm`]. The codec is a 1-bit adaptive
//! delta modulator: `q` is the current charge, `s` the adaptation strength and
//! `lt` the last target. Eight input samples become one output byte, LSB
//! first in the byte (the bit is shifted in from the top). Input is `u8`
//! centred at 128.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::unnecessary_wraps
)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DFPWM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_U8, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket,
};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `DFPWMState`.
#[derive(Default)]
struct DfpwmState {
    /// Current charge.
    q: i32,
    /// Adaptation strength.
    s: i32,
    /// Last target.
    lt: i32,
}

/// `ff_dfpwm_encoder`.
#[derive(Default)]
pub struct DfpwmEncoder {
    state: DfpwmState,
    nb_channels: i32,
    frame_size: i32,
    /// `avctx->internal->pad_samples`: samples the generic layer appends so
    /// that `nb_samples * nb_channels` is a multiple of eight.
    pad_samples: u8,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl DfpwmEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Frame size the encoder wants per frame (`avctx->frame_size`).
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        self.frame_size
    }

    /// Padding samples the generic layer appends to each frame.
    #[must_use]
    pub fn pad_samples(&self) -> u8 {
        self.pad_samples
    }

    /// `dfpwm_enc_init()`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // CODEC_SAMPLEFMTS(AV_SAMPLE_FMT_U8).
        if par.format != AV_SAMPLE_FMT_U8 {
            return Err(AVERROR_EINVAL);
        }
        self.state = DfpwmState { q: 0, s: 0, lt: -128 };
        self.nb_channels = par.ch_layout.nb_channels;
        // Pad so that nb_samples * nb_channels is always a multiple of eight.
        self.pad_samples =
            [1u8, 8, 4, 8, 2, 8, 4, 8][((self.nb_channels & 7) as u32) as usize];
        if par.frame_size <= 0 || par.frame_size * self.nb_channels % 8 != 0 {
            self.frame_size = 4096;
        } else {
            self.frame_size = par.frame_size;
        }
        Ok(())
    }

    /// `au_compress()`: encode `len` output bytes (8 samples each).
    fn au_compress(&mut self, len: usize, out: &mut [u8], inbuf: &[u8]) {
        let st = &mut self.state;
        let mut pos = 0usize;
        for o in out.iter_mut().take(len) {
            let mut d: u32 = 0;
            for _ in 0..8 {
                // Get sample (past-the-end reads are zero, like the padded
                // frame allocation upstream).
                let v = i32::from(inbuf.get(pos).copied().unwrap_or(0)) - 128;
                pos += 1;
                // Set bit / target.
                let t = if v > st.q || (v == st.q && v == 127) {
                    127
                } else {
                    -128
                };
                d >>= 1;
                if t > 0 {
                    d |= 0x80;
                }

                // Adjust charge.
                let mut nq = st.q + ((st.s * (t - st.q) + 512) >> 10);
                if nq == st.q && nq != t {
                    nq += if t == 127 { 1 } else { -1 };
                }
                st.q = nq;

                // Adjust strength (upstream: st = t != state->lt ? 0 : 1023).
                let st_target = if t == st.lt { 1023 } else { 0 };
                let mut ns = st.s;
                if ns != st_target {
                    ns += if st_target != 0 { 1 } else { -1 };
                }
                if ns < 8 {
                    ns = 8;
                }
                st.s = ns;

                st.lt = t;
            }
            // Output bits.
            *o = d as u8;
        }
    }

    /// `dfpwm_enc_frame()`.
    fn encode(&mut self, frame: &AVFrame) -> Result<Option<AVPacket>, i32> {
        let nb_samples = frame.nb_samples.max(0) as u64;
        let channels = self.nb_channels.max(0) as u64;
        let size = (nb_samples * channels / 8) as usize;
        let src = frame.plane(0);
        let mut out = vec![0u8; size];
        self.au_compress(size, &mut out, src);
        Ok(Some(AVPacket::new(&out)))
    }
}

impl Encoder for DfpwmEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init(par)?;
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
                if let Some(pkt) = self.encode(f)? {
                    self.queue.push_back(pkt);
                }
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DFPWM
    }

    fn name(&self) -> &'static str {
        "dfpwm"
    }
}
