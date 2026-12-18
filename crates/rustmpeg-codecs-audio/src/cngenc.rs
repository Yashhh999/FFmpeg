//! RFC 3389 comfort noise encoder - literal port of `libavcodec/cngenc.c`.
//!
//! `frame_size` is 640 samples, order 10. Each frame becomes an 11-byte
//! packet: one byte of quantized noise level (qdbov) followed by the ten
//! quantized reflection coefficients `ref[i] * 127 + 127` computed with
//! `ff_lpc_calc_ref_coefs` (the Levinson LPC port in [`crate::lpc`]).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use crate::lpc::{ff_lpc_calc_ref_coefs, ff_lpc_init, FfLpcType, LpcContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_COMFORT_NOISE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AV_SAMPLE_FMT_S16};
use std::collections::VecDeque;

/// `avctx->frame_size`.
pub const FRAME_SIZE: usize = 640;
/// `p->order`.
pub const ORDER: usize = 10;

/// `av_clip_uintp2` (common.h).
fn clip_uintp2(a: i32, p: u32) -> i32 {
    if a & !((1i32 << p) - 1) != 0 {
        (!a >> 31) & ((1i32 << p) - 1)
    } else {
        a
    }
}

/// Comfort noise encoder (`ff_comfortnoise_encoder`).
pub struct CngEncoder {
    lpc: LpcContext,
    /// `samples32`: persistent, only the first `nb_samples` entries are
    /// refreshed per frame (the LPC call always reads `frame_size`).
    samples32: [i32; FRAME_SIZE],
    ref_coef: [f64; ORDER],
    queue: VecDeque<AVPacket>,
    opened: bool,
    flushed: bool,
}

impl Default for CngEncoder {
    fn default() -> Self {
        Self {
            lpc: LpcContext::new(),
            samples32: [0; FRAME_SIZE],
            ref_coef: [0.0; ORDER],
            queue: VecDeque::new(),
            opened: false,
            flushed: false,
        }
    }
}

impl CngEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `cng_encode_init`.
    fn init(&mut self) {
        ff_lpc_init(&mut self.lpc, FRAME_SIZE, ORDER, FfLpcType::Levinson);
    }

    /// `cng_encode_frame`.
    fn encode_frame(&mut self, frame: &AVFrame) -> AVPacket {
        let mut energy = 0.0f64;
        let mut nb_samples = frame.nb_samples.max(0) as usize;

        // C indexes samples32[i] for i < frame->nb_samples into a frame_size
        // buffer; clamp so malformed oversized frames cannot go out of bounds.
        if nb_samples > FRAME_SIZE {
            nb_samples = FRAME_SIZE;
        }
        let plane = frame.plane(0);
        let avail = plane.len() / 2;
        for i in 0..nb_samples {
            let s = if i < avail {
                i16::from_le_bytes([plane[2 * i], plane[2 * i + 1]])
            } else {
                0
            };
            self.samples32[i] = i32::from(s);
            energy += f64::from(s) * f64::from(s);
        }

        let qdbov = if nb_samples > 0 {
            energy /= nb_samples as f64;
            if energy > 0.0 {
                let dbov = 10.0 * (energy / 1_081_109_975.0).log10();
                clip_uintp2(-dbov.floor() as i32, 7)
            } else {
                127
            }
        } else {
            // C divides by zero here (energy becomes NaN, `energy > 0` is
            // false), so the observable result is the same 127.
            127
        };

        ff_lpc_calc_ref_coefs(&mut self.lpc, &self.samples32, ORDER, &mut self.ref_coef);

        let mut pkt = vec![0u8; 1 + ORDER];
        pkt[0] = qdbov as u8; // av_clip_uintp2(..., 7) is in 0..=127
        for i in 0..ORDER {
            // (uint8_t)(ref_coef[i] * 127 + 127)
            pkt[1 + i] = (self.ref_coef[i] * 127.0 + 127.0) as u8;
        }
        AVPacket::new(&pkt)
    }
}

impl Encoder for CngEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // CODEC_SAMPLEFMTS(AV_SAMPLE_FMT_S16), CODEC_CH_LAYOUTS(MONO).
        if par.ch_layout.nb_channels != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.format >= 0 && par.format != AV_SAMPLE_FMT_S16 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.init();
        self.queue.clear();
        self.opened = true;
        self.flushed = false;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        match frame {
            None => {
                if self.flushed {
                    return Err(AVERROR_EOF);
                }
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if self.flushed {
                    return Err(AVERROR_EOF);
                }
                let pkt = self.encode_frame(f);
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        if let Some(p) = self.queue.pop_front() {
            return Ok(p);
        }
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_COMFORT_NOISE
    }

    fn name(&self) -> &'static str {
        "comfortnoise"
    }
}
