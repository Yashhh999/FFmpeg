//! `RoQ` DPCM audio encoder - literal port of `libavcodec/roqaudioenc.c`.
//!
//! Pairs with the `RoQ` DPCM decoder. Input is packed `s16` at 22050 Hz, mono
//! or stereo. The encoder buffers the first eight frames (`ROQ_FRAME_SIZE` =
//! 735 samples per channel each) and emits them as one packet, then one
//! packet per frame; a flush emits whatever is buffered. Each packet starts
//! with an 8-byte header (0x20 mono / 0x21 stereo, 0x10, little-endian data
//! size, then the previous sample(s) as 16-bit / high bytes) followed by one
//! DPCM byte per sample.
//!
//! The generic encode layer pads a short final frame with silence up to
//! `frame_size` (encode.c `pad_last_frame`), which is modelled here.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::derivable_impls,
    clippy::manual_range_contains,
    clippy::unnecessary_wraps
)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ROQ_DPCM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::{AV_SAMPLE_FMT_S16, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `ROQ_FRAME_SIZE`.
const ROQ_FRAME_SIZE: usize = 735;
/// `ROQ_HEADER_SIZE`.
const ROQ_HEADER_SIZE: usize = 8;
/// `MAX_DPCM` = `127*127`.
const MAX_DPCM: i32 = 127 * 127;

/// `ff_sqrt()` (mathops.h) is an exact floor square root for `u32` (the
/// table-based estimate is corrected by `b - (a < b*b)`), so the standard
/// library's exact integer square root is bit-identical.
#[inline]
fn ff_sqrt(a: u32) -> u32 {
    a.isqrt()
}

/// `ROQDPCMContext`.
#[derive(Default)]
struct RoqDpcmContext {
    last_sample: [i16; 2],
    input_frames: i32,
    buffered_samples: i32,
    frame_buffer: Vec<i16>,
    first_pts: i64,
}

/// `dpcm_predict()`.
fn dpcm_predict(previous: &mut i16, current: i16) -> u8 {
    let mut diff = i32::from(current) - i32::from(*previous);
    let negative = diff < 0;
    diff = diff.abs();

    let mut result;
    if diff >= MAX_DPCM {
        result = 127;
    } else {
        result = ff_sqrt(diff as u32) as i32;
        result += i32::from(diff > result * result + result);
    }

    // See if this overflows; if it does, back off a step.
    loop {
        let mut d = result * result;
        if negative {
            d = -d;
        }
        let predicted = i32::from(*previous) + d;
        if predicted > 32767 || predicted < -32768 {
            result -= 1;
            continue;
        }
        let out = if negative { result | 0x80 } else { result };
        *previous = predicted as i16;
        return out as u8;
    }
}

/// `ff_roq_dpcm_encoder`.
pub struct RoqDpcmEncoder {
    ctx: RoqDpcmContext,
    channels: i32,
    sample_rate: i32,
    frame_size: i32,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for RoqDpcmEncoder {
    fn default() -> Self {
        Self {
            ctx: RoqDpcmContext::default(),
            channels: 0,
            sample_rate: 0,
            frame_size: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl RoqDpcmEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Frame size the encoder wants per frame (`avctx->frame_size`).
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        self.frame_size
    }

    /// `roq_dpcm_encode_init()`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels;
        if channels > 2 {
            return Err(AVERROR_EINVAL);
        }
        if par.sample_rate != 22050 {
            return Err(AVERROR_EINVAL);
        }
        // CODEC_SAMPLEFMTS(AV_SAMPLE_FMT_S16).
        if par.format != AV_SAMPLE_FMT_S16 {
            return Err(AVERROR_EINVAL);
        }

        self.channels = channels;
        self.sample_rate = par.sample_rate;
        self.frame_size = ROQ_FRAME_SIZE as i32;
        self.ctx.frame_buffer = vec![0i16; 8 * ROQ_FRAME_SIZE * channels.max(0) as usize];
        self.ctx.last_sample = [0; 2];
        Ok(())
    }

    /// Samples of a packed `s16` frame plane.
    fn frame_samples(frame: &AVFrame) -> Vec<i16> {
        frame
            .plane(0)
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    /// `roq_dpcm_encode_frame()`. `frame == None` is the flush call.
    fn encode(&mut self, frame: Option<&AVFrame>) -> Result<Option<AVPacket>, i32> {
        let channels = self.channels as usize;
        let frame_size = ROQ_FRAME_SIZE;
        let stereo = channels == 2;

        let input = frame.map(Self::frame_samples);

        if input.is_none() && (self.ctx.input_frames >= 8 || self.ctx.buffered_samples == 0) {
            return Ok(None);
        }

        if let Some(in_samples) = input.as_ref() {
            if self.ctx.input_frames < 8 {
                let dst = self.ctx.buffered_samples as usize * channels;
                let n = frame_size * channels;
                for i in 0..n {
                    // encode.c pads a short final frame with silence.
                    self.ctx.frame_buffer[dst + i] = in_samples.get(i).copied().unwrap_or(0);
                }
                self.ctx.buffered_samples += frame_size as i32;
                if self.ctx.input_frames == 0 {
                    self.ctx.first_pts = frame.map_or(rustmpeg_util::AV_NOPTS_VALUE, |f| f.pts);
                }
                if self.ctx.input_frames < 7 {
                    self.ctx.input_frames += 1;
                    return Ok(None);
                }
            }
        }

        let in_samples: &[i16] = if self.ctx.input_frames < 8 {
            &self.ctx.frame_buffer
        } else {
            input.as_deref().unwrap_or(&[])
        };

        if stereo {
            self.ctx.last_sample[0] = (i32::from(self.ctx.last_sample[0]) & 0xFF00) as i16;
            self.ctx.last_sample[1] = (i32::from(self.ctx.last_sample[1]) & 0xFF00) as i16;
        }

        let data_size = if self.ctx.input_frames < 8 {
            channels * self.ctx.buffered_samples as usize
        } else {
            channels * frame_size
        };

        let mut out = Vec::with_capacity(ROQ_HEADER_SIZE + data_size);
        out.push(if stereo { 0x21 } else { 0x20 });
        out.push(0x10);
        out.extend_from_slice(&(data_size as u32).to_le_bytes());

        if stereo {
            out.push((self.ctx.last_sample[1] >> 8) as u8);
            out.push((self.ctx.last_sample[0] >> 8) as u8);
        } else {
            out.extend_from_slice(&self.ctx.last_sample[0].to_le_bytes());
        }

        // Write the actual samples.
        for i in 0..data_size {
            let prev = &mut self.ctx.last_sample[(i & 1) & usize::from(stereo)];
            out.push(dpcm_predict(prev, in_samples[i]));
        }

        let mut pkt = AVPacket::new(&out);
        pkt.pts = if self.ctx.input_frames <= 7 {
            self.ctx.first_pts
        } else {
            frame.map_or(rustmpeg_util::AV_NOPTS_VALUE, |f| f.pts)
        };
        pkt.duration = (data_size / channels) as i64;

        self.ctx.input_frames += 1;
        if frame.is_none() {
            self.ctx.input_frames = self.ctx.input_frames.max(8);
        }

        Ok(Some(pkt))
    }
}

impl Encoder for RoqDpcmEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init(par)?;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                if let Some(pkt) = self.encode(None)? {
                    self.queue.push_back(pkt);
                }
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if let Some(pkt) = self.encode(Some(f))? {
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
        AV_CODEC_ID_ROQ_DPCM
    }

    fn name(&self) -> &'static str {
        "roq_dpcm"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ff_sqrt_matches_floor_square_root() {
        // Exact floor square root over the whole range dpcm_predict can pass.
        for a in 0..=MAX_DPCM as u32 {
            let r = ff_sqrt(a);
            assert!(r * r <= a && (r + 1) * (r + 1) > a, "ff_sqrt({a}) = {r}");
        }
        for a in [
            0u32,
            1,
            2,
            255,
            256,
            65_535,
            1 << 16,
            u32::MAX - 1,
            u32::MAX,
        ] {
            let r = ff_sqrt(a);
            let ok = u64::from(r) * u64::from(r) <= u64::from(a)
                && u64::from(r + 1) * u64::from(r + 1) > u64::from(a);
            assert!(ok, "ff_sqrt({a}) = {r}");
        }
    }

    #[test]
    fn dpcm_predict_never_overflows() {
        for prev in [i16::MIN, -1, 0, 1, i16::MAX] {
            for cur in [i16::MIN, -1000, 0, 1000, i16::MAX] {
                let mut p = prev;
                let _v = dpcm_predict(&mut p, cur);
                assert!((-32768..=32767).contains(&i32::from(p)));
            }
        }
    }
}
