//! Packed Animation File audio decoder - literal port of
//! `libavcodec/pafaudio.c`.
//!
//! Each packet is a sequence of 4922-byte frames: a codebook of 256
//! little-endian 16-bit samples followed by 4410 8-bit codebook indices
//! (2205 stereo sample pairs). Output is interleaved stereo `s16`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PAF_AUDIO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AVBuffer, AVChannelLayout, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame,
    AVPacket,
};
use std::collections::VecDeque;

/// `PAF_SOUND_SAMPLES` (`libavcodec/paf.h`).
const PAF_SOUND_SAMPLES: usize = 2205;
/// `PAF_SOUND_FRAME_SIZE = ((256 + PAF_SOUND_SAMPLES) * 2)`.
const PAF_SOUND_FRAME_SIZE: usize = (256 + PAF_SOUND_SAMPLES) * 2;

/// Packed Animation File audio decoder (`ff_paf_audio_decoder`).
#[derive(Debug)]
pub struct PafAudioDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for PafAudioDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl PafAudioDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        let frames = data.len() / PAF_SOUND_FRAME_SIZE;
        if frames < 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        // C: frame->nb_samples = PAF_SOUND_SAMPLES * frames; always 2 channels.
        let mut samples = vec![0i16; PAF_SOUND_SAMPLES * frames * 2];
        let mut src = 0usize;
        let mut out = 0usize;
        for _ in 0..frames {
            // codebook of 256 16-bit samples and 8-bit indices to it
            let mut cb = [0i16; 256];
            for (i, c) in cb.iter_mut().enumerate() {
                let lo = data[src + i * 2];
                let hi = data[src + i * 2 + 1];
                *c = i16::from_le_bytes([lo, hi]);
            }
            src += 256 * 2;
            // always 2 channels
            for _ in 0..PAF_SOUND_SAMPLES * 2 {
                samples[out] = cb[data[src] as usize];
                out += 1;
                src += 1;
            }
        }

        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_S16;
        frame.nb_samples = (PAF_SOUND_SAMPLES * frames) as i32;
        frame.ch_layout = AVChannelLayout {
            order: 1, // AV_CHANNEL_ORDER_NATIVE
            nb_channels: 2,
            mask: 0x3, // AV_CH_LAYOUT_STEREO
            map: Vec::new(),
        };
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        Ok(Some(frame))
    }
}

impl Decoder for PafAudioDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // C: if (avctx->ch_layout.nb_channels != 2) return AVERROR_INVALIDDATA;
        if par.ch_layout.nb_channels != 2 {
            return Err(AVERROR_INVALIDDATA);
        }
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
                if let Some(f) = self.decode(pkt.data())? {
                    self.queue.push_back(f);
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
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_PAF_AUDIO
    }

    fn name(&self) -> &'static str {
        "paf_audio"
    }
}
