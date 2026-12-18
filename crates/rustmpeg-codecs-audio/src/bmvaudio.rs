//! Discworld II BMV audio decoder - literal port of `libavcodec/bmvaudio.c`.
//!
//! Each packet is `[total_blocks: u8]` followed by `total_blocks` blocks of
//! 1 scale byte + 64 interleaved stereo bytes. The output is packed stereo
//! s16 (`AV_SAMPLE_FMT_S16`), 32 samples per channel per block.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_BMV_AUDIO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AVChannelLayout, AVFrame, AVPacket, AV_SAMPLE_FMT_S16, AVBuffer, AVERROR_EOF,
    AVERROR_INVALIDDATA,
};
use std::collections::VecDeque;

const BMV_AUD_MULTS: [i32; 16] = [
    16512, 8256, 4128, 2064, 1032, 516, 258, 192, 129, 88, 64, 56, 48, 40, 36, 32,
];

fn clip_int16(a: i32) -> i16 {
    a.clamp(i16::MIN as i32, i16::MAX as i32) as i16
}

/// BMV audio decoder (`ff_bmv_audio_decoder`).
#[derive(Debug)]
pub struct BmvAudioDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for BmvAudioDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl BmvAudioDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let total_blocks = data[0] as usize;
        if data.len() < total_blocks * 65 + 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut buf = 1usize;
        let mut samples = vec![0i16; total_blocks * 32 * 2];
        let mut out = 0usize;
        for _ in 0..total_blocks {
            let mut code = data[buf];
            buf += 1;
            code = (code >> 1) | (code << 7);
            let scale = [
                BMV_AUD_MULTS[(code & 0xF) as usize],
                BMV_AUD_MULTS[(code >> 4) as usize],
            ];
            for _ in 0..32 {
                samples[out] = clip_int16((scale[0] * data[buf] as i8 as i32) >> 5);
                out += 1;
                buf += 1;
                samples[out] = clip_int16((scale[1] * data[buf] as i8 as i32) >> 5);
                out += 1;
                buf += 1;
            }
        }
        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_S16;
        frame.nb_samples = (total_blocks * 32) as i32;
        frame.ch_layout = AVChannelLayout {
            order: 1,
            nb_channels: 2,
            mask: 3,
            map: Vec::new(),
        };
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        Ok(frame)
    }
}

impl Decoder for BmvAudioDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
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

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_BMV_AUDIO
    }

    fn name(&self) -> &'static str {
        "bmv_audio"
    }
}
