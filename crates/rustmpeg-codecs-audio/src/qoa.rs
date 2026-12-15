//! QOA (Quite OK Audio) decoder — port of libavcodec/qoadec.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_QOA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const QOA_SLICE_LEN: usize = 20;
const QOA_LMS_LEN: usize = 4;

const DEQUANT_TAB: [[i32; 8]; 16] = [
    [1, -1, 3, -3, 5, -5, 7, -7],
    [5, -5, 18, -18, 32, -32, 49, -49],
    [16, -16, 53, -53, 95, -95, 147, -147],
    [34, -34, 113, -113, 203, -203, 315, -315],
    [63, -63, 210, -210, 378, -378, 588, -588],
    [104, -104, 345, -345, 621, -621, 966, -966],
    [158, -158, 528, -528, 950, -950, 1477, -1477],
    [228, -228, 760, -760, 1368, -1368, 2128, -2128],
    [316, -316, 1053, -1053, 1895, -1895, 2947, -2947],
    [422, -422, 1405, -1405, 2529, -2529, 3934, -3934],
    [548, -548, 1828, -1828, 3290, -3290, 5117, -5117],
    [696, -696, 2320, -2320, 4176, -4176, 6496, -6496],
    [868, -868, 2893, -2893, 5207, -5207, 8099, -8099],
    [1064, -1064, 3548, -3548, 6386, -6386, 9933, -9933],
    [1286, -1286, 4288, -4288, 7718, -7718, 12005, -12005],
    [1536, -1536, 5120, -5120, 9216, -9216, 14336, -14336],
];

#[derive(Clone, Copy)]
struct LmsState {
    history: [i32; QOA_LMS_LEN],
    weights: [i32; QOA_LMS_LEN],
}

impl LmsState {
    fn predict(&self) -> i32 {
        let mut p: i32 = 0;
        for i in 0..QOA_LMS_LEN {
            p = p.wrapping_add((self.weights[i] as u32).wrapping_mul(self.history[i] as u32) as i32);
        }
        p >> 13
    }
    fn update(&mut self, sample: i32, residual: i32) {
        let delta = residual >> 4;
        for i in 0..QOA_LMS_LEN {
            self.weights[i] += if self.history[i] < 0 { -delta } else { delta };
        }
        for i in 0..QOA_LMS_LEN - 1 {
            self.history[i] = self.history[i + 1];
        }
        self.history[QOA_LMS_LEN - 1] = sample;
    }
}

pub struct QoaDecoder {
    channels: usize,
    ch: Vec<LmsState>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl QoaDecoder {
    pub fn new() -> Self {
        QoaDecoder {
            channels: 0,
            ch: Vec::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        // bytestream2 reads (BE), zero-padded past end (FFmpeg semantics for
        // the checked paths below; bounds are validated explicitly).
        let get_byte = |pos: &mut usize| -> u8 {
            let v = if *pos < data.len() { data[*pos] } else { 0 };
            *pos += 1;
            v
        };
        let get_be16 = |pos: &mut usize| -> u16 {
            ((get_byte(pos) as u16) << 8) | get_byte(pos) as u16
        };
        let get_be24 = |pos: &mut usize| -> u32 {
            ((get_byte(pos) as u32) << 16) | ((get_byte(pos) as u32) << 8) | get_byte(pos) as u32
        };
        let get_be64 = |pos: &mut usize| -> u64 {
            let mut v: u64 = 0;
            for _ in 0..8 {
                v = (v << 8) | get_byte(pos) as u64;
            }
            v
        };

        let mut pos = 0usize;
        let nb_channels = get_byte(&mut pos) as usize;
        let sample_rate = get_be24(&mut pos);
        if sample_rate == 0 || nb_channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.ch.len() < nb_channels {
            self.ch.resize(
                nb_channels,
                LmsState { history: [0; QOA_LMS_LEN], weights: [0; QOA_LMS_LEN] },
            );
        }
        self.channels = nb_channels;
        let nb_samples = get_be16(&mut pos) as usize;
        let frame_size = get_be16(&mut pos) as usize;
        if frame_size > data.len() {
            return Err(-1094995529);
        }
        let needed = 8 + QOA_LMS_LEN * 4 * nb_channels
            + 8 * ((nb_samples + QOA_SLICE_LEN - 1) / QOA_SLICE_LEN) * nb_channels;
        if data.len() < needed {
            return Err(-1094995529);
        }

        for ch in 0..nb_channels {
            for n in 0..QOA_LMS_LEN {
                self.ch[ch].history[n] = get_be16(&mut pos) as i16 as i32;
            }
            for n in 0..QOA_LMS_LEN {
                self.ch[ch].weights[n] = get_be16(&mut pos) as i16 as i32;
            }
        }

        let mut samples = vec![0i16; nb_samples * nb_channels];
        let mut sample_index = 0usize;
        while sample_index < nb_samples {
            for ch in 0..nb_channels {
                let mut slice = get_be64(&mut pos);
                let scalefactor = ((slice >> 60) & 0xf) as usize;
                let slice_start = sample_index * nb_channels + ch;
                let slice_end = (sample_index + QOA_SLICE_LEN).min(nb_samples) * nb_channels + ch;
                let mut si = slice_start;
                while si < slice_end {
                    let predicted = self.ch[ch].predict();
                    let quantized = ((slice >> 57) & 0x7) as usize;
                    let dequantized = DEQUANT_TAB[scalefactor][quantized];
                    let reconstructed = (predicted + dequantized).clamp(-32768, 32767);
                    samples[si] = reconstructed as i16;
                    slice <<= 3;
                    self.ch[ch].update(reconstructed, dequantized);
                    si += nb_channels;
                }
            }
            sample_index += QOA_SLICE_LEN;
        }

        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::av_get_sample_fmt("s16");
        frame.nb_samples = nb_samples as i32;
        frame.channels = nb_channels as i32;
        frame.sample_rate = sample_rate as i32;
        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Default for QoaDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for QoaDecoder {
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
                self.decode_packet(pkt.data())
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
        AV_CODEC_ID_QOA
    }

    fn name(&self) -> &'static str {
        "qoa"
    }
}

