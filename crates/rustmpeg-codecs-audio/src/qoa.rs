//! QOA decoder — port of `libavcodec/qoidec.c`, S16 packed output.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_QOA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA};

const QOA_SLICE_LEN: usize = 20;
const QOA_LMS_LEN: usize = 4;

const DEQUANT: [[i32; 8]; 16] = [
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

#[derive(Debug, Clone, Copy)]
struct Channel {
    history: [i32; QOA_LMS_LEN],
    weights: [i32; QOA_LMS_LEN],
}

impl Channel {
    fn predict(&self) -> i32 {
        let mut prediction: u32 = 0;
        for i in 0..QOA_LMS_LEN {
            prediction = prediction.wrapping_add(
                (self.weights[i] as u32).wrapping_mul(self.history[i] as u32),
            );
        }
        (prediction as i32) >> 13
    }

    fn update(&mut self, sample: i32, residual: i32) {
        let delta = residual >> 4;
        for i in 0..QOA_LMS_LEN {
            self.weights[i] = self.weights[i].wrapping_add(if self.history[i] < 0 { -delta } else { delta });
        }
        for i in 0..QOA_LMS_LEN - 1 {
            self.history[i] = self.history[i + 1];
        }
        self.history[QOA_LMS_LEN - 1] = sample;
    }
}

/// QOA decoder.
#[derive(Debug)]
pub struct QoaDecoder {
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    ch: Vec<Channel>,
    sample_rate: i32,
    channels: i32,
}

impl Default for QoaDecoder {
    fn default() -> Self {
        Self {
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            ch: Vec::new(),
            sample_rate: 0,
            channels: 0,
        }
    }
}

impl QoaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        if data.len() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let nb_channels = data[0] as usize;
        let sample_rate = ((data[1] as i32) << 16) | ((data[2] as i32) << 8) | data[3] as i32;
        if sample_rate == 0 || nb_channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.sample_rate = sample_rate;
        self.channels = nb_channels as i32;
        if self.ch.len() < nb_channels {
            self.ch.resize(
                nb_channels,
                Channel { history: [0; QOA_LMS_LEN], weights: [0; QOA_LMS_LEN] },
            );
        }
        let nb_samples = i16::from_be_bytes([data[4], data[5]]) as usize;
        let frame_size = i16::from_be_bytes([data[6], data[7]]) as usize;
        if frame_size > data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let need = 8 + QOA_LMS_LEN * 4 * nb_channels
            + 8 * ((nb_samples + QOA_SLICE_LEN - 1) / QOA_SLICE_LEN) * nb_channels;
        if data.len() < need {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut samples = vec![0i16; nb_samples * nb_channels];
        let mut pos = 8usize;
        for chn in 0..nb_channels {
            for n in 0..QOA_LMS_LEN {
                self.ch[chn].history[n] =
                    i16::from_be_bytes([data[pos], data[pos + 1]]) as i32;
                pos += 2;
            }
            for n in 0..QOA_LMS_LEN {
                self.ch[chn].weights[n] =
                    i16::from_be_bytes([data[pos], data[pos + 1]]) as i32;
                pos += 2;
            }
        }
        let mut sample_index = 0usize;
        while sample_index < nb_samples {
            for chn in 0..nb_channels {
                let slice = u64::from_be_bytes(data[pos..pos + 8].try_into().unwrap());
                pos += 8;
                let scalefactor = ((slice >> 60) & 0xF) as usize;
                let slice_start = sample_index * nb_channels + chn;
                let slice_end = (sample_index + QOA_SLICE_LEN).min(nb_samples) * nb_channels + chn;
                let mut sl = slice;
                let mut si = slice_start;
                while si < slice_end {
                    let predicted = self.ch[chn].predict();
                    let quantized = ((sl >> 57) & 0x7) as usize;
                    let dequantized = DEQUANT[scalefactor][quantized];
                    let reconstructed = predicted.wrapping_add(dequantized).clamp(-32768, 32767);
                    samples[si] = reconstructed as i16;
                    sl <<= 3;
                    self.ch[chn].update(reconstructed, dequantized);
                    si += nb_channels;
                }
            }
            sample_index += QOA_SLICE_LEN;
        }
        let mut pcm = Vec::with_capacity(samples.len() * 2);
        for v in &samples {
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
        frame.channels = nb_channels as i32;
        frame.sample_rate = sample_rate;
        frame.nb_samples = nb_samples as i32;
        frame.width = nb_samples as i32;
        frame.time_base = AVRational::new(1, sample_rate.max(1));
        frame.channel_layout = match nb_channels {
            1 => 0x4,
            2 => 0x3,
            _ => 0,
        };
        frame.linesize[0] = pcm.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&pcm));
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for QoaDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.sample_rate = par.sample_rate;
        self.channels = par.ch_layout.nb_channels;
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
        self.ch.clear();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_QOA
    }

    fn name(&self) -> &'static str {
        "qoa"
    }
}
