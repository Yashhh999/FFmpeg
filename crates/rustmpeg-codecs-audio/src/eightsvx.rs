//! 8SVX fibonacci/exponential delta decoder (8svx.c), clean-room port.
//!
//! The first packet is buffered whole; frames of up to 2048 input bytes
//! (4096 output samples per channel) are emitted per packet pull.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_8SVX_EXP, AV_CODEC_ID_8SVX_FIB};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const FIBONACCI: [i8; 16] = [-34, -21, -13, -8, -5, -3, -2, -1, 0, 1, 2, 3, 5, 8, 13, 21];
const EXPONENTIAL: [i8; 16] = [-128, -64, -32, -16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16, 32, 64];
const MAX_FRAME_SIZE: usize = 2048;

pub struct EightSvxDecoder {
    table: &'static [i8; 16],
    channels: usize,
    fib_acc: [u8; 2],
    data: Vec<Vec<u8>>,
    data_idx: usize,
    first_packet_done: bool,
    opened: bool,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    sample_rate: i32,
}

impl Default for EightSvxDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl EightSvxDecoder {
    pub fn new() -> Self {
        EightSvxDecoder {
            table: &FIBONACCI,
            channels: 0,
            fib_acc: [0; 2],
            data: Vec::new(),
            data_idx: 0,
            first_packet_done: false,
            opened: false,
            queue: VecDeque::new(),
            flushed: false,
            sample_rate: 0,
        }
    }

    fn decode_chunk(&mut self, ch: usize, src: &[u8]) -> Vec<u8> {
        let mut val: i32 = self.fib_acc[ch] as i32;
        let mut out = Vec::with_capacity(src.len() * 2);
        for &d in src {
            val = (val + self.table[(d & 0xF) as usize] as i32).clamp(0, 255);
            out.push(val as u8);
            val = (val + self.table[(d >> 4) as usize] as i32).clamp(0, 255);
            out.push(val as u8);
        }
        self.fib_acc[ch] = val as u8;
        out
    }

    fn emit_frames(&mut self) {
        // data_size == data[0].len()
        let data_size = if self.data.is_empty() { 0 } else { self.data[0].len() };
        while self.data_idx < data_size {
            let buf_size = MAX_FRAME_SIZE.min(data_size - self.data_idx);
            let mut frame = AVFrame::new();
            frame.format = rustmpeg_util::av_get_sample_fmt("u8p");
            frame.nb_samples = (buf_size * 2) as i32;
            frame.sample_rate = self.sample_rate;
            frame.channels = self.channels as i32;
            for ch in 0..self.channels {
                let src: Vec<u8> = self.data[ch][self.data_idx..self.data_idx + buf_size].to_vec();
                let decoded = self.decode_chunk(ch, &src);
                frame.buf[ch] = Some(AVBuffer::from_bytes(&decoded));
                frame.linesize[ch] = decoded.len() as i32;
            }
            self.queue.push_back(frame);
            self.data_idx += buf_size;
        }
    }
}

impl Decoder for EightSvxDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels;
        if channels < 1 || channels > 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.channels = channels as usize;
        self.sample_rate = par.sample_rate;
        self.table = match par.codec_id {
            AV_CODEC_ID_8SVX_FIB => &FIBONACCI,
            AV_CODEC_ID_8SVX_EXP => &EXPONENTIAL,
            _ => &FIBONACCI,
        };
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
                if !self.first_packet_done {
                    let data = pkt.data();
                    let channels = self.channels;
                    let hdr_size = 2usize;
                    if data.len() < (hdr_size + 1) * channels {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let chan_size = data.len() / channels - hdr_size;
                    self.fib_acc[0] = data[1].wrapping_add(128);
                    if channels == 2 {
                        self.fib_acc[1] = data[2 + chan_size + 1].wrapping_add(128);
                    }
                    self.data_idx = 0;
                    self.data = vec![Vec::new(); channels];
                    self.data[0] = data[hdr_size..hdr_size + chan_size].to_vec();
                    if channels == 2 {
                        self.data[1] = data[2 * hdr_size + chan_size..2 * hdr_size + 2 * chan_size].to_vec();
                    }
                    self.first_packet_done = true;
                    self.emit_frames();
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            return Ok(f);
        }
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_8SVX_FIB
    }

    fn name(&self) -> &'static str {
        "8svx_fib"
    }
}
