//! ADX ADPCM decoder — port of `libavcodec/adxdec.c` (incl.
//! `ff_adx_calculate_coeffs` from adx.c), S16P planar output.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ADPCM_ADX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA};

const COEFF_BITS: i32 = 12;
const BLOCK_SIZE: usize = 18;
const BLOCK_SAMPLES: usize = 32;
const MAX_CHANNELS: usize = 6;

pub(crate) fn calculate_coeffs(cutoff: i32, sample_rate: i32, bits: i32, coeff: &mut [i32; 2]) {
    let a = std::f64::consts::SQRT_2 - ((2.0 * std::f64::consts::PI * cutoff as f64) / sample_rate as f64).cos();
    let b = std::f64::consts::SQRT_2 - 1.0;
    let c = (a - ((a + b) * (a - b)).sqrt()) / b;
    coeff[0] = rustmpeg_swresample::convert::lrintf((c * 2.0 * (1u32 << bits) as f64) as f32);
    coeff[1] = rustmpeg_swresample::convert::lrintf((-(c * c) * (1u32 << bits) as f64) as f32);
}

/// ADX decoder.
#[derive(Debug)]
pub struct AdxDecoder {
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    channels: usize,
    prev: [[i32; 2]; MAX_CHANNELS], // [s1, s2] per channel
    header_parsed: bool,
    eof: bool,
    coeff: [i32; 2],
    sample_rate: i32,
}

impl Default for AdxDecoder {
    fn default() -> Self {
        Self {
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            channels: 0,
            prev: [[0; 2]; MAX_CHANNELS],
            header_parsed: false,
            eof: false,
            coeff: [0; 2],
            sample_rate: 0,
        }
    }
}

impl AdxDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_header(&mut self, buf: &[u8]) -> Result<usize, i32> {
        if buf.len() < 24 {
            return Err(AVERROR_INVALIDDATA);
        }
        if u16::from_be_bytes([buf[0], buf[1]]) != 0x8000 {
            return Err(AVERROR_INVALIDDATA);
        }
        let offset = u16::from_be_bytes([buf[2], buf[3]]) as usize + 4;
        if buf.len() >= offset && offset >= 6 && &buf[offset - 6..offset] != b"(c)CRI" {
            return Err(AVERROR_INVALIDDATA);
        }
        if buf[4] != 3 || buf[5] != 18 || buf[6] != 4 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let channels = buf[7] as usize;
        if channels == 0 || channels > MAX_CHANNELS {
            return Err(AVERROR_INVALIDDATA);
        }
        let sample_rate = i32::from_be_bytes(buf[8..12].try_into().unwrap());
        if sample_rate < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let cutoff = i16::from_be_bytes([buf[16], buf[17]]) as i32;
        calculate_coeffs(cutoff, sample_rate, COEFF_BITS, &mut self.coeff);
        self.channels = channels;
        self.sample_rate = sample_rate;
        Ok(offset)
    }

    fn decode_block(&mut self, out: &mut [i16], offset: usize, inp: &[u8], ch: usize) -> bool {
        let prev = &mut self.prev[ch];
        let scale = i16::from_be_bytes([inp[0], inp[1]]) as i32;
        if scale & 0x8000 != 0 {
            return true; // EOF block
        }
        let mut gb = GetBitContext::init_get_bits(&inp[2..BLOCK_SIZE]);
        let mut s1 = prev[0];
        let mut s2 = prev[1];
        for i in 0..BLOCK_SAMPLES {
            let d = gb.get_sbits(4);
            let s0 = d * scale + ((self.coeff[0] * s1 + self.coeff[1] * s2) >> COEFF_BITS);
            s2 = s1;
            s1 = s0.clamp(-32768, 32767);
            out[offset + i] = s1 as i16;
        }
        prev[0] = s1;
        prev[1] = s2;
        false
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        if self.eof {
            return Ok(());
        }
        let mut buf = data;
        if !self.header_parsed && buf.len() >= 2 && u16::from_be_bytes([buf[0], buf[1]]) == 0x8000 {
            let header_size = self.decode_header(buf)?;
            self.header_parsed = true;
            if buf.len() < header_size {
                return Err(AVERROR_INVALIDDATA);
            }
            buf = &buf[header_size..];
        }
        if !self.header_parsed {
            return Err(AVERROR_INVALIDDATA);
        }
        let frame_size = BLOCK_SIZE * self.channels;
        let num_blocks = buf.len() / frame_size;
        if num_blocks == 0 || buf.len() % frame_size != 0 {
            if buf.len() >= 4 && (u16::from_be_bytes([buf[0], buf[1]]) as i32) & 0x8000 != 0 {
                self.eof = true;
                return Ok(());
            }
            return Err(AVERROR_INVALIDDATA);
        }
        let nb_samples = num_blocks * BLOCK_SAMPLES;
        let mut planes: Vec<Vec<i16>> = vec![vec![0i16; nb_samples]; self.channels];
        let mut off = 0usize;
        let mut samples_offset = 0usize;
        'outer: for _ in 0..num_blocks {
            for ch in 0..self.channels {
                if buf.len() - off < BLOCK_SIZE || self.decode_block(&mut planes[ch], samples_offset, &buf[off..], ch) {
                    self.eof = true;
                    break 'outer;
                }
                off += BLOCK_SIZE;
            }
            samples_offset += BLOCK_SAMPLES;
        }
        if samples_offset == 0 {
            return Ok(());
        }
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::AV_SAMPLE_FMT_S16P;
        frame.channels = self.channels as i32;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = samples_offset as i32;
        frame.width = samples_offset as i32;
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        frame.channel_layout = if self.channels == 1 { 0x4 } else if self.channels == 2 { 0x3 } else { 0 };
        for (ch, p) in planes.iter().enumerate() {
            let mut bytes = Vec::with_capacity(samples_offset * 2);
            for v in &p[..samples_offset] {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            frame.linesize[ch] = bytes.len() as i32;
            frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
        }
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for AdxDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.extradata.len() >= 24 {
            self.decode_header(&par.extradata)?;
            self.header_parsed = true;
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
        self.prev = [[0; 2]; MAX_CHANNELS];
        self.eof = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ADPCM_ADX
    }

    fn name(&self) -> &'static str {
        "adpcm_adx"
    }
}
