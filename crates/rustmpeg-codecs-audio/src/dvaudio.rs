//! Ulead DV Audio decoder — port of libavcodec/dvaudiodec.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVAUDIO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

pub struct DvAudioDecoder {
    block_size: usize,
    is_12bit: bool,
    is_pal: bool,
    shuffle: [i16; 2000],
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl DvAudioDecoder {
    pub fn new() -> Self {
        DvAudioDecoder {
            block_size: 0,
            is_12bit: false,
            is_pal: false,
            shuffle: [0; 2000],
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    fn sample_count(buf: &[u8], dsf: bool) -> i32 {
        let samples = (buf[0] & 0x3f) as i32;
        match (buf[3] >> 3) & 0x07 {
            0 => samples + if dsf { 1896 } else { 1580 },
            1 => samples + if dsf { 1742 } else { 1452 },
            _ => samples + if dsf { 1264 } else { 1053 },
        }
    }

    fn decode_12to16(mut sample: u16) -> u16 {
        if sample >= 0x800 {
            sample |= 0xf000;
        }
        let mut shift = (sample & 0xf00) >> 8;
        if shift < 2 || shift > 0xd {
            sample
        } else if shift < 8 {
            shift -= 1;
            (sample - (256 * shift)) << shift
        } else {
            shift = 0xe - shift;
            ((sample + ((256 * shift) + 1)) << shift) - 1
        }
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        if data.len() < self.block_size {
            return Err(AVERROR_INVALIDDATA);
        }
        let nb_samples = Self::sample_count(&data[244..], self.is_pal);
        let mut out: Vec<i16> = Vec::with_capacity(nb_samples as usize * 2);
        for i in 0..nb_samples as usize {
            let v = &data[self.shuffle[i] as usize..];
            if self.is_12bit {
                out.push(Self::decode_12to16((v[0] as u16) << 4 | ((v[2] >> 4) & 0x0f) as u16) as i16);
                out.push(Self::decode_12to16((v[1] as u16) << 4 | (v[2] & 0x0f) as u16) as i16);
            } else {
                let off = if self.is_pal { 4320 } else { 3600 };
                out.push(i16::from_be_bytes([v[0], v[1]]));
                out.push(i16::from_be_bytes([v[off], v[off + 1]]));
            }
        }
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::av_get_sample_fmt("s16");
        frame.nb_samples = nb_samples;
        frame.channels = 2;
        frame.sample_rate = if self.is_12bit { 32000 } else { 48000 };
        let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Default for DvAudioDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for DvAudioDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_tag == 0x0215 {
            self.block_size = 7200;
        } else if par.codec_tag == 0x0216 {
            self.block_size = 8640;
        } else if par.block_align == 7200 || par.block_align == 8640 {
            self.block_size = par.block_align as usize;
        } else {
            return Err(-22); // AVERROR(EINVAL)
        }
        self.is_pal = self.block_size == 8640;
        self.is_12bit = par.bits_per_coded_sample == 12;
        let a: usize = if self.is_pal { 18 } else { 15 };
        let b = 3 * a;
        for i in 0..2000usize {
            self.shuffle[i] = (80 * ((21 * (i % 3) + 9 * (i / 3) + ((i / a) % 3)) % b)
                + (2 + self.is_12bit as usize) * (i / b)
                + 8) as i16;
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
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DVAUDIO
    }

    fn name(&self) -> &'static str {
        "dvaudio"
    }
}
