//! Westwood SNDx codecs (SND1) - literal port of `libavcodec/ws-snd1.c`.
//!
//! A small ADPCM/run-length hybrid used by Westwood VQA files. Output is
//! packed mono u8 (`AV_SAMPLE_FMT_U8`). Packet header: `u16le out_size`,
//! `u16le in_size`, then the compressed payload.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_WESTWOOD_SND1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AVChannelLayout, AVFrame, AVPacket, AV_SAMPLE_FMT_U8, AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA,
};
use std::collections::VecDeque;

const WS_ADPCM_4BIT: [i8; 16] = [
    -9, -8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8,
];

fn clip_uint8(a: i32) -> u8 {
    a.clamp(0, 255) as u8
}

/// Westwood SND1 decoder (`ff_ws_snd1_decoder`).
#[derive(Debug)]
pub struct WsSnd1Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for WsSnd1Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl WsSnd1Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn make_frame(samples: &[u8]) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_U8;
        frame.nb_samples = samples.len() as i32;
        frame.ch_layout = AVChannelLayout {
            order: 1,
            nb_channels: 1,
            mask: 4,
            map: Vec::new(),
        };
        frame.buf[0] = Some(AVBuffer::from_bytes(samples));
        frame.linesize[0] = samples.len() as i32;
        frame
    }

    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        let buf_size = data.len();
        if buf_size == 0 {
            return Ok(None);
        }
        if buf_size < 4 {
            return Err(rustmpeg_util::error::averror(libc_einval()));
        }
        let out_size = u16::from_le_bytes([data[0], data[1]]) as usize;
        let in_size = u16::from_le_bytes([data[2], data[3]]) as usize;
        let mut buf = 4usize;
        // C compares against the whole packet size, header included.
        if in_size > buf_size {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut samples = vec![0u8; out_size];
        if in_size == out_size {
            let avail = buf_size - buf;
            let n = out_size.min(avail);
            samples[..n].copy_from_slice(&data[buf..buf + n]);
            return Ok(Some(Self::make_frame(&samples)));
        }

        let mut sample: i32 = 128;
        let mut pos = 0usize;
        while pos < out_size && buf < buf_size {
            let code = (data[buf] >> 6) as i32;
            let mut count = data[buf] & 0x3F;
            buf += 1;

            let smp = match code {
                0 => 4 * (count as usize + 1),
                1 => 2 * (count as usize + 1),
                2 => {
                    if count & 0x20 != 0 {
                        1
                    } else {
                        count as usize + 1
                    }
                }
                _ => count as usize + 1,
            };
            if out_size - pos < smp {
                break;
            }
            let size = if (code == 2 && (count & 0x20) != 0) || code == 3 {
                0
            } else {
                count as usize + 1
            };
            if buf + size > buf_size {
                break;
            }

            match code {
                0 => {
                    // ADPCM 2-bit
                    count += 1;
                    while count > 0 {
                        let c = data[buf];
                        buf += 1;
                        sample += (c & 0x3) as i32 - 2;
                        samples[pos] = clip_uint8(sample);
                        pos += 1;
                        sample += ((c >> 2) & 0x3) as i32 - 2;
                        samples[pos] = clip_uint8(sample);
                        pos += 1;
                        sample += ((c >> 4) & 0x3) as i32 - 2;
                        samples[pos] = clip_uint8(sample);
                        pos += 1;
                        sample += (c >> 6) as i32 - 2;
                        samples[pos] = clip_uint8(sample);
                        pos += 1;
                        count -= 1;
                    }
                }
                1 => {
                    // ADPCM 4-bit
                    count += 1;
                    while count > 0 {
                        let c = data[buf];
                        buf += 1;
                        sample += WS_ADPCM_4BIT[(c & 0xF) as usize] as i32;
                        samples[pos] = clip_uint8(sample);
                        pos += 1;
                        sample += WS_ADPCM_4BIT[(c >> 4) as usize] as i32;
                        samples[pos] = clip_uint8(sample);
                        pos += 1;
                        count -= 1;
                    }
                }
                2 => {
                    if count & 0x20 != 0 {
                        // big delta
                        let mut t: i8 = count as i8;
                        t <<= 3;
                        sample += (t as i32) >> 3;
                        samples[pos] = clip_uint8(sample);
                        pos += 1;
                    } else {
                        // copy
                        samples[pos..pos + smp].copy_from_slice(&data[buf..buf + smp]);
                        pos += smp;
                        buf += smp;
                        sample = data[buf - 1] as i32;
                    }
                }
                _ => {
                    // run
                    for s in samples[pos..pos + smp].iter_mut() {
                        *s = sample as u8;
                    }
                    pos += smp;
                }
            }
        }

        let frame = Self::make_frame(&samples[..pos]);
        Ok(Some(frame))
    }
}

/// `EINVAL` on the platforms this project targets.
fn libc_einval() -> i32 {
    22
}

impl Decoder for WsSnd1Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.sample_rate <= 0 {
            return Err(rustmpeg_util::error::averror(libc_einval()));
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
        AV_CODEC_ID_WESTWOOD_SND1
    }

    fn name(&self) -> &'static str {
        "ws_snd1"
    }
}
