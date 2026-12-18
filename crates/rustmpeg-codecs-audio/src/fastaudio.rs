//! MobiClip FastAudio decoder - literal port of `libavcodec/fastaudio.c`.
//!
//! Every subframe carries 10 little-endian 32-bit words per channel: eight
//! quantizer indices, four amplitude indices, four padding offsets and eight
//! 21-entry sample groups of 3-bit values. The decoded spectrum feeds a
//! 256-tap inverse transform followed by an 8-tap LPC post-filter with a
//! one-pole low-pass. Output is planar `f32`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FASTAUDIO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_FLTP, AVBuffer, AVChannelLayout, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame,
    AVPacket,
};
use std::collections::VecDeque;

/// `bits[8]`: bit width of each of the eight quantizer indices.
const BITS: [i32; 8] = [6, 6, 5, 5, 4, 0, 3, 3];

/// `ChannelItems`: LPC history plus the one-pole accumulator.
#[derive(Clone, Copy, Default)]
struct ChannelItems {
    f: [f32; 8],
    last: f32,
}

/// `bytestream2_get_le32()`: little-endian 32-bit read; when fewer than four
/// bytes remain the context is advanced to the end and zero is returned.
struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn get_le32(&mut self) -> u32 {
        if self.remaining() < 4 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u32::from_le_bytes([
            self.buf[self.pos],
            self.buf[self.pos + 1],
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
        ]);
        self.pos += 4;
        v
    }
}

/// `read_bits()`: MSB-first bit extraction from the 10-word little-endian
/// word array. `pos` is a bit position; for `bits == 0` the C expression
/// `(pos - 1) / 32` truncates toward zero (index 0) and the mask is zero.
fn read_bits(bits: i32, pos: &mut i32, src: &[u32; 10]) -> i32 {
    let p = *pos + bits;
    let idx = (p - 1) / 32;
    let r = src[idx as usize] >> ((-p) & 31);
    *pos = p;
    (r & ((1u32 << bits) - 1)) as i32
}

/// `set_sample()`.
fn set_sample(i: usize, j: usize, v: i32, result: &mut [f32; 256], pads: &[i32; 4], value: f32) {
    result[i * 64 + pads[i] as usize + j * 3] = value * (2 * v - 7) as f32;
}

/// MobiClip FastAudio decoder (`ff_fastaudio_decoder`).
pub struct FastAudioDecoder {
    table: [[f32; 64]; 8],
    ch: Vec<ChannelItems>,
    channels: usize,
    sample_rate: i32,
    ch_layout: AVChannelLayout,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for FastAudioDecoder {
    fn default() -> Self {
        Self {
            table: [[0.0; 64]; 8],
            ch: Vec::new(),
            channels: 0,
            sample_rate: 0,
            ch_layout: AVChannelLayout::default(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl FastAudioDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `fastaudio_init()` table construction.
    fn init_tables(&mut self) {
        let t = &mut self.table;
        for i in 0..8 {
            t[0][i] = (i as f32 - 159.5) / 160.0;
        }
        for i in 0..11 {
            t[0][i + 8] = (i as f32 - 37.5) / 40.0;
        }
        for i in 0..27 {
            t[0][i + 8 + 11] = (i as f32 - 13.0) / 20.0;
        }
        for i in 0..11 {
            t[0][i + 8 + 11 + 27] = (i as f32 + 27.5) / 40.0;
        }
        for i in 0..7 {
            t[0][i + 8 + 11 + 27 + 11] = (i as f32 + 152.5) / 160.0;
        }

        t[1] = t[0];

        for i in 0..7 {
            t[2][i] = (i as f32 - 33.5) / 40.0;
        }
        for i in 0..25 {
            t[2][i + 7] = (i as f32 - 13.0) / 20.0;
        }

        for i in 0..32 {
            t[3][i] = -t[2][31 - i];
        }

        for i in 0..16 {
            t[4][i] = i as f32 * 0.22 / 3.0 - 0.6;
        }
        for i in 0..16 {
            t[5][i] = i as f32 * 0.20 / 3.0 - 0.3;
        }
        for i in 0..8 {
            t[6][i] = i as f32 * 0.36 / 3.0 - 0.4;
        }
        for i in 0..8 {
            t[7][i] = i as f32 * 0.34 / 3.0 - 0.2;
        }
    }

    /// `fastaudio_decode()`.
    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        let channels = self.channels;
        if channels == 0 {
            // Upstream divides by zero here; reject instead of panicking.
            return Err(AVERROR_INVALIDDATA);
        }

        let subframes = data.len() / (40 * channels);
        if subframes == 0 || subframes > (i32::MAX / 256) as usize {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut gb = ByteReader::new(data);
        let mut planes: Vec<Vec<f32>> = vec![Vec::with_capacity(subframes * 256); channels];

        for _subframe in 0..subframes {
            for channel in 0..channels {
                let table = &self.table;
                let ch = &mut self.ch[channel];
                let mut result = [0.0f32; 256];
                let mut src = [0u32; 10];
                let mut pos = 0i32;

                for s in src.iter_mut() {
                    *s = gb.get_le32();
                }

                let mut m = [0.0f32; 8];
                for i in 0..8 {
                    m[7 - i] = table[i][read_bits(BITS[i], &mut pos, &src) as usize];
                }

                let mut inds = [0i32; 4];
                for i in 0..4 {
                    inds[3 - i] = read_bits(6, &mut pos, &src);
                }

                let mut pads = [0i32; 4];
                for i in 0..4 {
                    pads[3 - i] = read_bits(2, &mut pos, &src);
                }

                let mut index5 = 0i32;
                for i in 0..4 {
                    // av_int2float((inds[i] + 1) << 20) * powf(2.f, 116.f)
                    let value = f32::from_bits(((inds[i] + 1) as u32) << 20) * (2.0f32).powi(116);

                    let mut tmp = 0i32;
                    for j in 0..21 {
                        let v = if j == 20 {
                            tmp / 2
                        } else {
                            read_bits(3, &mut pos, &src)
                        };
                        set_sample(i as usize, j, v, &mut result, &pads, value);
                        if j % 10 == 9 {
                            tmp = 4 * tmp + read_bits(2, &mut pos, &src);
                        }
                        if j == 20 {
                            index5 = (2 * index5 + tmp % 2).min(63);
                        }
                    }

                    m[2] = table[5][index5 as usize];
                }

                for r in result.iter_mut() {
                    let mut x = *r;

                    for j in 0..8 {
                        x -= m[j] * ch.f[j];
                        ch.f[j] += m[j] * x;
                    }

                    ch.f.copy_within(1..8, 0);
                    ch.f[7] = x;
                    ch.last = x + ch.last * 0.86;
                    *r = ch.last * 2.0;
                }

                planes[channel].extend_from_slice(&result);
            }
        }

        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.nb_samples = (subframes * 256) as i32;
        frame.sample_rate = self.sample_rate;
        frame.channels = channels as i32;
        frame.ch_layout = self.ch_layout.clone();
        for (i, plane) in planes.iter().enumerate() {
            let mut bytes = Vec::with_capacity(plane.len() * 4);
            for v in plane {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
            frame.data_offset[i] = 0;
            frame.linesize[i] = (plane.len() * 4) as i32;
        }

        Ok(Some(frame))
    }
}

impl Decoder for FastAudioDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels;
        if channels < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.channels = channels as usize;
        self.sample_rate = par.sample_rate;
        let mask = if par.ch_layout.mask != 0 {
            par.ch_layout.mask
        } else if channels == 1 {
            0x4
        } else if channels == 2 {
            0x3
        } else {
            (1u64 << channels.min(63)) - 1
        };
        self.ch_layout = AVChannelLayout {
            order: 1, // AV_CHANNEL_ORDER_NATIVE
            nb_channels: channels,
            mask,
            map: Vec::new(),
        };
        self.init_tables();
        self.ch = vec![ChannelItems::default(); self.channels];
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
        AV_CODEC_ID_FASTAUDIO
    }

    fn name(&self) -> &'static str {
        "fastaudio"
    }
}
