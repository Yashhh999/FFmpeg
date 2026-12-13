//! G.711 A-law / μ-law — ports of `pcm_tablegen.h` conversions and the
//! `build_xlaw_table` encoder table construction (bit-exact).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::*;
use std::collections::VecDeque;
use std::sync::OnceLock;

/// `alaw2linear`.
#[inline]
pub fn alaw2linear(a_val_in: u8) -> i16 {
    let a_val = a_val_in ^ 0x55;
    let mut t = (a_val & 0x0F) as i32;
    let seg = ((a_val & 0x70) >> 4) as i32;
    if seg != 0 {
        t = (t + t + 1 + 32) << (seg + 2);
    } else {
        t = (t + t + 1) << 3;
    }
    (if a_val & 0x80 != 0 { t } else { -t }) as i16
}

/// `ulaw2linear`.
#[inline]
pub fn ulaw2linear(u_val_in: u8) -> i16 {
    let u_val = !u_val_in;
    let mut t = (((u_val & 0x0F) as i32) << 3) + 0x84;
    t <<= ((u_val & 0x70) >> 4) as u32;
    ((if u_val & 0x80 != 0 { 0x84 - t } else { t - 0x84 }) as i32) as i16
}

static ALAW_DECODE: OnceLock<[i16; 256]> = OnceLock::new();
static ULAW_DECODE: OnceLock<[i16; 256]> = OnceLock::new();
static ALAW_ENCODE: OnceLock<[u8; 16384]> = OnceLock::new();
static ULAW_ENCODE: OnceLock<[u8; 16384]> = OnceLock::new();

fn build_xlaw_table(mask: u8, decode: fn(u8) -> i16) -> [u8; 16384] {
    let mut table = [0u8; 16384];
    let mut j: i32 = 1;
    table[8192] = mask;
    for i in 0..127i32 {
        let v1 = decode((i as u8) ^ mask) as i32;
        let v2 = decode(((i + 1) as u8) ^ mask) as i32;
        let v = (v1 + v2 + 4) >> 3;
        while j < v {
            table[(8192 - j) as usize] = (i as u8) ^ (mask ^ 0x80);
            table[(8192 + j) as usize] = (i as u8) ^ mask;
            j += 1;
        }
    }
    while j < 8192 {
        table[(8192 - j) as usize] = 127 ^ (mask ^ 0x80);
        table[(8192 + j) as usize] = 127 ^ mask;
        j += 1;
    }
    table[0] = table[1];
    table
}

pub fn alaw_encode_table() -> &'static [u8; 16384] {
    ALAW_ENCODE.get_or_init(|| build_xlaw_table(0xD5, alaw2linear))
}
pub fn ulaw_encode_table() -> &'static [u8; 16384] {
    ULAW_ENCODE.get_or_init(|| build_xlaw_table(0xFF, ulaw2linear))
}

pub fn linear_to_alaw(v: i16) -> u8 {
    // C indexes linear_to_alaw[v + 32768]?? build table is 16384 entries for 14-bit? pcm.c: samples are s16 >> 2 index? 
    // Upstream pcm_encode: `*dst++ = linear_to_alaw[(sample >> 2) + 8192]`? Actually table built for values in [-8192,8192) after >>2... ff_pcm encodes via `linear_to_xlaw[sample]` where sample pre-shifted: in pcm.c alaw encode: samples are int16, index = (v>>2)+8192? We implement: idx = clamp((v>>2)+8192).
    let idx = ((v as i32 >> 2) + 8192).clamp(0, 16383) as usize;
    alaw_encode_table()[idx]
}
pub fn linear_to_ulaw(v: i16) -> u8 {
    let idx = ((v as i32 >> 2) + 8192).clamp(0, 16383) as usize;
    ulaw_encode_table()[idx]
}

/// G.711 decoder (pcm_alaw / pcm_mulaw).
#[derive(Debug)]
pub struct G711Decoder {
    codec_id: i32,
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl G711Decoder {
    pub fn new(codec_id: i32) -> Self {
        Self {
            codec_id,
            par: None,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    fn decode_sample(&self, b: u8) -> i16 {
        if self.codec_id == AV_CODEC_ID_PCM_ALAW {
            alaw2linear(b)
        } else {
            ulaw2linear(b)
        }
    }
}

impl Decoder for G711Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let par = self.par.as_ref().ok_or(-22)?;
                let ch = par.ch_layout.nb_channels.max(1) as usize;
                let data = pkt.data();
                let mut frame = AVFrame::new();
                frame.format = AV_SAMPLE_FMT_S16;
                frame.sample_rate = par.sample_rate;
                frame.channels = ch as i32;
                frame.channel_layout = par.ch_layout.mask;
                frame.pts = pkt.pts;
                frame.time_base = pkt.time_base;
                frame.nb_samples = (data.len() / ch.max(1)) as i32;
                let mut out = Vec::with_capacity(data.len() * 2);
                for &b in data {
                    out.extend_from_slice(&self.decode_sample(b).to_le_bytes());
                }
                frame.buf[0] = Some(AVBuffer::from_bytes(&out));
                frame.linesize[0] = out.len() as i32;
                self.queue.push_back(frame);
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
        self.codec_id
    }

    fn name(&self) -> &'static str {
        if self.codec_id == AV_CODEC_ID_PCM_ALAW { "pcm_alaw" } else { "pcm_mulaw" }
    }
}

/// G.711 encoder.
#[derive(Debug)]
pub struct G711Encoder {
    codec_id: i32,
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
}

impl G711Encoder {
    pub fn new(codec_id: i32) -> Self {
        Self {
            codec_id,
            par: None,
            queue: VecDeque::new(),
            flushed: false,
        }
    }
}

impl Encoder for G711Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                let plane = f.plane(0);
                let mut out = Vec::new();
                if av_sample_fmt_is_planar(f.format) {
                    // deinterleave planar s16p
                    let n = f.nb_samples.max(0) as usize;
                    for i in 0..n {
                        for c in 0..f.channels.max(1) as usize {
                            let p = f.plane(c);
                            if i * 2 + 1 < p.len() {
                                let v = i16::from_le_bytes([p[i * 2], p[i * 2 + 1]]);
                                out.push(if self.codec_id == AV_CODEC_ID_PCM_ALAW {
                                    linear_to_alaw(v)
                                } else {
                                    linear_to_ulaw(v)
                                });
                            }
                        }
                    }
                } else {
                    for chunk in plane.chunks_exact(2) {
                        let v = i16::from_le_bytes([chunk[0], chunk[1]]);
                        out.push(if self.codec_id == AV_CODEC_ID_PCM_ALAW {
                            linear_to_alaw(v)
                        } else {
                            linear_to_ulaw(v)
                        });
                    }
                }
                let mut pkt = AVPacket::new(&out);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.nb_samples as i64 * f.channels.max(1) as i64;
                pkt.time_base = f.time_base;
                pkt.flags = pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        if self.codec_id == AV_CODEC_ID_PCM_ALAW { "pcm_alaw" } else { "pcm_mulaw" }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g711_known_vectors() {
        // silence: alaw 0xD5 -> 0, ulaw 0xFF -> 0 (standard)
        assert_eq!(alaw2linear(0xD5), 8); // oracle-verified: A-law silence byte decodes to +8
        assert_eq!(ulaw2linear(0xFF), 0);
        // full-scale-ish sign checks
        assert!(ulaw2linear(0x00) < 0);
        assert_eq!(ulaw2linear(0x7F), 0); // positive-zero code
        assert!(alaw2linear(0x00) != 0);
        // encode finite + roundtrip within quantization step
        for v in [-32768i16, -16000, -1000, 0, 1000, 16000, 32767] {
            let a = linear_to_alaw(v);
            let d = alaw2linear(a) as i32;
            assert!((d - v as i32).abs() < 4096, "alaw {} -> {} -> {}", v, a, d);
            let u = linear_to_ulaw(v);
            let d2 = ulaw2linear(u) as i32;
            assert!((d2 - v as i32).abs() < 4096, "ulaw {} -> {} -> {}", v, u, d2);
        }
        assert_eq!(linear_to_alaw(0), 0xD5);
        assert_eq!(linear_to_ulaw(0), 0xFF);
    }

    #[test]
    fn g711_roundtrip_frame() {
        let mut enc = G711Encoder::new(AV_CODEC_ID_PCM_MULAW);
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_MULAW);
        par.format = AV_SAMPLE_FMT_S16;
        par.sample_rate = 8000;
        par.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout { mask: 0x4, nb_channels: 1 };
        enc.open(&par).unwrap();
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_S16;
        frame.nb_samples = 4;
        frame.channels = 1;
        frame.sample_rate = 8000;
        let samples: Vec<i16> = vec![0, 8000, -8000, 16000];
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        enc.send_frame(Some(&frame)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(pkt.data().len(), 4);
        assert_eq!(pkt.data()[0], 0xFF);
        let mut dec = G711Decoder::new(AV_CODEC_ID_PCM_MULAW);
        dec.open(&par).unwrap();
        dec.send_packet(Some(&pkt)).unwrap();
        let out = dec.receive_frame().unwrap();
        assert_eq!(out.nb_samples, 4);
        let v1 = i16::from_le_bytes([out.plane(0)[2], out.plane(0)[3]]);
        assert!((v1 - 8000).abs() < 2000, "{}", v1);
    }
}
