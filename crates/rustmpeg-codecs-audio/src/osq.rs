//! OSQ audio decoder - literal port of `libavcodec/osq.c` from release/9.1.
//!
//! The codec is a lossless-ish predictor/rice coder: per channel it reads a
//! prediction type, a coding mode and a residue parameter, then reconstructs
//! samples from signed rice codes and a fixed predictor. All bit reads are
//! little-endian (`BITSTREAM_READER_LE` in the C file).
//!
//! Output is planar (`U8P`/`S16P`/`S32P`) as selected by the extradata, one
//! frame per `frame_samples` samples per channel.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_OSQ;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::char::ceil_log2;
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AV_SAMPLE_FMT_S16P,
    AV_SAMPLE_FMT_S32P, AV_SAMPLE_FMT_U8P,
};
use std::collections::VecDeque;

const OFFSET: usize = 5;

/// Upper bound on the per-frame bitstream buffer (extradata-derived). The C
/// decoder feeds the value straight to `av_calloc`; a malformed header could
/// request an absurd allocation. Valid OSQ streams use 256-sample frames
/// (a few KiB), so a generous cap keeps behaviour identical for real files
/// while making garbage headers fail cleanly instead of aborting on OOM.
const MAX_FRAMESIZE_CAP: u64 = 1 << 26;
const MAX_FRAME_SAMPLES_CAP: u64 = 1 << 22;

#[derive(Debug, Clone, Copy)]
struct OsqChannel {
    prediction: u32,
    coding_mode: u32,
    residue_parameter: u32,
    residue_bits: u32,
    history: [u32; 3],
    pos: u32,
    count: u32,
    sum: f64,
    prev: i32,
}

impl Default for OsqChannel {
    fn default() -> Self {
        Self {
            prediction: 0,
            coding_mode: 0,
            residue_parameter: 0,
            residue_bits: 0,
            history: [0; 3],
            pos: 0,
            count: 0,
            sum: 0.0,
            prev: 0,
        }
    }
}

/// `OSQContext` + the packet-feed state of the decode loop.
#[derive(Debug)]
pub struct OsqDecoder {
    queue: VecDeque<Vec<u8>>,
    eof: bool,
    opened: bool,

    ch: [OsqChannel; 2],

    bitstream: Vec<u8>,
    max_framesize: usize,

    factor: i32,
    decorrelate: i32,
    frame_samples: i32,
    nb_samples: u64,
    sample_fmt: i32,
    channels: usize,
    sample_rate: i32,
    decode_buffer: [Vec<i32>; 2],

    pkt: Vec<u8>,
    pkt_offset: usize,
}

impl Default for OsqDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            eof: false,
            opened: false,
            ch: [OsqChannel::default(); 2],
            bitstream: Vec::new(),
            max_framesize: 0,
            factor: 1,
            decorrelate: 0,
            frame_samples: 0,
            nb_samples: 0,
            sample_fmt: 0,
            channels: 0,
            sample_rate: 0,
            decode_buffer: [Vec::new(), Vec::new()],
            pkt: Vec::new(),
            pkt_offset: 0,
        }
    }
}

/// `reset_stats()`.
fn reset_stats(cb: &mut OsqChannel) {
    cb.history = [0; 3];
    cb.pos = 0;
    cb.count = 0;
    cb.sum = 0.0;
}

/// `update_stats()`.
fn update_stats(cb: &mut OsqChannel, val: i32) {
    let abs = (val as i64).abs();
    cb.sum += (abs - cb.history[cb.pos as usize] as i64) as f64;
    cb.history[cb.pos as usize] = abs as u32;
    cb.pos += 1;
    cb.count += 1;
    if cb.pos as usize >= cb.history.len() {
        cb.pos = 0;
    }
}

/// `update_residue_parameter()`.
fn update_residue_parameter(cb: &OsqChannel) -> u32 {
    let sum = cb.sum;
    if sum == 0.0 {
        return 0;
    }
    let x = sum / cb.count as f64;
    // C: av_ceil_log2(x) converts the double to int first (truncation).
    let mut rice_k = ceil_log2(x as u32) as u32;
    if rice_k >= 30 {
        let f = (sum / 1.4426952 + 0.5).floor();
        rice_k = if f <= 1.0 {
            1
        } else if f >= 31.0 {
            31
        } else {
            f as u32
        };
    }
    rice_k
}

/// `get_unary(gb, 1, 512)` from `unary.h` (LE reader).
fn get_unary(gb: &mut GetBitContext, stop: u32, len: i32) -> u32 {
    let mut i = 0;
    while i < len && gb.get_bits_le(1) != stop {
        i += 1;
    }
    i as u32
}

/// `get_urice()`.
fn get_urice(gb: &mut GetBitContext, k: u32) -> u32 {
    let x = get_unary(gb, 1, 512);
    // C: get_bits_long() with BITSTREAM_READER_LE.
    let b = gb.get_bits_le(k as i32);
    b | x.wrapping_shl(k)
}

/// `get_srice()`.
fn get_srice(gb: &mut GetBitContext, x: u32) -> i32 {
    let y = get_urice(gb, x);
    if gb.get_bits_le(1) != 0 {
        0u32.wrapping_sub(y) as i32
    } else {
        y as i32
    }
}

impl OsqDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `osq_init()`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ex = &par.extradata;
        if ex.len() < 48 {
            return Err(-22); // AVERROR(EINVAL)
        }
        if ex[0] != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let sample_rate = i32::from_le_bytes([ex[4], ex[5], ex[6], ex[7]]);
        if sample_rate < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let channels = ex[3] as usize;
        if !(1..=2).contains(&channels) {
            return Err(AVERROR_INVALIDDATA);
        }

        self.factor = 1;
        match ex[2] {
            8 => self.sample_fmt = AV_SAMPLE_FMT_U8P,
            16 => self.sample_fmt = AV_SAMPLE_FMT_S16P,
            20 | 24 => {
                self.factor = 256;
                self.sample_fmt = AV_SAMPLE_FMT_S32P;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }

        self.sample_rate = sample_rate;
        self.channels = channels;
        self.nb_samples = u64::from_le_bytes([
            ex[16], ex[17], ex[18], ex[19], ex[20], ex[21], ex[22], ex[23],
        ]);
        self.frame_samples = i32::from(u16::from_le_bytes([ex[8], ex[9]]));

        let fs = self.frame_samples as i64;
        if fs <= 0 || fs as u64 > MAX_FRAME_SAMPLES_CAP {
            return Err(AVERROR_INVALIDDATA);
        }
        let max_framesize = (fs * 16 + 1024) * channels as i64;
        if max_framesize <= 0 || max_framesize as u64 > MAX_FRAMESIZE_CAP {
            return Err(AVERROR_INVALIDDATA);
        }
        self.max_framesize = max_framesize as usize;
        self.bitstream = Vec::new();
        for ch in 0..2 {
            self.decode_buffer[ch] = vec![0i32; self.frame_samples as usize + OFFSET];
        }
        Ok(())
    }

    /// `osq_channel_parameters()`.
    fn channel_parameters(&mut self, gb: &mut GetBitContext, ch: usize) -> Result<(), i32> {
        let cb = &mut self.ch[ch];
        cb.prev = 0;
        cb.prediction = get_urice(gb, 5);
        cb.coding_mode = get_urice(gb, 3);
        if cb.prediction >= 15 {
            return Err(AVERROR_INVALIDDATA);
        }
        if cb.coding_mode > 0 && cb.coding_mode < 3 {
            cb.residue_parameter = get_urice(gb, 4);
            if cb.residue_parameter == 0 || cb.residue_parameter >= 31 {
                return Err(AVERROR_INVALIDDATA);
            }
        } else if cb.coding_mode == 3 {
            cb.residue_bits = get_urice(gb, 4);
            if cb.residue_bits == 0 || cb.residue_bits >= 31 {
                return Err(AVERROR_INVALIDDATA);
            }
        } else if cb.coding_mode != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        if cb.coding_mode == 2 {
            reset_stats(cb);
        }
        Ok(())
    }

    /// `do_decode()`.
    ///
    /// The C decoder keeps a fixed 5-entry history window `dst[E..A]`
    /// (`E=-5` .. `A=-1` relative to `dst = decode_buffer + OFFSET`) plus the
    /// forward output area `dst[0..]`. All arithmetic on the history is
    /// two's-complement wrapping, as in C.
    fn do_decode(
        &mut self,
        gb: &mut GetBitContext,
        nb_samples: usize,
        decorrelate: i32,
        downsample: i32,
    ) -> Result<(), i32> {
        let nb_channels = self.channels;

        for n in 0..nb_samples {
            let b = OFFSET + n;
            for ch in 0..nb_channels {
                // Channel-0 history registers needed by channel 1 are
                // snapshotted before channel 1's buffer is borrowed mutably
                // (channel 0 is not modified any more in this iteration).
                let mut c0_prev = [0i32; 4];
                let mut c0_cur = 0i32;
                if nb_channels == 2 && ch == 1 {
                    for (k, v) in c0_prev.iter_mut().enumerate() {
                        *v = self.decode_buffer[0][3 - k];
                    }
                    c0_cur = self.decode_buffer[0][b];
                }

                let cb = &mut self.ch[ch];
                let buf = &mut self.decode_buffer[ch];
                let mut prev = cb.prev;

                if nb_channels == 2 && ch == 1 && decorrelate != self.decorrelate {
                    for (k, v) in c0_prev.iter().enumerate() {
                        if decorrelate == 0 {
                            buf[4 - k] = buf[4 - k].wrapping_add(*v);
                        } else {
                            buf[4 - k] = buf[4 - k].wrapping_sub(*v);
                        }
                    }
                    self.decorrelate = decorrelate;
                }

                let raw = if cb.coding_mode == 0 {
                    0
                } else if cb.coding_mode == 3 {
                    let bits = cb.residue_bits;
                    // C: get_sbits_long() with BITSTREAM_READER_LE
                    // (get_bits_long -> LE read, then sign_extend).
                    let v = gb.get_bits_le(bits as i32);
                    sign_extend32(v, bits as i32)
                } else {
                    get_srice(gb, cb.residue_parameter)
                };
                buf[b] = raw;

                if gb.bits_left() < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }

                let p = prev / 2;
                prev = buf[b];

                let a = buf[4] as u32;
                let bb = buf[3] as u32;
                let c = buf[2] as u32;
                let d = buf[1] as u32;
                let p2 = a.wrapping_add(a).wrapping_sub(bb);
                let p3 = a.wrapping_sub(bb).wrapping_mul(3).wrapping_add(c);

                let add = match cb.prediction {
                    0 => 0i32,
                    1 => a as i32,
                    2 => (a.wrapping_add(p as u32)) as i32,
                    3 => p2 as i32,
                    4 => p2.wrapping_add(p as u32) as i32,
                    5 => p3 as i32,
                    6 => p3.wrapping_add(p as u32) as i32,
                    7 => ((p2.wrapping_add(p3) as i32) / 2).wrapping_add(p),
                    8 => (p2.wrapping_add(p3) as i32) / 2,
                    9 => ((p2.wrapping_mul(2).wrapping_add(p3) as i32) / 3).wrapping_add(p),
                    10 => ((p2.wrapping_add(p3.wrapping_mul(2)) as i32) / 3).wrapping_add(p),
                    11 => (a.wrapping_add(bb) as i32) / 2,
                    12 => bb as i32,
                    13 => (d.wrapping_add(bb) as i32) / 2,
                    14 => ((p2.wrapping_add(a) as i32) / 2).wrapping_add(p),
                    _ => return Err(AVERROR_INVALIDDATA),
                };
                buf[b] = buf[b].wrapping_add(add);

                cb.prev = prev;

                if downsample != 0 {
                    buf[b] = buf[b].wrapping_mul(256);
                }

                buf[0] = buf[1];
                buf[1] = buf[2];
                buf[2] = buf[3];
                buf[3] = buf[4];
                buf[4] = buf[b];

                if cb.coding_mode == 2 {
                    update_stats(cb, buf[b]);
                    cb.residue_parameter = update_residue_parameter(cb);
                }

                if nb_channels == 2 && ch == 1 && decorrelate != 0 {
                    buf[b] = buf[b].wrapping_add(c0_cur);
                }

                if downsample != 0 {
                    buf[4] /= 256;
                }
            }
        }
        Ok(())
    }

    /// `osq_decode_block()`: decode one frame worth of samples.
    fn decode_block(&mut self, gb: &mut GetBitContext, nb_samples: usize) -> Result<AVFrame, i32> {
        gb.skip_bits(1);
        let decorrelate = gb.get_bits_le(1) as i32;
        let downsample = gb.get_bits_le(1) as i32;

        for ch in 0..self.channels {
            self.channel_parameters(gb, ch)?;
        }

        self.do_decode(gb, nb_samples, decorrelate, downsample)?;

        gb.align_get_bits();

        let mut frame = AVFrame::new();
        frame.nb_samples = nb_samples as i32;
        frame.format = self.sample_fmt;
        frame.channels = self.channels as i32;
        frame.ch_layout.nb_channels = self.channels as i32;
        frame.sample_rate = self.sample_rate;
        frame.channel_layout = if self.channels == 2 { 3 } else { 1 };

        for ch in 0..self.channels {
            let src = &self.decode_buffer[ch][OFFSET..OFFSET + nb_samples];
            let bytes: Vec<u8> = match self.sample_fmt {
                AV_SAMPLE_FMT_U8P => src
                    .iter()
                    .map(|&v| (v as i64 + 0x80).clamp(0, 255) as u8)
                    .collect(),
                AV_SAMPLE_FMT_S16P => src.iter().flat_map(|&v| (v as i16).to_le_bytes()).collect(),
                _ => src
                    .iter()
                    .flat_map(|&v| v.wrapping_mul(self.factor).to_le_bytes())
                    .collect(),
            };
            frame.linesize[ch] = bytes.len() as i32;
            frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
        }
        Ok(frame)
    }
}

/// `sign_extend()` / `sign_extend32()`.
fn sign_extend32(v: u32, n: i32) -> i32 {
    if n >= 32 {
        v as i32
    } else {
        let shift = 32 - n as u32;
        ((v << shift) as i32) >> shift
    }
}

impl Decoder for OsqDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init(par)?;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.eof = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.queue.push_back(pkt.data().to_vec());
                Ok(())
            }
        }
    }

    /// `osq_receive_frame()`: pull packets until `max_framesize` bytes are
    /// buffered, decode one frame, then drop the consumed bytes.
    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        while self.bitstream.len() < self.max_framesize {
            if self.pkt_offset >= self.pkt.len() {
                self.pkt.clear();
                self.pkt_offset = 0;
                if let Some(p) = self.queue.pop_front() {
                    self.pkt = p;
                } else if self.eof {
                    if self.bitstream.is_empty() {
                        return Err(AVERROR_EOF);
                    }
                    break;
                } else {
                    return Err(AVERROR_EAGAIN);
                }
            }

            let size = (self.pkt.len() - self.pkt_offset).min(self.max_framesize - self.bitstream.len());
            self.bitstream
                .extend_from_slice(&self.pkt[self.pkt_offset..self.pkt_offset + size]);
            self.pkt_offset += size;

            if self.pkt_offset == self.pkt.len() {
                self.pkt.clear();
                self.pkt_offset = 0;
            }
        }

        let nb_samples = (self.frame_samples as i64).min(self.nb_samples as i64);
        if nb_samples <= 0 {
            return Err(AVERROR_EOF);
        }
        let nb_samples = nb_samples as usize;

        let bitstream = std::mem::take(&mut self.bitstream);
        let (res, n) = {
            let mut gb = GetBitContext::init_get_bits(&bitstream);
            let res = self.decode_block(&mut gb, nb_samples);
            (res, gb.get_bits_count() / 8)
        };
        self.bitstream = bitstream;
        let frame = match res {
            Ok(f) => f,
            Err(e) => {
                self.bitstream.clear();
                self.pkt.clear();
                self.pkt_offset = 0;
                return Err(e);
            }
        };

        self.nb_samples -= nb_samples as u64;

        if n < 0 || n as usize > self.bitstream.len() {
            self.bitstream.clear();
            self.pkt.clear();
            self.pkt_offset = 0;
            return Err(AVERROR_INVALIDDATA);
        }
        self.bitstream.drain(..n as usize);

        Ok(frame)
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_OSQ
    }

    fn name(&self) -> &'static str {
        "osq"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_rejects_short_and_bad_extradata() {
        let mut d = OsqDecoder::new();
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_OSQ);
        assert_eq!(d.open(&par), Err(-22));
        par.extradata = vec![0; 48];
        assert_eq!(d.open(&par), Err(AVERROR_INVALIDDATA)); // version != 1
        par.extradata[0] = 1;
        par.extradata[2] = 16;
        par.extradata[3] = 3; // too many channels
        assert_eq!(d.open(&par), Err(AVERROR_INVALIDDATA));
        par.extradata[3] = 1;
        par.extradata[4] = 0; // zero sample rate
        assert_eq!(d.open(&par), Err(AVERROR_INVALIDDATA));
    }

    #[test]
    fn garbage_never_panics() {
        let mut d = OsqDecoder::new();
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_OSQ);
        let mut ex = vec![0u8; 48];
        ex[0] = 1;
        ex[2] = 16;
        ex[3] = 2;
        ex[4..8].copy_from_slice(&44100i32.to_le_bytes());
        ex[8..10].copy_from_slice(&64u16.to_le_bytes());
        ex[16..24].copy_from_slice(&1000u64.to_le_bytes());
        par.extradata = ex;
        d.open(&par).unwrap();

        let mut x = 0x1234_5678u32;
        for len in [0usize, 1, 3, 7, 16, 64, 1024] {
            let data: Vec<u8> = (0..len)
                .map(|_| {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    (x >> 24) as u8
                })
                .collect();
            let _ = d.send_packet(Some(&AVPacket::new(&data)));
            while d.receive_frame().is_ok() {}
        }
        let _ = d.send_packet(None);
        while d.receive_frame().is_ok() {}
    }
}
