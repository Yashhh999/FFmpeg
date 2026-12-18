//! Micronas SC-4 audio decoder - literal port of `libavcodec/misc4.c` from
//! release/9.1.
//!
//! Integer-only predictive codec (i64 fixed-point weights). One call decodes
//! one 29-nibble frame; the caller advances by the returned byte count, so a
//! packet can hold several frames - handled in `receive_frame` exactly like
//! the libavcodec decode loop.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MISC4;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AV_SAMPLE_FMT_S16,
};
use std::collections::VecDeque;

const STEPS: [i16; 16] = [
    4084, 18, 41, 64, 112, 198, 355, 1122, 1122, 355, 198, 112, 64, 41, 18, 4084,
];

const DIFFS: [i16; 16] = [
    2048, 4, 135, 213, 273, 323, 373, 425, 425, 373, 323, 273, 213, 135, 4, 2048,
];

const FRACBITS: i32 = 12;
const WEIGHTSBITS: i32 = 26;

/// `ChannelContext`.
#[derive(Debug, Clone, Copy, Default)]
struct ChannelContext {
    last_step: u32,
    new_pred: i64,
    pred: i64,
    weights_tab: [i64; 6],
    diffs_tab: [i32; 6],
}

/// `av_clip_intp2()`.
fn av_clip_intp2(a: i32, p: i32) -> i32 {
    let a_u = a as u32;
    if a_u.wrapping_add(1u32 << p) & !((2u32 << p) - 1) != 0 {
        (a >> 31) ^ ((1 << p) - 1)
    } else {
        a
    }
}

/// `av_clip_int16()`.
fn av_clip_int16(a: i32) -> i16 {
    if a.wrapping_add(0x8000) as u32 & !0xFFFF != 0 {
        ((a >> 31) ^ 0x7FFF) as i16
    } else {
        a as i16
    }
}

/// `prediction()`.
fn prediction(delta: i32, c: &mut ChannelContext) -> i64 {
    let isign = (delta > 0) as i64 - (delta < 0) as i64;
    let mut dotpr: i64 = 0;

    c.new_pred = (delta as i64) * (1i64 << FRACBITS) + c.pred;

    for i in 0..6 {
        // FFSIGN(a) = a > 0 ? 1 : -1
        let sign = if c.diffs_tab[i] > 0 { 1i64 } else { -1i64 };
        c.weights_tab[i] = (c.weights_tab[i] * 255) / 256;
        c.weights_tab[i] += (1i64 << (WEIGHTSBITS + 1)) * sign * isign;
    }

    c.diffs_tab.copy_within(0..5, 1);
    c.diffs_tab[0] = (-delta).wrapping_mul(1 << (FRACBITS - 8));
    c.pred = c.new_pred;

    for i in 0..6 {
        dotpr = dotpr.wrapping_add(
            ((c.diffs_tab[i] as i64).wrapping_mul(c.weights_tab[i])) >> WEIGHTSBITS,
        );
    }

    c.pred = c.pred.wrapping_add(dotpr);
    c.pred = c.pred.clamp(-16383 * (1 << FRACBITS), 16383 * (1 << FRACBITS));
    c.pred = c.pred * 9 / 10;

    c.new_pred
}

/// `decode()`: one nibble -> one sample.
fn decode(c: &mut ChannelContext, nibble: u8) -> i16 {
    let diff_sign = nibble >> 3;
    let diff = DIFFS[nibble as usize] as i32;
    let step = (diff as u32).wrapping_add(c.last_step >> 2);
    let newstep = step & 0xfff;
    let mut adiff: i32 = 0;
    if newstep >> 11 == 0 {
        // C shifts by `14 - (newstep >> 7)`, which can be -1 (UB); x86 masks
        // the count to 5 bits, so model that.
        let shift = (14i32 - (newstep >> 7) as i32) as u32 & 31;
        adiff = ((((step & 0x7f).wrapping_add(0x80)).wrapping_mul(128)) >> shift) as i32;
    }
    let mut delta = if diff_sign != 0 { -adiff } else { adiff };
    delta = av_clip_intp2(delta, 15);
    let pred = prediction(delta, c);

    let nib = STEPS[nibble as usize] as u32;
    let mut newstep = nib.wrapping_mul(32).wrapping_sub(c.last_step) & 0x1ffff;
    newstep = ((newstep >> 5)
        + (if newstep & 0x10000 != 0 { 0x1000 } else { 0 })
        + c.last_step)
        & 0x1fff;
    c.last_step = newstep.clamp(544, 5120);

    av_clip_int16((pred >> (FRACBITS - 3)) as i32)
}

/// `GetByteContext` (checked reads: past the end returns 0 and clamps).
#[derive(Debug, Clone, Copy)]
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.data.len() - self.pos
    }

    fn peek_be32(&self) -> u32 {
        if self.bytes_left() < 4 {
            return 0;
        }
        u32::from_be_bytes([
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ])
    }

    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.data.len());
    }

    fn get_byte(&mut self) -> u8 {
        if self.bytes_left() < 1 {
            self.pos = self.data.len();
            return 0;
        }
        let b = self.data[self.pos];
        self.pos += 1;
        b
    }

    fn tell(&self) -> i32 {
        self.pos as i32
    }
}

/// `MISC4Context`.
#[derive(Debug, Default)]
struct Misc4State {
    marker: u32,
    ch: [ChannelContext; 2],
}

impl Misc4State {
    /// `misc4_init()`.
    fn init(par: &AVCodecParameters) -> Result<Self, i32> {
        if par.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let channels = par.ch_layout.nb_channels;
        if channels != 1 && channels != 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut s = Self::default();
        match par.sample_rate {
            8000 | 11025 => s.marker = 0x11b,
            16000 | 32000 => s.marker = 0x2b2,
            _ => {}
        }
        Ok(s)
    }

    /// `misc4_decode()`: returns (frame, consumed bytes) or an error.
    fn decode_frame(
        &mut self,
        packet: &[u8],
        channels: i32,
    ) -> Result<(AVFrame, usize, usize), i32> {
        let mut gb = ByteReader::new(packet);
        let nb_samples = 29 * (1 + (channels == 1) as i32);

        let hdr = gb.peek_be32();
        if hdr == self.marker {
            gb.skip(5);
        } else if (hdr >> 16) == self.marker {
            gb.skip(3);
        }

        let st = (channels == 2) as usize;
        let mut samples: Vec<i16> = vec![0; (nb_samples * channels) as usize];
        let mut n = 0;
        while n < 29 {
            let nibble = gb.get_byte();
            samples[2 * n] = decode(&mut self.ch[0], nibble >> 4);
            samples[2 * n + 1] = decode(&mut self.ch[st], nibble & 15);
            if gb.bytes_left() == 0 {
                break;
            }
            n += 1;
        }
        // Number of samples actually written (the C decoder leaves the rest
        // of the frame uninitialized on a truncated packet).
        let written = (2 * n + 2).min(samples.len());

        if n == 29 && gb.get_byte() != 0x55 {
            return Err(AVERROR_INVALIDDATA);
        }

        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut frame = AVFrame::new();
        frame.nb_samples = nb_samples;
        frame.format = AV_SAMPLE_FMT_S16;
        frame.channels = channels;
        frame.ch_layout.nb_channels = channels;
        frame.channel_layout = if channels == 2 { 3 } else { 1 };
        frame.linesize[0] = bytes.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));

        Ok((frame, gb.tell() as usize, written))
    }
}

/// Decoder wrapper: one packet may hold many frames (the C decode loop keeps
/// calling `misc4_decode` on the remaining packet data).
#[derive(Debug, Default)]
pub struct Misc4Decoder {
    packets: VecDeque<Vec<u8>>,
    current: Option<(Vec<u8>, usize)>,
    state: Option<Misc4State>,
    channels: i32,
    sample_rate: i32,
    /// Samples actually written into the most recently decoded frame. The C
    /// decoder always reports a full frame, leaving the tail uninitialized
    /// on a truncated packet; this tracks the written prefix for tests.
    last_written: usize,
    eof: bool,
    opened: bool,
}

impl Misc4Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Samples actually written into the most recently decoded frame.
    #[must_use]
    pub fn last_frame_written(&self) -> usize {
        self.last_written
    }
}

impl Decoder for Misc4Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.state = Some(Misc4State::init(par)?);
        self.channels = par.ch_layout.nb_channels;
        self.sample_rate = par.sample_rate;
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
                self.packets.push_back(pkt.data().to_vec());
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if self.current.is_none() {
            match self.packets.pop_front() {
                Some(p) => self.current = Some((p, 0)),
                None => {
                    return Err(if self.eof { AVERROR_EOF } else { AVERROR_EAGAIN });
                }
            }
        }
        let (data_len, offset) = {
            let (data, offset) = self.current.as_ref().unwrap();
            (data.len(), *offset)
        };
        let remaining = &self.current.as_ref().unwrap().0[offset..];
        let state = self.state.as_mut().ok_or(AVERROR_INVALIDDATA)?;
        match state.decode_frame(remaining, self.channels) {
            Ok((mut frame, consumed, written)) => {
                self.last_written = written;
                let offset = &mut self.current.as_mut().unwrap().1;
                *offset += consumed;
                if consumed == 0 || *offset >= data_len {
                    self.current = None;
                }
                frame.sample_rate = self.sample_rate;
                Ok(frame)
            }
            Err(e) => {
                // The C decode loop discards the rest of the packet.
                self.current = None;
                Err(e)
            }
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MISC4
    }

    fn name(&self) -> &'static str {
        "misc4"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_checks_rate_and_channels() {
        let mut d = Misc4Decoder::new();
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_MISC4);
        par.sample_rate = 0;
        assert_eq!(d.open(&par), Err(AVERROR_INVALIDDATA));
        par.sample_rate = 8000;
        par.ch_layout.nb_channels = 3;
        assert_eq!(d.open(&par), Err(AVERROR_INVALIDDATA));
        par.ch_layout.nb_channels = 1;
        assert!(d.open(&par).is_ok());
    }

    #[test]
    fn garbage_never_panics() {
        let mut d = Misc4Decoder::new();
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_MISC4);
        par.sample_rate = 8000;
        par.ch_layout.nb_channels = 2;
        d.open(&par).unwrap();
        let mut x = 0x1234_5678u32;
        for len in [0usize, 1, 4, 5, 28, 29, 30, 34, 35, 64, 1000] {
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
