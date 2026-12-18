//! LPCM decoders for Blu-ray / PAMF streams - literal port of
//! `libavcodec/pcm-bluray.c`.
//!
//! A Blu-ray LPCM packet starts with a 4-byte header. `header[2]` holds the
//! channel-configuration index in the high nibble and a sample-rate code in
//! the low nibble; `header[3] >> 6` selects 16/20/24 bits. The payload stores
//! an even number of *source* channels as big-endian samples, with the
//! channel remapping mandated by the Blu-ray spec. Output is packed `s16`
//! for 16-bit sources and packed `s32` (left-justified) for 20/24-bit ones.
//!
//! `pcm_pamf` (`ff_pcm_pamf_decoder`) reuses the same sample decoder without
//! the per-packet header: depth, channel layout and rate come from the
//! demuxer's [`AVCodecParameters`].

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_PCM_BLURAY, AV_CODEC_ID_PCM_PAMF};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, AVBuffer, AVChannelLayout, AVERROR_EOF,
    AVERROR_INVALIDDATA, AVFrame, AVPacket,
};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `bits_per_samples[4]` (`header[3] >> 6`).
const BITS_PER_SAMPLES: [u8; 4] = [0, 16, 20, 24];

/// `channel_layouts[16]`: mask of each Blu-ray channel configuration index
/// (`{ 0 }` entries are `None`). Masks are from `libavutil/channel_layout.h`.
const CHANNEL_LAYOUTS: [Option<u64>; 16] = [
    None,
    Some(0x4),  // AV_CH_LAYOUT_MONO
    None,
    Some(0x3),  // AV_CH_LAYOUT_STEREO
    Some(0x7),  // AV_CH_LAYOUT_SURROUND
    Some(0x103), // AV_CH_LAYOUT_2_1
    Some(0x107), // AV_CH_LAYOUT_4POINT0
    Some(0x603), // AV_CH_LAYOUT_2_2
    Some(0x607), // AV_CH_LAYOUT_5POINT0
    Some(0x60F), // AV_CH_LAYOUT_5POINT1
    Some(0x637), // AV_CH_LAYOUT_7POINT0
    Some(0x63F), // AV_CH_LAYOUT_7POINT1
    None,
    None,
    None,
    None,
];

/// Native channel layout from a mask (`AV_CHANNEL_ORDER_NATIVE`).
fn native_layout(mask: u64) -> AVChannelLayout {
    AVChannelLayout {
        order: 1, // AV_CHANNEL_ORDER_NATIVE
        nb_channels: mask.count_ones() as i32,
        mask,
        map: Vec::new(),
    }
}

/// `bytestream2_get_*u()`: big-endian reads that zero-fill past the end
/// (the C unchecked variants read into the packet's zero padding).
struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn get_byteu(&mut self) -> u8 {
        let v = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }

    fn get_be16u(&mut self) -> u16 {
        u16::from_be_bytes([self.get_byteu(), self.get_byteu()])
    }

    fn get_be24u(&mut self) -> u32 {
        u32::from_be_bytes([0, self.get_byteu(), self.get_byteu(), self.get_byteu()])
    }

    /// `bytestream2_skip()` clamps at the end of the buffer.
    fn skip(&mut self, size: usize) {
        self.pos += size.min(self.buf.len() - self.pos.min(self.buf.len()));
    }
}

/// Sample decoder shared by `pcm_bluray` and `pcm_pamf`.
struct LpcmState {
    sample_fmt: i32,
    sample_rate: i32,
    bits_per_coded_sample: i32,
    bits_per_raw_sample: i32,
    bit_rate: i64,
    ch_layout: AVChannelLayout,
}

impl Default for LpcmState {
    fn default() -> Self {
        Self {
            sample_fmt: -1,
            sample_rate: 0,
            bits_per_coded_sample: 0,
            bits_per_raw_sample: 0,
            bit_rate: 0,
            ch_layout: AVChannelLayout::default(),
        }
    }
}

impl LpcmState {
    /// `decode_frame()` of `pcm-bluray.c`: turn one headerless LPCM payload
    /// into a frame (the C function always reports a frame, even an empty one).
    fn decode_frame(&self, data: &[u8]) -> AVFrame {
        let mut gb = ByteReader::new(data);

        // There's always an even number of channels in the source.
        let num_source_channels = (self.ch_layout.nb_channels + 1) & !1;
        let bits = if self.sample_fmt == AV_SAMPLE_FMT_S16 {
            16
        } else {
            24
        };
        let sample_size = (num_source_channels * bits) >> 3;
        let mut samples = if sample_size > 0 {
            data.len() as i32 / sample_size
        } else {
            0
        };

        let channels = self.ch_layout.nb_channels as usize;
        let nb_samples = samples;
        let out_samples = (nb_samples as usize) * channels;

        let mut out16: Vec<i16> = vec![0; out_samples];
        let mut out32: Vec<i32> = vec![0; out_samples];
        let mut o = 0usize;

        if samples > 0 {
            match self.ch_layout.mask {
                // cases with same number of source and coded channels
                0x3 | 0x107 | 0x603 => {
                    // AV_CH_LAYOUT_STEREO / 4POINT0 / 2_2
                    samples = samples.wrapping_mul(num_source_channels);
                    if self.sample_fmt == AV_SAMPLE_FMT_S16 {
                        loop {
                            out16[o] = gb.get_be16u() as i16;
                            o += 1;
                            samples -= 1;
                            if samples == 0 {
                                break;
                            }
                        }
                    } else {
                        loop {
                            out32[o] = (gb.get_be24u() << 8) as i32;
                            o += 1;
                            samples -= 1;
                            if samples == 0 {
                                break;
                            }
                        }
                    }
                }
                // cases where number of source channels = coded channels + 1
                0x4 | 0x7 | 0x103 | 0x607 => {
                    // AV_CH_LAYOUT_MONO / SURROUND / 2_1 / 5POINT0
                    if self.sample_fmt == AV_SAMPLE_FMT_S16 {
                        loop {
                            let mut channel = channels;
                            loop {
                                out16[o] = gb.get_be16u() as i16;
                                o += 1;
                                channel -= 1;
                                if channel == 0 {
                                    break;
                                }
                            }
                            gb.skip(2);
                            samples -= 1;
                            if samples == 0 {
                                break;
                            }
                        }
                    } else {
                        loop {
                            let mut channel = channels;
                            loop {
                                out32[o] = (gb.get_be24u() << 8) as i32;
                                o += 1;
                                channel -= 1;
                                if channel == 0 {
                                    break;
                                }
                            }
                            gb.skip(3);
                            samples -= 1;
                            if samples == 0 {
                                break;
                            }
                        }
                    }
                }
                // remapping: L, R, C, LBack, RBack, LF
                0x60F => {
                    // AV_CH_LAYOUT_5POINT1
                    if self.sample_fmt == AV_SAMPLE_FMT_S16 {
                        loop {
                            out16[o] = gb.get_be16u() as i16;
                            out16[o + 1] = gb.get_be16u() as i16;
                            out16[o + 2] = gb.get_be16u() as i16;
                            out16[o + 4] = gb.get_be16u() as i16;
                            out16[o + 5] = gb.get_be16u() as i16;
                            out16[o + 3] = gb.get_be16u() as i16;
                            o += 6;
                            samples -= 1;
                            if samples == 0 {
                                break;
                            }
                        }
                    } else {
                        loop {
                            out32[o] = (gb.get_be24u() << 8) as i32;
                            out32[o + 1] = (gb.get_be24u() << 8) as i32;
                            out32[o + 2] = (gb.get_be24u() << 8) as i32;
                            out32[o + 4] = (gb.get_be24u() << 8) as i32;
                            out32[o + 5] = (gb.get_be24u() << 8) as i32;
                            out32[o + 3] = (gb.get_be24u() << 8) as i32;
                            o += 6;
                            samples -= 1;
                            if samples == 0 {
                                break;
                            }
                        }
                    }
                }
                // remapping: L, R, C, LSide, LBack, RBack, RSide, <unused>
                0x637 => {
                    // AV_CH_LAYOUT_7POINT0
                    if self.sample_fmt == AV_SAMPLE_FMT_S16 {
                        loop {
                            out16[o] = gb.get_be16u() as i16;
                            out16[o + 1] = gb.get_be16u() as i16;
                            out16[o + 2] = gb.get_be16u() as i16;
                            out16[o + 5] = gb.get_be16u() as i16;
                            out16[o + 3] = gb.get_be16u() as i16;
                            out16[o + 4] = gb.get_be16u() as i16;
                            out16[o + 6] = gb.get_be16u() as i16;
                            o += 7;
                            gb.skip(2);
                            samples -= 1;
                            if samples == 0 {
                                break;
                            }
                        }
                    } else {
                        loop {
                            out32[o] = (gb.get_be24u() << 8) as i32;
                            out32[o + 1] = (gb.get_be24u() << 8) as i32;
                            out32[o + 2] = (gb.get_be24u() << 8) as i32;
                            out32[o + 5] = (gb.get_be24u() << 8) as i32;
                            out32[o + 3] = (gb.get_be24u() << 8) as i32;
                            out32[o + 4] = (gb.get_be24u() << 8) as i32;
                            out32[o + 6] = (gb.get_be24u() << 8) as i32;
                            o += 7;
                            gb.skip(3);
                            samples -= 1;
                            if samples == 0 {
                                break;
                            }
                        }
                    }
                }
                // remapping: L, R, C, LSide, LBack, RBack, RSide, LF
                0x63F => {
                    // AV_CH_LAYOUT_7POINT1
                    if self.sample_fmt == AV_SAMPLE_FMT_S16 {
                        loop {
                            out16[o] = gb.get_be16u() as i16;
                            out16[o + 1] = gb.get_be16u() as i16;
                            out16[o + 2] = gb.get_be16u() as i16;
                            out16[o + 6] = gb.get_be16u() as i16;
                            out16[o + 4] = gb.get_be16u() as i16;
                            out16[o + 5] = gb.get_be16u() as i16;
                            out16[o + 7] = gb.get_be16u() as i16;
                            out16[o + 3] = gb.get_be16u() as i16;
                            o += 8;
                            samples -= 1;
                            if samples == 0 {
                                break;
                            }
                        }
                    } else {
                        loop {
                            out32[o] = (gb.get_be24u() << 8) as i32;
                            out32[o + 1] = (gb.get_be24u() << 8) as i32;
                            out32[o + 2] = (gb.get_be24u() << 8) as i32;
                            out32[o + 6] = (gb.get_be24u() << 8) as i32;
                            out32[o + 4] = (gb.get_be24u() << 8) as i32;
                            out32[o + 5] = (gb.get_be24u() << 8) as i32;
                            out32[o + 7] = (gb.get_be24u() << 8) as i32;
                            out32[o + 3] = (gb.get_be24u() << 8) as i32;
                            o += 8;
                            samples -= 1;
                            if samples == 0 {
                                break;
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let bytes: Vec<u8> = if self.sample_fmt == AV_SAMPLE_FMT_S16 {
            out16.iter().flat_map(|v| v.to_le_bytes()).collect()
        } else {
            out32.iter().flat_map(|v| v.to_le_bytes()).collect()
        };

        let mut frame = AVFrame::new();
        frame.nb_samples = nb_samples;
        frame.format = self.sample_fmt;
        frame.sample_rate = self.sample_rate;
        frame.ch_layout = self.ch_layout.clone();
        frame.channels = channels as i32;
        frame.linesize[0] = bytes.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame
    }
}

/// `ff_pcm_bluray_decoder`.
#[derive(Default)]
pub struct PcmBlurayDecoder {
    state: LpcmState,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl PcmBlurayDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `pcm_bluray_parse_header()`.
    fn parse_header(&mut self, header: &[u8]) -> Result<(), i32> {
        let bits = BITS_PER_SAMPLES[(header[3] >> 6) as usize];
        self.state.bits_per_coded_sample = i32::from(bits);
        if !(bits == 16 || bits == 24) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.state.sample_fmt = if bits == 16 {
            AV_SAMPLE_FMT_S16
        } else {
            AV_SAMPLE_FMT_S32
        };
        if self.state.sample_fmt == AV_SAMPLE_FMT_S32 {
            self.state.bits_per_raw_sample = i32::from(bits);
        }

        self.state.sample_rate = match header[2] & 0x0f {
            1 => 48000,
            4 => 96000,
            5 => 192_000,
            _ => return Err(AVERROR_INVALIDDATA),
        };

        let mask = CHANNEL_LAYOUTS[(header[2] >> 4) as usize].ok_or(AVERROR_INVALIDDATA)?;
        self.state.ch_layout = native_layout(mask);

        self.state.bit_rate = i64::from((self.state.ch_layout.nb_channels + 1) & !1)
            * i64::from(self.state.sample_rate)
            * i64::from(self.state.bits_per_coded_sample);
        Ok(())
    }

    /// `pcm_bluray_decode_frame()`: strip the 4-byte header then decode.
    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.parse_header(data)?;
        Ok(self.state.decode_frame(&data[4..]))
    }
}

impl Decoder for PcmBlurayDecoder {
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
                let f = self.decode(pkt.data())?;
                self.queue.push_back(f);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_PCM_BLURAY
    }

    fn name(&self) -> &'static str {
        "pcm_bluray"
    }
}

/// `ff_pcm_pamf_decoder`: same sample decoder, parameters from the demuxer.
#[derive(Default)]
pub struct PcmPamfDecoder {
    state: LpcmState,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl PcmPamfDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Decoder for PcmPamfDecoder {
    /// `pcm_pamf_init_decode()`.
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        match par.bits_per_coded_sample {
            16 => self.state.sample_fmt = AV_SAMPLE_FMT_S16,
            20 | 24 => self.state.sample_fmt = AV_SAMPLE_FMT_S32,
            _ => return Err(AVERROR_EINVAL),
        }
        self.state.bits_per_raw_sample = par.bits_per_coded_sample;
        self.state.bits_per_coded_sample = par.bits_per_coded_sample;

        let mask = par.ch_layout.mask;
        match mask {
            // AV_CH_LAYOUT_MONO .. AV_CH_LAYOUT_7POINT1
            0x4 | 0x3 | 0x7 | 0x103 | 0x107 | 0x603 | 0x607 | 0x60F | 0x637 | 0x63F => {}
            _ => return Err(AVERROR_EINVAL),
        }
        self.state.ch_layout = native_layout(mask);
        self.state.sample_rate = par.sample_rate;
        self.state.bit_rate = i64::from((mask.count_ones() as i32 + 1) & !1)
            * i64::from(par.sample_rate)
            * if self.state.sample_fmt == AV_SAMPLE_FMT_S16 { 16 } else { 24 };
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
                let f = self.state.decode_frame(pkt.data());
                self.queue.push_back(f);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_PCM_PAMF
    }

    fn name(&self) -> &'static str {
        "pcm_pamf"
    }
}
