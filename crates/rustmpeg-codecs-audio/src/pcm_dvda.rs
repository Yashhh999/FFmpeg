//! LPCM decoder for PCM formats found in DVD-Audio streams - literal port of
//! `libavcodec/pcm-dvda.c`.
//!
//! Each packet starts with an 11-byte `PCMDVDAHeader`; `private_header_length`
//! counts the bytes that follow it, including stuffing, so the audio data
//! starts at `3 + private_header_length`. The header carries the per-group
//! quantization and sample rate, the channel assignment (index into a fixed
//! 21-entry speaker table) and the downmix/emphasis flags. Audio is arranged
//! in "two-pair" sets: for each set, group 2 comes first, then group 1, each
//! contributing two samples of 16-bit main words per channel, followed (for
//! 24-bit groups) by one low-order byte per channel and sample.
//!
//! Output is packed `s16` (16-bit groups) or packed `s32` (24-bit groups,
//! value left-justified: main word `<< 16` with the extra byte in bits 8..15).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop
)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_DVDA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, AVBuffer, AVChannelLayout, AVERROR_EOF,
    AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket,
};
use std::collections::VecDeque;

/// `AV_CH_FRONT_CENTER`.
const CH_C: u64 = 0x4;
/// `AV_CH_FRONT_LEFT`.
const CH_L: u64 = 0x1;
/// `AV_CH_FRONT_RIGHT`.
const CH_R: u64 = 0x2;
/// `AV_CH_LOW_FREQUENCY`.
const CH_LFE: u64 = 0x8;
/// `AV_CH_BACK_CENTER`.
const CH_S: u64 = 0x100;
/// `AV_CH_BACK_LEFT`.
const CH_LS: u64 = 0x10;
/// `AV_CH_BACK_RIGHT`.
const CH_RS: u64 = 0x20;

/// `channel_assignments[21]`: group sizes and the speaker fed by each stream
/// channel, in stream order.
struct ChannelAssignment {
    group1_channels: u8,
    group2_channels: u8,
    channels: [u64; 6],
}

const fn ca(group1: u8, group2: u8, channels: [u64; 6]) -> ChannelAssignment {
    ChannelAssignment {
        group1_channels: group1,
        group2_channels: group2,
        channels,
    }
}

/// `channel_assignments[]` (US 6,580,671 FIG. 26 and cols. 18-19).
const CHANNEL_ASSIGNMENTS: [ChannelAssignment; 21] = [
    ca(1, 0, [CH_C, 0, 0, 0, 0, 0]),
    ca(2, 0, [CH_L, CH_R, 0, 0, 0, 0]),
    ca(2, 1, [CH_L, CH_R, CH_S, 0, 0, 0]),
    ca(2, 2, [CH_L, CH_R, CH_LS, CH_RS, 0, 0]),
    ca(2, 1, [CH_L, CH_R, CH_LFE, 0, 0, 0]),
    ca(2, 2, [CH_L, CH_R, CH_LFE, CH_S, 0, 0]),
    ca(2, 3, [CH_L, CH_R, CH_LFE, CH_LS, CH_RS, 0]),
    ca(2, 1, [CH_L, CH_R, CH_C, 0, 0, 0]),
    ca(2, 2, [CH_L, CH_R, CH_C, CH_S, 0, 0]),
    ca(2, 3, [CH_L, CH_R, CH_C, CH_LS, CH_RS, 0]),
    ca(2, 2, [CH_L, CH_R, CH_C, CH_LFE, 0, 0]),
    ca(2, 3, [CH_L, CH_R, CH_C, CH_LFE, CH_S, 0]),
    ca(2, 4, [CH_L, CH_R, CH_C, CH_LFE, CH_LS, CH_RS]),
    ca(3, 1, [CH_L, CH_R, CH_C, CH_S, 0, 0]),
    ca(3, 2, [CH_L, CH_R, CH_C, CH_LS, CH_RS, 0]),
    ca(3, 1, [CH_L, CH_R, CH_C, CH_LFE, 0, 0]),
    ca(3, 2, [CH_L, CH_R, CH_C, CH_LFE, CH_S, 0]),
    ca(3, 3, [CH_L, CH_R, CH_C, CH_LFE, CH_LS, CH_RS]),
    ca(4, 1, [CH_L, CH_R, CH_LS, CH_RS, CH_LFE, 0]),
    ca(4, 1, [CH_L, CH_R, CH_LS, CH_RS, CH_C, 0]),
    ca(4, 2, [CH_L, CH_R, CH_LS, CH_RS, CH_C, CH_LFE]),
];

/// `bytestream2_get_*u()`: big-endian reads that zero-fill past the end.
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
}

/// `PCMDVDAHeader`: the 11 header bytes of a DVD-Audio `A_PKT`. The fields the
/// decoder does not read are kept so the layout mirrors upstream's struct.
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
struct PcmDvdaHeader {
    /// `[0]` reserved (4 bits), ISRC number (4 bits).
    isrc_number: u8,
    /// `[1]` the ISRC character designated by `isrc_number`.
    isrc_data: u8,
    /// `[2]` header bytes following this field, stuffing included.
    private_header_length: u8,
    /// `[3..5]` first access unit pointer (unused by the decoder).
    first_access_unit_pointer: [u8; 2],
    /// `[5]` emphasis flag + reserved + downmix code.
    emphasis_downmix: u8,
    /// `[6]` quantization of group 1 (high nibble) and group 2.
    quantization: u8,
    /// `[7]` sampling frequency of group 1 (high nibble) and group 2.
    sampling_frequency: u8,
    /// `[8]` reserved + multichannel type.
    multichannel_type: u8,
    /// `[9]` reserved + channel assignment.
    channel_assignment: u8,
    /// `[10]` dynamic range control (not applied, as in other PCM decoders).
    dynamic_range_control: u8,
}

impl PcmDvdaHeader {
    fn parse(data: &[u8]) -> Self {
        Self {
            isrc_number: data[0],
            isrc_data: data[1],
            private_header_length: data[2],
            first_access_unit_pointer: [data[3], data[4]],
            emphasis_downmix: data[5],
            quantization: data[6],
            sampling_frequency: data[7],
            multichannel_type: data[8],
            channel_assignment: data[9],
            dynamic_range_control: data[10],
        }
    }
}

/// `PCMDVDAContext`.
pub struct PcmDvdaDecoder {
    /// `last_header`: cached header to avoid reparsing (`uint32_t`, init -1).
    last_header: u32,
    /// Size of a set of 2 samples over all channels.
    block_size: i32,
    channels: i32,
    /// Channels in group 1 / group 2 (0 = unused).
    group_channels: [i32; 2],
    /// Quantization of group 1 / group 2.
    group_bits: [i32; 2],
    /// Stream channel -> native layout position.
    group_map: [[u8; 6]; 2],
    // AVCodecContext fields written by the header parser.
    sample_fmt: i32,
    bits_per_raw_sample: i32,
    sample_rate: i32,
    ch_layout: AVChannelLayout,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for PcmDvdaDecoder {
    fn default() -> Self {
        Self {
            last_header: u32::MAX,
            block_size: 0,
            channels: 0,
            group_channels: [0; 2],
            group_bits: [0; 2],
            group_map: [[0; 6]; 2],
            sample_fmt: -1,
            bits_per_raw_sample: 0,
            sample_rate: 0,
            ch_layout: AVChannelLayout::default(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl PcmDvdaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `pcm_dvda_parse_header()`.
    fn parse_header(&mut self, header: &PcmDvdaHeader) -> Result<(), i32> {
        let header_int = u32::from(header.quantization)
            | u32::from(header.sampling_frequency) << 8
            | u32::from(header.channel_assignment) << 16;
        let assignment = (header.channel_assignment & 0x1f) as usize;
        let mut bits = [0i32; 2];
        let mut rate = [0i32; 2];
        let mut mask = 0u64;

        // early exit if the header didn't change
        if self.last_header == header_int {
            return Ok(());
        }
        self.last_header = u32::MAX;

        if assignment > 20 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.group_channels[0] = i32::from(CHANNEL_ASSIGNMENTS[assignment].group1_channels);
        self.group_channels[1] = i32::from(CHANNEL_ASSIGNMENTS[assignment].group2_channels);

        for i in 0..2 {
            let quant = if i == 1 {
                header.quantization & 0xf
            } else {
                header.quantization >> 4
            };
            let freq = if i == 1 {
                header.sampling_frequency & 0xf
            } else {
                header.sampling_frequency >> 4
            };

            // 0xf marks an absent channel group
            if i == 1 && (quant == 0xf || freq == 0xf) {
                self.group_channels[1] = 0;
            }
            if self.group_channels[i] == 0 {
                bits[i] = 0;
                rate[i] = 0;
                continue;
            }

            if quant > 2 || (freq & 7) > 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            bits[i] = 16 + 4 * i32::from(quant);
            rate[i] = (if freq & 8 != 0 { 44100 } else { 48000 }) << (freq & 7);

            if bits[i] == 20 {
                return Err(AVERROR_PATCHWELCOME);
            }
        }

        if self.group_channels[1] != 0 && rate[1] != rate[0] {
            return Err(AVERROR_PATCHWELCOME);
        }

        self.group_bits = bits;
        self.channels = self.group_channels[0] + self.group_channels[1];
        self.block_size =
            2 * (self.group_channels[0] * bits[0] + self.group_channels[1] * bits[1]) / 8;

        // map the stream channel order to the native layout order
        for i in 0..self.channels as usize {
            mask |= CHANNEL_ASSIGNMENTS[assignment].channels[i];
        }
        for i in 0..self.channels as usize {
            let ch = CHANNEL_ASSIGNMENTS[assignment].channels[i];
            let pos = (mask & (ch - 1)).count_ones() as u8;
            if i < self.group_channels[0] as usize {
                self.group_map[0][i] = pos;
            } else {
                self.group_map[1][i - self.group_channels[0] as usize] = pos;
            }
        }

        self.sample_fmt = if bits[0].max(bits[1]) == 16 {
            AV_SAMPLE_FMT_S16
        } else {
            AV_SAMPLE_FMT_S32
        };
        self.bits_per_raw_sample = bits[0].max(bits[1]);
        self.sample_rate = rate[0];
        self.ch_layout = AVChannelLayout {
            order: 1, // AV_CHANNEL_ORDER_NATIVE
            nb_channels: mask.count_ones() as i32,
            mask,
            map: Vec::new(),
        };

        self.last_header = header_int;

        Ok(())
    }

    /// `pcm_dvda_decode_samples()`.
    fn decode_samples(&self, gb: &mut ByteReader, dst: &mut [i32], blocks: i32) {
        let channels = self.channels as usize;
        let mut base = 0usize;

        for _ in 0..blocks {
            // The patent leaves the order of the groups within a set open;
            // discs store the second channel group first.
            for g in (0..2).rev() {
                let ch = self.group_channels[g] as usize;
                let bits = self.group_bits[g];
                let map = &self.group_map[g];

                if ch == 0 {
                    continue;
                }

                for n in 0..2usize {
                    for j in 0..ch {
                        let v = u32::from(gb.get_be16u());
                        let idx = base + n * channels + map[j] as usize;
                        if self.sample_fmt == AV_SAMPLE_FMT_S16 {
                            dst[idx] = i32::from(v as u16 as i16);
                        } else {
                            dst[idx] = (v << 16) as i32;
                        }
                    }
                }
                if bits == 24 {
                    for n in 0..2usize {
                        for j in 0..ch {
                            let idx = base + n * channels + map[j] as usize;
                            dst[idx] |= i32::from(gb.get_byteu()) << 8;
                        }
                    }
                }
            }
            base += 2 * channels;
        }
    }

    /// `pcm_dvda_decode_frame()`: `Ok(None)` when the packet held no complete
    /// block (C returns the packet size without a frame).
    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < 11 {
            return Err(AVERROR_INVALIDDATA);
        }
        let header = PcmDvdaHeader::parse(data);

        // the private header length counts the bytes following its own field,
        // including the stuffing bytes that precede the audio data
        let header_size = 3 + data[2] as usize;
        if header_size < 11 || header_size > data.len() {
            return Err(AVERROR_INVALIDDATA);
        }

        self.parse_header(&header)?;

        let buf_size = data.len() - header_size;
        let blocks = (buf_size / self.block_size as usize) as i32;
        if blocks == 0 {
            return Ok(None);
        }

        let mut out = vec![0i32; blocks as usize * 2 * self.channels as usize];
        let mut gb = ByteReader::new(
            &data[header_size..header_size + blocks as usize * self.block_size as usize],
        );
        self.decode_samples(&mut gb, &mut out, blocks);

        let bytes: Vec<u8> = if self.sample_fmt == AV_SAMPLE_FMT_S16 {
            out.iter().flat_map(|v| (*v as i16).to_le_bytes()).collect()
        } else {
            out.iter().flat_map(|v| v.to_le_bytes()).collect()
        };

        let mut frame = AVFrame::new();
        frame.nb_samples = blocks * 2;
        frame.format = self.sample_fmt;
        frame.sample_rate = self.sample_rate;
        frame.ch_layout = self.ch_layout.clone();
        frame.channels = self.channels;
        frame.channel_layout = self.ch_layout.mask;
        frame.linesize[0] = bytes.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        Ok(Some(frame))
    }
}

impl Decoder for PcmDvdaDecoder {
    /// `pcm_dvda_decode_init()`: invalid header to force parsing of the first.
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        self.last_header = u32::MAX;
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
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_PCM_DVDA
    }

    fn name(&self) -> &'static str {
        "pcm_dvda"
    }
}
