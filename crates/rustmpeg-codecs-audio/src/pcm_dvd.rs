//! LPCM decoder for DVD-Video streams - literal port of
//! `libavcodec/pcm-dvd.c`.
//!
//! Every packet starts with a 3-byte header: emphasis/mute/reserved/frame
//! number, then quantization, sample rate, reserved bit and channel count,
//! then a dynamic-range-control byte. 16-bit samples are stored as plain
//! big-endian words; 20/24-bit samples are stored in 4-sample groups whose
//! low bits trail in separate bytes.  A block is the number of groups needed
//! to complete one set of samples per channel, and packets may end in the
//! middle of a block, so leftover bytes are carried into the next packet.
//! Output is packed `s16` or packed `s32` (left-justified).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_DVD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, AVBuffer, AVChannelLayout, AVERROR_EOF,
    AVERROR_INVALIDDATA, AVFrame, AVPacket,
};
use std::collections::VecDeque;

/// `frequencies[4]` (`header[1] >> 4 & 3`).
const FREQUENCIES: [i32; 4] = [48000, 96000, 44100, 32000];

/// `extra_samples[8 * 3 * 4]` capacity of `PCMDVDContext`.
const EXTRA_SAMPLES_LEN: usize = 8 * 3 * 4;

/// `av_channel_layout_default()` for the channel counts a DVD can carry.
///
/// The upstream default table is searched in order and the first entry with
/// the requested channel count wins, which for 1..=8 gives:
/// mono, stereo, 2.1, 4.0, 5.0(back), 5.1(back), 6.1, 7.1.
fn default_layout(nb_channels: i32) -> AVChannelLayout {
    let mask: Option<u64> = match nb_channels {
        1 => Some(0x4),   // AV_CH_LAYOUT_MONO
        2 => Some(0x3),   // AV_CH_LAYOUT_STEREO
        3 => Some(0xB),   // AV_CH_LAYOUT_2POINT1
        4 => Some(0x107), // AV_CH_LAYOUT_4POINT0
        5 => Some(0x37),  // AV_CH_LAYOUT_5POINT0_BACK
        6 => Some(0x3F),  // AV_CH_LAYOUT_5POINT1_BACK
        7 => Some(0x70F), // AV_CH_LAYOUT_6POINT1
        8 => Some(0x63F), // AV_CH_LAYOUT_7POINT1
        _ => None,
    };
    match mask {
        Some(mask) => AVChannelLayout {
            order: 1, // AV_CHANNEL_ORDER_NATIVE
            nb_channels,
            mask,
            map: Vec::new(),
        },
        None => AVChannelLayout {
            order: 0, // AV_CHANNEL_ORDER_UNSPEC
            nb_channels,
            mask: 0,
            map: Vec::new(),
        },
    }
}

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

/// `ff_pcm_dvd_decoder`.
pub struct PcmDvdDecoder {
    /// `PCMDVDContext.last_header` (`uint32_t`, initialised to `-1`).
    last_header: i64,
    block_size: i32,
    last_block_size: i32,
    samples_per_block: i32,
    groups_per_block: i32,
    extra_sample_count: i32,
    extra_samples: Vec<u8>,
    // AVCodecContext fields written by the header parser.
    sample_fmt: i32,
    bits_per_coded_sample: i32,
    sample_rate: i32,
    ch_layout: AVChannelLayout,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for PcmDvdDecoder {
    fn default() -> Self {
        Self {
            last_header: -1,
            block_size: 0,
            last_block_size: 0,
            samples_per_block: 0,
            groups_per_block: 0,
            extra_sample_count: 0,
            extra_samples: vec![0; EXTRA_SAMPLES_LEN],
            sample_fmt: -1,
            bits_per_coded_sample: 0,
            sample_rate: 0,
            ch_layout: AVChannelLayout::default(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl PcmDvdDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `pcm_dvd_parse_header()`.
    fn parse_header(&mut self, header: &[u8]) -> Result<(), i32> {
        let header_int = i64::from(
            (i32::from(header[0]) & 0xe0) | (i32::from(header[1]) << 8) | (i32::from(header[2]) << 16),
        );

        // early exit if the header didn't change apart from the frame number
        if self.last_header == header_int {
            return Ok(());
        }
        self.last_header = -1;

        // Discard potentially existing leftover samples from old channel layout
        self.extra_sample_count = 0;

        self.bits_per_coded_sample = 16 + ((i32::from(header[1]) >> 6) & 3) * 4;
        if self.bits_per_coded_sample == 28 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.sample_fmt = if self.bits_per_coded_sample == 16 {
            AV_SAMPLE_FMT_S16
        } else {
            AV_SAMPLE_FMT_S32
        };

        self.sample_rate = FREQUENCIES[((i32::from(header[1]) >> 4) & 3) as usize];

        let channels = 1 + (i32::from(header[1]) & 7);
        self.ch_layout = default_layout(channels);

        // 4 samples form a group in 20/24-bit PCM on DVD Video. A block is
        // formed by the number of groups needed to complete a set of samples
        // for each channel.
        if self.bits_per_coded_sample == 16 {
            self.samples_per_block = 1;
            self.block_size = channels * 2;
        } else {
            match channels {
                1 | 2 | 4 => {
                    // one group has all the samples needed
                    self.block_size = 4 * self.bits_per_coded_sample / 8;
                    self.samples_per_block = 4 / channels;
                    self.groups_per_block = 1;
                }
                8 => {
                    // two groups have all the samples needed
                    self.block_size = 8 * self.bits_per_coded_sample / 8;
                    self.samples_per_block = 1;
                    self.groups_per_block = 2;
                }
                _ => {
                    // need channels groups
                    self.block_size = 4 * channels * self.bits_per_coded_sample / 8;
                    self.samples_per_block = 4;
                    self.groups_per_block = channels;
                }
            }
        }

        self.last_header = header_int;
        Ok(())
    }

    /// `pcm_dvd_decode_samples()`: decode `blocks` blocks from `src` into
    /// `dst` starting at index `o`, returning the updated index.
    fn decode_samples(&self, src: &[u8], dst: &mut [i32], mut o: usize, blocks: i32) -> usize {
        let mut gb = ByteReader::new(src);
        let channels = self.ch_layout.nb_channels;
        match self.bits_per_coded_sample {
            16 => {
                let mut samples = blocks * channels;
                while samples > 0 {
                    dst[o] = i32::from(gb.get_be16u() as i16);
                    o += 1;
                    samples -= 1;
                }
            }
            20 => {
                if channels == 1 {
                    let mut b = blocks;
                    while b > 0 {
                        for _ in 0..2 {
                            dst[o] = i32::from(gb.get_be16u()) << 16;
                            dst[o + 1] = i32::from(gb.get_be16u()) << 16;
                            let t = gb.get_byteu();
                            dst[o] += i32::from(t & 0xf0) << 8;
                            dst[o + 1] += i32::from(t & 0x0f) << 12;
                            o += 2;
                        }
                        b -= 1;
                    }
                } else {
                    let mut b = blocks;
                    while b > 0 {
                        for _ in 0..self.groups_per_block {
                            dst[o] = i32::from(gb.get_be16u()) << 16;
                            dst[o + 1] = i32::from(gb.get_be16u()) << 16;
                            dst[o + 2] = i32::from(gb.get_be16u()) << 16;
                            dst[o + 3] = i32::from(gb.get_be16u()) << 16;
                            let t = gb.get_byteu();
                            dst[o] += i32::from(t & 0xf0) << 8;
                            dst[o + 1] += i32::from(t & 0x0f) << 12;
                            let t = gb.get_byteu();
                            dst[o + 2] += i32::from(t & 0xf0) << 8;
                            dst[o + 3] += i32::from(t & 0x0f) << 12;
                            o += 4;
                        }
                        b -= 1;
                    }
                }
            }
            24 => {
                if channels == 1 {
                    let mut b = blocks;
                    while b > 0 {
                        for _ in 0..2 {
                            dst[o] = i32::from(gb.get_be16u()) << 16;
                            dst[o + 1] = i32::from(gb.get_be16u()) << 16;
                            dst[o] += i32::from(gb.get_byteu()) << 8;
                            dst[o + 1] += i32::from(gb.get_byteu()) << 8;
                            o += 2;
                        }
                        b -= 1;
                    }
                } else {
                    let mut b = blocks;
                    while b > 0 {
                        for _ in 0..self.groups_per_block {
                            dst[o] = i32::from(gb.get_be16u()) << 16;
                            dst[o + 1] = i32::from(gb.get_be16u()) << 16;
                            dst[o + 2] = i32::from(gb.get_be16u()) << 16;
                            dst[o + 3] = i32::from(gb.get_be16u()) << 16;
                            dst[o] += i32::from(gb.get_byteu()) << 8;
                            dst[o + 1] += i32::from(gb.get_byteu()) << 8;
                            dst[o + 2] += i32::from(gb.get_byteu()) << 8;
                            dst[o + 3] += i32::from(gb.get_byteu()) << 8;
                            o += 4;
                        }
                        b -= 1;
                    }
                }
            }
            _ => {}
        }
        o
    }

    /// `pcm_dvd_decode_frame()`: returns `None` when the packet only
    /// buffered a partial block (C returns the packet size without a frame).
    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.parse_header(data)?;
        if self.last_block_size != 0 && self.last_block_size != self.block_size {
            self.extra_sample_count = 0;
        }
        self.last_block_size = self.block_size;

        let mut src_pos = 3usize;
        let mut buf_size = (data.len() - 3) as i32;
        let mut blocks = (buf_size + self.extra_sample_count) / self.block_size;

        let channels = self.ch_layout.nb_channels;
        let nb_samples = blocks * self.samples_per_block;
        let mut out = vec![0i32; (nb_samples * channels) as usize];
        let mut o = 0usize;

        // consume leftover samples from last packet
        if self.extra_sample_count > 0 {
            let missing_samples = self.block_size - self.extra_sample_count;
            if buf_size >= missing_samples {
                let extra = self.extra_sample_count as usize;
                let missing = missing_samples as usize;
                self.extra_samples[extra..extra + missing]
                    .copy_from_slice(&data[src_pos..src_pos + missing]);
                o = self.decode_samples(&self.extra_samples, &mut out, o, 1);
                src_pos += missing;
                buf_size -= missing_samples;
                self.extra_sample_count = 0;
                blocks -= 1;
            } else {
                // new packet still doesn't have enough samples
                let extra = self.extra_sample_count as usize;
                let len = buf_size as usize;
                self.extra_samples[extra..extra + len].copy_from_slice(&data[src_pos..]);
                self.extra_sample_count += buf_size;
                return Ok(None);
            }
        }

        // decode remaining complete samples
        if blocks > 0 {
            self.decode_samples(&data[src_pos..], &mut out, o, blocks);
            buf_size -= blocks * self.block_size;
        }

        // store leftover samples
        if buf_size > 0 {
            src_pos += (blocks * self.block_size) as usize;
            let len = buf_size as usize;
            self.extra_samples[..len].copy_from_slice(&data[src_pos..src_pos + len]);
            self.extra_sample_count = buf_size;
        }

        let bytes: Vec<u8> = if self.sample_fmt == AV_SAMPLE_FMT_S16 {
            out.iter()
                .flat_map(|v| (*v as i16).to_le_bytes())
                .collect()
        } else {
            out.iter().flat_map(|v| v.to_le_bytes()).collect()
        };

        let mut frame = AVFrame::new();
        frame.nb_samples = nb_samples;
        frame.format = self.sample_fmt;
        frame.sample_rate = self.sample_rate;
        frame.ch_layout = self.ch_layout.clone();
        frame.channels = channels;
        frame.linesize[0] = bytes.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        Ok(Some(frame))
    }
}

impl Decoder for PcmDvdDecoder {
    /// `pcm_dvd_decode_init()`: invalid header to force parsing of the first.
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        self.last_header = -1;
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
        AV_CODEC_ID_PCM_DVD
    }

    fn name(&self) -> &'static str {
        "pcm_dvd"
    }
}
