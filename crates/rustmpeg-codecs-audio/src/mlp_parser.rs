//! MLP parser - literal port of `libavcodec/mlp_parser.c` and the major sync
//! reader from `libavcodec/mlp_parse.c` (with the small helpers from
//! `mlp.h` / `mlp_parse.h` it needs).
//!
//! Buffers the stream until a major sync (`F8726FBB` MLP / `F8726FBA` TrueHD)
//! is found, derives each access-unit size from the first two bytes of the
//! frame (`(value & 0xfff) * 2`), verifies the per-frame parity nibble, and
//! updates the codec parameters a demuxer would set (sample rate, channel
//! layout, bit depth, frame size).
//!
//! No panics: the C code indexes `buf` assuming complete frames, so the Rust
//! port bounds-checks every read and treats missing bytes as zero.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use std::sync::OnceLock;

use crate::parse_context::{CombineResult, ParseContext, END_NOT_FOUND};
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MLP;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::{av_crc, av_crc_init, AVPacket, AVERROR_INVALIDDATA};

/// `SYNC_MLP` / `SYNC_TRUEHD` (mlp.h).
const SYNC_MLP: i32 = 0xbb;
const SYNC_TRUEHD: i32 = 0xba;

/// `mlp_quants[16]` (mlp_parse.c).
const MLP_QUANTS: [u8; 16] = [16, 20, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `mlp_channels[32]` (mlp_parse.c).
const MLP_CHANNELS: [u8; 32] = [
    1, 2, 3, 4, 3, 4, 5, 3, 4, 5, 4, 5, 6, 4, 5, 4, 5, 6, 5, 5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// `mlp_layout[32]` (mlp_parse.c) as AVChannelLayout bit masks.
const MLP_LAYOUT: [u64; 32] = [
    0x4, 0x3, 0x103, 0x33, 0xb, 0x10b, 0x3b, 0x7, 0x107, 0x37, 0xf, 0x10f, 0x3f, 0x107, 0x37,
    0xf, 0x10f, 0x3f, 0x3b, 0x37, 0x3f, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
];

/// `thd_chancount[13]` (mlp_parse.h).
const THD_CHANCOUNT: [u8; 13] = [2, 1, 1, 2, 2, 2, 2, 1, 1, 2, 2, 1, 1];

/// `thd_layout[13]` (mlp_parse.h) as AVChannelLayout bit masks.
const THD_LAYOUT: [u64; 13] = [
    0x3,          // LR
    0x4,          // C
    0x8,          // LFE
    0x600,        // LRs
    0x5000,       // LRvh
    0xc0,         // LRc
    0x30,         // LRrs
    0x100,        // Cs
    0x800,        // Ts
    0x600000000,  // LRsd
    0x180000000,  // LRw
    0x2000,       // Cvh
    0x800000000,  // LFE2
];

/// `MLPHeaderInfo` (mlp_parse.h), the fields the parser uses.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MlpHeaderInfo {
    pub stream_type: i32,
    pub header_size: i32,
    pub group1_bits: i32,
    pub group2_bits: i32,
    pub group1_samplerate: i32,
    pub group2_samplerate: i32,
    pub channel_arrangement: i32,
    pub channel_modifier_thd_stream0: i32,
    pub channel_modifier_thd_stream1: i32,
    pub channel_modifier_thd_stream2: i32,
    pub channels_mlp: i32,
    pub channels_thd_stream1: i32,
    pub channels_thd_stream2: i32,
    pub channel_layout_mlp: u64,
    pub channel_layout_thd_stream1: u64,
    pub channel_layout_thd_stream2: u64,
    pub access_unit_size: i32,
    pub access_unit_size_pow2: i32,
    pub is_vbr: i32,
    pub peak_bitrate: i32,
    pub num_substreams: i32,
    pub extended_substream_info: i32,
    pub substream_info: i32,
}

fn mlp_samplerate(inp: i32) -> i32 {
    if inp == 0xF {
        return 0;
    }
    (if inp & 8 != 0 { 44100 } else { 48000 }) << (inp & 7)
}

fn truehd_channels(chanmap: i32) -> i32 {
    let mut channels = 0;
    for (i, &count) in THD_CHANCOUNT.iter().enumerate() {
        channels += i32::from(count) * ((chanmap >> i) & 1);
    }
    channels
}

fn truehd_layout(chanmap: i32) -> u64 {
    let mut layout = 0u64;
    for (i, &l) in THD_LAYOUT.iter().enumerate() {
        layout |= l * ((chanmap >> i) & 1) as u64;
    }
    layout
}

fn crc_table_2d() -> &'static [u32; 257] {
    static TABLE: OnceLock<[u32; 257]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0u32; 257];
        let _ = av_crc_init(&mut t, false, 16, 0x002D, 257 * 4);
        t
    })
}

/// `ff_mlp_checksum16` (mlp.c).
fn mlp_checksum16(buf: &[u8], buf_size: usize) -> u16 {
    if buf_size < 2 || buf_size > buf.len() {
        return 0;
    }
    let crc = av_crc(crc_table_2d(), 0, &buf[..buf_size - 2]);
    let last = u16::from_le_bytes([buf[buf_size - 2], buf[buf_size - 1]]);
    (crc as u16) ^ last
}

/// `mlp_get_major_sync_size` (mlp_parse.c).
fn mlp_get_major_sync_size(buf: &[u8]) -> i32 {
    let mut size = 28;
    if buf.len() < 28 {
        return -1;
    }
    if u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) == 0xf872_6fba {
        let has_extension = buf[25] & 1;
        if has_extension != 0 {
            let extensions = buf[26] >> 4;
            size += 2 + i32::from(extensions) * 2;
        }
    }
    size
}

/// `ff_mlp_read_major_sync` (mlp_parse.c). `gb` is freshly initialised.
pub fn ff_mlp_read_major_sync(gb: &mut GetBitContext) -> Result<MlpHeaderInfo, i32> {
    let mut mh = MlpHeaderInfo::default();
    let header_size = mlp_get_major_sync_size(gb.buffer());
    if header_size < 0 || gb.bits_left() < header_size * 8 {
        return Err(-1);
    }
    let hsz = header_size as usize;
    let checksum = mlp_checksum16(gb.buffer(), hsz - 2);
    let stored = u16::from_le_bytes([gb.buffer()[hsz - 2], gb.buffer()[hsz - 1]]);
    if checksum != stored {
        return Err(AVERROR_INVALIDDATA);
    }

    if gb.get_bits(24) != 0xf8726f {
        return Err(AVERROR_INVALIDDATA);
    }
    mh.stream_type = gb.get_bits(8) as i32;
    mh.header_size = header_size;

    let ratebits;
    if mh.stream_type == SYNC_MLP {
        mh.group1_bits = i32::from(MLP_QUANTS[gb.get_bits(4) as usize]);
        mh.group2_bits = i32::from(MLP_QUANTS[gb.get_bits(4) as usize]);
        ratebits = gb.get_bits(4) as i32;
        mh.group1_samplerate = mlp_samplerate(ratebits);
        mh.group2_samplerate = mlp_samplerate(gb.get_bits(4) as i32);
        gb.skip_bits(11);
        let channel_arrangement = gb.get_bits(5) as usize;
        mh.channel_arrangement = channel_arrangement as i32;
        mh.channels_mlp = i32::from(MLP_CHANNELS[channel_arrangement]);
        mh.channel_layout_mlp = MLP_LAYOUT[channel_arrangement];
    } else if mh.stream_type == SYNC_TRUEHD {
        mh.group1_bits = 24;
        mh.group2_bits = 0;
        ratebits = gb.get_bits(4) as i32;
        mh.group1_samplerate = mlp_samplerate(ratebits);
        mh.group2_samplerate = 0;
        gb.skip_bits(4);
        mh.channel_modifier_thd_stream0 = gb.get_bits(2) as i32;
        mh.channel_modifier_thd_stream1 = gb.get_bits(2) as i32;
        let channel_arrangement = gb.get_bits(5) as i32;
        mh.channel_arrangement = channel_arrangement;
        mh.channels_thd_stream1 = truehd_channels(channel_arrangement);
        mh.channel_layout_thd_stream1 = truehd_layout(channel_arrangement);
        mh.channel_modifier_thd_stream2 = gb.get_bits(2) as i32;
        let channel_arrangement = gb.get_bits(13) as i32;
        mh.channels_thd_stream2 = truehd_channels(channel_arrangement);
        mh.channel_layout_thd_stream2 = truehd_layout(channel_arrangement);
    } else {
        return Err(AVERROR_INVALIDDATA);
    }

    mh.access_unit_size = 40 << (ratebits & 7);
    mh.access_unit_size_pow2 = 64 << (ratebits & 7);
    gb.skip_bits_long(48);
    mh.is_vbr = gb.get_bits1() as i32;
    mh.peak_bitrate = (gb.get_bits(15) as i32 * mh.group1_samplerate + 8) >> 4;
    mh.num_substreams = gb.get_bits(4) as i32;
    gb.skip_bits(2);
    mh.extended_substream_info = gb.get_bits(2) as i32;
    mh.substream_info = gb.get_bits(8) as i32;
    gb.skip_bits_long((header_size - 18) * 8);
    Ok(mh)
}

/// The `AVCodecContext` fields `mlp_parse` writes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MlpParserInfo {
    pub bits_per_raw_sample: i32,
    pub sample_rate: i32,
    pub frame_size: i32,
    pub duration: i32,
    pub channels: i32,
    pub channel_layout: u64,
    pub bit_rate: i32,
    pub key_frame: i32,
}

/// MLP/TrueHD parser (`mlp_parser.c`).
#[derive(Debug)]
pub struct MlpParser {
    pc: ParseContext,
    bytes_left: i32,
    in_sync: bool,
    num_substreams: i32,
    codec_id: i32,
    /// Observable side info.
    pub info: MlpParserInfo,
}

impl Default for MlpParser {
    fn default() -> Self {
        Self::new()
    }
}

impl MlpParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            bytes_left: 0,
            in_sync: false,
            num_substreams: 0,
            codec_id: AV_CODEC_ID_MLP,
            info: MlpParserInfo::default(),
        }
    }

    /// Select the codec this parser instance is registered for
    /// (`AV_CODEC_ID_MLP` or `AV_CODEC_ID_TRUEHD`).
    #[must_use]
    pub fn with_codec_id(mut self, codec_id: i32) -> Self {
        self.codec_id = codec_id;
        self
    }

    /// `lost_sync:` label.
    fn lost_sync(&mut self) -> Result<(usize, Option<AVPacket>), i32> {
        self.in_sync = false;
        Ok((1, None))
    }
}

impl Parser for MlpParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let input_len = data.len();
        self.info.key_frame = 0;
        if data.is_empty() {
            return Ok((0, None));
        }

        let next;
        if !self.in_sync {
            // Not in sync - find a major sync header.
            let mut i = 0usize;
            while i < data.len() {
                self.pc.state = (self.pc.state << 8) | u32::from(data[i]);
                if (self.pc.state & 0xffff_fffe) == 0xf872_6fba
                    && self.pc.index() + i >= 7
                {
                    self.in_sync = true;
                    self.bytes_left = 0;
                    break;
                }
                i += 1;
            }

            if !self.in_sync {
                match self.pc.combine_frame(END_NOT_FOUND, data) {
                    CombineResult::Error(e) => return Err(e),
                    _ => return Ok((input_len, None)),
                }
            }

            // Discard the bytes before the sync word.
            match self.pc.combine_frame(i as i32 - 7, data) {
                CombineResult::Error(e) => return Err(e),
                _ => {}
            }
            return Ok(((i as i32 - 7).max(0) as usize, None));
        }

        if self.bytes_left == 0 {
            // Find length of this packet.
            // Copy overread bytes from last frame into buffer.
            while self.pc.overread() > 0 {
                self.pc.replay_overread_byte();
            }

            if self.pc.index() + data.len() < 2 {
                match self.pc.combine_frame(END_NOT_FOUND, data) {
                    CombineResult::Error(e) => return Err(e),
                    _ => return Ok((input_len, None)),
                }
            }

            let b0 = if self.pc.index() > 0 {
                self.pc.buffer().first().copied().unwrap_or(0)
            } else {
                data.first().copied().unwrap_or(0)
            };
            let b1 = if self.pc.index() > 1 {
                self.pc.buffer().get(1).copied().unwrap_or(0)
            } else {
                data.get(1usize.saturating_sub(self.pc.index()))
                    .copied()
                    .unwrap_or(0)
            };
            self.bytes_left = (i32::from(b0) << 8) | i32::from(b1);
            self.bytes_left = (self.bytes_left & 0xfff) * 2;
            if self.bytes_left <= 0 {
                // Prevent infinite loop.
                return self.lost_sync();
            }
            self.bytes_left -= self.pc.index() as i32;
        }

        next = if self.bytes_left > input_len as i32 {
            END_NOT_FOUND
        } else {
            self.bytes_left
        };

        let packet = match self.pc.combine_frame(next, data) {
            CombineResult::Frame(packet) => {
                self.bytes_left = 0;
                packet
            }
            CombineResult::Buffered | CombineResult::Error(_) => {
                self.bytes_left -= input_len as i32;
                return Ok((input_len, None));
            }
        };

        // A whole access unit is available in `packet`.
        let sync_present = packet.len() >= 8
            && (u32::from_be_bytes([packet[4], packet[5], packet[6], packet[7]]) & 0xffff_fffe)
                == 0xf872_6fba;

        if !sync_present {
            // The first nibble of a frame is a parity check of the 4-byte
            // access unit header and all the 2- or 4-byte substream headers.
            self.info.key_frame = 0;
            let mut parity_bits: u8 = 0;
            let mut p = 0usize;
            let mut i = -1i32;
            while i < self.num_substreams {
                let b = packet.get(p).copied().unwrap_or(0);
                p += 1;
                parity_bits ^= b;
                let b = packet.get(p).copied().unwrap_or(0);
                p += 1;
                parity_bits ^= b;
                if i < 0 || packet.get(p - 2).copied().unwrap_or(0) & 0x80 != 0 {
                    let b = packet.get(p).copied().unwrap_or(0);
                    p += 1;
                    parity_bits ^= b;
                    let b = packet.get(p).copied().unwrap_or(0);
                    p += 1;
                    parity_bits ^= b;
                }
                i += 1;
            }
            if (((parity_bits >> 4) ^ parity_bits) & 0xF) != 0xF {
                return self.lost_sync();
            }
        } else {
            let mut gb = GetBitContext::init_get_bits(&packet[4..]);
            let mh = match ff_mlp_read_major_sync(&mut gb) {
                Ok(mh) => mh,
                Err(_) => return self.lost_sync(),
            };
            self.info.key_frame = 1;
            self.info.bits_per_raw_sample = mh.group1_bits;
            self.info.sample_rate = mh.group1_samplerate;
            self.info.frame_size = mh.access_unit_size;
            self.info.duration = mh.access_unit_size;
            if mh.stream_type == SYNC_MLP {
                self.info.channel_layout = mh.channel_layout_mlp;
                self.info.channels = mh.channels_mlp;
            } else if mh.channels_thd_stream2 > 0 {
                self.info.channel_layout = mh.channel_layout_thd_stream2;
                self.info.channels = mh.channels_thd_stream2;
            } else {
                self.info.channel_layout = mh.channel_layout_thd_stream1;
                self.info.channels = mh.channels_thd_stream1;
            }
            if mh.is_vbr == 0 {
                self.info.bit_rate = mh.peak_bitrate;
            }
            self.num_substreams = mh.num_substreams;
        }

        Ok((next.max(0) as usize, Some(AVPacket::new(&packet))))
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncation_never_panics() {
        let mut p = MlpParser::new();
        let mut s = 0x1234_5678u32;
        for len in 0..300usize {
            let data: Vec<u8> = (0..len)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    s as u8
                })
                .collect();
            let _ = p.parse(&data);
        }
        let _ = p.parse(&[]);
    }

    #[test]
    fn sync_search_buffers_and_resumes() {
        let mut p = MlpParser::new();
        // 40 bytes of garbage followed by a TrueHD major sync word.
        let mut data = vec![0x55u8; 40];
        data.extend_from_slice(&[0xf8, 0x72, 0x6f, 0xba, 0, 0, 0, 0]);
        let (consumed, pkt) = p.parse(&data).unwrap();
        assert!(pkt.is_none());
        assert_eq!(consumed, 36); // i - 7 with i = 43
        let (consumed, pkt) = p.parse(&data[consumed..]).unwrap();
        assert!(consumed > 0);
        let _ = pkt;
    }
}
