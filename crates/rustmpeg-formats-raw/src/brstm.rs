//! BRSTM/BFSTM demuxer - port of `libavformat/brstm.c` (`ff_brstm_demuxer` /
//! `ff_bfstm_demuxer`, `FFmpeg` release/9.1).
//!
//! BRSTM ("RSTM", Nintendo Revolution stream) and BFSTM/BCSTM ("FSTM" /
//! "CSTM", Binary Cafe stream) are audio containers:
//!
//! ```text
//! [0..4)   magic
//! [4..6)   BOM (0xFEFF big-endian, 0xFFFE little-endian)
//! BRSTM:   [6] major, [7] minor, [8..12) file size, [12..14) header size,
//!          then "HEAD": codec/info fields followed by SEEK/ADPC/DATA chunks
//! BFSTM:   [6..8) header size, section table (INFO/SEEK/DATA/REGN),
//!          then "INFO": codec/info fields followed by SEEK/ADPC/DATA chunks
//! ```
//!
//! Codecs: 0 = PCM S8 planar, 1 = PCM S16 planar (endianness-dependent),
//! 2 = ADPCM THP (endianness-dependent). ADPCM packets carry the coefficient
//! table, the per-block ADPCM history and one block of channel data; PCM
//! packets are plain `av_get_packet` reads of one block per call.
//!
//! `loop_start` metadata is computed by upstream through `av_dict_set_int` on
//! the *format* context; the local `AVFormatContext` has no metadata map, so
//! it is stored on the demuxer ([`BrstmDemuxer::loop_start`]) instead
//! (documented limit).
//!
//! Further local limits: `read_seek` does not update `cur_dts`
//! (`avpriv_update_cur_dts`) because the local `AVStream` has no such field,
//! and `avio_feof` follows the in-memory IO position instead of C's sticky
//! `eof_reached` flag (identical for well-formed files that end on a block
//! boundary).

use std::fmt;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, probe_score};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, av_reduce,
    av_rescale,
};

use crate::pcm::av_get_packet;

/// `AV_TIME_BASE` (loop_start metadata is rescaled to it).
const AV_TIME_BASE: i64 = 1_000_000;
/// `MKTAG('H','E','A','D')` as read by `avio_rl32`.
const HEAD_TAG: u32 = u32::from_le_bytes(*b"HEAD");
/// `MKTAG('I','N','F','O')`.
const INFO_TAG: u32 = u32::from_le_bytes(*b"INFO");
/// `MKTAG('D','A','T','A')`.
const DATA_TAG: u32 = u32::from_le_bytes(*b"DATA");
/// `MKTAG('S','E','E','K')`.
const SEEK_TAG: u32 = u32::from_le_bytes(*b"SEEK");
/// `MKTAG('A','D','P','C')`.
const ADPC_TAG: u32 = u32::from_le_bytes(*b"ADPC");
/// `MKTAG('R','S','T','M')`.
const RSTM_TAG: u32 = u32::from_le_bytes(*b"RSTM");
/// `MKTAG('F','S','T','M')`.
const FSTM_TAG: u32 = u32::from_le_bytes(*b"FSTM");
/// `MKTAG('C','S','T','M')`.
const CSTM_TAG: u32 = u32::from_le_bytes(*b"CSTM");

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    lo | (hi << 8)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
}

/// `avio_skip`: seek when possible, otherwise read and discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

/// `avio_skip(pb, target - avio_tell(pb))`: seek to an absolute position.
fn seek_to(io: &mut dyn AvioRead, target: i64) {
    let cur = io.avio_tell();
    avio_skip(io, target - cur);
}

/// `avio_read` (aviobuf.c): loop until the buffer is full or EOF.
fn avio_read(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// `ffio_read_size` (aviobuf.c) keeping C's return value: `size` on success,
/// an error for a short read.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let n = avio_read(io, buf)?;
    if n == buf.len() {
        Ok(n)
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `avpriv_set_pts_info`: reduced time base (0/1 when invalid).
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `read16` (endianness-dependent).
fn read16(io: &mut dyn AvioRead, little_endian: bool) -> u32 {
    if little_endian {
        avio_rl16(io)
    } else {
        avio_rb16(io)
    }
}

/// `read32` (endianness-dependent).
fn read32(io: &mut dyn AvioRead, little_endian: bool) -> u32 {
    if little_endian {
        let lo = avio_rl16(io);
        let hi = avio_rl16(io);
        lo | (hi << 16)
    } else {
        let hi = avio_rb16(io);
        let lo = avio_rb16(io);
        (hi << 16) | lo
    }
}

/// BRSTM/BFSTM demuxer (`bfstm` selects the Binary Cafe variant).
pub struct BrstmDemuxer {
    bfstm: bool,
    block_size: u32,
    block_count: u32,
    current_block: u32,
    samples_per_block: u32,
    last_block_used_bytes: u32,
    last_block_size: u32,
    last_block_samples: u32,
    data_start: i64,
    table: [u8; 256 * 32],
    adpc: Vec<u8>,
    /// `loop_start` format metadata in AV_TIME_BASE units (see module docs).
    pub loop_start: Option<i64>,
}

impl fmt::Debug for BrstmDemuxer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BrstmDemuxer")
            .field("bfstm", &self.bfstm)
            .field("block_size", &self.block_size)
            .field("block_count", &self.block_count)
            .field("current_block", &self.current_block)
            .field("samples_per_block", &self.samples_per_block)
            .field("data_start", &self.data_start)
            .field("loop_start", &self.loop_start)
            .finish_non_exhaustive()
    }
}

impl BrstmDemuxer {
    /// The `brstm` demuxer.
    #[must_use]
    pub fn new() -> Self {
        Self::with_bfstm(false)
    }

    /// The `bfstm` demuxer (also registered for the `.bcstm` extension).
    #[must_use]
    pub fn new_bfstm() -> Self {
        Self::with_bfstm(true)
    }

    fn with_bfstm(bfstm: bool) -> Self {
        Self {
            bfstm,
            block_size: 0,
            block_count: 0,
            current_block: 0,
            samples_per_block: 0,
            last_block_used_bytes: 0,
            last_block_size: 0,
            last_block_samples: 0,
            data_start: 0,
            table: [0u8; 256 * 32],
            adpc: Vec::new(),
            loop_start: None,
        }
    }

    /// `probe` / `probe_bfstm`.
    fn probe_impl(&self, data: &[u8]) -> i32 {
        let b = |i: usize| data.get(i).copied().unwrap_or(0);
        let rl32 = |off: usize| {
            u32::from(b(off))
                | (u32::from(b(off + 1)) << 8)
                | (u32::from(b(off + 2)) << 16)
                | (u32::from(b(off + 3)) << 24)
        };
        let rl16 = |off: usize| u32::from(b(off)) | (u32::from(b(off + 1)) << 8);
        let magic = rl32(0);
        let bom = rl16(4);
        let magic_ok = if self.bfstm {
            magic == FSTM_TAG || magic == CSTM_TAG
        } else {
            magic == RSTM_TAG
        };
        if magic_ok && (bom == 0xFFFE || bom == 0xFEFF) {
            probe_score::MAX / 3 * 2
        } else {
            0
        }
    }

    fn read_header_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        let bfstm = self.bfstm;
        let mut little_endian = false;
        // DATA offset: from the BFSTM section table or the BRSTM header.
        let mut start: u32 = 0;

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;

        avio_skip(io, 4);
        let bom = avio_rb16(io);
        if bom != 0xFEFF && bom != 0xFFFE {
            return Err(AVERROR_INVALIDDATA);
        }
        if bom == 0xFFFE {
            little_endian = true;
        }

        let pos: i64;
        let mut size: u32;
        if !bfstm {
            let _major = avio_r8(io) as i32; // version; upstream only logs
            let _minor = avio_r8(io) as i32; // non-1.0 versions
            avio_skip(io, 4); // size of file
            size = read16(io, little_endian);
            if size < 14 {
                return Err(AVERROR_INVALIDDATA);
            }
            avio_skip(io, i64::from(size - 14));
            pos = io.avio_tell();
            if avio_rl32(io) != HEAD_TAG {
                return Err(AVERROR_INVALIDDATA);
            }
            // avpriv_request_sample() is a log, not an error.
        } else {
            let mut info_offset: u32 = 0;
            let header_size = read16(io, little_endian); // 6
            avio_skip(io, 4); // unknown constant 0x00030000
            avio_skip(io, 4); // size of file
            let section_count = read16(io, little_endian);
            avio_skip(io, 2); // padding
            let mut i: u32 = 0;
            while io.avio_tell() < i64::from(header_size)
                && !(start != 0 && info_offset != 0)
                && i < section_count
            {
                let flag = read16(io, little_endian);
                avio_skip(io, 2);
                match flag {
                    0x4000 => {
                        info_offset = read32(io, little_endian);
                        let _info_size = read32(io, little_endian);
                    }
                    0x4001 => {
                        avio_skip(io, 4); // seek offset
                        avio_skip(io, 4); // seek size
                    }
                    0x4002 => {
                        start = read32(io, little_endian).wrapping_add(8);
                        avio_skip(io, 4); // data size
                    }
                    0x4003 => {
                        avio_skip(io, 4); // REGN offset
                        avio_skip(io, 4); // REGN size
                    }
                    _ => {}
                }
                i += 1;
            }
            if info_offset == 0 || start == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            seek_to(io, i64::from(info_offset));
            pos = io.avio_tell();
            if avio_rl32(io) != INFO_TAG {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        size = read32(io, little_endian);
        if size < 40 {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 4); // unknown
        let h1offset = read32(io, little_endian);
        if h1offset > size {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 12);
        let mut toffset = i64::from(read32(io, little_endian)) + 16;
        if toffset > i64::from(size) {
            return Err(AVERROR_INVALIDDATA);
        }

        seek_to(io, pos + i64::from(h1offset) + 8);
        let codec_raw = avio_r8(io) as i32;
        let codec = match codec_raw {
            0 => AV_CODEC_ID_PCM_S8_PLANAR,
            1 => {
                if little_endian {
                    AV_CODEC_ID_PCM_S16LE_PLANAR
                } else {
                    AV_CODEC_ID_PCM_S16BE_PLANAR
                }
            }
            2 => {
                if little_endian {
                    AV_CODEC_ID_ADPCM_THP_LE
                } else {
                    AV_CODEC_ID_ADPCM_THP
                }
            }
            _ => return Err(AVERROR_PATCHWELCOME),
        };

        let loop_flag = avio_r8(io) as i32; // loop flag
        st.codecpar.codec_id = codec;
        st.codecpar.ch_layout.nb_channels = avio_r8(io) as i32;
        if st.codecpar.ch_layout.nb_channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 1); // padding

        st.codecpar.sample_rate = if bfstm {
            read32(io, little_endian) as i32
        } else {
            read16(io, little_endian) as i32
        };
        if st.codecpar.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        if !bfstm {
            avio_skip(io, 2); // padding
        }

        if loop_flag != 0 {
            self.loop_start = Some(av_rescale(
                i64::from(read32(io, little_endian)),
                AV_TIME_BASE,
                i64::from(st.codecpar.sample_rate),
            ));
        } else {
            avio_skip(io, 4);
        }

        st.start_time = 0;
        st.duration = i64::from(read32(io, little_endian));
        st.time_base = set_pts_info(1, i64::from(st.codecpar.sample_rate));

        if !bfstm {
            start = read32(io, little_endian);
        }

        self.current_block = 0;
        self.block_count = read32(io, little_endian);
        if self.block_count > u32::from(u16::MAX) {
            return Err(AVERROR_INVALIDDATA);
        }

        self.block_size = read32(io, little_endian);
        if self.block_size > u32::MAX / st.codecpar.ch_layout.nb_channels as u32 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.samples_per_block = read32(io, little_endian);
        self.last_block_used_bytes = read32(io, little_endian);
        self.last_block_samples = read32(io, little_endian);
        self.last_block_size = read32(io, little_endian);
        if self.last_block_size > u32::MAX / st.codecpar.ch_layout.nb_channels as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.last_block_used_bytes > self.last_block_size {
            return Err(AVERROR_INVALIDDATA);
        }

        let channels = st.codecpar.ch_layout.nb_channels;

        if codec == AV_CODEC_ID_ADPCM_THP || codec == AV_CODEC_ID_ADPCM_THP_LE {
            let ch = usize::try_from(channels).unwrap_or(0);
            seek_to(io, pos + toffset);
            if !bfstm {
                toffset = i64::from(read32(io, little_endian)) + 16;
            } else {
                toffset = toffset + i64::from(read32(io, little_endian)) + (ch as i64) * 8 - 8;
            }
            if toffset > i64::from(size) {
                return Err(AVERROR_INVALIDDATA);
            }

            let mut offsets = Vec::new();
            if !bfstm {
                seek_to(io, pos + toffset - 8 * (ch as i64 + 1));
                for _ in 0..ch {
                    avio_skip(io, 4);
                    offsets.push(read32(io, little_endian));
                }
                offsets.sort_unstable();
            }

            seek_to(io, pos + toffset);

            for ch in 0..ch {
                if !bfstm {
                    seek_to(io, pos + 16 + i64::from(offsets[ch]));
                }
                let table_start = ch * 32;
                ffio_read_size(io, &mut self.table[table_start..table_start + 32])?;
                if bfstm {
                    avio_skip(io, 14);
                }
            }
        }

        if i64::from(size) < io.avio_tell() - pos {
            return Err(AVERROR_INVALIDDATA);
        }
        seek_to(io, pos + i64::from(size));

        while !io.avio_eof() {
            let chunk = avio_rl32(io);
            let mut size = read32(io, little_endian);
            if size < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            size -= 8;
            match chunk {
                SEEK_TAG | ADPC_TAG => {
                    if codec != AV_CODEC_ID_ADPCM_THP && codec != AV_CODEC_ID_ADPCM_THP_LE {
                        avio_skip(io, i64::from(size));
                        continue;
                    }
                    let asize = self
                        .block_count
                        .wrapping_mul(channels as u32)
                        .wrapping_mul(4);
                    if size < asize {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if !self.adpc.is_empty() {
                        avio_skip(io, i64::from(size));
                        continue;
                    }
                    self.adpc = vec![0u8; asize as usize];
                    if bfstm && codec != AV_CODEC_ID_ADPCM_THP_LE {
                        // Big-endian BFSTMs have little-endian SEEK tables.
                        let mut i = 0usize;
                        while i < asize as usize {
                            let a = avio_r8(io) as u8;
                            let b = avio_r8(io) as u8;
                            self.adpc[i + 1] = a;
                            self.adpc[i] = b;
                            i += 2;
                        }
                    } else {
                        let _ = avio_read(io, &mut self.adpc);
                    }
                    avio_skip(io, i64::from(size - asize));
                }
                DATA_TAG => {
                    if i64::from(start) < io.avio_tell()
                        || (self.adpc.is_empty()
                            && (codec == AV_CODEC_ID_ADPCM_THP
                                || codec == AV_CODEC_ID_ADPCM_THP_LE))
                    {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    seek_to(io, i64::from(start));
                    if bfstm
                        && (codec == AV_CODEC_ID_ADPCM_THP || codec == AV_CODEC_ID_ADPCM_THP_LE)
                    {
                        avio_skip(io, 24);
                    }
                    self.data_start = io.avio_tell();
                    ctx.format_name = if bfstm { "bfstm" } else { "brstm" }.to_string();
                    ctx.format_long_name = if bfstm {
                        "BFSTM (Binary Cafe Stream)"
                    } else {
                        "BRSTM (Binary Revolution Stream)"
                    }
                    .to_string();
                    return Ok(());
                }
                _ => avio_skip(io, i64::from(size)),
            }
        }

        Err(AVERROR_EOF)
    }
}

impl Default for BrstmDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl InputFormat for BrstmDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        self.probe_impl(data)
    }

    fn name(&self) -> &'static str {
        if self.bfstm { "bfstm" } else { "brstm" }
    }

    fn long_name(&self) -> &'static str {
        if self.bfstm {
            "BFSTM (Binary Cafe Stream)"
        } else {
            "BRSTM (Binary Revolution Stream)"
        }
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.read_header_impl(ctx, io)
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        let codec_id = st.codecpar.codec_id;
        let channels = st.codecpar.ch_layout.nb_channels;
        let time_base = st.time_base;

        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
        self.current_block = self.current_block.wrapping_add(1);
        let (mut size, samples);
        let mut skip: u32 = 0;
        if self.current_block == self.block_count {
            size = self.last_block_used_bytes;
            samples = self.last_block_samples;
            skip = self
                .last_block_size
                .wrapping_sub(self.last_block_used_bytes);

            if samples < size.wrapping_mul(14) / 8 {
                let mut adjusted_size = samples / 14 * 8;
                if samples % 14 != 0 {
                    adjusted_size = adjusted_size.wrapping_add((samples % 14 + 1) / 2 + 1);
                }
                skip = skip.wrapping_add(size.wrapping_sub(adjusted_size));
                size = adjusted_size;
            }
        } else if self.current_block < self.block_count {
            size = self.block_size;
            samples = self.samples_per_block;
        } else {
            return Err(AVERROR_EOF);
        }

        let mut pkt;
        if codec_id == AV_CODEC_ID_ADPCM_THP || codec_id == AV_CODEC_ID_ADPCM_THP_LE {
            if self.adpc.is_empty() {
                return Err(AVERROR_INVALIDDATA);
            }
            let ch = i64::from(channels);
            if size > (i32::MAX as u32 - 32 - 4)
                || i64::from(32 + 4 + size) > i64::from(i32::MAX) / ch
                || i64::from(32 + 4 + size) * ch > i64::from(i32::MAX) - 8
            {
                return Err(AVERROR_INVALIDDATA);
            }
            let total = 8 + (32 + 4 + size as usize) * channels as usize;
            let mut data = vec![0u8; total];
            let size_x_ch = size.wrapping_mul(channels as u32);
            if codec_id == AV_CODEC_ID_ADPCM_THP_LE {
                data[0..4].copy_from_slice(&size_x_ch.to_le_bytes());
                data[4..8].copy_from_slice(&samples.to_le_bytes());
            } else {
                data[0..4].copy_from_slice(&size_x_ch.to_be_bytes());
                data[4..8].copy_from_slice(&samples.to_be_bytes());
            }
            let mut dst = 8usize;
            let table_len = 32 * channels as usize;
            data[dst..dst + table_len].copy_from_slice(&self.table[..table_len]);
            dst += table_len;
            let adpc_off =
                (4 * channels as usize).wrapping_mul(self.current_block.wrapping_sub(1) as usize);
            if adpc_off + 4 * channels as usize > self.adpc.len() {
                // C would read out of bounds after an invalid seek; the port
                // reports invalid data instead.
                return Err(AVERROR_INVALIDDATA);
            }
            data[dst..dst + 4 * channels as usize]
                .copy_from_slice(&self.adpc[adpc_off..adpc_off + 4 * channels as usize]);
            dst += 4 * channels as usize;
            for _ in 0..channels {
                ffio_read_size(io, &mut data[dst..dst + size as usize])?;
                dst += size as usize;
                avio_skip(io, i64::from(skip));
            }
            pkt = AVPacket::new(&data);
            pkt.duration = i64::from(samples);
        } else {
            size = size.wrapping_mul(channels as u32);
            // C: ret = av_get_packet(); if (ret != size) ret = INVALIDDATA.
            pkt = match av_get_packet(io, size as i32) {
                Ok(p) => p,
                Err(_) => return Err(AVERROR_INVALIDDATA),
            };
            if pkt.size() != size as usize {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        pkt.stream_index = 0;
        pkt.time_base = time_base;
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // The C read_seek takes a stream index; the local trait has none, so
        // this always seeks the (single) stream 0.
        let Some(st) = ctx.streams.first() else {
            return Err(-1);
        };
        let channels = i64::from(st.codecpar.ch_layout.nb_channels);
        let mut timestamp = ts.max(0);
        if self.samples_per_block == 0 {
            return Err(-1);
        }
        timestamp /= i64::from(self.samples_per_block);
        if timestamp >= i64::from(self.block_count) {
            // C: timestamp = b->block_count - 1 (int64 arithmetic, can be -1)
            timestamp = i64::from(self.block_count).wrapping_sub(1);
        }
        let target = self.data_start.wrapping_add(
            timestamp
                .wrapping_mul(i64::from(self.block_size))
                .wrapping_mul(channels),
        );
        io.avio_seek(target, 0)?;
        self.current_block = timestamp as u32;
        Ok(())
    }
}
