//! MCA Audio Format demuxer - port of `libavformat/mca.c`
//! (`ff_mca_demuxer`, FFmpeg release/9.1).
//!
//! Header (little-endian unless noted):
//!
//! ```text
//! 0x00  "MADP"
//! 0x04  u16 version          (<= 4: data offset from the file size, 5: stored)
//! 0x06  u16 padding
//! 0x08  u8  channels
//! 0x09  u8  padding
//! 0x0a  u16 block size
//! 0x0c  u32 nb_samples
//! 0x10  u32 sample rate
//! 0x14  u32 loop start (samples)
//! 0x18  u32 loop end   (samples)
//! 0x1c  u32 header size
//! 0x20  u32 data size
//! 0x24  u32 unknown
//! 0x28  u16 nb_metadata
//! 0x2a  u16 unknown
//! ```
//!
//! `samples_per_block = (block_size * 14) >> 3` (Nintendo DSP ADPCM: 14
//! samples per 8 bytes) and each packet is `block_size * channels` bytes.
//! The coefficient table lives near the end of the header: per channel 32
//! bytes of DSP coefficients followed by 16 bytes of padding, at
//! `header_size - 0x30 * channels + nb_metadata * 0x14` (note: upstream
//! checks `... > header_size` with a minus but then computes the offset with
//! a plus - ported literally).
//!
//! The format-level `loop_start`/`loop_end` tags have no home on the local
//! `AVFormatContext` (it carries no metadata dictionary), so the rescaled
//! AV_TIME_BASE values are kept on [`McaDemuxer`] instead.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, av_reduce, av_rescale,
};

use crate::pcm::av_get_packet;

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

/// `ffio_read_size`: exactly `size` bytes or `AVERROR_INVALIDDATA`.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    match io.avio_read(buf) {
        Ok(n) if n == buf.len() => Ok(()),
        Ok(_) => Err(AVERROR_INVALIDDATA),
        Err(e) => Err(e),
    }
}

/// `probe`: "MADP" and a version this demuxer knows (<= 5).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = u32::from(b(0))
        | (u32::from(b(1)) << 8)
        | (u32::from(b(2)) << 16)
        | (u32::from(b(3)) << 24);
    let rl16 = u32::from(b(4)) | (u32::from(b(5)) << 8);
    if rl32 == u32::from_le_bytes(*b"MADP") && rl16 <= 5 {
        // AVPROBE_SCORE_MAX / 3 * 2
        100 / 3 * 2
    } else {
        0
    }
}

/// MCA demuxer (`ff_mca_demuxer`).
#[derive(Debug, Default)]
pub struct McaDemuxer {
    block_count: u32,
    block_size: u16,
    current_block: u32,
    data_start: u32,
    samples_per_block: u32,
    /// Format metadata `loop_start`, rescaled to AV_TIME_BASE units.
    loop_start: i64,
    /// Format metadata `loop_end`, rescaled to AV_TIME_BASE units.
    loop_end: i64,
}

impl McaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// ffprobe's `TAG:loop_start` (AV_TIME_BASE units).
    #[must_use]
    pub fn loop_start(&self) -> i64 {
        self.loop_start
    }

    /// ffprobe's `TAG:loop_end` (AV_TIME_BASE units).
    #[must_use]
    pub fn loop_end(&self) -> i64 {
        self.loop_end
    }

    #[must_use]
    pub fn block_count(&self) -> u32 {
        self.block_count
    }

    #[must_use]
    pub fn data_start(&self) -> u32 {
        self.data_start
    }
}

impl InputFormat for McaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mca"
    }

    fn long_name(&self) -> &'static str {
        "MCA Audio Format"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let file_size = io.avio_size();

        // Upstream creates the stream before parsing anything.
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;

        avio_skip(io, 0x4); // skip the file magic
        let version = avio_rl16(io);
        avio_skip(io, 0x2); // padding
        st.codecpar.ch_layout.nb_channels = avio_r8(io) as i32;
        avio_skip(io, 0x1); // padding
        self.block_size = avio_rl16(io) as u16;
        let nb_samples = avio_rl32(io);
        st.codecpar.sample_rate = avio_rl32(io) as i32;
        let loop_start = avio_rl32(io);
        let loop_end = avio_rl32(io);
        let mut header_size = avio_rl32(io);
        let data_size = avio_rl32(io);
        avio_skip(io, 0x4);
        let mut nb_metadata = avio_rl16(io);
        avio_skip(io, 0x2); // unknown u16 field

        // samples per frame = 14; frame size = 8 (2^3)
        self.samples_per_block = (u32::from(self.block_size) * 14) >> 3;
        if self.samples_per_block < 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.block_count = nb_samples / self.samples_per_block;
        st.duration = i64::from(nb_samples);

        // Sanity checks.
        let channels = st.codecpar.ch_layout.nb_channels;
        if channels == 0
            || st.codecpar.sample_rate <= 0
            || loop_start > loop_end
            || self.block_count < 1
        {
            return Err(AVERROR_INVALIDDATA);
        }
        self.loop_start = av_rescale(
            i64::from(loop_start),
            1_000_000,
            i64::from(st.codecpar.sample_rate),
        );
        self.loop_end = av_rescale(
            i64::from(loop_end),
            1_000_000,
            i64::from(st.codecpar.sample_rate),
        );
        let ch = i64::from(channels);
        let bs = i64::from(self.block_size);
        if (32 + 4 + bs) > i64::from(i32::MAX) / ch || (32 + 4 + bs) * ch > i64::from(i32::MAX) - 8
        {
            return Err(AVERROR_INVALIDDATA);
        }
        // avpriv_set_pts_info(st, 64, 1, sample_rate)
        let (num, den, _exact) =
            av_reduce(1, i64::from(st.codecpar.sample_rate), i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }

        if version <= 4 {
            // version <= 4 needs to use the file size to calculate the offsets
            if file_size < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if file_size - i64::from(data_size) > i64::from(u32::MAX) {
                return Err(AVERROR_INVALIDDATA);
            }
            self.data_start = (file_size - i64::from(data_size)) as u32;
            if version <= 3 {
                nb_metadata = 0;
                // header_size is not available or incorrect in older versions
                header_size = self.data_start;
            }
        } else if version == 5 {
            // read data_start location from the header
            if 0x30 * ch + 4 > i64::from(header_size) {
                return Err(AVERROR_INVALIDDATA);
            }
            let data_offset = header_size.wrapping_sub((0x30 * ch) as u32).wrapping_sub(4);
            let ret_size = io.avio_seek(i64::from(data_offset), 0)?;
            if ret_size < 0 {
                return Err(ret_size as i32);
            }
            self.data_start = avio_rl32(io);
            // check if the metadata is reasonable
            if file_size > 0 && i64::from(self.data_start) + i64::from(data_size) > file_size {
                // the header is broken beyond repair
                if i64::from(header_size) + i64::from(data_size) > file_size {
                    return Err(AVERROR_INVALIDDATA);
                }
                // recover the data_start information from the data size
                if file_size - i64::from(data_offset) > i64::from(u32::MAX) {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.data_start = (file_size - i64::from(data_size)) as u32;
            }
        } else {
            // avpriv_request_sample(s, "version %d", version);
            return Err(AVERROR_PATCHWELCOME);
        }

        // coefficient alignment = 0x30; metadata size = 0x14
        if 0x30 * ch + i64::from(nb_metadata) * 0x14 > i64::from(header_size) {
            return Err(AVERROR_INVALIDDATA);
        }
        // Upstream computes the offset with `+ nb_metadata * 0x14` even
        // though the bounds check above uses `* 0x14 > header_size` on the
        // sum: ported literally (32-bit wrapping arithmetic).
        let coef_offset = header_size
            .wrapping_sub((0x30 * ch) as u32)
            .wrapping_add(nb_metadata * 0x14);

        st.start_time = 0;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_THP_LE;

        st.codecpar.extradata = vec![0u8; (32 * ch) as usize];
        let ret_size = io.avio_seek(i64::from(coef_offset), 0)?;
        if ret_size < 0 {
            return Err(ret_size as i32);
        }
        for c in 0..channels as usize {
            let start = c * 32;
            ffio_read_size(io, &mut st.codecpar.extradata[start..start + 32])?;
            // 0x30 (alignment) - 0x20 (actual size, 32) = 0x10 (padding)
            avio_skip(io, 0x10);
        }

        // seek to the beginning of the adpcm data
        let ret_size = io.avio_seek(i64::from(self.data_start), 0)?;
        if ret_size < 0 {
            return Err(ret_size as i32);
        }

        ctx.format_name = "mca".to_string();
        ctx.format_long_name = "MCA Audio Format".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let channels = st.codecpar.ch_layout.nb_channels;

        if io.avio_eof() {
            return Err(rustmpeg_util::AVERROR_EOF);
        }
        self.current_block = self.current_block.wrapping_add(1);
        if self.current_block > self.block_count {
            return Err(rustmpeg_util::AVERROR_EOF);
        }

        let size = i32::from(self.block_size) * channels;
        let mut pkt = av_get_packet(io, size)?;
        pkt.duration = i64::from(self.samples_per_block);
        pkt.stream_index = 0;
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let channels = st.codecpar.ch_layout.nb_channels;
        let mut timestamp = ts.max(0);
        if self.samples_per_block == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        timestamp /= i64::from(self.samples_per_block);
        if timestamp >= i64::from(self.block_count) {
            timestamp = i64::from(self.block_count) - 1;
        }
        let pos = i64::from(self.data_start)
            + timestamp * i64::from(self.block_size) * i64::from(channels);
        io.avio_seek(pos, 0)?;
        self.current_block = timestamp as u32;
        // avpriv_update_cur_dts(s, st, timestamp * samples_per_block) has no
        // local equivalent: AVStream carries no cur_dts field in this port.
        Ok(())
    }
}
