//! MD STUDIO audio (AEA) demuxer and muxer - port of `libavformat/aeadec.c`
//! (`ff_aea_demuxer`) and `libavformat/aeaenc.c` (`ff_aea_muxer`), FFmpeg
//! release/9.1.
//!
//! Header (2048 bytes):
//!
//! ```text
//! [0..4)     u32le magic 0x800
//! [4..260)   title, NUL padded (stream metadata "title" when non-empty)
//! [260..264) u32le block count (demuxer ignores it; muxer patches it)
//! [264]      u8 channels (1..8 accepted by the demuxer, 1..2 by the muxer)
//! [265]      u8 0
//! [266..2048) zero padding (demuxer skips 1783, muxer fills 1782 + the
//!             zero byte it wrote at 265)
//! ```
//!
//! Payload: fixed 212-byte ATRAC1 blocks per channel (`block_align =
//! 212 * channels`), read with `av_get_packet` / written raw.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::muxio::{AvioWriteSeek, fill_zero, wl32};
use crate::pcm::{PcmState, av_get_packet, pcm_read_seek};

/// `AT1_SU_SIZE`: one ATRAC1 super unit per channel.
pub const AT1_SU_SIZE: i32 = 212;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 4];
    for byte in &mut b {
        *byte = avio_r8(io) as u8;
    }
    u32::from_le_bytes(b)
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

/// `ffio_read_size`: fill the buffer completely or fail with INVALIDDATA.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `avpriv_set_pts_info` (avformat.c): keep the old time base when the
/// reduction is invalid.
fn set_pts_info(current: AVRational, num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        current
    }
}

/// `av_channel_layout_default` for the 1..8 channels the demuxer accepts.
#[must_use]
pub fn default_layout(channels: i32) -> ChannelLayout {
    let mask: u64 = match channels {
        1 => 0x4,   // mono (FC)
        2 => 0x3,   // stereo (FL FR)
        3 => 0xB,   // 2.1 (FL FR LFE)
        4 => 0x107, // 4.0 (FL FR FC BC)
        5 => 0x37,  // 5.0(back) (FL FR FC BL BR)
        6 => 0x3F,  // 5.1(back) (FL FR FC LFE BL BR)
        7 => 0x70F, // 6.1 (FL FR FC LFE BC SL SR)
        8 => 0x63F, // 7.1 (FL FR FC LFE BL BR SL SR)
        n => {
            return ChannelLayout {
                mask: 0,
                nb_channels: n,
            };
        }
    };
    ChannelLayout::from_mask(mask)
}

/// `aea_read_probe`: magic 0x800, 1 or 2 channels, and redundant block bytes.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() <= 2048 + AT1_SU_SIZE as usize {
        return 0;
    }
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| u32::from_le_bytes([b(off), b(off + 1), b(off + 2), b(off + 3)]);
    if rl32(0) != 0x800 {
        return 0;
    }
    let ch = i32::from(b(264));
    if ch != 1 && ch != 2 {
        return 0;
    }
    let block_size = ch * AT1_SU_SIZE;
    let mut score = 0i32;
    let mut i = 2048 + block_size;
    // AV_RN16 = native-endian unaligned 16-bit read.
    let rn16 = |off: usize| u16::from_ne_bytes([b(off), b(off + 1)]);
    while i + block_size <= data.len() as i32 {
        if rn16(i as usize) != rn16((i + AT1_SU_SIZE) as usize) {
            return 0;
        }
        score += 1;
        i += block_size;
    }
    (25 + score).min(100) // FFMIN(AVPROBE_SCORE_MAX/4 + score, MAX)
}

/// MD STUDIO audio demuxer (`ff_aea_demuxer`).
#[derive(Debug, Default)]
pub struct AeaDemuxer {
    pcm: PcmState,
}

impl AeaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for AeaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "aea"
    }

    fn long_name(&self) -> &'static str {
        "MD STUDIO audio"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.time_base = AVRational::new(1, 90000); // avformat_new_stream default

        // Read the title, parse the number of channels and skip to 2048.
        avio_rl32(io); // magic
        let mut title = [0u8; 256];
        ffio_read_size(io, &mut title)?;
        // av_dict_set(&st->metadata, "title", title): a C string.
        let len = title.iter().position(|&c| c == 0).unwrap_or(title.len());
        if len != 0 {
            let value = String::from_utf8_lossy(&title[..len]).into_owned();
            st.metadata.push(("title".to_string(), value));
        }
        avio_rl32(io); // block count
        let channels = avio_r8(io) as i32;
        avio_skip(io, 1783);

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ATRAC1;
        st.codecpar.sample_rate = 44100;
        st.codecpar.bit_rate = 146000 * i64::from(channels);

        if !(1..=8).contains(&channels) {
            // "Channels %d not supported!"
            return Err(AVERROR_INVALIDDATA);
        }

        st.codecpar.ch_layout = default_layout(channels);
        st.codecpar.block_align = AT1_SU_SIZE * st.codecpar.ch_layout.nb_channels;
        let tb = set_pts_info(st.time_base, 1, 44100);
        st.time_base = tb;

        ctx.format_name = "aea".to_string();
        ctx.format_long_name = "MD STUDIO audio".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        let block_align = st.codecpar.block_align;
        av_get_packet(io, block_align)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        // aea never sets data_offset; ff_pcm_read_seek uses the context's
        // (zero) data offset.
        pcm_read_seek(&mut self.pcm, ctx, io, ts, by_bytes)
    }
}

/// MD STUDIO audio muxer (`ff_aea_muxer`).
#[derive(Debug, Default)]
pub struct AeaMuxer {
    /// `s->streams[0]->nb_frames`: packets written so far.
    frames: i64,
}

impl AeaMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `aea_write_trailer` for a seekable sink (`AVIO_SEEKABLE_NORMAL`),
    /// patching the block count at offset 260.
    pub fn write_trailer_seekable<S: AvioWriteSeek>(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut S,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        io.avio_seek(260, 0)?;
        let mut total_blocks = self.frames * i64::from(st.codecpar.ch_layout.nb_channels);
        if total_blocks > i64::from(u32::MAX) {
            total_blocks = i64::from(u32::MAX);
        }
        wl32(io, total_blocks as u32)?;
        Ok(())
    }
}

impl OutputFormat for AeaMuxer {
    fn name(&self) -> &'static str {
        "aea"
    }

    fn long_name(&self) -> &'static str {
        "MD STUDIO audio"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        let channels = st.codecpar.ch_layout.nb_channels;
        if channels != 1 && channels != 2 {
            // "Only maximum 2 channels are supported in the audio stream"
            return Err(-22);
        }
        if st.codecpar.sample_rate != 44100 {
            // "Invalid sample rate ... AEA only supports 44.1kHz."
            return Err(-22);
        }

        wl32(io, 2048)?; // magic

        // AEA title (stream metadata, a C string).
        let title: &[u8] = st
            .metadata
            .iter()
            .find(|(k, _)| k == "title")
            .map_or(&[], |(_, v)| v.as_bytes());
        let title_len = title.iter().position(|&c| c == 0).unwrap_or(title.len());
        let title_len = title_len.min(256);
        if title_len != 0 {
            let n = io.avio_write(&title[..title_len])?;
            if n != title_len {
                return Err(-5);
            }
        }
        fill_zero(io, 256 - title_len)?;

        // Number of frames (patched by the trailer) and channels.
        wl32(io, 0)?;
        let chunk = [channels as u8, 0];
        let n = io.avio_write(&chunk)?;
        if n != chunk.len() {
            return Err(-5);
        }

        // Pad the header to 2048 bytes.
        fill_zero(io, 1782)?;
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // ff_raw_write_packet.
        let n = io.avio_write(pkt.data())?;
        if n != pkt.size() {
            return Err(-5);
        }
        self.frames += 1;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Non-seekable AvioWrite: upstream warns and leaves the header.
        // Use write_trailer_seekable for a seekable sink.
        Ok(())
    }
}
