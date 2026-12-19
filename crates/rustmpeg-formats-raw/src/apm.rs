//! Ubisoft Rayman 2 APM demuxer and muxer - port of `libavformat/apm.c`
//! (`ff_apm_demuxer` and `ff_apm_muxer`), FFmpeg release/9.1.
//!
//! File layout: a 20-byte WAVEFORMATEX-like header followed by an 80-byte
//! extradata block, then raw ADPCM data:
//!
//! ```text
//! u16le 0x2000 (APM_TAG_CODEC)   u16le channels
//! u32le sample rate             u32le bitrate (ignored by the demuxer)
//! u16le block align             u16le bits per coded sample (4)
//! u32le 80                      [80 bytes extradata]
//! u32le data...
//! ```
//!
//! The extradata block holds `"vs12"` at 0, file/data sizes at 4/8, the
//! 28-byte decoder state at 20 (saved to `codecpar->extradata`) and
//! `"DATA"` at 76. The demuxer rejects saved samples
//! (`AVERROR_PATCHWELCOME`); the muxer writes the state back verbatim and
//! patches the file/data sizes in `write_trailer`.
//!
//! Packet payloads are `av_get_packet(pb, pkt, 4096)` chunks; the demuxer
//! clears the CORRUPT flag a short read sets and fills `pkt->duration`
//! (`bytes * 8 / bits / channels`).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{
    av_reduce, mktag, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational,
    AV_SAMPLE_FMT_S16,
};

use crate::muxio::{AvioWriteSeek, wl32};

/// `APM_FILE_HEADER_SIZE`.
pub const APM_FILE_HEADER_SIZE: i64 = 20;
/// `APM_FILE_EXTRADATA_SIZE`.
pub const APM_FILE_EXTRADATA_SIZE: i64 = 80;
/// `APM_EXTRADATA_SIZE` (the 28-byte decoder state kept in codecpar).
pub const APM_EXTRADATA_SIZE: usize = 28;
/// `APM_MAX_READ_SIZE`.
const APM_MAX_READ_SIZE: i32 = 4096;
/// `APM_TAG_CODEC`.
const APM_TAG_CODEC: u32 = 0x2000;
/// `APM_TAG_VS12`.
const APM_TAG_VS12: u32 = mktag(b'v', b's', b'1', b'2') as u32;
/// `APM_TAG_DATA`.
const APM_TAG_DATA: u32 = mktag(b'D', b'A', b'T', b'A') as u32;

/// `AVERROR(ERANGE)` (34 on the POSIX-ish targets FFmpeg builds for).
const AVERROR_ERANGE: i32 = -34;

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

/// `avio_skip`: seek forward when possible, else read and discard.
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

/// `ffio_read_size`: read exactly `buf.len()` bytes; a short read is
/// `AVERROR_INVALIDDATA` (libavformat/aviobuf.c).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let size = buf.len();
    let ret = io.avio_read(buf)?;
    if ret != size {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `av_channel_layout_default()` for the only counts APM accepts.
fn channel_layout_default(channels: i32) -> ChannelLayout {
    match channels {
        // AV_CHANNEL_LAYOUT_MONO (AV_CH_LAYOUT_MONO = 0x4)
        1 => ChannelLayout { mask: 0x4, nb_channels: 1 },
        // AV_CHANNEL_LAYOUT_STEREO (AV_CH_LAYOUT_STEREO = 0x3)
        2 => ChannelLayout { mask: 0x3, nb_channels: 2 },
        n => ChannelLayout { mask: 0, nb_channels: n },
    }
}

/// Ubisoft Rayman 2 APM demuxer (`ff_apm_demuxer`).
#[derive(Debug, Default)]
pub struct ApmDemuxer;

impl ApmDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for ApmDemuxer {
    /// `apm_probe`: needs 100 bytes and the three tags; `AVPROBE_SCORE_MAX-1`.
    fn probe(&self, data: &[u8]) -> i32 {
        if data.len() < 100 {
            return 0;
        }
        let rl16 = u16::from_le_bytes([data[0], data[1]]);
        if u32::from(rl16) != APM_TAG_CODEC {
            return 0;
        }
        let rl32 = |off: usize| {
            u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
        };
        if rl32(20) != APM_TAG_VS12 {
            return 0;
        }
        if rl32(96) != APM_TAG_DATA {
            return 0;
        }
        99 // AVPROBE_SCORE_MAX - 1
    }

    fn name(&self) -> &'static str {
        "apm"
    }

    fn long_name(&self) -> &'static str {
        "Ubisoft Rayman 2 APM"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();

        // Not really a WAVEFORMATEX: the codec tag is 16-bit and there are
        // two extra bytes of extradata size.
        if avio_rl16(io) != APM_TAG_CODEC {
            return Err(AVERROR_INVALIDDATA);
        }

        let par = &mut st.codecpar;
        let channels = avio_rl16(io) as i32;
        par.sample_rate = avio_rl32(io) as i32;
        avio_skip(io, 4); // bitrate, usually wrong anyway
        par.block_align = avio_rl16(io) as i32;
        par.bits_per_coded_sample = avio_rl16(io) as i32;

        if avio_rl32(io) != APM_FILE_EXTRADATA_SIZE as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        // 8 = bits per sample * max channels.
        if par.sample_rate > i32::MAX / 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.bits_per_coded_sample != 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        if channels > 2 || channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        par.ch_layout = channel_layout_default(channels);
        par.codec_type = AVMEDIA_TYPE_AUDIO;
        par.codec_id = AV_CODEC_ID_ADPCM_IMA_APM;
        par.format = AV_SAMPLE_FMT_S16;
        par.bit_rate = i64::from(par.ch_layout.nb_channels)
            * i64::from(par.sample_rate)
            * i64::from(par.bits_per_coded_sample);

        let mut buf = [0u8; APM_FILE_EXTRADATA_SIZE as usize];
        ffio_read_size(io, &mut buf)?;

        let rl32 = |off: usize| {
            u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };
        let magic = rl32(0);
        let data_size = rl32(8);
        let has_saved = rl32(20);
        let data = rl32(76);

        if magic != APM_TAG_VS12 || data != APM_TAG_DATA {
            return Err(AVERROR_INVALIDDATA);
        }
        if has_saved != 0 {
            // avpriv_request_sample(s, "Saved Samples")
            return Err(AVERROR_PATCHWELCOME);
        }

        // The entire state becomes extradata.
        st.codecpar.extradata = buf[20..20 + APM_EXTRADATA_SIZE].to_vec();

        st.time_base = set_pts_info(1, st.codecpar.sample_rate);
        st.start_time = 0;
        // data_size is uint32_t in C, so the scaling wraps at 32 bits.
        st.duration = i64::from(
            data_size
                .wrapping_mul(8 / st.codecpar.bits_per_coded_sample as u32)
                / st.codecpar.ch_layout.nb_channels as u32,
        );
        ctx.format_name = "apm".to_string();
        ctx.format_long_name = "Ubisoft Rayman 2 APM".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = crate::pcm::av_get_packet(io, APM_MAX_READ_SIZE)?;
        pkt.flags &= !rustmpeg_util::pkt_flag::CORRUPT;
        pkt.stream_index = 0;

        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let par = &st.codecpar;
        // int arithmetic in C before the assignment to int64_t.
        let ret = pkt.size() as i32;
        pkt.duration = i64::from(
            ret.wrapping_mul(8 / par.bits_per_coded_sample)
                .wrapping_div(par.ch_layout.nb_channels),
        );
        pkt.time_base = st.time_base;
        Ok(pkt)
    }
}

/// Ubisoft Rayman 2 APM muxer (`ff_apm_muxer`).
#[derive(Debug, Default)]
pub struct ApmMuxer;

impl ApmMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// `apm_write_trailer` with a seekable sink: patch the file/data sizes at
    /// offset 24 (`AvioWrite` alone is write-only).
    pub fn write_trailer_seekable<S: AvioWriteSeek>(&mut self, io: &mut S) -> Result<(), i32> {
        let file_size = io.avio_tell();
        let data_size = file_size - (APM_FILE_HEADER_SIZE + APM_FILE_EXTRADATA_SIZE);
        if file_size >= i64::from(u32::MAX) {
            return Err(AVERROR_ERANGE);
        }
        io.avio_seek(24, 0)?;
        wl32(io, file_size as u32)?;
        wl32(io, data_size as u32)?;
        io.avio_seek(file_size, 0)?;
        Ok(())
    }

    /// `apm_write_trailer`'s seek-back for a finished buffer: patch the
    /// file/data sizes in place.
    pub fn patch_header(&self, buf: &mut [u8]) -> Result<(), i32> {
        let file_size = buf.len() as i64;
        if file_size >= i64::from(u32::MAX) {
            return Err(AVERROR_ERANGE);
        }
        if buf.len() < 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let data_size = file_size - (APM_FILE_HEADER_SIZE + APM_FILE_EXTRADATA_SIZE);
        buf[24..28].copy_from_slice(&(file_size as u32).to_le_bytes());
        buf[28..32].copy_from_slice(&(data_size as u32).to_le_bytes());
        Ok(())
    }
}

impl OutputFormat for ApmMuxer {
    fn name(&self) -> &'static str {
        "apm"
    }

    fn long_name(&self) -> &'static str {
        "Ubisoft Rayman 2 APM"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // apm_write_init().
        let Some(st) = ctx.streams.first() else {
            return Err(-22); // AVERROR(EINVAL)
        };
        let par = &st.codecpar;
        if par.ch_layout.nb_channels > 2 {
            return Err(-22);
        }
        if par.sample_rate > i32::MAX / 8 {
            return Err(-22);
        }
        if par.extradata.len() != APM_EXTRADATA_SIZE {
            return Err(-22);
        }

        // apm_write_header(): the WAVEFORMATEX bodge.
        wl16(io, APM_TAG_CODEC as u16)?;
        wl16(io, par.ch_layout.nb_channels as u16)?;
        wl32(io, par.sample_rate as u32)?;
        // The wrong calculation, but what the original files have.
        wl32(
            io,
            par.sample_rate
                .wrapping_mul(par.ch_layout.nb_channels)
                .wrapping_mul(2) as u32,
        )?;
        wl16(io, par.block_align as u16)?;
        wl16(io, par.bits_per_coded_sample as u16)?;
        wl32(io, APM_FILE_EXTRADATA_SIZE as u32)?;

        let mut buf = [0u8; APM_FILE_EXTRADATA_SIZE as usize];
        buf[0..4].copy_from_slice(&APM_TAG_VS12.to_le_bytes());
        buf[12..16].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        buf[20..20 + APM_EXTRADATA_SIZE].copy_from_slice(&par.extradata);
        buf[76..80].copy_from_slice(&APM_TAG_DATA.to_le_bytes());
        write_all(io, &buf)
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // ff_raw_write_packet(): the payload verbatim.
        write_all(io, pkt.data())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Non-seekable AvioWrite: upstream patches the sizes here. Use
        // write_trailer_seekable / patch_header with a seekable sink.
        io.avio_flush()
    }
}

/// `avio_wl16` for the muxio module set.
fn wl16(io: &mut dyn AvioWrite, v: u16) -> Result<(), i32> {
    write_all(io, &v.to_le_bytes())
}

fn write_all(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
    let n = io.avio_write(data)?;
    if n == data.len() {
        Ok(())
    } else {
        Err(-5) // AVERROR(EIO): short write
    }
}
