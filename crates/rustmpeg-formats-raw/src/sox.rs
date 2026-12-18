//! SoX native format demuxer and muxer - port of `libavformat/soxdec.c`
//! (`ff_sox_demuxer`) and `libavformat/soxenc.c` (`ff_sox_muxer`), FFmpeg
//! release/9.1 (`libavformat/sox.h` common data).
//!
//! Header (32 bytes fixed + 8-byte aligned comment):
//!
//! ```text
//! u32 magic       '.SoX' (little endian) or 'XoS.' (big endian)
//! u32 header_size SOX_FIXED_HDR (28) + comment_size, excludes the magic
//! u64 sample count (written by the muxer trailer)
//! u64 sample rate as the bit pattern of an IEEE-754 double
//! u32 channels
//! u32 comment size (8-byte aligned)
//! [comment bytes, zero padded]      (demuxer: format metadata "comment")
//! [extra bytes up to header_size]   (skipped)
//! payload: 32-bit PCM, little endian for '.SoX', big endian for 'XoS.'
//! ```
//!
//! The demuxer always exposes PCM S32 (LE or BE) with 32 bits per coded
//! sample and packets from `ff_pcm_read_packet`. The muxer accepts only
//! `pcm_s32le` / `pcm_s32be` and patches the sample count in `write_trailer`
//! when the sink is seekable (`AvioWrite` itself is write-only here, so the
//! seek-back lives in [`SoxMuxer::write_trailer_seekable`] and
//! [`SoxMuxer::patch_header`]).
//!
//! `AVFormatContext` has no metadata dictionary in this workspace, so the
//! comment is carried on the demuxer (`comment`) and the muxer
//! (`with_comment`) instead of the upstream metadata dict.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag};

use crate::muxio::{AvioWriteSeek, fill_zero, wb32, wb64, wfourcc, wl32, wl64};
use crate::pcm::{PcmState, pcm_read_packet, pcm_read_seek};

/// `SOX_FIXED_HDR` (sox.h): size of the fixed header without the magic.
pub const SOX_FIXED_HDR: u32 = 4 + 8 + 8 + 4 + 4;

/// `SOX_TAG` = MKTAG('.', 'S', 'o', 'X').
pub const SOX_TAG: i32 = mktag(b'.', b'S', b'o', b'X');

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

/// `avio_rl64`.
fn avio_rl64(io: &mut dyn AvioRead) -> u64 {
    let lo = u64::from(avio_rl32(io));
    let hi = u64::from(avio_rl32(io));
    lo | (hi << 32)
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_rb16(io);
    (hi << 16) | lo
}

/// `avio_rb64`.
fn avio_rb64(io: &mut dyn AvioRead) -> u64 {
    let hi = u64::from(avio_rb32(io));
    let lo = u64::from(avio_rb32(io));
    (hi << 32) | lo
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

/// `av_int2double`.
#[must_use]
pub fn int2double(i: u64) -> f64 {
    f64::from_bits(i)
}

/// `av_double2int`.
#[must_use]
pub fn double2int(f: f64) -> u64 {
    f.to_bits()
}

/// `sox_probe`: either magic, a non-zero sample count word at 4 and a
/// non-zero sample rate word at 24.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let word = |off: usize, le: bool| -> u32 {
        let arr = [b(off), b(off + 1), b(off + 2), b(off + 3)];
        if le {
            u32::from_le_bytes(arr)
        } else {
            u32::from_be_bytes(arr)
        }
    };
    if word(0, true) != SOX_TAG as u32 && word(0, false) != SOX_TAG as u32 {
        return 0;
    }
    let native = |off: usize| u32::from_ne_bytes([b(off), b(off + 1), b(off + 2), b(off + 3)]);
    if native(4) == 0 {
        return 0;
    }
    if native(24) == 0 {
        return 0;
    }
    100
}

/// SoX demuxer (`ff_sox_demuxer`).
#[derive(Debug, Default)]
pub struct SoxDemuxer {
    state: PcmState,
    /// Format-level `comment` metadata (upstream `s->metadata`; this
    /// workspace's `AVFormatContext` has no metadata dict). C string bytes,
    /// i.e. truncated at the first NUL like `strlen`.
    pub comment: Option<Vec<u8>>,
}

impl SoxDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for SoxDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "sox"
    }

    fn long_name(&self) -> &'static str {
        "SoX (Sound eXchange) native"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // Upstream creates the stream before parsing anything.
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;

        let header_size: u32;
        let comment_size: u32;
        let sample_rate: f64;
        let channels: i32;
        if avio_rl32(io) == SOX_TAG as u32 {
            st.codecpar.codec_id = AV_CODEC_ID_PCM_S32LE;
            header_size = avio_rl32(io);
            avio_skip(io, 8); // sample count
            sample_rate = int2double(avio_rl64(io));
            channels = avio_rl32(io) as i32;
            comment_size = avio_rl32(io);
        } else {
            st.codecpar.codec_id = AV_CODEC_ID_PCM_S32BE;
            header_size = avio_rb32(io);
            avio_skip(io, 8); // sample count
            sample_rate = int2double(avio_rb64(io));
            channels = avio_rb32(io) as i32;
            comment_size = avio_rb32(io);
        }

        st.codecpar.ch_layout.nb_channels = channels;

        if comment_size > u32::MAX - SOX_FIXED_HDR - 4 {
            // "invalid comment size"
            return Err(AVERROR_INVALIDDATA);
        }
        if sample_rate <= 0.0 || sample_rate > f64::from(i32::MAX) || sample_rate.is_nan() {
            // "invalid sample rate"
            return Err(AVERROR_INVALIDDATA);
        }
        // Fractional part is only logged upstream:
        // sample_rate_frac = sample_rate - floor(sample_rate).

        if ((header_size.wrapping_add(4)) & 7) != 0
            || header_size < SOX_FIXED_HDR + comment_size
            || channels > 65535
            || channels <= 0
        {
            // "invalid header"
            return Err(AVERROR_INVALIDDATA);
        }

        self.comment = None;
        if comment_size != 0 && comment_size < u32::MAX {
            let mut comment = vec![0u8; comment_size as usize];
            ffio_read_size(io, &mut comment)?;
            // av_dict_set(&s->metadata, "comment", comment): the value is a
            // C string.
            let len = comment
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(comment.len());
            comment.truncate(len);
            self.comment = Some(comment);
        }

        avio_skip(io, i64::from(header_size - SOX_FIXED_HDR - comment_size));

        st.codecpar.sample_rate = sample_rate as i32;
        st.codecpar.bits_per_coded_sample = 32;
        st.codecpar.bit_rate = i64::from(st.codecpar.sample_rate)
            * i64::from(st.codecpar.bits_per_coded_sample)
            * i64::from(channels);
        st.codecpar.block_align = st.codecpar.bits_per_coded_sample * channels / 8;

        let (num, den, _exact) =
            av_reduce(1, i64::from(st.codecpar.sample_rate), i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }

        self.state.data_offset = io.avio_tell();
        self.state.pts = 0;

        ctx.format_name = "sox".to_string();
        ctx.format_long_name = "SoX (Sound eXchange) native".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        pcm_read_packet(ctx, io)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        pcm_read_seek(&mut self.state, ctx, io, ts, by_bytes)
    }
}

/// SoX muxer (`ff_sox_muxer`).
#[derive(Debug, Default)]
pub struct SoxMuxer {
    /// `SoXContext.header_size`.
    header_size: i64,
    /// Comment bytes (upstream reads the `comment` metadata entry).
    comment: Option<Vec<u8>>,
    /// Codec id chosen by `write_header` (drives the trailer endianness).
    codec_id: i32,
}

impl SoxMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the `comment` metadata entry used by `write_header`.
    #[must_use]
    pub fn with_comment(mut self, comment: &[u8]) -> Self {
        self.comment = Some(comment.to_vec());
        self
    }

    /// `sox_write_trailer`'s seek-back for a finished buffer: patch the
    /// 64-bit sample count at offset 8.
    pub fn patch_header(&self, buf: &mut [u8]) {
        if buf.len() < 16 {
            return;
        }
        let file_size = buf.len() as i64;
        let num_samples = (file_size - self.header_size - 4) >> 2;
        if self.codec_id == AV_CODEC_ID_PCM_S32LE {
            buf[8..16].copy_from_slice(&(num_samples as u64).to_le_bytes());
        } else {
            buf[8..16].copy_from_slice(&(num_samples as u64).to_be_bytes());
        }
    }

    /// `sox_write_trailer` with a seekable sink.
    pub fn write_trailer_seekable<S: AvioWriteSeek>(&mut self, io: &mut S) -> Result<(), i32> {
        let file_size = io.avio_tell();
        let num_samples = (file_size - self.header_size - 4) >> 2;
        io.avio_seek(8, 0)?;
        if self.codec_id == AV_CODEC_ID_PCM_S32LE {
            wl64(io, num_samples as u64)?;
        } else {
            wb64(io, num_samples as u64)?;
        }
        io.avio_seek(file_size, 0)?;
        Ok(())
    }
}

impl OutputFormat for SoxMuxer {
    fn name(&self) -> &'static str {
        "sox"
    }

    fn long_name(&self) -> &'static str {
        "SoX (Sound eXchange) native"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        let par = &st.codecpar;
        let comment = self.comment.clone().unwrap_or_default();
        // strlen(): stop at the first NUL.
        let comment_len = comment
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(comment.len());
        let comment_size = (comment_len + 7) & !7usize;

        self.header_size = i64::from(SOX_FIXED_HDR) + comment_size as i64;
        self.codec_id = par.codec_id;

        if par.codec_id == AV_CODEC_ID_PCM_S32LE {
            wfourcc(io, b".SoX")?;
            wl32(io, self.header_size as u32)?;
            wl64(io, 0)?; // number of samples
            wl64(io, double2int(f64::from(par.sample_rate)))?;
            wl32(io, par.ch_layout.nb_channels as u32)?;
            wl32(io, comment_size as u32)?;
        } else if par.codec_id == AV_CODEC_ID_PCM_S32BE {
            wfourcc(io, b"XoS.")?;
            wb32(io, self.header_size as u32)?;
            wb64(io, 0)?; // number of samples
            wb64(io, double2int(f64::from(par.sample_rate)))?;
            wb32(io, par.ch_layout.nb_channels as u32)?;
            wb32(io, comment_size as u32)?;
        } else {
            // "invalid codec; use pcm_s32le or pcm_s32be"
            return Err(-22); // AVERROR(EINVAL)
        }

        if comment_len != 0 {
            io.avio_write(&comment[..comment_len])?;
        }
        fill_zero(io, comment_size - comment_len)?;
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let n = io.avio_write(pkt.data())?;
        if n == pkt.data().len() {
            Ok(())
        } else {
            Err(-5)
        }
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Non-seekable AvioWrite: upstream skips the sample-count update.
        // Use write_trailer_seekable / patch_header with a seekable sink.
        Ok(())
    }
}
