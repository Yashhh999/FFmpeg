//! AST (Audio Stream) demuxer and muxer - port of `libavformat/astdec.c`
//! (`ff_ast_demuxer`), `libavformat/astenc.c` (`ff_ast_muxer`) and the
//! `ff_codec_ast_tags` table from `libavformat/ast.c`, FFmpeg release/9.1.
//!
//! File layout (all multi-byte header fields big endian):
//!
//! ```text
//! [0..4)   "STRM"
//! [4..8)   u32 file size minus 64 (written by the muxer trailer)
//! [8..10)  u16 codec tag   (0 = ADPCM_AFC, 1 = PCM_S16BE_PLANAR)
//! [10..12) u16 bit depth   (demuxer accepts 16 only)
//! [12..14) u16 channels
//! [14..16) u16 loop flag
//! [16..20) u32 sample rate
//! [20..24) u32 sample count (written by the muxer trailer)
//! [24..28) u32 loop start  (muxer option, samples)
//! [28..32) u32 loop end    (muxer option, samples)
//! [32..36) u32 size of first block (per channel)
//! [36..64) padding: u32 0, u32le 0x7f, u64 0, u64 0, u32 0
//! ```
//!
//! Chunks follow: `"BLCK"`, u32 big-endian size (per channel), 24 padding
//! bytes, then `size * channels` payload bytes.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{
    av_reduce, av_rescale_rnd_raw, mktag, AVPacket, AVRational, AvRounding, AVERROR_EOF,
    AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};

use crate::muxio::{fill_zero, wb16, wb32, wb64, wfourcc, wl32, AvioWriteSeek};
use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// `AV_CODEC_ID_NONE` entry of `ff_codec_ast_tags`.
struct AstTag {
    id: i32,
    tag: u32,
}

/// `ff_codec_ast_tags` (libavformat/ast.c).
const AST_TAGS: &[AstTag] = &[
    AstTag {
        id: AV_CODEC_ID_ADPCM_AFC,
        tag: 0,
    },
    AstTag {
        id: AV_CODEC_ID_PCM_S16BE_PLANAR,
        tag: 1,
    },
];

/// `ff_toupper4` (internal.h): uppercase the four bytes of a tag.
fn toupper4(x: u32) -> u32 {
    let up = |b: u32| -> u32 {
        let c = b & 0xFF;
        if (u8::try_from(c).unwrap_or(0)).is_ascii_lowercase() {
            c - 32
        } else {
            c
        }
    };
    up(x) | (up(x >> 8) << 8) | (up(x >> 16) << 16) | (up(x >> 24) << 24)
}

/// `ff_codec_get_id` (libavformat/utils.c).
#[must_use]
pub fn codec_get_id(tag: u32) -> i32 {
    for t in AST_TAGS {
        if tag == t.tag {
            return t.id;
        }
    }
    for t in AST_TAGS {
        if toupper4(tag) == toupper4(t.tag) {
            return t.id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_codec_get_tag` (libavformat/utils.c).
#[must_use]
pub fn codec_get_tag(codec_id: i32) -> u32 {
    AST_TAGS
        .iter()
        .find(|t| t.id == codec_id)
        .map_or(0, |t| t.tag)
}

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

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_rb16(io);
    (hi << 16) | lo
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

/// `avpriv_set_pts_info` (avformat.c): reduce `num/den`; on an invalid result
/// the previous time base is kept.
fn set_pts_info(current: AVRational, num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        current
    }
}

/// `ast_probe`: "STRM" magic, then header sanity.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| u32::from_le_bytes([b(off), b(off + 1), b(off + 2), b(off + 3)]);
    let rb16 = |off: usize| (u32::from(b(off)) << 8) | u32::from(b(off + 1));
    let rb32 = |off: usize| (rb16(off) << 16) | rb16(off + 2);

    if rl32(0) != mktag(b'S', b'T', b'R', b'M') as u32 {
        return 0;
    }
    if rb16(10) == 0 || rb16(12) == 0 || rb16(12) > 256 || rb32(16) == 0 || rb32(16) > 8 * 48000 {
        return AVPROBE_SCORE_MAX / 8; // 12
    }
    AVPROBE_SCORE_MAX / 3 * 2 // 66
}

/// AST demuxer (`ff_ast_demuxer`).
#[derive(Debug, Default)]
pub struct AstDemuxer;

impl AstDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for AstDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ast"
    }

    fn long_name(&self) -> &'static str {
        "AST (Audio Stream)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        // avformat_new_stream() default for inputs (MPEG-like).
        st.time_base = AVRational::new(1, 90000);
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;

        avio_skip(io, 8);
        st.codecpar.codec_id = codec_get_id(avio_rb16(io));

        let depth = avio_rb16(io);
        if depth != 16 {
            // avpriv_request_sample(s, "depth %d", depth)
            return Err(AVERROR_INVALIDDATA);
        }

        st.codecpar.ch_layout.nb_channels = avio_rb16(io) as i32;
        if st.codecpar.ch_layout.nb_channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if st.codecpar.ch_layout.nb_channels == 2 {
            st.codecpar.ch_layout = ChannelLayout::from_mask(0x3); // stereo
        } else if st.codecpar.ch_layout.nb_channels == 4 {
            st.codecpar.ch_layout = ChannelLayout::from_mask(0x107); // 4.0
        }

        avio_skip(io, 2);
        st.codecpar.sample_rate = avio_rb32(io) as i32;
        if st.codecpar.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.start_time = 0;
        st.duration = i64::from(avio_rb32(io));
        avio_skip(io, 40);

        let tb = set_pts_info(st.time_base, 1, i64::from(st.codecpar.sample_rate));
        st.time_base = tb;

        ctx.format_name = "ast".to_string();
        ctx.format_long_name = "AST (Audio Stream)".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }

        let pos = io.avio_tell();
        let chunk_type = avio_rl32(io);
        let mut size = avio_rb32(io);
        let channels = ctx
            .streams
            .first()
            .map_or(0, |st| st.codecpar.ch_layout.nb_channels);
        if channels == 0 || size > (i32::MAX / channels) as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        size = size.wrapping_mul(channels as u32);
        avio_skip(io, 24); // padding

        if chunk_type == mktag(b'B', b'L', b'C', b'K') as u32 {
            let mut pkt = av_get_packet(io, size as i32)?;
            pkt.stream_index = 0;
            pkt.pos = pos;
            Ok(pkt)
        } else {
            avio_skip(io, i64::from(size));
            Err(AVERROR_INVALIDDATA)
        }
    }
}

/// AST muxer (`ff_ast_muxer`).
#[derive(Debug)]
pub struct AstMuxer {
    /// `ASTMuxContext.size`: offset of the file-size field.
    size: i64,
    /// `ASTMuxContext.samples`: offset of the sample-count field.
    samples: i64,
    /// `loopstart` option in milliseconds, converted to samples in
    /// `write_header` (default -1 = unset).
    loopstart: i64,
    /// `loopend` option in milliseconds (default 0 = unset).
    loopend: i64,
    /// `ASTMuxContext.fbs`: size of the first block (per channel).
    fbs: i32,
    /// `s->streams[0]->nb_frames`: packets written so far.
    frames: i64,
}

impl Default for AstMuxer {
    fn default() -> Self {
        Self {
            size: 0,
            samples: 0,
            loopstart: -1,
            loopend: 0,
            fbs: 0,
            frames: 0,
        }
    }
}

impl AstMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the `loopstart` / `loopend` AVOptions (milliseconds).
    #[must_use]
    pub fn with_loop(mut self, loopstart_ms: i64, loopend_ms: i64) -> Self {
        self.loopstart = loopstart_ms;
        self.loopend = loopend_ms;
        self
    }

    /// `ast_write_trailer` for a seekable sink (`AVIO_SEEKABLE_NORMAL`).
    ///
    /// The plain [`OutputFormat::write_trailer`] cannot seek back on a
    /// write-only `AvioWrite`, so the header patch-up lives here, like the
    /// SoX muxer.
    pub fn write_trailer_seekable<S: AvioWriteSeek>(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut S,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        let par = &st.codecpar;
        let file_size = io.avio_tell();
        if par.block_align == 0 {
            // C divides by block_align (UB when 0); the port reports EINVAL.
            return Err(-22);
        }
        let samples = (file_size - 64 - 32 * self.frames) / i64::from(par.block_align);

        io.avio_seek(self.samples, 0)?;
        wb32(io, samples as u32)?;

        // Loopstart if provided.
        if self.loopstart > 0 {
            if self.loopstart >= samples {
                self.loopstart = -1;
                io.avio_seek(4, 1)?;
            } else {
                wb32(io, self.loopstart as u32)?;
            }
        } else {
            io.avio_seek(4, 1)?;
        }

        // Loopend if provided, otherwise the sample count again.
        if self.loopend != 0 && self.loopstart >= 0 {
            if self.loopend > samples {
                self.loopend = samples;
            }
            wb32(io, self.loopend as u32)?;
        } else {
            wb32(io, samples as u32)?;
        }

        // Size of the first block.
        wb32(io, self.fbs as u32)?;

        // File size minus header.
        io.avio_seek(self.size, 0)?;
        wb32(io, (file_size - 64) as u32)?;

        // Loop flag.
        if self.loopstart >= 0 {
            io.avio_seek(6, 1)?;
            wb16(io, 0xFFFF)?;
        }

        io.avio_seek(file_size, 0)?;
        Ok(())
    }
}

impl OutputFormat for AstMuxer {
    fn name(&self) -> &'static str {
        "ast"
    }

    fn long_name(&self) -> &'static str {
        "AST (Audio Stream)"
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

        if par.codec_id == AV_CODEC_ID_ADPCM_AFC {
            // "muxing ADPCM AFC is not implemented"
            return Err(AVERROR_PATCHWELCOME);
        }
        let codec_tag = codec_get_tag(par.codec_id);
        if codec_tag == 0 {
            // "unsupported codec"
            return Err(-22);
        }
        if self.loopend > 0 && self.loopstart >= self.loopend {
            // "loopend can't be less or equal to loopstart"
            return Err(-22);
        }

        // Convert milliseconds to samples.
        if self.loopstart > 0 {
            self.loopstart = av_rescale_rnd_raw(
                self.loopstart,
                i64::from(par.sample_rate),
                1000,
                AvRounding::Down.as_i32(),
            );
            if self.loopstart < 0 || self.loopstart > i64::from(u32::MAX) {
                return Err(-22);
            }
        }
        if self.loopend > 0 {
            self.loopend = av_rescale_rnd_raw(
                self.loopend,
                i64::from(par.sample_rate),
                1000,
                AvRounding::Down.as_i32(),
            );
            if self.loopend < 0 || self.loopend > i64::from(u32::MAX) {
                return Err(-22);
            }
        }

        wfourcc(io, b"STRM")?;

        self.size = io.avio_tell();
        wb32(io, 0)?; // file size minus header
        wb16(io, codec_tag)?;
        wb16(io, 16)?; // bit depth
        wb16(io, par.ch_layout.nb_channels as u32)?;
        wb16(io, 0)?; // loop flag
        wb32(io, par.sample_rate as u32)?;

        self.samples = io.avio_tell();
        wb32(io, 0)?; // number of samples
        wb32(io, 0)?; // loopstart
        wb32(io, 0)?; // loopend
        wb32(io, 0)?; // size of first block

        // Unknown.
        wb32(io, 0)?;
        wl32(io, 0x7F)?;
        wb64(io, 0)?;
        wb64(io, 0)?;
        wb32(io, 0)?;

        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        let channels = st.codecpar.ch_layout.nb_channels;
        if channels <= 0 {
            // C divides by nb_channels (UB when 0); the port reports EINVAL.
            return Err(-22);
        }
        let size = pkt.size() / channels as usize;
        if self.frames == 0 {
            self.fbs = size as i32;
        }

        wfourcc(io, b"BLCK")?;
        wb32(io, size as u32)?;
        fill_zero(io, 24)?;
        let n = io.avio_write(pkt.data())?;
        if n != pkt.size() {
            return Err(-5); // AVERROR(EIO)
        }
        self.frames += 1;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Non-seekable AvioWrite: upstream skips the header patch-up.
        // Use write_trailer_seekable for a seekable sink.
        Ok(())
    }
}
