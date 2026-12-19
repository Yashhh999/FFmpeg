//! Gremlin Digital Video demuxer - port of `libavformat/gdv.c`
//! (`ff_gdv_demuxer`), FFmpeg release/9.1.
//!
//! Header (little-endian): `u32 0x29111994`, `u16 size_id`, `u16 nb_frames`,
//! `u16 fps`, `u16 sound flags`; when sound is present a `u16 sample rate`,
//! otherwise two skipped bytes; then `u16 video depth`, four skipped bytes,
//! `u16 width`, `u16 height` and - when bit 0 of the video depth is set - a
//! 768-byte RGB palette.
//!
//! Packets alternate between the audio stream (index 1) and the video stream
//! (index 0): each video chunk is `u16 0x1305`, `u16 size`, then `size + 4`
//! payload bytes. The first video packet carries the palette as
//! `AV_PKT_DATA_PALETTE` side data and the KEY flag.
//!
//! Traps ported literally: a zero width/height falls back to the fixed-size
//! table, whose lookup loop stops one entry early (an unknown id maps to the
//! last entry, 320x240); `read_packet` returns 0 for the video path even when
//! `av_get_packet` short-reads.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    av_reduce, pkt_flag, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational,
};

/// `AV_PKT_DATA_PALETTE` (libavcodec/packet.h enum value).
pub const AV_PKT_DATA_PALETTE: i32 = 0;
/// `AVPALETTE_SIZE` (libavcodec/packet.h): 256 entries of 4 bytes.
pub const AVPALETTE_SIZE: usize = 1024;

const GDV_TAG: u32 = 0x2911_1994;

/// `FixedSize[]`: id -> resolution.
const FIXED_SIZE: [(u16, u16, u16); 18] = [
    (0, 320, 200),
    (1, 640, 200),
    (2, 320, 167),
    (3, 320, 180),
    (4, 320, 400),
    (5, 320, 170),
    (6, 160, 85),
    (7, 160, 83),
    (8, 160, 90),
    (9, 280, 128),
    (10, 320, 240),
    (11, 320, 201),
    (16, 640, 400),
    (17, 640, 200),
    (18, 640, 180),
    (19, 640, 167),
    (20, 640, 170),
    (21, 320, 240),
];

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

/// `avpriv_set_pts_info(st, 64, num, den)`.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `AVIOContext` wrapper reproducing C's `eof_reached` semantics (same shape
/// as the DFA/BFI ports): `avio_feof` is false until a read actually returns
/// EOF, while `MemoryIo::avio_eof` reports `pos >= size` and would stop the
/// packet loop one iteration early at an exact end of file. The flag persists
/// across `read_packet` calls and a successful seek clears it.
struct EofTracked<'a> {
    io: &'a mut dyn AvioRead,
    eof: &'a mut bool,
}

impl AvioRead for EofTracked<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read(buf);
        // C's fill_buffer sets eof_reached on a short read as well.
        if matches!(ret, Ok(n) if n < buf.len()) {
            *self.eof = true;
        }
        ret
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read_line(buf);
        if matches!(ret, Ok(0)) {
            *self.eof = true;
        }
        ret
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let ret = self.io.avio_seek(offset, whence);
        if ret.is_ok() {
            *self.eof = false;
        }
        ret
    }

    fn avio_tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    fn avio_size(&self) -> i64 {
        self.io.avio_size()
    }

    fn avio_eof(&self) -> bool {
        // avio_feof(): C's sticky eof_reached flag.
        *self.eof
    }
}

/// Gremlin Digital Video demuxer (`ff_gdv_demuxer`).
#[derive(Debug)]
pub struct GdvDemuxer {
    is_first_video: bool,
    is_audio: bool,
    audio_size: i32,
    pal: [u32; 256],
    /// `AVIOContext.eof_reached` (sticky until a successful seek).
    eof: bool,
}

impl Default for GdvDemuxer {
    fn default() -> Self {
        Self {
            is_first_video: false,
            is_audio: false,
            audio_size: 0,
            pal: [0; 256],
            eof: false,
        }
    }
}

impl GdvDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for GdvDemuxer {
    /// `gdv_read_probe`: magic only, `AVPROBE_SCORE_MAX`.
    fn probe(&self, data: &[u8]) -> i32 {
        if data.len() < 4 {
            return 0;
        }
        let tag = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        if tag == GDV_TAG { 100 } else { 0 }
    }

    fn name(&self) -> &'static str {
        "gdv"
    }

    fn long_name(&self) -> &'static str {
        "Gremlin Digital Video"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut tracked = EofTracked {
            io,
            eof: &mut self.eof,
        };
        let io = &mut tracked;
        avio_skip(io, 4); // magic
        let size_id = avio_rl16(io);

        let vst = ctx.new_stream();
        vst.start_time = 0;
        let nb_frames = avio_rl16(io);
        vst.duration = i64::from(nb_frames);
        vst.nb_frames = i64::from(nb_frames);

        let fps = avio_rl16(io);
        if fps == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let snd_flags = avio_rl16(io);
        if snd_flags & 1 != 0 {
            let ast = ctx.new_stream();
            ast.start_time = 0;
            ast.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            ast.codecpar.codec_tag = 0;
            ast.codecpar.sample_rate = avio_rl16(io) as i32;
            ast.codecpar.ch_layout.nb_channels = 1 + i32::from(snd_flags & 2 != 0);
            if snd_flags & 8 != 0 {
                ast.codecpar.codec_id = AV_CODEC_ID_GREMLIN_DPCM;
            } else {
                ast.codecpar.codec_id = if snd_flags & 4 != 0 {
                    AV_CODEC_ID_PCM_S16LE
                } else {
                    AV_CODEC_ID_PCM_U8
                };
            }
            ast.time_base = set_pts_info(1, ast.codecpar.sample_rate);
            // All int arithmetic, exactly like the C expression.
            self.audio_size = (ast.codecpar.sample_rate / fps as i32)
                * ast.codecpar.ch_layout.nb_channels
                * (1 + i32::from(snd_flags & 4 != 0))
                / (1 + i32::from(snd_flags & 8 != 0));
            self.is_audio = true;
        } else {
            avio_skip(io, 2);
        }

        let vid_depth = avio_rl16(io);
        avio_skip(io, 4);

        let vst = &mut ctx.streams[0];
        vst.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        vst.codecpar.codec_id = AV_CODEC_ID_GDV;
        vst.codecpar.codec_tag = 0;
        vst.codecpar.width = avio_rl16(io) as i32;
        vst.codecpar.height = avio_rl16(io) as i32;

        if vst.codecpar.width == 0 || vst.codecpar.height == 0 {
            // Literal upstream loop: stops one entry early, so an unknown id
            // resolves to the last table entry.
            let mut i = 0;
            while i < FIXED_SIZE.len() - 1 {
                if FIXED_SIZE[i].0 == size_id as u16 {
                    break;
                }
                i += 1;
            }
            vst.codecpar.width = i32::from(FIXED_SIZE[i].1);
            vst.codecpar.height = i32::from(FIXED_SIZE[i].2);
        }

        vst.time_base = set_pts_info(1, fps as i32);

        if vid_depth & 1 != 0 {
            for i in 0..256 {
                let r = avio_r8(io);
                let g = avio_r8(io);
                let b = avio_r8(io);
                self.pal[i] = (0xFFu32 << 24) | (r << 18) | (g << 10) | (b << 2);
            }
        }

        self.is_first_video = true;
        ctx.format_name = "gdv".to_string();
        ctx.format_long_name = "Gremlin Digital Video".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut tracked = EofTracked {
            io,
            eof: &mut self.eof,
        };
        let io = &mut tracked;
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }

        if self.audio_size != 0 && self.is_audio {
            let mut pkt = crate::pcm::av_get_packet(io, self.audio_size)?;
            pkt.stream_index = 1;
            pkt.time_base = ctx
                .streams
                .get(1)
                .map_or(AVRational::new(0, 1), |st| st.time_base);
            self.is_audio = false;
            Ok(pkt)
        } else {
            if avio_rl16(io) != 0x1305 {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = avio_rl16(io) as i32;
            let mut pkt = crate::pcm::av_get_packet(io, 4 + size)?;
            pkt.stream_index = 0;
            pkt.time_base = ctx
                .streams
                .first()
                .map_or(AVRational::new(0, 1), |st| st.time_base);
            self.is_audio = true;

            if self.is_first_video {
                let mut pal = Vec::with_capacity(AVPALETTE_SIZE);
                for c in self.pal {
                    // AV_PKT_DATA_PALETTE is a native-endian uint32 array.
                    pal.extend_from_slice(&c.to_ne_bytes());
                }
                pkt.side_data.push((AV_PKT_DATA_PALETTE, pal));
                pkt.flags |= pkt_flag::KEY;
                self.is_first_video = false;
            }
            Ok(pkt)
        }
    }
}
