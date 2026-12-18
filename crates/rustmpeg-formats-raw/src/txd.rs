//! Renderware TeXture Dictionary (.txd) demuxer - port of
//! `libavformat/txd.c` (`ff_txd_demuxer`, FFmpeg release/9.1).
//!
//! A TXD file is a chain of chunks, each `[u32 id][u32 size][u32 marker]`
//! followed by `size` payload bytes. The probe accepts a `TXD_FILE` (0x16)
//! chunk whose marker is 0x1803_ffff or 0x1003_ffff.
//!
//! The demuxer reports one video stream (`AV_CODEC_ID_TXD`, time base 1/5,
//! `avg_frame_rate = 5/1`). Chunk ids 0x16 (file) and 0x15 (texture) are
//! containers that are skipped, id 0x03 (extra) is skipped, and id 0x01
//! (info / texture data) is skipped when its size is at most 100 - larger
//! ones become packets. Any other id is invalid data.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::pcm::av_get_packet;

const TXD_FILE: u32 = 0x16;
const TXD_INFO: u32 = 0x01;
const TXD_EXTRA: u32 = 0x03;
const TXD_TEXTURE: u32 = 0x15;
const TXD_MARKER: u32 = 0x1803_ffff;
const TXD_MARKER2: u32 = 0x1003_ffff;

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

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
///
/// C's `avio_seek(SEEK_CUR)` cannot move past EOF: the buffered seek fills to
/// EOF, sets `eof_reached` and fails. The local `AvioRead` seek is unbounded,
/// so when the target is past the end the read-and-discard path is used
/// instead, which reproduces the C outcome (position at EOF + sticky flag).
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    let size = io.avio_size();
    let seek_ok = offset <= 0 || size < 0 || io.avio_tell().saturating_add(offset) <= size;
    if seek_ok && io.avio_seek(offset, 1).is_ok() {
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

/// `AVIOContext` wrapper reproducing C's `eof_reached` semantics (see
/// `crate::bfi`): `avio_feof` stays false until a read actually returns EOF,
/// so a chunk header ending exactly at EOF is still processed. The flag is
/// sticky across calls and cleared by a successful seek.
struct EofTracked<'a> {
    io: &'a mut dyn AvioRead,
    eof: &'a mut bool,
}

impl AvioRead for EofTracked<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read(buf);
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
        // `avio_feof()`: C's sticky eof_reached flag.
        *self.eof
    }
}

/// `txd_probe`. The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| {
        u32::from(b(off))
            | (u32::from(b(off + 1)) << 8)
            | (u32::from(b(off + 2)) << 16)
            | (u32::from(b(off + 3)) << 24)
    };
    if rl32(0) == TXD_FILE && (rl32(8) == TXD_MARKER || rl32(8) == TXD_MARKER2) {
        return AVPROBE_SCORE_MAX;
    }
    0
}

/// TXD demuxer (`ff_txd_demuxer`).
#[derive(Debug, Default)]
pub struct TxdDemuxer {
    started: bool,
    /// `AVIOContext.eof_reached` (sticky until a successful seek).
    eof: bool,
}

impl TxdDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for TxdDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "txd"
    }

    fn long_name(&self) -> &'static str {
        "Renderware TeXture Dictionary"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_TXD;
        // avformat_new_stream installs 1/90000 for inputs, then set_pts_info.
        st.time_base = AVRational::new(1, 5);
        st.avg_frame_rate = AVRational::new(st.time_base.den, st.time_base.num);
        ctx.format_name = "txd".to_string();
        ctx.format_long_name = "Renderware TeXture Dictionary".to_string();
        self.started = true;
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if !self.started {
            return Err(-22);
        }
        let mut tracked = EofTracked {
            io,
            eof: &mut self.eof,
        };
        loop {
            let id = avio_rl32(&mut tracked);
            let chunk_size = avio_rl32(&mut tracked);
            let marker = avio_rl32(&mut tracked);

            if tracked.avio_eof() {
                return Err(AVERROR_EOF);
            }
            if marker != TXD_MARKER && marker != TXD_MARKER2 {
                return Err(AVERROR_INVALIDDATA);
            }

            match id {
                TXD_INFO if chunk_size <= 100 => {
                    avio_skip(&mut tracked, i64::from(chunk_size));
                    continue;
                }
                TXD_EXTRA => {
                    avio_skip(&mut tracked, i64::from(chunk_size));
                    continue;
                }
                TXD_FILE | TXD_TEXTURE => continue,
                TXD_INFO => {} // > 100: falls out of the switch as data
                _ => return Err(AVERROR_INVALIDDATA),
            }

            let mut pkt = av_get_packet(&mut tracked, chunk_size as i32)?;
            pkt.stream_index = 0;
            pkt.time_base = ctx
                .streams
                .first()
                .map_or(AVRational::new(0, 1), |st| st.time_base);
            return Ok(pkt);
        }
    }
}
