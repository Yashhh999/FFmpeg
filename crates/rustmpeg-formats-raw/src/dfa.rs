//! Chronomaster DFA demuxer - port of `libavformat/dfa.c` (`ff_dfa_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! Header (little-endian, 128 bytes):
//!
//! ```text
//! [0..4)   "DFIA"
//! [4..6)   version (stored as 2-byte extradata; 0x100 implies SAR 2:1)
//! [6..8)   frame count (stream duration)
//! [8..10)  width
//! [10..12) height
//! [12..16) milliseconds per frame (0 -> 100, time base = mspf/1000)
//! [16..128) padding
//! ```
//!
//! Frames are chains of 12-byte chunks: `u32 tag, u32 size, u32 payload_size`
//! followed by `payload_size` bytes. A chunk tagged `EOFR` terminates the
//! frame (its payload is skipped, not included in the packet).
//!
//! There is no DFA muxer in `FFmpeg` 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{probe_score, AVFormatContext, InputFormat};
use rustmpeg_util::{
    av_reduce, mktag, pkt_flag, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational,
};

use crate::pcm::{av_get_packet, ffio_limit};

/// `MKTAG('D','F','I','A')`.
const DFA_TAG: u32 = mktag(b'D', b'F', b'I', b'A') as u32;
/// `MKTAG('E','O','F','R')`.
const EOFR_TAG: u32 = mktag(b'E', b'O', b'F', b'R') as u32;
/// `SANE_CHUNK_SIZE` (utils.c).
const SANE_CHUNK_SIZE: i32 = 50_000_000;

/// `avpriv_set_pts_info(st, wrap, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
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

/// `AVIOContext` wrapper reproducing C's `eof_reached` semantics: `avio_feof`
/// is false until a read actually returns EOF (the local `MemoryIo::avio_eof`
/// instead reports `pos >= size`, which would stop dfa's packet loop one
/// iteration early at an exact end of file). The flag persists across
/// `read_packet` calls like the `AVIOContext` field, and a successful seek
/// clears it, like `avio_seek`.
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
        // `avio_feof()`: C's sticky eof_reached flag.
        *self.eof
    }
}

/// `append_packet_chunked()` (utils.c) on a byte buffer: grow-and-read in
/// sane chunks, mark `CORRUPT` on a short read, return the number of bytes
/// appended or the last read error.
fn append_packet_chunked(
    io: &mut dyn AvioRead,
    data: &mut Vec<u8>,
    flags: &mut i32,
    size: i32,
) -> Result<i32, i32> {
    let orig_size = data.len();
    let mut remaining = size;
    let mut ret: i32;
    loop {
        let mut read_size = remaining;
        if read_size > SANE_CHUNK_SIZE / 10 {
            read_size = ffio_limit(io, read_size);
            read_size = read_size.min(SANE_CHUNK_SIZE);
        }
        let prev_size = data.len();
        if read_size < 0 {
            ret = -22; // av_grow_packet(): AVERROR(EINVAL)
            break;
        }
        if data.try_reserve_exact(read_size as usize).is_err() {
            ret = -12; // AVERROR(ENOMEM)
            break;
        }
        data.resize(prev_size + read_size as usize, 0);
        ret = match io.avio_read(&mut data[prev_size..]) {
            Ok(0) if read_size > 0 => AVERROR_EOF,
            Ok(n) => n as i32,
            Err(e) => e,
        };
        if ret != read_size {
            data.truncate(prev_size + ret.max(0) as usize);
            break;
        }
        remaining -= read_size;
        if remaining <= 0 {
            break;
        }
    }
    if remaining > 0 {
        *flags |= pkt_flag::CORRUPT;
    }
    if data.is_empty() {
        // av_packet_unref(): the empty packet is reset, flags included.
        *flags = 0;
    }
    if data.len() > orig_size {
        Ok((data.len() - orig_size) as i32)
    } else if ret < 0 {
        Err(ret)
    } else {
        Ok(ret)
    }
}

/// `av_append_packet()`: an empty packet starts with `av_get_packet`.
fn append_packet(
    io: &mut dyn AvioRead,
    data: &mut Vec<u8>,
    flags: &mut i32,
    size: i32,
) -> Result<i32, i32> {
    if size == 0 {
        return Ok(0);
    }
    append_packet_chunked(io, data, flags, size)
}

/// `dfa_probe`: "DFIA" magic; full score only when the mspf field at offset
/// 16 is 0x80.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| {
        u32::from(b(off))
            | (u32::from(b(off + 1)) << 8)
            | (u32::from(b(off + 2)) << 16)
            | (u32::from(b(off + 3)) << 24)
    };
    if data.len() < 4 || rl32(0) != DFA_TAG {
        return 0;
    }
    if rl32(16) != 0x80 {
        return probe_score::MAX / 4;
    }
    probe_score::MAX
}

/// Chronomaster DFA demuxer.
#[derive(Debug, Default)]
pub struct DfaDemuxer {
    /// `AVIOContext.eof_reached` (sticky until a successful seek).
    eof: bool,
}

impl DfaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for DfaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "dfa"
    }

    fn long_name(&self) -> &'static str {
        "Chronomaster DFA"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        if avio_rl32(io) != DFA_TAG {
            return Err(AVERROR_INVALIDDATA);
        }
        let version = avio_rl16(io);
        let frames = avio_rl16(io);

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_DFA;
        st.codecpar.width = avio_rl16(io) as i32;
        st.codecpar.height = avio_rl16(io) as i32;
        let mut mspf = avio_rl32(io);
        if mspf == 0 {
            mspf = 100;
        }
        st.time_base = set_pts_info(i64::from(mspf), 1000);
        avio_skip(io, 128 - 16);
        st.duration = i64::from(frames);
        st.codecpar.extradata = (version as u16).to_le_bytes().to_vec();
        if version == 0x100 {
            st.sample_aspect_ratio = AVRational::new(2, 1);
        }

        ctx.format_name = "dfa".to_string();
        ctx.format_long_name = "Chronomaster DFA".to_string();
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
        if tracked.avio_eof() {
            return Err(AVERROR_EOF);
        }

        let Ok(first) = av_get_packet(&mut tracked, 12) else {
            // dfa.c compares the return value with 12: any error (including
            // EOF) becomes AVERROR_INVALIDDATA.
            return Err(AVERROR_INVALIDDATA);
        };
        if first.size() != 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let pos = first.pos;
        let mut flags = first.flags;
        let mut data = first.data().to_vec();

        let mut first_chunk = true;
        while !tracked.avio_eof() {
            if first_chunk {
                first_chunk = false;
            } else {
                append_packet(&mut tracked, &mut data, &mut flags, 12)?;
            }
            let n = data.len();
            let frame_size = u32::from_le_bytes([
                data[n - 8],
                data[n - 7],
                data[n - 6],
                data[n - 5],
            ]);
            if frame_size > i32::MAX as u32 - 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            let tag = u32::from_le_bytes([data[n - 12], data[n - 11], data[n - 10], data[n - 9]]);
            if tag == EOFR_TAG {
                if frame_size != 0 {
                    avio_skip(&mut tracked, i64::from(frame_size));
                }
                break;
            }
            append_packet(&mut tracked, &mut data, &mut flags, frame_size as i32)?;
        }

        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.flags = flags;
        pkt.stream_index = 0;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
