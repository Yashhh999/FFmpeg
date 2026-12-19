//! PlayDate Video demuxer + muxer - port of `libavformat/pdvdec.c`
//! (`ff_pdv_demuxer`) and `libavformat/pdvenc.c` (`ff_pdv_muxer`),
//! FFmpeg release/9.1.
//!
//! Header (little-endian):
//!
//! ```text
//! [0..16)  "Playdate VID\0\0\0\0"
//! [16..18) number of frames
//! [18..20) zero
//! [20..24) frame rate as IEEE-754 binary32 bits
//! [24..26) width
//! [26..28) height
//! [28..)   nb_frames + 1 u32 table entries, (offset << 2) | flags
//! ```
//!
//! The demuxer turns the table into an index: entry `n` is frame `n` at
//! `payload_start + offset` with `size = offset[n+1] - offset[n]` and the key
//! flag from bit 0. Entries with zero flags, non-positive sizes or offsets
//! past EOF stop the index build. `read_packet` emits one indexed frame per
//! call with `pts = n` and `duration = 1`.
//!
//! The muxer reserves `max_frames + 1` table slots, writes frames back to
//! back and patches the table in the trailer (seek-back; the write-only AVIO
//! trait cannot seek, so [`PdvMuxer::write_trailer_seekable`] carries the
//! upstream trailer logic).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_cmp_q, av_d2q, av_q2intfloat,
    av_reduce, pkt_flag,
};

use crate::muxio::{AvioWriteSeek, fill_zero, wl32};

/// `PDV_MAGIC` (the probe compares `sizeof(PDV_MAGIC) - 1` = 15 bytes).
pub const PDV_MAGIC: &[u8; 16] = b"Playdate VID\0\0\0\0";
/// `PDV_MAX_FRAMES`.
pub const PDV_MAX_FRAMES: i32 = u16::MAX as i32;
/// `PDV_MAX_OFFSET`.
pub const PDV_MAX_OFFSET: u32 = (1 << 30) - 1;
/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;
/// `AV_TIME_BASE_Q` default time base of `avformat_new_stream`.
const DEFAULT_TIME_BASE: AVRational = AVRational { num: 1, den: 90000 };

/// `AVIndexEntry` subset used by the PDV demuxer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdvIndexEntry {
    pub pos: i64,
    pub timestamp: i64,
    pub size: i32,
    pub flags: i32,
}

/// `AVINDEX_KEYFRAME`.
pub const AVINDEX_KEYFRAME: i32 = 0x0001;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = u32::from(avio_r8(io));
    let hi = u32::from(avio_r8(io));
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

/// `avpriv_set_pts_info(st, 64, num, den)`: reduce bounded by `INT_MAX`; an
/// invalid result leaves the stream time base unchanged.
fn set_pts_info(current: AVRational, num: u32, den: u32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        current
    }
}

/// `av_inv_q`.
fn av_inv_q(q: AVRational) -> AVRational {
    AVRational::new(q.den, q.num)
}

/// `pdv_probe`: `strncmp(buf, PDV_MAGIC, sizeof(PDV_MAGIC) - 1) == 0`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let magic = &PDV_MAGIC[..PDV_MAGIC.len() - 1];
    let n = magic.len().min(data.len());
    if data[..n] == magic[..n] && n == magic.len() {
        AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// PlayDate Video demuxer (`ff_pdv_demuxer`).
#[derive(Debug, Default)]
pub struct PdvDemuxer {
    current_frame: i32,
    frame_flags: Vec<u8>,
    frame_offsets: Vec<u32>,
    index: Vec<PdvIndexEntry>,
}

impl PdvDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Port of `av_index_search_timestamp(st, ts, flags)` for the entries
    /// this demuxer builds. `backward` mirrors `AVSEEK_FLAG_BACKWARD`; only
    /// keyframe entries are returned, like upstream.
    fn index_search(&self, ts: i64, backward: bool) -> Option<usize> {
        let entries = &self.index;
        let (mut a, mut b): (i64, i64) = (-1, entries.len() as i64);
        if b > 0 && entries[b as usize - 1].timestamp < ts {
            a = b - 1;
        }
        while b - a > 1 {
            let m = (a + b) >> 1;
            let timestamp = entries[m as usize].timestamp;
            if timestamp >= ts {
                b = m;
            }
            if timestamp <= ts {
                a = m;
            }
        }
        let mut m = if backward { a } else { b };
        while m >= 0 && (m as usize) < entries.len() && entries[m as usize].flags & AVINDEX_KEYFRAME == 0
        {
            m += if backward { -1 } else { 1 };
        }
        if m == entries.len() as i64 || m < 0 {
            None
        } else {
            Some(m as usize)
        }
    }
}

impl InputFormat for PdvDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "pdv"
    }

    fn long_name(&self) -> &'static str {
        "PlayDate Video"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 16);

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_PDV;
        st.start_time = 0;
        st.time_base = DEFAULT_TIME_BASE;
        st.duration = i64::from(avio_rl16(io));
        st.nb_frames = st.duration;
        avio_skip(io, 2);
        let fps = avio_rl32(io);
        let avg = av_d2q(f64::from(f32::from_bits(fps)), i32::MAX);
        st.avg_frame_rate = avg;
        st.codecpar.width = avio_rl16(io) as i32;
        st.codecpar.height = avio_rl16(io) as i32;

        st.time_base = set_pts_info(st.time_base, avg.den as u32, avg.num as u32);

        self.current_frame = 0;
        let count = (st.nb_frames + 1) as usize;
        self.frame_flags = vec![0; count];
        self.frame_offsets = vec![0; count];
        for n in 0..count {
            let entry = avio_rl32(io);
            self.frame_flags[n] = (entry & 3) as u8;
            self.frame_offsets[n] = entry >> 2;
        }

        let start = io.avio_tell();
        let file_size = io.avio_size();
        self.index.clear();
        for n in 0..st.nb_frames as usize {
            let pos = start as u64 + u64::from(self.frame_offsets[n]);
            let size = self.frame_offsets[n + 1].wrapping_sub(self.frame_offsets[n]) as i32;
            let flags = if self.frame_flags[n] & 1 != 0 {
                AVINDEX_KEYFRAME
            } else {
                0
            };
            // C compares uint64_t pos + int32_t size against avio_size():
            // size > 0 here, and a negative (unknown) size converts to a
            // huge uint64 and never breaks the loop.
            if self.frame_flags[n] == 0
                || size <= 0
                || pos + size as u64 > file_size as u64
            {
                break;
            }
            self.index.push(PdvIndexEntry {
                pos: pos as i64,
                timestamp: n as i64,
                size,
                flags,
            });
        }

        ctx.format_name = "pdv".to_string();
        ctx.format_long_name = "PlayDate Video".to_string();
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
        if self.current_frame >= st.nb_frames as i32 {
            return Err(AVERROR_EOF);
        }
        if self.current_frame as usize >= self.index.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let entry = self.index[self.current_frame as usize];

        io.avio_seek(entry.pos, 0)?;
        if io.avio_eof()
            || entry.pos + i64::from(entry.size) > io.avio_size()
            || entry.size == 0
        {
            return Err(AVERROR_EOF);
        }

        let mut pkt = crate::pcm::av_get_packet(io, entry.size)?;
        if entry.flags & AVINDEX_KEYFRAME != 0 {
            pkt.flags |= pkt_flag::KEY;
        }
        pkt.stream_index = 0;
        pkt.pts = i64::from(self.current_frame);
        self.current_frame += 1;
        pkt.duration = 1;
        pkt.time_base = st.time_base;
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // pdv_read_seek() uses flags 0 (forward search for a keyframe).
        let Some(index) = self.index_search(ts, false) else {
            return Err(-1);
        };
        io.avio_seek(self.index[index].pos, 0)?;
        self.current_frame = index as i32;
        let _ = ctx;
        Ok(())
    }
}

/// PlayDate Video muxer (`ff_pdv_muxer`).
#[derive(Debug)]
pub struct PdvMuxer {
    entries: Vec<u32>,
    nb_frames: i32,
    max_frames: i32,
    fps_bits: u32,
    nb_frames_pos: i64,
    table_pos: i64,
    payload_start: i64,
}

impl Default for PdvMuxer {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            nb_frames: 0,
            max_frames: -1,
            fps_bits: 0,
            nb_frames_pos: -1,
            table_pos: -1,
            payload_start: -1,
        }
    }
}

impl PdvMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `-max_frames` (mandatory in upstream: [1, 65535]).
    #[must_use]
    pub fn with_max_frames(mut self, max_frames: i32) -> Self {
        self.max_frames = max_frames;
        self
    }

    /// `pdv_get_fps`.
    fn get_fps(st: &rustmpeg_format_core::context::AVStream) -> Result<u32, i32> {
        let mut rate = st.avg_frame_rate;
        if rate.num == 0 || rate.den == 0 {
            rate = av_inv_q(st.time_base);
        }
        if rate.num == 0 || rate.den == 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        if av_cmp_q(rate, AVRational::new(0, 1)) <= 0 {
            return Err(-22);
        }
        Ok(av_q2intfloat(rate))
    }

    /// `pdv_write_trailer` with a seekable sink (`AvioWriteSeek`).
    pub fn write_trailer_seekable<S: AvioWriteSeek>(&mut self, io: &mut S) -> Result<(), i32> {
        let mut payload_size = io.avio_tell();
        if payload_size < 0 {
            return Err(payload_size as i32);
        }
        let table_gap = 4u32 * (self.max_frames - self.nb_frames) as u32;
        payload_size -= self.payload_start;
        if payload_size < 0 || payload_size as u64 > u64::from(PDV_MAX_OFFSET - table_gap) {
            return Err(-22);
        }
        self.entries[self.nb_frames as usize] = (payload_size as u32) << 2;

        io.avio_seek(self.nb_frames_pos, 0)?;
        let n = self.nb_frames as u16;
        io.avio_write(&n.to_le_bytes())?;

        io.avio_seek(self.table_pos, 0)?;
        for i in 0..=self.nb_frames as usize {
            let frame_off = (self.entries[i] >> 2) + table_gap;
            if frame_off > PDV_MAX_OFFSET {
                return Err(-22);
            }
            wl32(io, (frame_off << 2) | (self.entries[i] & 3))?;
        }

        io.avio_seek(self.payload_start + payload_size, 0)?;
        Ok(())
    }
}

impl OutputFormat for PdvMuxer {
    fn name(&self) -> &'static str {
        "pdv"
    }

    fn long_name(&self) -> &'static str {
        "PlayDate Video"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        if st.codecpar.width > i32::from(u16::MAX) || st.codecpar.height > i32::from(u16::MAX) {
            return Err(-22);
        }
        self.fps_bits = Self::get_fps(st)?;
        if self.max_frames < 1 || self.max_frames > PDV_MAX_FRAMES {
            return Err(-22);
        }
        self.entries = vec![0; (self.max_frames + 1) as usize];
        self.nb_frames = 0;

        io.avio_write(PDV_MAGIC)?;
        self.nb_frames_pos = io.avio_tell();
        if self.nb_frames_pos < 0 {
            return Err(self.nb_frames_pos as i32);
        }
        io.avio_write(&0u16.to_le_bytes())?;
        io.avio_write(&0u16.to_le_bytes())?;
        io.avio_write(&self.fps_bits.to_le_bytes())?;
        io.avio_write(&(st.codecpar.width as u16).to_le_bytes())?;
        io.avio_write(&(st.codecpar.height as u16).to_le_bytes())?;

        self.table_pos = io.avio_tell();
        if self.table_pos < 0 {
            return Err(self.table_pos as i32);
        }
        fill_zero(io, 4 * (self.max_frames as usize + 1))?;
        self.payload_start = io.avio_tell();
        if self.payload_start < 0 {
            return Err(self.payload_start as i32);
        }
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let offset = io.avio_tell();
        if offset < 0 {
            return Err(offset as i32);
        }
        let offset = offset - self.payload_start;
        if offset < 0 {
            return Err(-22);
        }
        let max_table_gap = 4u32 * self.max_frames as u32;
        if pkt.size() == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.nb_frames >= self.max_frames {
            return Err(-22);
        }
        let offset = offset as u64;
        let size = pkt.size() as u64;
        if offset > u64::from(PDV_MAX_OFFSET - max_table_gap)
            || size > u64::from(PDV_MAX_OFFSET - max_table_gap) - offset
        {
            return Err(-22);
        }
        self.entries[self.nb_frames as usize] =
            ((offset as u32) << 2) | if pkt.flags & pkt_flag::KEY != 0 { 1 } else { 2 };
        let n = io.avio_write(pkt.data())?;
        if n != pkt.size() {
            return Err(-5);
        }
        self.nb_frames += 1;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // The trailer patches the header/table; a write-only sink cannot seek.
        // Use write_trailer_seekable with a seekable sink.
        io.avio_flush()
    }
}
