//! RCWT (Raw Captions With Time) demuxer + muxer - port of
//! `libavformat/rcwtdec.c` (`ff_rcwt_demuxer`) and `libavformat/rcwtenc.c`
//! (`ff_rcwt_muxer`), `FFmpeg` release/9.1, plus the used subset of
//! `libavformat/subtitles.c` (subtitle queue).
//!
//! RCWT is ccextractor's native container for 608/708 closed captions:
//!
//! ```text
//! header (11 bytes):  CC CC ED  FF 00 60  00 01  00 00 00
//!                     magic   writer/ver  fmt ver  reserved
//! cluster:            u64le pts (ms), u16le nb_blocks, nb_blocks * 3 bytes
//! ```
//!
//! The demuxer reads every cluster into the subtitle queue (one packet per
//! cluster, `pos` = cluster start, `pts` = cluster PTS); clusters with zero
//! blocks are skipped. `ff_subtitles_queue_finalize` sorts by PTS then
//! position and drops duplicates whose PTS/duration/stream index match and
//! whose payload compares equal with `strcmp` (i.e. only up to the first
//! NUL). The muxer regroups packets by PTS into clusters, filters blocks
//! (`cc_valid` or `cc_type == 3`) and splits at 65535 blocks.
//!
//! Unlike the C code path, the queue packet handed to `av_get_packet` is a
//! fresh packet here: `av_init_packet` clears flags/PTS/DTS before the read,
//! so the KEY flag set by `ff_subtitles_queue_insert` is gone afterwards (the
//! KEY shown by ffprobe is added by demux.c for intra-only codecs).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{av_reduce, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, AV_NOPTS_VALUE};

use crate::pcm::av_get_packet;

/// `RCWT_HEADER_SIZE`.
pub const RCWT_HEADER_SIZE: usize = 11;
/// `RCWT_CLUSTER_MAX_BLOCKS`.
pub const RCWT_CLUSTER_MAX_BLOCKS: usize = 65535;
/// `RCWT_BLOCK_SIZE`.
pub const RCWT_BLOCK_SIZE: usize = 3;

/// `AVSEEK_FLAG_BYTE`.
const AVSEEK_FLAG_BYTE: i32 = 2;
/// `AVSEEK_FLAG_FRAME`.
const AVSEEK_FLAG_FRAME: i32 = 8;
/// `AVERROR(ENOSYS)` / `AVERROR(ERANGE)` with POSIX errno values.
const AVERROR_ENOSYS: i32 = -38;
const AVERROR_ERANGE: i32 = -34;

// ---------------------------------------------------------------------------
// AVIO helpers
// ---------------------------------------------------------------------------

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

/// `avio_rl64`.
fn avio_rl64(io: &mut dyn AvioRead) -> u64 {
    let lo = u64::from(avio_rl16(io)) | (u64::from(avio_rl16(io)) << 16);
    let hi = u64::from(avio_rl16(io)) | (u64::from(avio_rl16(io)) << 16);
    lo | (hi << 32)
}

/// `ffio_read_size` (aviobuf.c): exactly `buf.len()` bytes or an error; EOF
/// and short reads become `AVERROR_INVALIDDATA`.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) | Err(AVERROR_EOF) => return Err(AVERROR_INVALIDDATA),
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `avio_w8`.
fn avio_w8(io: &mut dyn AvioWrite, b: u8) -> Result<(), i32> {
    io.avio_write(&[b]).map(|_| ())
}

/// `avio_wb16`.
fn avio_wb16(io: &mut dyn AvioWrite, v: u16) -> Result<(), i32> {
    io.avio_write(&v.to_be_bytes()).map(|_| ())
}

/// `avio_wl16`.
fn avio_wl16(io: &mut dyn AvioWrite, v: u16) -> Result<(), i32> {
    io.avio_write(&v.to_le_bytes()).map(|_| ())
}

/// `avio_wl64`.
fn avio_wl64(io: &mut dyn AvioWrite, v: u64) -> Result<(), i32> {
    io.avio_write(&v.to_le_bytes()).map(|_| ())
}

// ---------------------------------------------------------------------------
// Subtitle queue (libavformat/subtitles.c)
// ---------------------------------------------------------------------------

/// `FFDemuxSubtitlesQueue` fields used by RCWT.
#[allow(clippy::struct_field_names)] // upstream field names
#[derive(Debug, Default)]
struct SubQueue {
    subs: Vec<AVPacket>,
    current: usize,
    /// `SUB_SORT_TS_POS = 0`, `SUB_SORT_POS_TS = 1`.
    sort_pos_ts: bool,
    keep_duplicates: bool,
}

/// Length of the C string in `data` (up to the first NUL, else all bytes).
fn c_str(data: &[u8]) -> &[u8] {
    match data.iter().position(|&b| b == 0) {
        Some(i) => &data[..i],
        None => data,
    }
}

impl SubQueue {
    /// `ff_subtitles_queue_insert`; returns the index of the stored event.
    ///
    /// `None` mirrors the C allocation-failure path (the Vec itself aborts on
    /// OOM, so it is unobservable here).
    #[allow(clippy::unnecessary_wraps)]
    fn insert(&mut self, event: Option<&[u8]>, merge: bool) -> Option<usize> {
        if merge && !self.subs.is_empty() {
            // merge with previous event: av_grow_packet + memcpy
            let last = self.subs.last_mut().unwrap();
            if let Some(ev) = event {
                let mut data = last.data().to_vec();
                data.extend_from_slice(ev);
                let pts = last.pts;
                let dts = last.dts;
                let duration = last.duration;
                let stream_index = last.stream_index;
                let flags = last.flags;
                let pos = last.pos;
                *last = AVPacket::new(&data);
                last.pts = pts;
                last.dts = dts;
                last.duration = duration;
                last.stream_index = stream_index;
                last.flags = flags;
                last.pos = pos;
            }
            Some(self.subs.len() - 1)
        } else {
            let mut sub = AVPacket::new(event.unwrap_or(&[]));
            sub.flags |= rustmpeg_util::pkt_flag::KEY;
            sub.pts = 0;
            sub.dts = 0;
            self.subs.push(sub);
            Some(self.subs.len() - 1)
        }
    }

    /// `ff_subtitles_queue_finalize`.
    fn finalize(&mut self) {
        if self.subs.is_empty() {
            return;
        }
        if self.sort_pos_ts {
            self.subs
                .sort_by(|a, b| a.pos.cmp(&b.pos).then(a.pts.cmp(&b.pts)));
        } else {
            self.subs
                .sort_by(|a, b| a.pts.cmp(&b.pts).then(a.pos.cmp(&b.pos)));
        }
        for i in 0..self.subs.len() {
            if self.subs[i].duration < 0 && i < self.subs.len() - 1 {
                // next->pts - (uint64_t)cur->pts <= INT64_MAX
                let diff = (self.subs[i + 1].pts as u64).wrapping_sub(self.subs[i].pts as u64);
                if diff <= i64::MAX as u64 {
                    self.subs[i].duration = diff as i64;
                }
            }
        }
        if !self.keep_duplicates {
            self.drop_dups();
        }
    }

    /// `drop_dups`: payload comparison is `strcmp` (stops at the first NUL).
    fn drop_dups(&mut self) {
        let mut drop = 0usize;
        for i in 1..self.subs.len() {
            let last_id = i - 1 - drop;
            let dup = self.subs[i].pts == self.subs[last_id].pts
                && self.subs[i].duration == self.subs[last_id].duration
                && self.subs[i].stream_index == self.subs[last_id].stream_index
                && c_str(self.subs[i].data()) == c_str(self.subs[last_id].data());
            if dup {
                drop += 1;
            } else if drop > 0 {
                self.subs[last_id + 1] = self.subs[i].clone();
            }
        }
        if drop > 0 {
            let len = self.subs.len();
            self.subs.truncate(len - drop);
        }
    }

    /// `ff_subtitles_queue_read_packet`.
    fn read_packet(&mut self) -> Result<AVPacket, i32> {
        if self.current == self.subs.len() {
            return Err(AVERROR_EOF);
        }
        let mut pkt = self.subs[self.current].clone();
        pkt.dts = pkt.pts;
        self.current += 1;
        Ok(pkt)
    }

    /// `search_sub_ts`.
    fn search_sub_ts(&self, ts: i64) -> Option<usize> {
        if self.subs.is_empty() {
            return None;
        }
        let mut s1 = 0usize;
        let mut s2 = self.subs.len() - 1;
        loop {
            if s1 == s2 {
                return Some(s1);
            }
            if s1 == s2 - 1 {
                return Some(if self.subs[s1].pts <= self.subs[s2].pts {
                    s1
                } else {
                    s2
                });
            }
            let mid = (s1 + s2) / 2; // C may overflow here; keep the literal form
            if self.subs[mid].pts <= ts {
                s1 = mid;
            } else {
                s2 = mid;
            }
        }
    }

    /// `ff_subtitles_queue_seek`.
    fn seek(
        &mut self,
        stream_index: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        if flags & AVSEEK_FLAG_BYTE != 0 {
            return Err(AVERROR_ENOSYS);
        }
        if flags & AVSEEK_FLAG_FRAME != 0 {
            if ts < 0 || ts >= self.subs.len() as i64 {
                return Err(AVERROR_ERANGE);
            }
            self.current = ts as usize;
            return Ok(());
        }
        let Some(mut idx) = self.search_sub_ts(ts) else {
            return Err(AVERROR_ERANGE);
        };
        let mut i = idx;
        while i < self.subs.len() && self.subs[i].pts < min_ts {
            if stream_index == -1 || self.subs[i].stream_index == stream_index {
                idx = i;
            }
            i += 1;
        }
        let mut i = idx;
        while i > 0 && self.subs[i].pts > max_ts {
            if stream_index == -1 || self.subs[i].stream_index == stream_index {
                idx = i;
            }
            i -= 1;
        }
        let ts_selected = self.subs[idx].pts;
        if ts_selected < min_ts || ts_selected > max_ts {
            return Err(AVERROR_ERANGE);
        }
        let mut i = idx as i64 - 1;
        while i >= 0 {
            let j = i as usize;
            let pts = self.subs[j].pts;
            if self.subs[j].duration <= 0
                || (stream_index != -1 && self.subs[j].stream_index != stream_index)
            {
                i -= 1;
                continue;
            }
            if pts >= min_ts && pts > ts_selected - self.subs[j].duration {
                idx = j;
            } else {
                break;
            }
            i -= 1;
        }
        if stream_index == -1 {
            while idx > 0 && self.subs[idx - 1].pts == self.subs[idx].pts {
                idx -= 1;
            }
        }
        self.current = idx;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Demuxer
// ---------------------------------------------------------------------------

/// `rcwt_probe`: magic + format version, requiring more than the header.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| u32::from(data.get(i).copied().unwrap_or(0));
    if data.len() > RCWT_HEADER_SIZE
        && b(0) == 0xCC
        && b(1) == 0xCC
        && b(2) == 0xED
        && b(6) == 0x00
        && b(7) == 0x01
    {
        50 // AVPROBE_SCORE_EXTENSION
    } else {
        0
    }
}

/// RCWT demuxer (`ff_rcwt_demuxer`).
#[derive(Debug, Default)]
pub struct RcwtDemuxer {
    queue: SubQueue,
}

impl RcwtDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of queued subtitle events after `read_header`.
    #[must_use]
    pub fn queued(&self) -> usize {
        self.queue.subs.len()
    }
}

impl InputFormat for RcwtDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "rcwt"
    }

    fn long_name(&self) -> &'static str {
        "RCWT (Raw Captions With Time)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut header = [0u8; RCWT_HEADER_SIZE];
        ffio_read_size(io, &mut header)?;
        let version = u16::from_be_bytes([header[6], header[7]]);
        if version != 0x0001 {
            return Err(AVERROR_INVALIDDATA);
        }

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        st.codecpar.codec_id = AV_CODEC_ID_EIA_608;
        // avpriv_set_pts_info(st, 64, 1, 1000)
        let (tb_num, tb_den, _exact) = av_reduce(1, 1000, i64::from(i32::MAX));
        if tb_num > 0 && tb_den > 0 {
            st.time_base = AVRational::new(tb_num, tb_den);
        }

        // demux
        while !io.avio_eof() {
            let cluster_pos = io.avio_tell();
            let cluster_pts = avio_rl64(io) as i64;
            let cluster_nb_blocks = avio_rl16(io);

            if cluster_nb_blocks == 0 {
                continue;
            }

            let idx = self
                .queue
                .insert(None, false)
                .ok_or(-12)?; // AVERROR(ENOMEM)

            // av_get_packet(): av_init_packet() clears the KEY flag and the
            // PTS/DTS set by insert; only pos is restored afterwards.
            let mut sub = av_get_packet(io, (cluster_nb_blocks * 3) as i32)?;
            sub.pos = cluster_pos;
            sub.pts = cluster_pts;
            self.queue.subs[idx] = sub;
        }

        self.queue.finalize();

        ctx.format_name = "rcwt".to_string();
        ctx.format_long_name = "RCWT (Raw Captions With Time)".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        self.queue.read_packet()
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        let flags = if by_bytes { AVSEEK_FLAG_BYTE } else { 0 };
        self.queue.seek(-1, i64::MIN, ts, i64::MAX, flags)
    }

    fn read_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // ff_subtitles_read_close -> ff_subtitles_queue_clean
        self.queue.subs.clear();
        self.queue.current = 0;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Muxer
// ---------------------------------------------------------------------------

/// RCWT muxer (`ff_rcwt_muxer`).
#[derive(Debug)]
pub struct RcwtMuxer {
    /// `RCWTContext.cluster_pos` (bytes buffered).
    cluster_pos: usize,
    /// `RCWTContext.cluster_pts`.
    cluster_pts: i64,
    /// `RCWTContext.cluster_buf[RCWT_CLUSTER_MAX_BLOCKS * RCWT_BLOCK_SIZE]`.
    cluster_buf: Vec<u8>,
}

impl Default for RcwtMuxer {
    fn default() -> Self {
        Self {
            cluster_pos: 0,
            cluster_pts: AV_NOPTS_VALUE,
            cluster_buf: Vec::with_capacity(RCWT_CLUSTER_MAX_BLOCKS * RCWT_BLOCK_SIZE),
        }
    }
}

impl RcwtMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `rcwt_init_cluster`.
    fn init_cluster(&mut self) {
        self.cluster_pos = 0;
        self.cluster_pts = AV_NOPTS_VALUE;
        self.cluster_buf.clear();
    }

    /// `rcwt_flush_cluster`.
    fn flush_cluster(&mut self, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if self.cluster_pos > 0 {
            avio_wl64(io, self.cluster_pts as u64)?;
            avio_wl16(io, (self.cluster_pos / RCWT_BLOCK_SIZE) as u16)?;
            io.avio_write(&self.cluster_buf[..self.cluster_pos])?;
        }
        self.init_cluster();
        Ok(())
    }

    /// Bytes of the cluster currently buffered (observable state).
    #[must_use]
    pub fn cluster_pos(&self) -> usize {
        self.cluster_pos
    }
}

impl OutputFormat for RcwtMuxer {
    fn name(&self) -> &'static str {
        "rcwt"
    }

    fn long_name(&self) -> &'static str {
        "RCWT (Raw Captions With Time)"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first_mut() else {
            return Err(AVERROR_INVALIDDATA);
        };
        // avpriv_set_pts_info(avf->streams[0], 64, 1, 1000)
        let (tb_num, tb_den, _exact) = av_reduce(1, 1000, i64::from(i32::MAX));
        if tb_num > 0 && tb_den > 0 {
            st.time_base = AVRational::new(tb_num, tb_den);
        }

        // magic number
        avio_wb16(io, 0xCCCC)?;
        avio_w8(io, 0xED)?;
        // program version (identify as ffmpeg)
        avio_wb16(io, 0xFF00)?;
        avio_w8(io, 0x60)?;
        // format version, only version 0.001 supported for now
        avio_wb16(io, 0x0001)?;
        // reserved
        avio_wb16(io, 0x0000)?;
        avio_w8(io, 0x00)?;

        self.init_cluster();
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let data = pkt.data();
        if data.len() < RCWT_BLOCK_SIZE {
            return Ok(());
        }

        // new PTS, new cluster
        if pkt.pts != self.cluster_pts {
            self.flush_cluster(io)?;
            self.cluster_pts = pkt.pts;
        }

        if pkt.pts == AV_NOPTS_VALUE {
            return Ok(());
        }

        let size = data.len();
        let mut i = 0usize;
        while i <= size - RCWT_BLOCK_SIZE {
            if self.cluster_pos == RCWT_CLUSTER_MAX_BLOCKS * RCWT_BLOCK_SIZE {
                self.flush_cluster(io)?;
            }

            let cc_valid = (data[i] & 0x04) >> 2;
            let cc_type = data[i] & 0x03;

            if !(cc_valid != 0 || cc_type == 3) {
                i += 1;
                continue;
            }

            self.cluster_buf.extend_from_slice(&data[i..i + 3]);
            self.cluster_pos += 3;
            i += 3;
        }
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.flush_cluster(io)
    }
}
