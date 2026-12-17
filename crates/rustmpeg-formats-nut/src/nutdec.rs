//! NUT demuxer - literal port of `libavformat/nutdec.c` (FFmpeg release/9.1).

use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_SUBTITLE, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::intreadwrite::{av_rb32, av_rb64, av_rl16, av_rl32};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, AvCrcId, av_crc_with,
    av_gcd, av_rescale_q, averror,
};

use crate::nut::{
    AVINDEX_DISCARD_FRAME, AVINDEX_KEYFRAME, INDEX_STARTCODE, INFO_STARTCODE, IndexEntry,
    MAIN_STARTCODE, NUT_DATA_TAGS, NUT_METADATA_CONV, NUT_PIPE, NUT_SUBTITLE_TAGS, NutContext,
    STREAM_STARTCODE, SYNCPOINT_STARTCODE, StreamContext, Syncpoint, codec_get_id, dict_set, flag,
    metadata_conv, nut_audio_get_id, nut_video_get_id,
};

/// `AVFormatContext.max_streams` default (`options_table.h`).
const MAX_STREAMS: u64 = 1000;

/// `RELATIVE_TS_BASE` (libavformat/internal.h), used by `ff_wrap_timestamp`.
const RELATIVE_TS_BASE: i64 = i64::MAX - 999;

/// `AV_TIME_BASE`.
const AV_TIME_BASE: f64 = 1_000_000.0;

/// `AVERROR(ENOMEM)` / `AVERROR(ENOSYS)` / `AVERROR(EINVAL)` in this repo's
/// Linux-errno convention.
pub(crate) const AVERROR_ENOMEM: i32 = averror(12);
pub(crate) const AVERROR_ENOSYS: i32 = averror(38);
pub(crate) const AVERROR_EINVAL: i32 = averror(22);

// ---------------------------------------------------------------------------
// IO helper mirroring AVIOContext (checksum, eof and varlen semantics)
// ---------------------------------------------------------------------------

pub(crate) struct NutReader<'a> {
    pub(crate) io: &'a mut dyn AvioRead,
    checksum: Option<u32>,
    error: i32,
    pub(crate) eof_reached: bool,
}

impl<'a> NutReader<'a> {
    pub(crate) fn new(io: &'a mut dyn AvioRead) -> Self {
        Self {
            io,
            checksum: None,
            error: 0,
            eof_reached: false,
        }
    }

    fn update_checksum(&mut self, data: &[u8]) {
        if let Some(crc) = self.checksum {
            self.checksum = Some(av_crc_with(AvCrcId::Crc32Ieee, crc, data));
        }
    }

    /// `ffio_init_checksum`: `None` = NULL update function.
    pub(crate) fn init_checksum(&mut self, seed: Option<u32>) {
        self.checksum = seed;
    }

    /// `ffio_get_checksum` (disables further updates).
    pub(crate) fn get_checksum(&mut self) -> u32 {
        self.checksum.take().unwrap_or(0)
    }

    /// `avio_r8` - returns 0 at EOF and records it.
    pub(crate) fn r8(&mut self) -> i32 {
        let mut b = [0u8; 1];
        match self.io.avio_read(&mut b) {
            Ok(1) => {
                if let Some(crc) = self.checksum {
                    self.checksum = Some(av_crc_with(AvCrcId::Crc32Ieee, crc, &b));
                }
                i32::from(b[0])
            }
            Ok(_) => {
                self.eof_reached = true;
                0
            }
            Err(e) => {
                self.eof_reached = true;
                self.error = e;
                0
            }
        }
    }

    /// `avio_read` - fills as much as the protocol provides, returns
    /// AVERROR_EOF when nothing could be read at EOF.
    pub(crate) fn read(&mut self, buf: &mut [u8]) -> i32 {
        let size1 = buf.len();
        let mut off = 0usize;
        while off < buf.len() {
            match self.io.avio_read(&mut buf[off..]) {
                Ok(0) => {
                    self.eof_reached = true;
                    break;
                }
                Ok(n) => off += n,
                Err(e) => {
                    self.eof_reached = true;
                    self.error = e;
                    break;
                }
            }
        }
        self.update_checksum(&buf[..off]);
        if size1 == off {
            if self.error != 0 {
                return self.error;
            }
            if self.feof() {
                return AVERROR_EOF;
            }
        }
        off as i32
    }

    /// `avio_rb32`.
    pub(crate) fn rb32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        for x in &mut b {
            *x = self.r8() as u8;
        }
        av_rb32(&b)
    }

    /// `avio_rb64`.
    pub(crate) fn rb64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        for x in &mut b {
            *x = self.r8() as u8;
        }
        av_rb64(&b)
    }

    /// `avio_rl16`.
    pub(crate) fn rl16(&mut self) -> u16 {
        let mut b = [0u8; 2];
        for x in &mut b {
            *x = self.r8() as u8;
        }
        av_rl16(&b)
    }

    /// `avio_rl32`.
    pub(crate) fn rl32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        for x in &mut b {
            *x = self.r8() as u8;
        }
        av_rl32(&b)
    }

    /// `ffio_read_varlen`.
    pub(crate) fn v(&mut self) -> u64 {
        let mut val: u64 = 0;
        loop {
            let tmp = self.r8();
            val = (val << 7).wrapping_add(u64::from((tmp & 127) as u32));
            if tmp & 128 == 0 {
                return val;
            }
        }
    }

    /// `get_s`.
    pub(crate) fn s(&mut self) -> i64 {
        let v = (self.v() as i64).wrapping_add(1);
        if v & 1 != 0 { -(v >> 1) } else { v >> 1 }
    }

    pub(crate) fn tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    pub(crate) fn size(&self) -> i64 {
        self.io.avio_size()
    }

    pub(crate) fn seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let res = self.io.avio_seek(offset, whence);
        if res.is_ok() {
            self.eof_reached = false;
        }
        res
    }

    /// `avio_skip` / `avio_seek(.., SEEK_CUR)`; the return value is ignored
    /// like upstream callers do.
    pub(crate) fn skip(&mut self, offset: i64) {
        let _ = self.seek(offset, 1);
    }

    /// `avio_feof`. The C helper clears the sticky flag and retries a fill;
    /// with a direct (unbuffered) reader a retry cannot conjure data, so the
    /// sticky flag is returned as-is (a successful seek clears it).
    pub(crate) fn feof(&mut self) -> bool {
        self.eof_reached
    }
}

/// Seekability test standing in for `bc->seekable & AVIO_SEEKABLE_NORMAL`.
pub(crate) fn is_seekable(r: &mut NutReader) -> bool {
    let cur = r.tell();
    r.seek(cur, 0).is_ok()
}

// ---------------------------------------------------------------------------
// Header primitives
// ---------------------------------------------------------------------------

/// `get_str`.
fn get_str(r: &mut NutReader, maxlen: usize) -> (String, i32) {
    let mut len = r.v();
    let mut string = vec![0u8; maxlen];
    if len != 0 && maxlen != 0 {
        let n = len.min(maxlen as u64) as usize;
        let _ = r.read(&mut string[..n]);
    }
    while len > maxlen as u64 {
        r.r8();
        len -= 1;
        if r.eof_reached {
            len = maxlen as u64;
        }
    }
    if maxlen != 0 {
        string[len.min(maxlen as u64 - 1) as usize] = 0;
    }
    let end = string.iter().position(|&b| b == 0).unwrap_or(string.len());
    let out = String::from_utf8_lossy(&string[..end]).into_owned();
    if r.eof_reached {
        return (out, AVERROR_EOF);
    }
    if maxlen as u64 == len {
        (out, -1)
    } else {
        (out, 0)
    }
}

/// `get_fourcc`.
fn get_fourcc(r: &mut NutReader) -> u64 {
    let len = r.v();
    if len == 2 {
        u64::from(r.rl16())
    } else if len == 4 {
        u64::from(r.rl32())
    } else {
        u64::MAX
    }
}

/// `get_packetheader`.
fn get_packetheader(r: &mut NutReader, calculate_checksum: bool, startcode: u64) -> i64 {
    let mut sc = [0u8; 8];
    rustmpeg_util::intreadwrite::av_wb64(&mut sc, startcode);
    let startcode = av_crc_with(AvCrcId::Crc32Ieee, 0, &sc);

    r.init_checksum(Some(startcode));
    let size = r.v();
    if size > 4096 {
        r.rb32();
    }
    if r.get_checksum() != 0 && size > 4096 {
        return -1;
    }
    r.init_checksum(if calculate_checksum { Some(0) } else { None });
    size as i64
}

/// `skip_reserved`.
fn skip_reserved(r: &mut NutReader, pos: i64) -> i32 {
    let pos = pos.wrapping_sub(r.tell());
    if pos < 0 {
        let _ = r.seek(pos, 1);
        AVERROR_INVALIDDATA
    } else {
        for _ in 0..pos {
            if r.eof_reached {
                return AVERROR_INVALIDDATA;
            }
            r.r8();
        }
        0
    }
}

/// `find_any_startcode`.
fn find_any_startcode(r: &mut NutReader, pos: i64) -> u64 {
    let mut state: u64 = 0;
    if pos >= 0 {
        let _ = r.seek(pos, 0);
    }
    while !r.feof() {
        state = (state << 8) | u64::from(r.r8() as u8);
        if (state >> 56) != u64::from(b'N') {
            continue;
        }
        match state {
            MAIN_STARTCODE | STREAM_STARTCODE | SYNCPOINT_STARTCODE | INFO_STARTCODE
            | INDEX_STARTCODE => return state,
            _ => {}
        }
    }
    0
}

/// `find_startcode`.
fn find_startcode(r: &mut NutReader, code: u64, pos: i64) -> i64 {
    let mut pos = pos;
    loop {
        let startcode = find_any_startcode(r, pos);
        if startcode == code {
            return r.tell() - 8;
        } else if startcode == 0 {
            return -1;
        }
        pos = -1;
    }
}

// ---------------------------------------------------------------------------
// ff_wrap_timestamp / ff_add_index_entry / ff_index_search_timestamp
// ---------------------------------------------------------------------------

/// `ff_wrap_timestamp` (internal.h).
fn wrap_timestamp(pts_wrap_bits: i32, timestamp: i64) -> i64 {
    if timestamp < 0 {
        if timestamp.wrapping_add(RELATIVE_TS_BASE) < 0 {
            return timestamp;
        }
        return timestamp.wrapping_add(RELATIVE_TS_BASE);
    }
    // The C code shifts a 64-bit value by pts_wrap_bits (64 in the muxer,
    // where avpriv_set_pts_info is called with 64). x86 masks the shift
    // count to 6 bits (1 << 0 == 1), which is reproduced here; it keeps
    // the same "timestamp - 1" behaviour as the oracle build.
    let shift = pts_wrap_bits & 63;
    if timestamp >= (1i64 << shift) {
        return timestamp.wrapping_sub(1i64 << shift);
    }
    timestamp
}

/// `ff_index_search_timestamp` over an index entry list.
pub(crate) fn index_search_timestamp(
    entries: &[IndexEntry],
    wanted_timestamp: i64,
    flags: i32,
) -> i32 {
    let nb_entries = entries.len() as i32;
    if nb_entries == 0 {
        return -1;
    }
    let mut a: i32 = -1;
    let mut b: i32 = nb_entries;
    if entries[(b - 1) as usize].timestamp < wanted_timestamp {
        a = b - 1;
    }
    while b - a > 1 {
        let mut m = (a + b) >> 1;
        // The C loop tests entries[m] before m < b; the order is swapped
        // here so the index is always in range.
        loop {
            if !(m < b
                && m < nb_entries - 1
                && entries[m as usize].flags & AVINDEX_DISCARD_FRAME != 0)
            {
                break;
            }
            m += 1;
            if m == b
                && entries
                    .get(m as usize)
                    .is_none_or(|e| e.timestamp >= wanted_timestamp)
            {
                m = b - 1;
                break;
            }
        }
        let timestamp = entries[m as usize].timestamp;
        if timestamp >= wanted_timestamp {
            b = m;
        }
        if timestamp <= wanted_timestamp {
            a = m;
        }
    }
    let mut m = if flags & rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD != 0 {
        a
    } else {
        b
    };
    if flags & rustmpeg_format_core::avio::AVSEEK_FLAG_ANY == 0 {
        while m >= 0 && m < nb_entries && entries[m as usize].flags & AVINDEX_KEYFRAME == 0 {
            m += if flags & rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD != 0 {
                -1
            } else {
                1
            };
        }
    }
    if m == nb_entries { -1 } else { m }
}

/// `ff_add_index_entry` (index_entries vector form).
pub(crate) fn add_index_entry(
    entries: &mut Vec<IndexEntry>,
    pos: i64,
    timestamp: i64,
    size: i32,
    distance: i32,
    flags: i32,
) -> i32 {
    if timestamp == AV_NOPTS_VALUE {
        return AVERROR_EINVAL;
    }
    if size < 0 || size > 0x3FFF_FFFF {
        return AVERROR_EINVAL;
    }
    let index = index_search_timestamp(
        entries,
        timestamp,
        rustmpeg_format_core::avio::AVSEEK_FLAG_ANY,
    );
    let index = if index < 0 {
        let idx = entries.len() as i32;
        entries.push(IndexEntry::default());
        idx
    } else {
        let ie = entries[index as usize];
        if ie.timestamp != timestamp {
            if ie.timestamp <= timestamp {
                return -1;
            }
            let idx = index as usize;
            entries.insert(idx, IndexEntry::default());
            index
        } else {
            if ie.pos == pos && distance < ie.min_distance {
                entries[index as usize].min_distance = distance;
            }
            index
        }
    };
    let ie = &mut entries[index as usize];
    ie.pos = pos;
    ie.timestamp = timestamp;
    ie.min_distance = distance;
    ie.size = size;
    ie.flags = flags;
    index
}

/// `av_add_index_entry` (adds the timestamp wrapping).
pub(crate) fn av_add_index_entry(
    entries: &mut Vec<IndexEntry>,
    pts_wrap_bits: i32,
    pos: i64,
    timestamp: i64,
    size: i32,
    distance: i32,
    flags: i32,
) -> i32 {
    add_index_entry(
        entries,
        pos,
        wrap_timestamp(pts_wrap_bits, timestamp),
        size,
        distance,
        flags,
    )
}

// ---------------------------------------------------------------------------
// Demuxer
// ---------------------------------------------------------------------------

/// A NUT chapter (`AVChapter` has no counterpart in this workspace's core).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NutChapter {
    pub id: i64,
    pub time_base: AVRational,
    pub start: i64,
    pub end: i64,
    pub metadata: Vec<(String, String)>,
}

/// `AVStream.discard` default (`AVDISCARD_DEFAULT`); the workspace's
/// `AVStream` has no discard field.
const AVDISCARD_DEFAULT: i32 = 0;

/// `AVDiscard` values used by `nutdec`'s discard checks.
const AVDISCARD_NONKEY: i32 = 32;
const AVDISCARD_BIDIR: i32 = 16;
const AVDISCARD_ALL: i32 = 48;

/// NUT demuxer (`ff_nut_demuxer`).
#[derive(Debug)]
pub struct NutDemuxer {
    /// `NUTContext`.
    pub nut: NutContext,
    /// Global (`AVFormatContext.metadata`) dictionary.
    pub metadata: Vec<(String, String)>,
    /// `AVFormatContext.chapters`.
    pub chapters: Vec<NutChapter>,
    data_offset: i64,
    started: bool,
}

impl Default for NutDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl NutDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            nut: NutContext::new(),
            metadata: Vec::new(),
            chapters: Vec::new(),
            data_offset: 0,
            started: false,
        }
    }

    /// `nut_probe`.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let first = (MAIN_STARTCODE >> 32) as u32;
        let second = (MAIN_STARTCODE & 0xFFFF_FFFF) as u32;
        if (data.len() as i64) > 8 {
            for i in 0..data.len() - 8 {
                if av_rb32(&data[i..]) != first {
                    continue;
                }
                if av_rb32(&data[i + 4..]) == second {
                    return 100; // AVPROBE_SCORE_MAX
                }
            }
        }
        0
    }

    fn set_disposition_bits(&self, ctx: &mut AVFormatContext, value: &str, stream_id: i32) {
        let mut flag = 0;
        for &(s, f) in crate::nut::NUT_DISPOSITIONS {
            if s == value {
                flag = f;
            }
        }
        for (i, st) in ctx.streams.iter_mut().enumerate() {
            if stream_id == i as i32 || stream_id == -1 {
                st.disposition |= flag;
            }
        }
    }

    /// `decode_main_header`.
    ///
    /// Each attempt starts from the state the C `fail:` label leaves behind
    /// (`time_base` freed, elision headers freed, `header_count` 0).
    fn decode_main_header(
        &mut self,
        ctx: &mut AVFormatContext,
        r: &mut NutReader,
    ) -> Result<(), i32> {
        self.nut.time_base.clear();
        self.nut.header_count = 0;
        for h in &mut self.nut.header[1..] {
            h.clear();
        }
        let length = get_packetheader(r, true, MAIN_STARTCODE) as u64;
        if length == u64::MAX {
            return Err(AVERROR_INVALIDDATA);
        }
        let end = length.wrapping_add(r.tell() as u64);

        self.nut.version = r.v() as i32;
        if !(crate::nut::NUT_MIN_VERSION..=crate::nut::NUT_MAX_VERSION).contains(&self.nut.version)
        {
            return Err(AVERROR_ENOSYS);
        }
        if self.nut.version > 3 {
            self.nut.minor_version = r.v() as i32;
        }

        // GET_V(stream_count, tmp > 0 && tmp <= s->max_streams)
        let tmp = r.v();
        if !(tmp > 0 && tmp <= MAX_STREAMS) {
            return Err(AVERROR_INVALIDDATA);
        }
        let stream_count = tmp as u32;

        self.nut.max_distance = r.v() as u32;
        if self.nut.max_distance > 65536 {
            self.nut.max_distance = 65536;
        }

        // GET_V(time_base_count, tmp > 0 && tmp < INT_MAX / sizeof(AVRational) && tmp < length / 2)
        let tmp = r.v();
        if !(tmp > 0 && tmp < (i32::MAX / 8) as u64 && tmp < length / 2) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.nut.time_base_count = tmp as u32;
        self.nut.time_base.clear();
        for _ in 0..self.nut.time_base_count {
            let num = r.v();
            if !(num > 0 && num < (1u64 << 31)) {
                return Err(AVERROR_INVALIDDATA);
            }
            let den = r.v();
            if !(den > 0 && den < (1u64 << 31)) {
                return Err(AVERROR_INVALIDDATA);
            }
            if av_gcd(num as i64, den as i64) != 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.nut
                .time_base
                .push(AVRational::new(num as i32, den as i32));
        }

        let mut tmp_pts: i32 = 0;
        let mut tmp_mul: i32 = 1;
        let mut tmp_stream: i32 = 0;
        let mut tmp_size: i32;
        let mut tmp_head_idx: i32 = 0;
        let mut i: usize = 0;
        while i < 256 {
            let tmp_flags = r.v() as i32;
            let tmp_fields = r.v() as i32;
            if tmp_fields < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if tmp_fields > 0 {
                tmp_pts = r.s() as i32;
            }
            if tmp_fields > 1 {
                tmp_mul = r.v() as i32;
            }
            if tmp_fields > 2 {
                tmp_stream = r.v() as i32;
            }
            if tmp_fields > 3 {
                tmp_size = r.v() as i32;
            } else {
                tmp_size = 0;
            }
            let tmp_res = if tmp_fields > 4 { r.v() as i32 } else { 0 };
            let count = if tmp_fields > 5 {
                r.v() as i32
            } else {
                (tmp_mul as u32).wrapping_sub(tmp_size as u32) as i32
            };
            if tmp_fields > 6 {
                r.s();
            }
            if tmp_fields > 7 {
                tmp_head_idx = r.v() as i32;
            }
            let mut extra = tmp_fields - 8;
            while extra > 0 {
                if r.eof_reached {
                    return Err(AVERROR_INVALIDDATA);
                }
                r.v();
                extra -= 1;
            }

            if count <= 0 || count > 256 - i32::from(i <= b'N' as usize) - i as i32 {
                return Err(AVERROR_INVALIDDATA);
            }
            if tmp_stream < 0 || tmp_stream as u32 >= stream_count {
                return Err(AVERROR_INVALIDDATA);
            }
            if tmp_size < 0 || tmp_size > i32::MAX - count {
                return Err(AVERROR_INVALIDDATA);
            }

            let mut j: i32 = 0;
            while j < count {
                if i == b'N' as usize {
                    self.nut.frame_code[i].flags = flag::INVALID as u16;
                    i += 1;
                    j -= 1;
                } else {
                    let fc = &mut self.nut.frame_code[i];
                    fc.flags = tmp_flags as u16;
                    fc.pts_delta = tmp_pts as i16;
                    fc.stream_id = tmp_stream;
                    fc.size_mul = tmp_mul as u16;
                    fc.size_lsb = tmp_size.wrapping_add(j) as u16;
                    fc.reserved_count = tmp_res as u8;
                    fc.header_idx = tmp_head_idx as u8;
                    i += 1;
                }
                j += 1;
            }
        }
        // Upstream av_assert0: a corrupt table skips the N entry.
        if u32::from(self.nut.frame_code[b'N' as usize].flags) != flag::INVALID {
            return Err(AVERROR_INVALIDDATA);
        }

        if end > (r.tell() as u64).wrapping_add(4) {
            let tmp = r.v();
            if !(tmp < 128) {
                return Err(AVERROR_INVALIDDATA);
            }
            self.nut.header_count = tmp as i32 + 1;
            let mut rem: i32 = 1024;
            for i in 1..self.nut.header_count as usize {
                let tmp = r.v();
                if !(tmp > 0 && tmp < 256) {
                    return Err(AVERROR_INVALIDDATA);
                }
                let len = tmp as u8;
                if rem < i32::from(len) {
                    return Err(AVERROR_INVALIDDATA);
                }
                rem -= i32::from(len);
                let mut hdr = vec![0u8; len as usize];
                let _ = r.read(&mut hdr);
                self.nut.header_len[i] = len;
                self.nut.header[i] = hdr;
            }
            debug_assert_eq!(self.nut.header_len[0], 0);
        }

        if self.nut.version > 3 && end > (r.tell() as u64).wrapping_add(4) {
            self.nut.flags = r.v() as i32;
        }

        if skip_reserved(r, end as i64) != 0 || r.get_checksum() != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.nut.stream = vec![StreamContext::new(); stream_count as usize];
        for _ in 0..stream_count {
            ctx.new_stream();
        }
        Ok(())
    }

    /// `decode_stream_header`.
    fn decode_stream_header(
        &mut self,
        ctx: &mut AVFormatContext,
        r: &mut NutReader,
    ) -> Result<(), i32> {
        let end =
            (get_packetheader(r, true, STREAM_STARTCODE) as u64).wrapping_add(r.tell() as u64);

        // GET_V(stream_id, tmp < s->nb_streams && !nut->stream[tmp].time_base)
        let tmp = r.v();
        let stream_id = tmp as usize;
        if !(tmp < ctx.streams.len() as u64
            && self
                .nut
                .stream
                .get(stream_id)
                .is_some_and(|s| s.time_base == AVRational::new(0, 0)))
        {
            return Err(AVERROR_INVALIDDATA);
        }

        let class = r.v() as i32;
        let fourcc = get_fourcc(r);
        ctx.streams[stream_id].codecpar.codec_tag = fourcc as u32;
        let (codec_type, codec_id) = match class {
            0 => (AVMEDIA_TYPE_VIDEO, nut_video_get_id(fourcc as u32)),
            1 => (AVMEDIA_TYPE_AUDIO, nut_audio_get_id(fourcc as u32)),
            2 => (
                AVMEDIA_TYPE_SUBTITLE,
                codec_get_id(NUT_SUBTITLE_TAGS, fourcc as u32),
            ),
            3 => (
                AVMEDIA_TYPE_DATA,
                codec_get_id(NUT_DATA_TAGS, fourcc as u32),
            ),
            _ => return Err(AVERROR_ENOSYS),
        };
        ctx.streams[stream_id].codecpar.codec_type = codec_type;
        ctx.streams[stream_id].codecpar.codec_id = codec_id;

        // GET_V(stc->time_base_id, tmp < nut->time_base_count)
        let tmp = r.v();
        if !(tmp < u64::from(self.nut.time_base_count)) {
            return Err(AVERROR_INVALIDDATA);
        }
        let time_base_id = tmp as usize;
        self.nut.stream[stream_id].time_base_id = time_base_id;
        // GET_V(stc->msb_pts_shift, tmp < 16)
        let tmp = r.v();
        if !(tmp < 16) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.nut.stream[stream_id].msb_pts_shift = tmp as i32;
        self.nut.stream[stream_id].max_pts_distance = r.v() as i32;
        // GET_V(stc->decode_delay, tmp < 1000)
        let tmp = r.v();
        if !(tmp < 1000) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.nut.stream[stream_id].decode_delay = tmp as i32;
        ctx.streams[stream_id].codecpar.video_delay = self.nut.stream[stream_id].decode_delay;
        r.v(); // stream flags

        // GET_V(extradata_size, tmp < (1 << 30))
        let tmp = r.v();
        if !(tmp < (1u64 << 30)) {
            return Err(AVERROR_INVALIDDATA);
        }
        if tmp != 0 {
            let mut ed = vec![0u8; tmp as usize];
            let ret = r.read(&mut ed);
            if ret != tmp as i32 {
                return Err(if ret < 0 { ret } else { AVERROR_INVALIDDATA });
            }
            ctx.streams[stream_id].codecpar.extradata = ed;
        }

        let codec_type = ctx.streams[stream_id].codecpar.codec_type;
        if codec_type == AVMEDIA_TYPE_VIDEO {
            // GET_V(width, tmp > 0) / GET_V(height, tmp > 0)
            let tmp = r.v();
            if !(tmp > 0) {
                return Err(AVERROR_INVALIDDATA);
            }
            ctx.streams[stream_id].codecpar.width = tmp as i32;
            let tmp = r.v();
            if !(tmp > 0) {
                return Err(AVERROR_INVALIDDATA);
            }
            ctx.streams[stream_id].codecpar.height = tmp as i32;
            let sar_num = r.v() as i32;
            let sar_den = r.v() as i32;
            if (sar_num == 0) != (sar_den == 0) {
                return Err(AVERROR_INVALIDDATA);
            }
            ctx.streams[stream_id].sample_aspect_ratio = AVRational::new(sar_num, sar_den);
            r.v(); // csp type
        } else if codec_type == AVMEDIA_TYPE_AUDIO {
            // GET_V(sample_rate, tmp > 0)
            let tmp = r.v();
            if !(tmp > 0) {
                return Err(AVERROR_INVALIDDATA);
            }
            ctx.streams[stream_id].codecpar.sample_rate = tmp as i32;
            r.v(); // samplerate_den
            // GET_V(ch_layout.nb_channels, tmp > 0)
            let tmp = r.v();
            if !(tmp > 0) {
                return Err(AVERROR_INVALIDDATA);
            }
            ctx.streams[stream_id].codecpar.ch_layout.nb_channels = tmp as i32;
        }

        if skip_reserved(r, end as i64) != 0 || r.get_checksum() != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let tb = self.nut.time_base[time_base_id];
        self.nut.stream[stream_id].time_base = tb;
        // avpriv_set_pts_info(stream, 63, tb.num, tb.den)
        crate::nut::set_pts_info(&mut ctx.streams[stream_id], 63, tb.num, tb.den);
        Ok(())
    }

    /// `decode_info_header`.
    fn decode_info_header(&mut self, ctx: &mut AVFormatContext, r: &mut NutReader) -> i32 {
        let end = (get_packetheader(r, true, INFO_STARTCODE) as u64).wrapping_add(r.tell() as u64);

        // GET_V(stream_id_plus1, tmp <= s->nb_streams)
        let tmp = r.v();
        if !(tmp <= ctx.streams.len() as u64) {
            return AVERROR_INVALIDDATA;
        }
        let stream_id_plus1 = tmp as u32;
        let chapter_id = r.s();
        let chapter_start = r.v();
        let chapter_len = r.v();
        let count = r.v();

        let mut chapter_idx: Option<usize> = None;
        let mut stream_idx: Option<usize> = None;
        let mut target_global = false;
        if chapter_id != 0 && stream_id_plus1 == 0 {
            let start = (chapter_start / u64::from(self.nut.time_base_count)) as i64;
            let tb =
                self.nut.time_base[(chapter_start % u64::from(self.nut.time_base_count)) as usize];
            let idx = match self.chapters.iter().position(|c| c.id == chapter_id) {
                Some(i) => i,
                None => {
                    self.chapters.push(NutChapter::default());
                    self.chapters.len() - 1
                }
            };
            let ch = &mut self.chapters[idx];
            ch.id = chapter_id;
            ch.time_base = tb;
            ch.start = start;
            ch.end = start.wrapping_add(chapter_len as i64);
            chapter_idx = Some(idx);
        } else if stream_id_plus1 != 0 {
            stream_idx = Some(stream_id_plus1 as usize - 1);
        } else {
            target_global = true;
        }

        let mut ret: i32 = 0;
        for _ in 0..count {
            let (name, r1) = get_str(r, 256);
            ret = r1;
            if ret < 0 {
                return ret;
            }
            let mut value = r.s();
            let mut str_value = String::new();
            let type_str: String;
            if value == -1 {
                type_str = "UTF-8".to_string();
                let (s, rr) = get_str(r, 1024);
                str_value = s;
                ret = rr;
            } else if value == -2 {
                let (t, rr) = get_str(r, 256);
                type_str = t;
                if rr < 0 {
                    return rr;
                }
                let (s, rr) = get_str(r, 1024);
                str_value = s;
                ret = rr;
            } else if value == -3 {
                type_str = "s".to_string();
                value = r.s();
            } else if value == -4 {
                type_str = "t".to_string();
                value = r.v() as i64;
            } else if value < -4 {
                type_str = "r".to_string();
                r.s();
            } else {
                type_str = "v".to_string();
            }

            if ret < 0 {
                return ret;
            }

            if stream_id_plus1 > ctx.streams.len() as u32 {
                continue;
            }

            if type_str == "UTF-8" {
                if chapter_id == 0 && name == "Disposition" {
                    self.set_disposition_bits(ctx, &str_value, stream_id_plus1 as i32 - 1);
                    continue;
                }
                if let Some(si) = stream_idx {
                    if name == "r_frame_rate" {
                        let st = &mut ctx.streams[si];
                        let mut num = st.r_frame_rate.num;
                        let mut den = st.r_frame_rate.den;
                        let (pn, pd) = sscanf_two_ints(&str_value);
                        if let Some(v) = pn {
                            num = v;
                        }
                        if let Some(v) = pd {
                            den = v;
                        }
                        if i64::from(num) >= 1000i64 * i64::from(den) || num < 0 || den < 0 {
                            num = 0;
                            den = 0;
                        }
                        st.r_frame_rate = AVRational::new(num, den);
                        continue;
                    }
                }
                if !name.eq_ignore_ascii_case("Uses")
                    && !name.eq_ignore_ascii_case("Depends")
                    && !name.eq_ignore_ascii_case("Replaces")
                {
                    if let Some(ci) = chapter_idx {
                        dict_set(&mut self.chapters[ci].metadata, &name, &str_value);
                    } else if let Some(si) = stream_idx {
                        dict_set(&mut ctx.streams[si].metadata, &name, &str_value);
                    } else if target_global {
                        dict_set(&mut self.metadata, &name, &str_value);
                    }
                }
            }
        }

        if skip_reserved(r, end as i64) != 0 || r.get_checksum() != 0 {
            return AVERROR_INVALIDDATA;
        }
        ret.min(0)
    }

    /// `decode_syncpoint`.
    fn decode_syncpoint(
        &mut self,
        r: &mut NutReader,
        ts: &mut i64,
        back_ptr: &mut i64,
    ) -> Result<(), i32> {
        self.nut.last_syncpoint_pos = r.tell() - 8;
        let end =
            (get_packetheader(r, true, SYNCPOINT_STARTCODE) as u64).wrapping_add(r.tell() as u64);

        let mut tmp = r.v();
        *back_ptr = self
            .nut
            .last_syncpoint_pos
            .wrapping_sub(r.v().wrapping_mul(16) as i64);
        if *back_ptr < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let count = u64::from(self.nut.time_base_count);
        if count == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let idx = (tmp % count) as usize;
        let tb = *self.nut.time_base.get(idx).ok_or(AVERROR_INVALIDDATA)?;
        self.nut.reset_ts(tb, (tmp / count) as i64);

        if self.nut.flags & crate::nut::NUT_BROADCAST != 0 {
            tmp = r.v();
        }

        if skip_reserved(r, end as i64) != 0 || r.get_checksum() != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        *ts = ((tmp / count) as f64 * tb.q2d() * AV_TIME_BASE) as i64;

        self.nut
            .add_sp(self.nut.last_syncpoint_pos as u64, *back_ptr as u64, *ts);
        Ok(())
    }

    /// `nut_read_timestamp`.
    fn read_timestamp(
        &mut self,
        r: &mut NutReader,
        stream_index: i32,
        pos_arg: &mut i64,
        _pos_limit: i64,
    ) -> i64 {
        let mut pos = *pos_arg;
        let mut pts = 0i64;
        let mut back_ptr = 0i64;
        loop {
            pos = find_startcode(r, SYNCPOINT_STARTCODE, pos) + 1;
            if pos < 1 {
                return AV_NOPTS_VALUE;
            }
            if self.decode_syncpoint(r, &mut pts, &mut back_ptr).is_ok() {
                break;
            }
        }
        *pos_arg = pos - 1;
        debug_assert_eq!(self.nut.last_syncpoint_pos, *pos_arg);
        if stream_index == -2 {
            return back_ptr;
        }
        debug_assert_eq!(stream_index, -1);
        pts
    }

    /// `ff_find_last_ts`.
    fn find_last_ts(
        &mut self,
        r: &mut NutReader,
        stream_index: i32,
        ts: Option<&mut i64>,
        pos_out: Option<&mut i64>,
    ) -> i32 {
        let mut step: i64 = 1024;
        let filesize = r.size();
        let mut pos_max = filesize - 1;
        let mut ts_max;
        let mut limit;
        loop {
            limit = pos_max;
            pos_max = (pos_max - step).max(0);
            ts_max = self.read_timestamp(r, stream_index, &mut pos_max, limit);
            step = step.wrapping_add(step);
            if !(ts_max == AV_NOPTS_VALUE && limit.wrapping_mul(2) > step) {
                break;
            }
        }
        if ts_max == AV_NOPTS_VALUE {
            return -1;
        }
        loop {
            let mut tmp_pos = pos_max + 1;
            let tmp_ts = self.read_timestamp(r, stream_index, &mut tmp_pos, i64::MAX);
            if tmp_ts == AV_NOPTS_VALUE {
                break;
            }
            debug_assert!(tmp_pos > pos_max);
            ts_max = tmp_ts;
            pos_max = tmp_pos;
            if tmp_pos >= filesize {
                break;
            }
        }
        if let Some(ts) = ts {
            *ts = ts_max;
        }
        if let Some(pos) = pos_out {
            *pos = pos_max;
        }
        0
    }

    /// `ff_gen_search`.
    fn gen_search(
        &mut self,
        r: &mut NutReader,
        stream_index: i32,
        target_ts: i64,
        mut pos_min: i64,
        mut pos_max: i64,
        mut pos_limit: i64,
        mut ts_min: i64,
        mut ts_max: i64,
        flags: i32,
    ) -> Result<(i64, i64), i32> {
        if ts_min == AV_NOPTS_VALUE {
            pos_min = self.data_offset;
            ts_min = self.read_timestamp(r, stream_index, &mut pos_min, i64::MAX);
            if ts_min == AV_NOPTS_VALUE {
                return Err(-1);
            }
        }
        if ts_min >= target_ts {
            return Ok((pos_min, ts_min));
        }
        if ts_max == AV_NOPTS_VALUE {
            if self.find_last_ts(r, stream_index, Some(&mut ts_max), Some(&mut pos_max)) < 0 {
                return Err(-1);
            }
            pos_limit = pos_max;
        }
        if ts_max <= target_ts {
            return Ok((pos_max, ts_max));
        }
        debug_assert!(ts_min < ts_max);

        let mut no_change = 0;
        while pos_min < pos_limit {
            debug_assert!(pos_limit <= pos_max);
            let mut pos;
            if no_change == 0 {
                let approximate_keyframe_distance = pos_max - pos_limit;
                pos = rustmpeg_util::av_rescale(
                    target_ts.wrapping_sub(ts_min),
                    pos_max.wrapping_sub(pos_min),
                    ts_max.wrapping_sub(ts_min),
                )
                .wrapping_add(pos_min)
                .wrapping_sub(approximate_keyframe_distance);
            } else if no_change == 1 {
                pos = pos_min.wrapping_add(pos_limit) >> 1;
            } else {
                pos = pos_min;
            }
            if pos <= pos_min {
                pos = pos_min + 1;
            } else if pos > pos_limit {
                pos = pos_limit;
            }
            let start_pos = pos;

            let ts = self.read_timestamp(r, stream_index, &mut pos, i64::MAX);
            if pos == pos_max {
                no_change += 1;
            } else {
                no_change = 0;
            }
            if ts == AV_NOPTS_VALUE {
                return Err(-1);
            }
            if target_ts <= ts {
                pos_limit = start_pos - 1;
                pos_max = pos;
                ts_max = ts;
            }
            if target_ts >= ts {
                pos_min = pos;
                ts_min = ts;
            }
        }
        let (pos, ts) = if flags & rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD != 0 {
            (pos_min, ts_min)
        } else {
            (pos_max, ts_max)
        };
        Ok((pos, ts))
    }

    /// `find_duration`.
    fn find_duration(&mut self, r: &mut NutReader) -> i64 {
        let mut duration = 0i64;
        self.find_last_ts(r, -1, Some(&mut duration), None);
        duration
    }

    /// `find_and_decode_index`.
    fn find_and_decode_index(
        &mut self,
        ctx: &mut AVFormatContext,
        r: &mut NutReader,
    ) -> Result<(), i32> {
        let filesize = r.size();
        if filesize <= 0 {
            return Err(-1);
        }
        let _ = r.seek(filesize - 12, 0);
        let file_size_field = r.rb64();
        let _ = r.seek(filesize.wrapping_sub(file_size_field as i64), 0);
        if r.rb64() != INDEX_STARTCODE {
            if ctx.duration <= 0 {
                ctx.duration = self.find_duration(r);
            }
            return Err(AVERROR_INVALIDDATA);
        }

        let end = (get_packetheader(r, true, INDEX_STARTCODE) as u64).wrapping_add(r.tell() as u64);

        let max_pts = r.v();
        ctx.duration = av_rescale_q(
            (max_pts / u64::from(self.nut.time_base_count)) as i64,
            self.nut.time_base[(max_pts % u64::from(self.nut.time_base_count)) as usize],
            rustmpeg_format_core::context::AV_TIME_BASE_Q,
        );

        // GET_V(syncpoint_count, tmp < INT_MAX / 8 && tmp > 0)
        let tmp = r.v();
        if !(tmp < (i32::MAX / 8) as u64 && tmp > 0) {
            return Err(AVERROR_INVALIDDATA);
        }
        let syncpoint_count = tmp as usize;
        let mut syncpoints: Vec<i64> = Vec::with_capacity(syncpoint_count.min(1 << 16));
        let mut has_keyframe: Vec<i8> = vec![0; syncpoint_count + 1];
        for i in 0..syncpoint_count {
            let mut v = r.v() as i64;
            if v <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if i > 0 {
                v = v.wrapping_add(syncpoints[i - 1]);
            }
            syncpoints.push(v);
        }

        for i in 0..ctx.streams.len() {
            let mut last_pts: i64 = -1;
            let mut j: usize = 0;
            while j < syncpoint_count {
                let mut x = r.v();
                let type_ = x & 1;
                let mut n = j;
                x >>= 1;
                if type_ != 0 {
                    let flag = (x & 1) as i8;
                    x >>= 1;
                    if (n as u64).wrapping_add(x) > syncpoint_count as u64 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    while x != 0 {
                        has_keyframe[n] = flag;
                        n += 1;
                        x -= 1;
                    }
                    has_keyframe[n] = 1 - flag;
                    n += 1;
                } else {
                    if x <= 1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    while x != 1 {
                        if n > syncpoint_count {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        has_keyframe[n] = (x & 1) as i8;
                        n += 1;
                        x >>= 1;
                    }
                }
                if has_keyframe[0] != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                debug_assert!(n <= syncpoint_count + 1);
                while j < n && j < syncpoint_count {
                    if has_keyframe[j] != 0 {
                        let mut a = r.v();
                        let b;
                        if a == 0 {
                            a = r.v();
                            b = r.v();
                        } else {
                            b = 0;
                        }
                        let pos = 16i64.wrapping_mul(syncpoints[j - 1]);
                        let ts = last_pts.wrapping_add(a as i64);
                        let entries = &mut self.nut.stream[i].index_entries;
                        av_add_index_entry(entries, 63, pos, ts, 0, 0, AVINDEX_KEYFRAME);
                        last_pts = last_pts.wrapping_add(a as i64).wrapping_add(b as i64);
                    }
                    j += 1;
                }
            }
        }

        if skip_reserved(r, end as i64) != 0 || r.get_checksum() != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    /// `decode_frame_header`. Returns (size, stream_id, pts, header_idx).
    fn decode_frame_header(
        &mut self,
        ctx: &AVFormatContext,
        r: &mut NutReader,
        frame_code: i32,
    ) -> Result<(i32, i32, i64, u8), i32> {
        if self.nut.flags & NUT_PIPE == 0
            && r.tell() > self.nut.last_syncpoint_pos + i64::from(self.nut.max_distance)
        {
            return Err(AVERROR_INVALIDDATA);
        }

        let fc = self.nut.frame_code[frame_code as usize];
        let mut flags = u32::from(fc.flags);
        let size_mul = i32::from(fc.size_mul);
        let mut size = i32::from(fc.size_lsb);
        let mut stream_id = fc.stream_id;
        let pts_delta = i32::from(fc.pts_delta);
        let mut reserved_count = i32::from(fc.reserved_count);
        let mut header_idx = fc.header_idx;

        if flags & flag::INVALID != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if flags & flag::CODED != 0 {
            flags ^= r.v() as u32;
        }
        if flags & flag::STREAM_ID != 0 {
            let tmp = r.v();
            if !(tmp < ctx.streams.len() as u64) {
                return Err(AVERROR_INVALIDDATA);
            }
            stream_id = tmp as i32;
        }
        let stc = &self.nut.stream[stream_id as usize];
        let pts;
        if flags & flag::CODED_PTS != 0 {
            let coded_pts = r.v() as i64;
            if coded_pts < (1i64 << stc.msb_pts_shift) {
                pts = NutContext::lsb2full(stc, coded_pts);
            } else {
                pts = coded_pts - (1i64 << stc.msb_pts_shift);
            }
        } else {
            pts = stc.last_pts.wrapping_add(i64::from(pts_delta));
        }
        if flags & flag::SIZE_MSB != 0 {
            let v = r.v();
            size = (size as u64).wrapping_add((size_mul as u64).wrapping_mul(v)) as i32;
        }
        if flags & flag::MATCH_TIME != 0 {
            r.s();
        }
        if flags & flag::HEADER_IDX != 0 {
            header_idx = r.v() as u8;
        }
        if flags & flag::RESERVED != 0 {
            reserved_count = r.v() as i32;
        }
        for _ in 0..reserved_count {
            if r.eof_reached {
                return Err(AVERROR_INVALIDDATA);
            }
            r.v();
        }

        if u32::from(header_idx) >= self.nut.header_count as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if size > 4096 {
            header_idx = 0;
        }
        size -= i32::from(self.nut.header_len[header_idx as usize]);

        let stc = &self.nut.stream[stream_id as usize];
        if flags & flag::CHECKSUM != 0 {
            r.rb32(); // FIXME check this
        } else if (self.nut.flags & NUT_PIPE == 0 && size > 2 * self.nut.max_distance as i32)
            || stc.last_pts.wrapping_sub(pts).wrapping_abs() > i64::from(stc.max_pts_distance)
        {
            return Err(AVERROR_INVALIDDATA);
        }

        let stc = &mut self.nut.stream[stream_id as usize];
        stc.last_pts = pts;
        stc.last_flags = flags as i32;

        Ok((size, stream_id, pts, header_idx))
    }

    /// `decode_frame`. `Ok(true)` = packet delivered, `Ok(false)` = discarded.
    fn decode_frame(
        &mut self,
        ctx: &mut AVFormatContext,
        r: &mut NutReader,
        pkt: &mut AVPacket,
        frame_code: i32,
    ) -> Result<bool, i32> {
        let (size, stream_id, pts, header_idx) = self.decode_frame_header(ctx, r, frame_code)?;
        let stc = &mut self.nut.stream[stream_id as usize];

        if stc.last_flags & flag::KEY as i32 != 0 {
            stc.skip_until_key_frame = false;
        }

        let discard: i32 = AVDISCARD_DEFAULT;
        let last_ip_pts: i64 = AV_NOPTS_VALUE;
        let is_key = stc.last_flags & flag::KEY as i32 != 0;
        if (discard >= AVDISCARD_NONKEY && !is_key)
            || (discard >= AVDISCARD_BIDIR && last_ip_pts != AV_NOPTS_VALUE && last_ip_pts > pts)
            || discard >= AVDISCARD_ALL
            || stc.skip_until_key_frame
        {
            let _ = r.skip(i64::from(size));
            return Ok(false);
        }

        let hlen = usize::from(self.nut.header_len[header_idx as usize]);
        let total = size.wrapping_add(hlen as i32);
        if total < 0 {
            return Err(AVERROR_EINVAL);
        }
        let mut data: Vec<u8> = Vec::new();
        if data.try_reserve_exact(total as usize).is_err() {
            return Err(AVERROR_ENOMEM);
        }
        data.resize(total as usize, 0);
        if hlen > 0 {
            let hdr = &self.nut.header[header_idx as usize];
            if !hdr.is_empty() {
                let n = hlen.min(data.len()).min(hdr.len());
                data[..n].copy_from_slice(&hdr[..n]);
            }
        }
        pkt.pos = r.tell();
        let mut size = size;
        if stc.last_flags & flag::SM_DATA as i32 != 0 {
            let maxpos = pkt.pos.wrapping_add(i64::from(size));
            if read_sm_data(ctx, r, pkt, false, maxpos) < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if read_sm_data(ctx, r, pkt, true, maxpos) < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let sm_size = r.tell() - pkt.pos;
            size = size.wrapping_sub(sm_size as i32);
        }

        let ret = if size <= 0 {
            // avio_read with a non-positive size reads nothing but may
            // report EOF.
            r.read(&mut [])
        } else {
            r.read(&mut data[hlen..hlen + size as usize])
        };
        if ret != size {
            if ret < 0 {
                return Err(ret);
            }
        }
        let new_len = hlen.wrapping_add(ret.max(0) as usize);
        data.truncate(new_len.min(data.len()));
        pkt.buf = Some(rustmpeg_util::AVBuffer::from_bytes(&data));
        pkt.offset = 0;

        pkt.stream_index = stream_id;
        if stc.last_flags & flag::KEY as i32 != 0 {
            pkt.flags |= rustmpeg_util::pkt_flag::KEY;
        }
        pkt.pts = pts;
        pkt.dts = if stc.decode_delay == 0 {
            // Workspace stand-in for `compute_pkt_fields`: with no reordering
            // delay dts equals pts.
            pts
        } else {
            AV_NOPTS_VALUE
        };
        if let Some(st) = ctx.streams.get(stream_id as usize) {
            pkt.time_base = st.time_base;
        }
        Ok(true)
    }

    /// `nut_read_packet` body.
    fn read_packet_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        r: &mut NutReader,
        pkt: &mut AVPacket,
    ) -> Result<(), i32> {
        let mut frame_code: i32 = 0;
        loop {
            // The C av_log uses the start position of the current unit.
            let mut tmp = self.nut.next_startcode;
            self.nut.next_startcode = 0;

            if tmp == 0 {
                frame_code = r.r8();
                if r.feof() {
                    return Err(AVERROR_EOF);
                }
                if frame_code == b'N' as i32 {
                    tmp = frame_code as u64;
                    for _ in 1..8 {
                        tmp = (tmp << 8) + r.r8() as u64;
                    }
                }
            }

            let mut resync = false;
            match tmp {
                MAIN_STARTCODE | STREAM_STARTCODE | INDEX_STARTCODE => {
                    let skip = get_packetheader(r, false, tmp);
                    let _ = r.skip(skip);
                }
                INFO_STARTCODE => {
                    if self.decode_info_header(ctx, r) < 0 {
                        resync = true;
                    }
                }
                SYNCPOINT_STARTCODE => {
                    let mut ts = 0i64;
                    let mut back_ptr = 0i64;
                    match self.decode_syncpoint(r, &mut ts, &mut back_ptr) {
                        Err(_) => resync = true,
                        Ok(()) => {
                            frame_code = r.r8();
                            match self.decode_frame(ctx, r, pkt, frame_code) {
                                Ok(true) => return Ok(()),
                                Ok(false) => {}
                                Err(_) => resync = true,
                            }
                        }
                    }
                }
                0 => match self.decode_frame(ctx, r, pkt, frame_code) {
                    Ok(true) => return Ok(()),
                    Ok(false) => {}
                    Err(_) => resync = true,
                },
                _ => resync = true,
            }

            if resync {
                let start = self.nut.last_syncpoint_pos.max(self.nut.last_resync_pos) + 1;
                let tmp = find_any_startcode(r, start);
                self.nut.last_resync_pos = r.tell();
                if tmp == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.nut.next_startcode = tmp;
            }
        }
    }

    /// `read_seek`. `ts` is a timestamp in stream 0's time base (workspace
    /// convention, see the AVI demuxer); `by_bytes` = `AVSEEK_FLAG_BYTE`.
    fn read_seek_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        r: &mut NutReader,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        if by_bytes {
            // avformat's seek_frame_byte: clamp to [data_offset, size - 1].
            let pos_max = r.size() - 1;
            let pos = ts.clamp(self.data_offset, pos_max.max(self.data_offset));
            r.seek(pos, 0)?;
            return Ok(());
        }
        if self.nut.flags & NUT_PIPE != 0 {
            return Err(AVERROR_ENOSYS);
        }
        let st_tb = ctx.streams.first().ok_or(AVERROR_EINVAL)?.time_base;
        let dummy_ts = (ts as f64 * st_tb.q2d() * AV_TIME_BASE) as i64;
        let nopts_sp = Syncpoint {
            pos: 0,
            back_ptr: AV_NOPTS_VALUE as u64,
            ts: AV_NOPTS_VALUE,
        };
        let pos2;

        let stream0 = self.nut.stream.first().ok_or(AVERROR_EINVAL)?;
        if !stream0.index_entries.is_empty() {
            let entries = &stream0.index_entries;
            let mut index = index_search_timestamp(entries, ts, 0);
            if index < 0 {
                index = index_search_timestamp(
                    entries,
                    ts,
                    rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD,
                );
            }
            if index < 0 {
                return Err(-1);
            }
            pos2 = entries[index as usize].pos;
        } else {
            let (lower_ts, upper_ts) = self.nut.sp_neighbors_ts(dummy_ts);
            let lower = lower_ts.unwrap_or(nopts_sp);
            let upper = upper_ts.unwrap_or(nopts_sp);
            let (mut pos, _) = self.gen_search(
                r,
                -1,
                dummy_ts,
                lower.pos as i64,
                upper.pos as i64,
                upper.pos as i64,
                lower.ts,
                upper.ts,
                rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD,
            )?;

            // No AVSEEK_FLAG_BACKWARD requested: refine by back_ptr.
            let mut dummy = Syncpoint {
                pos: (pos + 16) as u64,
                ..Syncpoint::default()
            };
            let (lower_p, upper_p) = self.nut.sp_neighbors_pos(dummy.pos);
            let lower = lower_p.unwrap_or(nopts_sp);
            let upper = upper_p.unwrap_or(nopts_sp);
            if let Ok((p2, _)) = self.gen_search(
                r,
                -2,
                dummy.pos as i64,
                lower.pos as i64,
                upper.pos as i64,
                upper.pos as i64,
                lower.back_ptr as i64,
                upper.back_ptr as i64,
                0,
            ) {
                pos = p2;
            }
            dummy.pos = pos as u64;
            let sp = self.nut.find_sp_pos(dummy.pos).ok_or(AVERROR_INVALIDDATA)?;
            pos2 = sp.back_ptr.wrapping_sub(15) as i64;
        }

        let pos = find_startcode(r, SYNCPOINT_STARTCODE, pos2);
        if pos < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        r.seek(pos, 0)?;
        self.nut.last_syncpoint_pos = pos;
        for st in &mut self.nut.stream {
            st.skip_until_key_frame = true;
        }
        self.nut.last_resync_pos = 0;
        Ok(())
    }

    fn read_header_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        r: &mut NutReader,
    ) -> Result<(), i32> {
        // main header
        let mut pos: i64 = 0;
        loop {
            pos = find_startcode(r, MAIN_STARTCODE, pos) + 1;
            if pos < 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            match self.decode_main_header(ctx, r) {
                Ok(()) => break,
                Err(e) if e == AVERROR_ENOMEM => return Err(e),
                Err(_) => {}
            }
        }

        // stream headers
        pos = 0;
        let mut initialized_stream_count = 0usize;
        while initialized_stream_count < ctx.streams.len() {
            pos = find_startcode(r, STREAM_STARTCODE, pos) + 1;
            if pos < 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            if self.decode_stream_header(ctx, r).is_ok() {
                initialized_stream_count += 1;
            }
        }

        // info headers
        pos = 0;
        loop {
            let startcode = find_any_startcode(r, pos);
            pos = r.tell();
            if startcode == 0 {
                return Err(AVERROR_INVALIDDATA);
            } else if startcode == SYNCPOINT_STARTCODE {
                self.nut.next_startcode = startcode;
                break;
            } else if startcode != INFO_STARTCODE {
                continue;
            }
            self.decode_info_header(ctx, r);
        }

        self.data_offset = pos - 8;

        if is_seekable(r) {
            let orig_pos = r.tell();
            let _ = self.find_and_decode_index(ctx, r);
            let _ = r.seek(orig_pos, 0);
        }

        metadata_conv(&mut self.metadata, None, Some(NUT_METADATA_CONV));
        for st in &mut ctx.streams {
            metadata_conv(&mut st.metadata, None, Some(NUT_METADATA_CONV));
        }
        for ch in &mut self.chapters {
            metadata_conv(&mut ch.metadata, None, Some(NUT_METADATA_CONV));
        }

        ctx.format_name = "nut".to_string();
        ctx.format_long_name = "NUT".to_string();
        self.started = true;
        Ok(())
    }
}

/// `sscanf(str, "%d/%d", &num, &den)` - returns which conversions succeeded.
fn sscanf_two_ints(s: &str) -> (Option<i32>, Option<i32>) {
    let b = s.as_bytes();
    let mut i = 0usize;
    let skip_ws = |i: &mut usize| {
        while *i < b.len() && (b[*i] == b' ' || (b[*i] >= 9 && b[*i] <= 13)) {
            *i += 1;
        }
    };
    let parse_int = |i: &mut usize| -> Option<i32> {
        skip_ws(i);
        let start = *i;
        if *i < b.len() && (b[*i] == b'+' || b[*i] == b'-') {
            *i += 1;
        }
        let digits = *i;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
        if *i == digits {
            *i = start;
            return None;
        }
        s[start..*i].parse::<i32>().ok().or_else(|| {
            // C %d overflow is undefined; clamp like strtol truncation.
            let neg = b[start] == b'-';
            let max = if neg {
                i32::MIN as i64
            } else {
                i32::MAX as i64
            };
            Some(
                if s[start..*i]
                    .parse::<i64>()
                    .map_or(false, |v| neg && v <= max)
                {
                    i32::MIN
                } else {
                    i32::MAX
                },
            )
        })
    };
    let num = parse_int(&mut i);
    let mut den = None;
    if i < b.len() && b[i] == b'/' {
        i += 1;
        den = parse_int(&mut i);
    }
    (num, den)
}

/// `read_sm_data` - side/metadata stored in the frame header (NUT v4).
fn read_sm_data(
    ctx: &mut AVFormatContext,
    r: &mut NutReader,
    pkt: &mut AVPacket,
    is_meta: bool,
    maxpos: i64,
) -> i32 {
    let count = r.v();
    let mut skip_start: i32 = 0;
    let mut skip_end: i32 = 0;
    let mut sample_rate: i32 = 0;
    let mut width: i32 = 0;
    let mut height: i32 = 0;

    for _ in 0..count {
        if r.tell() >= maxpos {
            return AVERROR_INVALIDDATA;
        }
        let (name, ret) = get_str(r, 256);
        if ret < 0 {
            return ret;
        }
        let mut value = r.s();
        if value == -1 {
            let (_sv, ret) = get_str(r, 256);
            if ret < 0 {
                return ret;
            }
        } else if value == -2 {
            let (type_str, ret) = get_str(r, 256);
            if ret < 0 {
                return ret;
            }
            let value_len = r.v() as i64;
            if value_len < 0 || value_len >= maxpos.wrapping_sub(r.tell()) {
                return AVERROR_INVALIDDATA;
            }
            let value_len = value_len as usize;
            let side_type = if is_meta {
                None
            } else if name == "Palette" {
                Some(crate::nut::side_data::PALETTE)
            } else if name == "Extradata" {
                Some(crate::nut::side_data::NEW_EXTRADATA)
            } else if let Some(rest) = name.strip_prefix("CodecSpecificSide") {
                if rest.parse::<i64>().is_ok() {
                    Some(crate::nut::side_data::MATROSKA_BLOCKADDITIONAL)
                } else {
                    None
                }
            } else if name == "ChannelLayout" && value_len == 8 {
                continue;
            } else {
                let _ = type_str;
                let _ = r.skip(value_len as i64);
                continue;
            };
            let Some(side_type) = side_type else {
                let _ = r.skip(value_len as i64);
                continue;
            };
            let extra = if side_type == crate::nut::side_data::MATROSKA_BLOCKADDITIONAL {
                8
            } else {
                0
            };
            let mut sd: Vec<u8> = Vec::new();
            if sd.try_reserve_exact(value_len + extra).is_err() {
                return AVERROR_ENOMEM;
            }
            sd.resize(value_len + extra, 0);
            if extra > 0 {
                let v64: i64 = name["CodecSpecificSide".len()..].parse().unwrap_or(0);
                sd[..8].copy_from_slice(&(v64 as u64).to_be_bytes());
            }
            let _ = r.read(&mut sd[extra..]);
            pkt.side_data.push((side_type, sd));
        } else if value == -3 {
            value = r.s();
        } else if value == -4 {
            value = r.v() as i64;
        } else if value < -4 {
            r.s();
        } else if name == "SkipStart" {
            skip_start = value as i32;
        } else if name == "SkipEnd" {
            skip_end = value as i32;
        } else if name == "Channels" {
            // ignored
        } else if name == "SampleRate" {
            sample_rate = value as i32;
        } else if name == "Width" {
            width = value as i32;
        } else if name == "Height" {
            height = value as i32;
        }
        let _ = ctx;
    }

    if sample_rate != 0 || width != 0 || height != 0 {
        let mut dst = Vec::with_capacity(16);
        let flags = u32::from(crate::nut::side_data::PARAM_CHANGE_SAMPLE_RATE)
            * u32::from(sample_rate != 0)
            + u32::from(crate::nut::side_data::PARAM_CHANGE_DIMENSIONS)
                * u32::from(width != 0 || height != 0);
        dst.extend_from_slice(&flags.to_le_bytes());
        if sample_rate != 0 {
            dst.extend_from_slice(&sample_rate.to_le_bytes());
        }
        if width != 0 || height != 0 {
            dst.extend_from_slice(&width.to_le_bytes());
            dst.extend_from_slice(&height.to_le_bytes());
        }
        pkt.side_data
            .push((crate::nut::side_data::PARAM_CHANGE, dst));
    }

    if skip_start != 0 || skip_end != 0 {
        let mut dst = vec![0u8; 10];
        dst[..4].copy_from_slice(&skip_start.to_le_bytes());
        dst[4..8].copy_from_slice(&skip_end.to_le_bytes());
        pkt.side_data
            .push((crate::nut::side_data::SKIP_SAMPLES, dst));
    }

    if r.tell() >= maxpos {
        return AVERROR_INVALIDDATA;
    }
    0
}

impl rustmpeg_format_core::context::InputFormat for NutDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "nut"
    }

    fn long_name(&self) -> &'static str {
        "NUT"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut r = NutReader::new(io);
        self.read_header_impl(ctx, &mut r)
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if !self.started {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut r = NutReader::new(io);
        let mut pkt = AVPacket::default();
        self.read_packet_impl(ctx, &mut r, &mut pkt)?;
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        let mut r = NutReader::new(io);
        self.read_seek_impl(ctx, &mut r, ts, by_bytes)
    }
}
