//! RL2 demuxer - port of `libavformat/rl2.c` (`ff_rl2_demuxer`, FFmpeg
//! release/9.1).
//!
//! RL2 is an old Interplay container: a FORM header (RLV2/RLV3), one video
//! stream (RL2, 320x200, extradata = 2-byte video base + 4-byte colour count
//! + 256*3 palette [+ background frame for RLV3]) and an optional unsigned
//! 8-bit PCM audio stream. The header ends with three per-frame tables
//! (chunk size, chunk offset, audio size); packets are served in file-offset
//! order from an in-memory index, so audio and video interleave exactly like
//! the chunk layout.
//!
//! The demuxer sets each packet's `pts` from the index timestamp but leaves
//! `dts`/`duration`/flags to demux.c. There is no RL2 muxer in FFmpeg 9.1,
//! so fixtures are crafted from the header logic and checked against
//! ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    av_reduce, av_rescale_q, AVPacket, AVRational, AVERROR_INVALIDDATA, AV_NOPTS_VALUE,
};

use crate::pcm::av_get_packet;

/// `EXTRADATA1_SIZE`: video base, colour count and the 256-colour palette.
const EXTRADATA1_SIZE: usize = 6 + 256 * 3;

const FORM_TAG: u32 = u32::from_be_bytes(*b"FORM");
const RLV2_TAG: u32 = u32::from_be_bytes(*b"RLV2");
const RLV3_TAG: u32 = u32::from_be_bytes(*b"RLV3");

/// `AVINDEX_KEYFRAME`.
const AVINDEX_KEYFRAME: i32 = 0x0001;
/// `AVINDEX_DISCARD_FRAME`.
const AVINDEX_DISCARD_FRAME: i32 = 0x0002;
/// `AVSEEK_FLAG_BACKWARD`.
const AVSEEK_FLAG_BACKWARD: i32 = 1;
/// `AVSEEK_FLAG_ANY`.
const AVSEEK_FLAG_ANY: i32 = 4;
/// `RELATIVE_TS_BASE` (libavformat/avformat_internal.h).
const RELATIVE_TS_BASE: i64 = i64::MAX - (1 << 48);

/// `AVIndexEntry`.
#[derive(Debug, Clone, Copy, Default)]
struct IndexEntry {
    pos: i64,
    timestamp: i64,
    size: i32,
    min_distance: i32,
    flags: i32,
}

/// `is_relative()`.
fn is_relative(ts: i64) -> bool {
    ts > RELATIVE_TS_BASE - (1 << 48)
}

/// `ff_index_search_timestamp()`.
fn index_search_timestamp(entries: &[IndexEntry], wanted_timestamp: i64, flags: i32) -> i32 {
    let nb_entries = entries.len();
    let mut a: i64 = -1;
    let mut b: i64 = nb_entries as i64;

    // Optimize appending index entries at the end.
    if b != 0 && entries[(b - 1) as usize].timestamp < wanted_timestamp {
        a = b - 1;
    }

    while b - a > 1 {
        let mut m = (a + b) >> 1;

        // Search for the next non-discarded packet.
        while m < b
            && m < nb_entries as i64 - 1
            && (entries[m as usize].flags & AVINDEX_DISCARD_FRAME) != 0
        {
            m += 1;
            if m == b && entries[m as usize].timestamp >= wanted_timestamp {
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
    let mut m = if flags & AVSEEK_FLAG_BACKWARD != 0 {
        a
    } else {
        b
    };

    if flags & AVSEEK_FLAG_ANY == 0 {
        while m >= 0 && m < nb_entries as i64 && entries[m as usize].flags & AVINDEX_KEYFRAME == 0 {
            m += if flags & AVSEEK_FLAG_BACKWARD != 0 {
                -1
            } else {
                1
            };
        }
    }

    if m == nb_entries as i64 {
        return -1;
    }
    m as i32
}

/// Per-stream index mirroring `AVStream.index_entries` / `index_entries`.
#[derive(Debug, Default)]
struct StreamIndex {
    entries: Vec<IndexEntry>,
}

impl StreamIndex {
    /// `ff_add_index_entry()` (libavformat/seek.c).
    fn add(&mut self, pos: i64, timestamp: i64, size: i32, distance: i32, flags: i32) -> i32 {
        if timestamp == AV_NOPTS_VALUE {
            return -22; // AVERROR(EINVAL)
        }
        if size < 0 || size > 0x3FFF_FFFF {
            return -22;
        }
        let mut timestamp = timestamp;
        if is_relative(timestamp) {
            timestamp -= RELATIVE_TS_BASE;
        }

        let index = index_search_timestamp(&self.entries, timestamp, AVSEEK_FLAG_ANY);
        let mut distance = distance;
        let ie_index;
        if index < 0 {
            ie_index = self.entries.len();
            self.entries.push(IndexEntry::default());
        } else {
            ie_index = index as usize;
            let ie = self.entries[ie_index];
            if ie.timestamp != timestamp {
                if ie.timestamp <= timestamp {
                    return -1;
                }
                self.entries.insert(ie_index, IndexEntry::default());
            } else if ie.pos == pos && distance < ie.min_distance {
                // do not reduce the distance
                distance = ie.min_distance;
            }
        }

        let ie = &mut self.entries[ie_index];
        ie.pos = pos;
        ie.timestamp = timestamp;
        ie.min_distance = distance;
        ie.size = size;
        ie.flags = flags;
        index
    }

    fn search(&self, wanted_timestamp: i64, flags: i32) -> i32 {
        index_search_timestamp(&self.entries, wanted_timestamp, flags)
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

/// `avpriv_set_pts_info(st, bits, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n as i32, d as i32)
    } else {
        AVRational::new(0, 1)
    }
}

/// `ff_get_extradata()`: allocates `size` bytes and requires a full read.
fn get_extradata(io: &mut dyn AvioRead, size: usize) -> Result<Vec<u8>, i32> {
    let mut data = vec![0u8; size];
    let mut got = 0usize;
    while got < size {
        match io.avio_read(&mut data[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) => return Err(e),
        }
    }
    if got != size {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(data)
}

/// `rl2_probe`: FORM magic and an RLV2/RLV3 signature at offset 8.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rb32 = |off: usize| u32::from_be_bytes([b(off), b(off + 1), b(off + 2), b(off + 3)]);
    if rb32(0) != FORM_TAG {
        return 0;
    }
    if rb32(8) != RLV2_TAG && rb32(8) != RLV3_TAG {
        return 0;
    }
    rustmpeg_format_core::context::probe_score::MAX
}

/// RL2 demuxer (`ff_rl2_demuxer`).
#[derive(Debug, Default)]
pub struct Rl2Demuxer {
    indexes: [StreamIndex; 2],
    index_pos: [usize; 2],
    nb_streams: usize,
}

impl Rl2Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for Rl2Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "rl2"
    }

    fn long_name(&self) -> &'static str {
        "RL2"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.indexes = Default::default();
        self.index_pos = [0; 2];
        self.nb_streams = 0;

        avio_skip(io, 4); // skip FORM tag
        let back_size = avio_rl32(io); // size of the background frame
        let signature = avio_rb32(io);
        avio_skip(io, 4); // data size
        let frame_count = avio_rl32(io);

        // Disallow back_sizes and frame_counts that may overflow later.
        if back_size > i32::MAX as u32 / 2 || frame_count > i32::MAX as u32 / 4 {
            return Err(AVERROR_INVALIDDATA);
        }

        avio_skip(io, 2); // encoding method
        let sound_rate = avio_rl16(io);
        let rate = avio_rl16(io);
        let channels = avio_rl16(io);
        let def_sound_size = avio_rl16(io);

        // Video stream.
        let mut pts_den: u32 = 11025; // video only case
        let mut pts_num: u32 = 1103;
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_RL2;
            st.codecpar.codec_tag = 0;
            st.codecpar.width = 320;
            st.codecpar.height = 200;

            let mut extradata_size = EXTRADATA1_SIZE;
            if signature == RLV3_TAG && back_size > 0 {
                extradata_size += back_size as usize;
            }
            st.codecpar.extradata = get_extradata(io, extradata_size)?;
        }

        // Audio stream if present.
        if sound_rate != 0 {
            if channels == 0 || channels > 42 {
                return Err(AVERROR_INVALIDDATA);
            }
            pts_num = def_sound_size;
            pts_den = rate;

            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
            st.codecpar.codec_tag = 1;
            st.codecpar.ch_layout.nb_channels = channels as i32;
            st.codecpar.bits_per_coded_sample = 8;
            st.codecpar.sample_rate = rate as i32;
            st.codecpar.bit_rate = i64::from(channels)
                * i64::from(st.codecpar.sample_rate)
                * i64::from(st.codecpar.bits_per_coded_sample);
            st.codecpar.block_align =
                (channels * st.codecpar.bits_per_coded_sample as u32 / 8) as i32;
            st.time_base = set_pts_info(1, i64::from(rate));
        }

        ctx.streams[0].time_base = set_pts_info(i64::from(pts_num), i64::from(pts_den));

        let frame_count = frame_count as usize;
        let mut chunk_size: Vec<u32> = Vec::new();
        let mut chunk_offset: Vec<u32> = Vec::new();
        let mut audio_size: Vec<u32> = Vec::new();
        chunk_size.try_reserve_exact(frame_count).map_err(|_| -12)?;
        chunk_offset
            .try_reserve_exact(frame_count)
            .map_err(|_| -12)?;
        audio_size.try_reserve_exact(frame_count).map_err(|_| -12)?;

        // Read offset and size tables.
        for _ in 0..frame_count {
            if io.avio_eof() {
                return Err(AVERROR_INVALIDDATA);
            }
            chunk_size.push(avio_rl32(io));
        }
        for _ in 0..frame_count {
            if io.avio_eof() {
                return Err(AVERROR_INVALIDDATA);
            }
            chunk_offset.push(avio_rl32(io));
        }
        for _ in 0..frame_count {
            if io.avio_eof() {
                return Err(AVERROR_INVALIDDATA);
            }
            audio_size.push(avio_rl32(io) & 0xFFFF);
        }

        // Build the sample index.
        let mut audio_frame_counter: u32 = 0;
        let mut video_frame_counter: u32 = 0;
        for i in 0..frame_count {
            let cs = chunk_size[i] as i32;
            let au = audio_size[i];
            if cs < 0 || au > cs as u32 {
                return Err(AVERROR_INVALIDDATA);
            }

            if sound_rate != 0 && au != 0 {
                self.indexes[1].add(
                    i64::from(chunk_offset[i]),
                    i64::from(audio_frame_counter),
                    au as i32,
                    0,
                    AVINDEX_KEYFRAME,
                );
                audio_frame_counter = audio_frame_counter.wrapping_add(au / channels);
            }
            self.indexes[0].add(
                i64::from(chunk_offset[i].wrapping_add(au)),
                i64::from(video_frame_counter),
                (cs as u32 - au) as i32,
                0,
                AVINDEX_KEYFRAME,
            );
            video_frame_counter = video_frame_counter.wrapping_add(1);
        }

        self.nb_streams = ctx.streams.len();
        ctx.format_name = "rl2".to_string();
        ctx.format_long_name = "RL2".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut sample: Option<IndexEntry> = None;
        let mut stream_id: Option<usize> = None;
        let mut pos = i64::MAX;

        // Check if there is a valid video or audio entry that can be used.
        for i in 0..self.nb_streams {
            let idx = self.index_pos[i];
            if idx < self.indexes[i].entries.len() && self.indexes[i].entries[idx].pos < pos {
                sample = Some(self.indexes[i].entries[idx]);
                pos = self.indexes[i].entries[idx].pos;
                stream_id = Some(i);
            }
        }

        let (Some(sample), Some(stream_id)) = (sample, stream_id) else {
            return Err(rustmpeg_util::AVERROR_EOF);
        };
        self.index_pos[stream_id] += 1;

        // Position the stream (it will probably already be there).
        let _ = io.avio_seek(sample.pos, 0);

        let mut pkt = match av_get_packet(io, sample.size) {
            Ok(p) => p,
            // C: ret = av_get_packet(); if (ret != sample->size) return
            // AVERROR_INVALIDDATA; -- a negative ret is mapped too.
            Err(_) => return Err(AVERROR_INVALIDDATA),
        };
        if pkt.size() != sample.size as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        pkt.stream_index = stream_id as i32;
        pkt.pts = sample.timestamp;
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // The C read_seek takes a stream index; the local trait has none, so
        // this always seeks stream 0 (the video stream).
        let stream_index = 0usize;
        let Some(st) = ctx.streams.get(stream_index) else {
            return Err(-1);
        };
        let index = self.indexes[stream_index].search(ts, 0);
        if index < 0 {
            return Err(-1);
        }
        self.index_pos[stream_index] = index as usize;
        let timestamp = self.indexes[stream_index].entries[index as usize].timestamp;

        for i in 0..self.nb_streams {
            let Some(st2) = ctx.streams.get(i) else {
                break;
            };
            let scaled = av_rescale_q(timestamp, st.time_base, st2.time_base);
            let mut index = self.indexes[i].search(scaled, AVSEEK_FLAG_BACKWARD);
            if index < 0 {
                index = 0;
            }
            self.index_pos[i] = index as usize;
        }
        Ok(())
    }
}
