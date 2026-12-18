//! Playstation Portable PMP demuxer - port of `libavformat/pmpdec.c`
//! (`ff_pmp_demuxer`), FFmpeg release/9.1.
//!
//! Header (little-endian):
//!
//! ```text
//! [0..4)   "pmpm"                        (probe: native u32 compare)
//! [4..8)   version (probe: == 1)
//! [8..12)  video codec: 0 = MPEG-4, 1 = H.264
//! [12..16) index count (also the video stream duration / nb_frames)
//! [16..20) width
//! [20..24) height
//! [24..28) video time base numerator
//! [28..32) video time base denominator
//! [32..36) audio codec: 0 = MP3, 1 = AAC
//! [36..38) stream count - 1 (one video + N audio)
//! [38..48) skipped
//! [48..52) audio sample rate
//! [52..56) audio channel count - 1
//! [56..)   index: u32 per entry, bit 0 = keyframe, size = value >> 1
//! ```
//!
//! Packet blocks start with `u8 audio_packets`, 8 skipped bytes and
//! `1 + (num_streams - 1) * audio_packets` little-endian sub-packet sizes,
//! followed by the sub-packets themselves. Streams rotate: after every
//! `audio_packets` packets the next stream index is selected.
//!
//! No PMP muxer exists in FFmpeg 9.1: fixtures are crafted from the header
//! logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;
/// `AVINDEX_KEYFRAME` (avformat.h).
pub const AVINDEX_KEYFRAME: i32 = 0x0001;

/// One `AVIndexEntry` added by `av_add_index_entry()` in `pmp_header()`.
///
/// The local stream model has no index array; the demuxer keeps the entries
/// itself so the port stays faithful. `pmp_seek()` ignores them (upstream only
/// resets `cur_stream` and returns -1), so they are not observable through the
/// demux trait, but [`PmpDemuxer::index`] exposes them for tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PmpIndexEntry {
    pub pos: i64,
    pub timestamp: i64,
    pub size: i32,
    pub flags: i32,
}

fn padded(data: &[u8], off: usize) -> u8 {
    data.get(off).copied().unwrap_or(0)
}

fn rl32(data: &[u8], off: usize) -> u32 {
    u32::from(padded(data, off))
        | (u32::from(padded(data, off + 1)) << 8)
        | (u32::from(padded(data, off + 2)) << 16)
        | (u32::from(padded(data, off + 3)) << 24)
}

/// `pmp_probe`: "pmpm" magic and version 1.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if rl32(data, 0) == u32::from_le_bytes(*b"pmpm") && rl32(data, 4) == 1 {
        AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// `avpriv_set_pts_info(st, max_ts_bits, num, den)`.
fn set_pts_info(num: u32, den: u32) -> AVRational {
    let (rnum, rden, _exact) =
        rustmpeg_util::av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if rnum > 0 && rden > 0 {
        AVRational::new(rnum, rden)
    } else {
        AVRational::new(0, 1)
    }
}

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
    let b0 = u32::from(avio_r8(io));
    let b1 = u32::from(avio_r8(io));
    b0 | (b1 << 8)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let b0 = u32::from(avio_r8(io));
    let b1 = u32::from(avio_r8(io));
    let b2 = u32::from(avio_r8(io));
    let b3 = u32::from(avio_r8(io));
    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

/// `PMPContext`.
#[derive(Debug, Default)]
pub struct PmpDemuxer {
    cur_stream: i32,
    num_streams: i32,
    audio_packets: i32,
    current_packet: i32,
    packet_sizes: Vec<u32>,
    index: Vec<PmpIndexEntry>,
}

impl PmpDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Index entries added during `read_header`.
    #[must_use]
    pub fn index(&self) -> &[PmpIndexEntry] {
        &self.index
    }

    /// `av_fast_malloc(&packet_sizes, &packet_sizes_alloc, min_size)`.
    ///
    /// The growth bookkeeping and the allocation-failure path are not
    /// observable in Rust: `Vec` either succeeds or aborts. The buffer holds
    /// `num_packets` u32 entries, exactly like the C array.
    fn alloc_packet_sizes(&mut self, num_packets: usize) {
        self.packet_sizes.clear();
        self.packet_sizes.resize(num_packets, 0);
    }
}

impl InputFormat for PmpDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "pmp"
    }

    fn long_name(&self) -> &'static str {
        "Playstation Portable PMP"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.index.clear();
        self.packet_sizes.clear();
        self.cur_stream = 0;
        self.current_packet = 0;
        self.audio_packets = 0;

        let fsize = io.avio_size();

        let vst = ctx.new_stream();
        vst.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        let _ = io.avio_seek(8, 0);
        match avio_rl32(io) {
            0 => vst.codecpar.codec_id = AV_CODEC_ID_MPEG4,
            1 => vst.codecpar.codec_id = AV_CODEC_ID_H264,
            _ => {
                // "Unsupported video format": codec_id stays NONE.
            }
        }
        let index_cnt = avio_rl32(io);
        vst.codecpar.width = avio_rl32(io) as i32;
        vst.codecpar.height = avio_rl32(io) as i32;

        let tb_num = avio_rl32(io);
        let tb_den = avio_rl32(io);
        vst.time_base = set_pts_info(tb_num, tb_den);
        vst.nb_frames = i64::from(index_cnt);
        vst.duration = i64::from(index_cnt);

        let mut audio_codec_id = AV_CODEC_ID_NONE;
        match avio_rl32(io) {
            0 => audio_codec_id = AV_CODEC_ID_MP3,
            1 => {
                // "AAC not yet correctly supported"
                audio_codec_id = AV_CODEC_ID_AAC;
            }
            _ => {
                // "Unsupported audio format": codec_id stays NONE.
            }
        }
        self.num_streams = avio_rl16(io) as i32 + 1;
        let _ = io.avio_seek(10, 1);
        let srate = avio_rl32(io) as i32;
        let channels = avio_rl32(io) as i32 + 1;

        // pos = avio_tell(pb) + 4LL * index_cnt;
        let mut pos: i64 = io.avio_tell() + 4 * i64::from(index_cnt);
        for i in 0..index_cnt {
            let size_word = avio_rl32(io);
            let flags = if size_word & 1 != 0 {
                AVINDEX_KEYFRAME
            } else {
                0
            };
            if io.avio_eof() {
                // "Encountered EOF while reading index."
                return Err(AVERROR_INVALIDDATA);
            }
            let size = (size_word >> 1) as i32;
            if size < 9 + 4 * self.num_streams {
                // "Packet too small"
                return Err(AVERROR_INVALIDDATA);
            }
            self.index.push(PmpIndexEntry {
                pos,
                timestamp: i64::from(i),
                size,
                flags,
            });
            pos += i64::from(size);
            if fsize > 0 && i == 0 && pos > fsize {
                // "File ends before first packet"
                return Err(AVERROR_INVALIDDATA);
            }
        }

        for _ in 1..self.num_streams {
            let ast = ctx.new_stream();
            ast.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            ast.codecpar.codec_id = audio_codec_id;
            ast.codecpar.ch_layout.nb_channels = channels;
            ast.codecpar.sample_rate = srate;
            ast.time_base = set_pts_info(1, srate as u32);
        }

        ctx.format_name = "pmp".to_string();
        ctx.format_long_name = "Playstation Portable PMP".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
        if self.cur_stream == 0 {
            self.audio_packets = i32::from(avio_r8(io));
            if self.audio_packets == 0 {
                // "No audio packets."
                return Err(AVERROR_INVALIDDATA);
            }
            let num_packets = (self.num_streams - 1) * self.audio_packets + 1;
            let _ = io.avio_seek(8, 1);
            self.current_packet = 0;
            self.alloc_packet_sizes(num_packets as usize);
            for slot in &mut self.packet_sizes {
                *slot = avio_rl32(io);
            }
        }

        let size = self.packet_sizes[self.current_packet as usize];
        let mut pkt = match av_get_packet(io, size as i32) {
            Ok(p) => p,
            Err(e) => {
                // av_get_packet() failed: ret is the error, stream_index is
                // left untouched, but the rotation below still happens.
                self.rotate_stream();
                return Err(e);
            }
        };
        pkt.stream_index = self.cur_stream;
        self.rotate_stream();
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        _ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        self.cur_stream = 0;
        // pmp_seek() falls back on the default seek by returning -1.
        Err(-1)
    }
}

impl PmpDemuxer {
    /// Stream rotation at the end of `pmp_packet()`.
    fn rotate_stream(&mut self) {
        if self.audio_packets != 0 && self.current_packet % self.audio_packets == 0 {
            self.cur_stream = (self.cur_stream + 1) % self.num_streams;
        }
        self.current_packet += 1;
    }
}
