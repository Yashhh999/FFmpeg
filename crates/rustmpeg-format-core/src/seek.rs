//! `libavformat/seek.c` -- seeking and index-related functions (FFmpeg
//! release/9.1).
//!
//! Ported literally:
//! - [`AVIndexEntry`] (the C `int flags:2; int size:30` bitfields are modelled
//!   with explicit sign extension), [`AVINDEX_KEYFRAME`],
//!   [`AVINDEX_DISCARD_FRAME`]
//! - [`avpriv_update_cur_dts`], [`ff_reduce_index`],
//!   [`ff_add_index_entry`], [`av_add_index_entry`],
//!   [`ff_index_search_timestamp`], [`av_index_search_timestamp`],
//!   [`avformat_index_get_entries_count`], [`avformat_index_get_entry`],
//!   [`avformat_index_get_entry_from_timestamp`]
//! - [`ff_find_last_ts`], [`ff_gen_search`], [`ff_seek_frame_binary`]
//! - [`seek_frame_byte`], [`seek_frame_generic`], [`seek_frame_internal`],
//!   [`av_seek_frame`], [`avformat_seek_file`]
//! - [`ff_read_frame_flush`], [`avformat_flush`], [`ff_rescale_interval`]
//! - [`ff_configure_buffers_for_index`]
//! - [`av_find_default_stream_index`] (defined in `libavformat/avformat.c`,
//!   included here because `seek_frame_internal` calls it)
//! - [`avformat_queue_attached_pictures`] (defined in
//!   `libavformat/demux_utils.c`, called by `av_seek_frame` /
//!   `avformat_seek_file`)
//!
//! # Rust model
//!
//! * The `AVFormatContext`/`AVStream`/`FFStream` structures are reduced to
//!   [`SeekContext`] / [`SeekStream`], which carry exactly the fields these
//!   functions read (the same modelling approach as `demux.rs`). `AVStream`
//!   and `FFStream` are merged like in `aviobuf.rs`'s `AVIOContext`.
//! * `AVFormatContext.pb` is the `io` argument ([`SeekIo`]); the demuxer
//!   vtable (`read_seek`, `read_seek2`, `read_timestamp`, `av_read_frame`) is
//!   the [`SeekFormat`] trait. The C `read_timestamp` callback reaches
//!   `s->pb` directly, so the port passes the IO context to it explicitly.
//! * [`SeekIo`] is the subset of `AVIOContext` used here (`avio_seek`,
//!   `avio_read`, `avio_size`); it is implemented for [`AVIOContext`],
//!   [`crate::avio::MemoryIo`] and [`crate::avio::FileIo`].
//! * `av_assert0` is `assert!`, `av_assert1` is `debug_assert!`.
//! * `av_log()` output is not modelled.
//!
//! # Documented skips
//!
//! * `AVIndexEntry`'s bitfields: a 2-bit signed `flags` and 30-bit signed
//!   `size` are stored sign-extended, so `size = 0x3FFFFFFF` reads back as
//!   -1 exactly like GCC's `int size:30`. `sizeof(AVIndexEntry)` is 24 bytes
//!   on the 64-bit targets this workspace builds for.
//! * `ff_flush_packet_queue` frees the three packet lists; here they are
//!   `VecDeque<AVPacket>` cleared in [`ff_read_frame_flush`] (the raw packet
//!   buffer size is reset too).
//! * `sti->parser` (an `AVCodecParserContext *`) is modelled by the
//!   `SeekStream::parser` boolean: closing the parser is setting it false.
//! * `avformat_queue_attached_pictures` queues `AVStream.attached_pic`
//!   references into the raw packet buffer; [`SeekStream::attached_pic`] is
//!   an owned `AVPacket` whose `Clone` is the C `av_packet_ref` (the payload
//!   is an `Arc` buffer).
//! * C undefined behaviour is replaced by defined Rust behaviour where it is
//!   reachable from the literal control flow: out-of-bounds `AVIndexEntry`
//!   reads in [`ff_index_search_timestamp`] / [`ff_seek_frame_binary`] see a
//!   zeroed entry, signed overflow uses `wrapping_*` (two's-complement, what
//!   GCC emits), and `ff_reduce_index` compares `2*i < nb` in `i64` instead
//!   of overflowing `int`. In-range inputs are identical to C.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::return_self_not_must_use,
    clippy::missing_panics_doc,
    clippy::doc_markdown,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools,
    clippy::manual_range_contains
)]

use std::collections::VecDeque;

use rustmpeg_util::error::averror;
use rustmpeg_util::mem::av_max_alloc_get;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVPacket, AVRational, AvRounding, av_rescale, av_rescale_q, av_rescale_rnd_raw,
};

use crate::avio::{AVSEEK_FLAG_ANY, AVSEEK_FLAG_BACKWARD, AVSEEK_FLAG_BYTE};
use crate::aviobuf::{AVIOContext, SEEK_SET};
use crate::context::{AV_TIME_BASE, AV_TIME_BASE_Q};
use crate::demux::{MAX_REORDER_DELAY, RELATIVE_TS_BASE, is_relative, pts_wrap_behavior};
use crate::format::{AVFMT_NO_BYTE_SEEK, AVFMT_NOBINSEARCH, AVFMT_NOGENSEARCH, media_type};
use crate::url::{UrlProtocolRegistry, avio_find_protocol_name};

/// `AVINDEX_KEYFRAME`.
pub const AVINDEX_KEYFRAME: i32 = 0x0001;
/// `AVINDEX_DISCARD_FRAME`.
pub const AVINDEX_DISCARD_FRAME: i32 = 0x0002;

/// `sizeof(AVIndexEntry)` on the 64-bit targets of this workspace
/// (`int64_t pos; int64_t timestamp; int flags:2; int size:30; int
/// min_distance;`): 24 bytes, because the two bitfields share one `int`.
///
/// This is the C size used for the allocation bookkeeping; the Rust
/// [`AVIndexEntry`] stores the bitfields as two separate `i32`s (32 bytes) and
/// only models the C bitfield semantics through sign extension.
pub const AV_INDEX_ENTRY_SIZE: usize = 24;

/// `AV_PKT_FLAG_KEY` (rustmpeg-util's `pkt_flag::KEY`).
const AV_PKT_FLAG_KEY: i32 = rustmpeg_util::frame::pkt_flag::KEY;

/// `AV_CODEC_ID_CDGRAPHICS`.
const AV_CODEC_ID_CDGRAPHICS: i32 = rustmpeg_codec_core::codec_id::AV_CODEC_ID_CDGRAPHICS;

/// `AVDISCARD_ALL`.
const AVDISCARD_ALL: i32 = rustmpeg_codec_core::avcodec::AVDISCARD_ALL as i32;

/// `AV_DISPOSITION_ATTACHED_PIC`.
const AV_DISPOSITION_ATTACHED_PIC: i32 = crate::context::disposition::ATTACHED_PIC;

/// `AVERROR(EAGAIN)` (11 on the targets of this workspace).
const AVERROR_EAGAIN: i32 = averror(11);

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = averror(22);

/// `AVIndexEntry`: one entry of a stream's index.
///
/// C declares `int flags:2; int size:30;`. Both are signed bitfields, so an
/// assignment is truncated to the field width and sign-extended on read:
/// `size = 0x3FFFFFFF` reads back as -1. The port reproduces that by
/// sign-extending in [`AVIndexEntry::set_flags`] / [`AVIndexEntry::set_size`]
/// (the public fields hold the already sign-extended values).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVIndexEntry {
    /// `pos`: byte position.
    pub pos: i64,
    /// `timestamp`: in `AVStream.time_base` units.
    pub timestamp: i64,
    /// `flags`: 2-bit signed bitfield value (sign-extended).
    pub flags: i32,
    /// `size`: 30-bit signed bitfield value (sign-extended).
    pub size: i32,
    /// `min_distance`: minimum distance to the previous keyframe.
    pub min_distance: i32,
}

/// C bitfield truncation + sign extension: `((v << (32-bits)) >> (32-bits))`
/// with arithmetic shifts.
#[inline]
const fn sign_extend_bitfield(v: i32, bits: u32) -> i32 {
    (v.wrapping_shl(32 - bits)) >> (32 - bits)
}

impl AVIndexEntry {
    /// Assign the `int flags:2` bitfield.
    pub fn set_flags(&mut self, flags: i32) {
        self.flags = sign_extend_bitfield(flags, 2);
    }

    /// Assign the `int size:30` bitfield.
    pub fn set_size(&mut self, size: i32) {
        self.size = sign_extend_bitfield(size, 30);
    }
}

/// `AVStream` + `FFStream` fields read by seek.c (merged like `AVIOContext`).
#[allow(non_snake_case)]
#[derive(Debug, Clone)]
pub struct SeekStream {
    // ---- AVStream (public) ----
    /// `index`.
    pub index: i32,
    /// `time_base`.
    pub time_base: AVRational,
    /// `codecpar->codec_type` (`AVMediaType`).
    pub codec_type: i32,
    /// `codecpar->codec_id`.
    pub codec_id: i32,
    /// `codecpar->width`.
    pub width: i32,
    /// `codecpar->height`.
    pub height: i32,
    /// `codecpar->sample_rate`.
    pub sample_rate: i32,
    /// `disposition` (`AV_DISPOSITION_*`).
    pub disposition: i32,
    /// `discard` (`AVDiscard`).
    pub discard: i32,
    /// `attached_pic`.
    pub attached_pic: AVPacket,
    /// `pts_wrap_bits`.
    pub pts_wrap_bits: i32,
    /// `pts_wrap_behavior` (`AV_PTS_WRAP_*`).
    pub pts_wrap_behavior: i32,
    /// `pts_wrap_reference`.
    pub pts_wrap_reference: i64,

    // ---- FFStream (private) ----
    /// `index_entries` (the allocation is `index_entries_allocated_size`
    /// bytes; the Vec length models that allocation in entries).
    pub index_entries: Vec<AVIndexEntry>,
    /// `nb_index_entries`.
    pub nb_index_entries: i32,
    /// `index_entries_allocated_size` in bytes (0 = the C NULL pointer).
    pub index_entries_allocated_size: u32,
    /// `cur_dts`.
    pub cur_dts: i64,
    /// `first_dts`.
    pub first_dts: i64,
    /// `last_IP_pts`.
    pub last_IP_pts: i64,
    /// `last_dts_for_order_check`.
    pub last_dts_for_order_check: i64,
    /// `pts_buffer[MAX_REORDER_DELAY + 1]`.
    pub pts_buffer: [i64; MAX_REORDER_DELAY + 1],
    /// `probe_packets`.
    pub probe_packets: i32,
    /// `skip_samples`.
    pub skip_samples: i64,
    /// `codec_info_nb_frames`.
    pub codec_info_nb_frames: i32,
    /// `parser != NULL`.
    pub parser: bool,
}

impl SeekStream {
    /// A stream as created by `avformat_new_stream()` for a demuxer:
    /// MPEG-like `1/90000` time base, `cur_dts = RELATIVE_TS_BASE`, all
    /// timestamps `AV_NOPTS_VALUE`.
    #[must_use]
    pub fn new(index: i32) -> Self {
        Self {
            index,
            time_base: AVRational::new(1, 90000),
            codec_type: media_type::UNKNOWN,
            codec_id: rustmpeg_codec_core::codec_id::AV_CODEC_ID_NONE,
            width: 0,
            height: 0,
            sample_rate: 0,
            disposition: 0,
            discard: 0,
            attached_pic: AVPacket::default(),
            pts_wrap_bits: 33,
            pts_wrap_behavior: pts_wrap_behavior::IGNORE,
            pts_wrap_reference: AV_NOPTS_VALUE,
            index_entries: Vec::new(),
            nb_index_entries: 0,
            index_entries_allocated_size: 0,
            cur_dts: RELATIVE_TS_BASE,
            first_dts: AV_NOPTS_VALUE,
            last_IP_pts: AV_NOPTS_VALUE,
            last_dts_for_order_check: AV_NOPTS_VALUE,
            pts_buffer: [AV_NOPTS_VALUE; MAX_REORDER_DELAY + 1],
            probe_packets: 2500,
            skip_samples: 0,
            codec_info_nb_frames: 0,
            parser: false,
        }
    }

    /// `avformat_index_get_entries_count()` body.
    #[must_use]
    pub fn nb_index_entries(&self) -> i32 {
        self.nb_index_entries
    }
}

impl Default for SeekStream {
    fn default() -> Self {
        Self::new(0)
    }
}

/// `AVFormatContext` + `FFFormatContext` fields read by seek.c (merged).
#[derive(Debug)]
pub struct SeekContext {
    /// `streams`.
    pub streams: Vec<SeekStream>,
    /// `max_index_size` (option default 1 MiB).
    pub max_index_size: i32,
    /// `max_probe_packets` (option default 2500).
    pub max_probe_packets: i32,
    /// `si->data_offset`.
    pub data_offset: i64,
    /// `seek2any`.
    pub seek2any: i32,
    /// `io_repositioned`.
    pub io_repositioned: bool,
    /// `s->url`.
    pub url: String,
    /// `si->packet_buffer`.
    pub packet_buffer: VecDeque<AVPacket>,
    /// `fci->parse_queue`.
    pub parse_queue: VecDeque<AVPacket>,
    /// `fci->raw_packet_buffer`.
    pub raw_packet_buffer: VecDeque<AVPacket>,
    /// `fci->raw_packet_buffer_size`.
    pub raw_packet_buffer_size: i64,
    /// `si->pkt` (reused by `seek_frame_generic`).
    pub pkt: AVPacket,
}

impl SeekContext {
    /// A context with the AVFormatContext option defaults that seek.c uses.
    #[must_use]
    pub fn new() -> Self {
        Self {
            streams: Vec::new(),
            max_index_size: 1 << 20,
            max_probe_packets: 2500,
            data_offset: 0,
            seek2any: 0,
            io_repositioned: false,
            url: String::new(),
            packet_buffer: VecDeque::new(),
            parse_queue: VecDeque::new(),
            raw_packet_buffer: VecDeque::new(),
            raw_packet_buffer_size: 0,
            pkt: AVPacket::default(),
        }
    }

    /// `avformat_new_stream()` allocation part: append a stream with
    /// demuxer defaults and `probe_packets = max_probe_packets`.
    pub fn new_stream(&mut self) -> &mut SeekStream {
        let idx = self.streams.len() as i32;
        let mut st = SeekStream::new(idx);
        st.probe_packets = self.max_probe_packets;
        self.streams.push(st);
        self.streams.last_mut().unwrap()
    }
}

impl Default for SeekContext {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// IO subset (AVIOContext *pb)
// ---------------------------------------------------------------------------

/// The `AVIOContext` operations seek.c performs on `s->pb`
/// (`avio_seek`/`avio_read`/`avio_size`). Implemented for [`AVIOContext`],
/// [`crate::avio::MemoryIo`] and [`crate::avio::FileIo`].
pub trait SeekIo {
    /// `avio_seek()`; negative results are `AVERROR` codes.
    fn seek(&mut self, offset: i64, whence: i32) -> i64;
    /// `avio_read()`; negative results are `AVERROR` codes.
    fn read(&mut self, buf: &mut [u8]) -> i32;
    /// `avio_size()`; negative on error.
    fn size(&mut self) -> i64;
}

impl<O> SeekIo for AVIOContext<O> {
    fn seek(&mut self, offset: i64, whence: i32) -> i64 {
        self.avio_seek(offset, whence)
    }
    fn read(&mut self, buf: &mut [u8]) -> i32 {
        self.avio_read(buf)
    }
    fn size(&mut self) -> i64 {
        self.avio_size()
    }
}

impl SeekIo for crate::avio::MemoryIo {
    fn seek(&mut self, offset: i64, whence: i32) -> i64 {
        use crate::avio::AvioRead;
        match AvioRead::avio_seek(self, offset, whence) {
            Ok(p) => p,
            Err(e) => i64::from(e),
        }
    }
    fn read(&mut self, buf: &mut [u8]) -> i32 {
        use crate::avio::AvioRead;
        match AvioRead::avio_read(self, buf) {
            Ok(n) => n as i32,
            Err(e) => e,
        }
    }
    fn size(&mut self) -> i64 {
        use crate::avio::AvioRead;
        AvioRead::avio_size(self)
    }
}

impl SeekIo for crate::avio::FileIo {
    fn seek(&mut self, offset: i64, whence: i32) -> i64 {
        use crate::avio::AvioRead;
        match AvioRead::avio_seek(self, offset, whence) {
            Ok(p) => p,
            Err(e) => i64::from(e),
        }
    }
    fn read(&mut self, buf: &mut [u8]) -> i32 {
        use crate::avio::AvioRead;
        match AvioRead::avio_read(self, buf) {
            Ok(n) => n as i32,
            Err(e) => e,
        }
    }
    fn size(&mut self) -> i64 {
        use crate::avio::AvioRead;
        AvioRead::avio_size(self)
    }
}

// ---------------------------------------------------------------------------
// Format vtable subset (AVInputFormat)
// ---------------------------------------------------------------------------

/// Which of the C `AVInputFormat` callbacks are non-NULL.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SeekCaps {
    /// `read_seek`.
    pub read_seek: bool,
    /// `read_seek2`.
    pub read_seek2: bool,
    /// `read_timestamp`.
    pub read_timestamp: bool,
    /// `read_packet` (only `av_read_frame` matters, modelled as a callback).
    pub read_packet: bool,
}

/// The `AVInputFormat` vtable functions seek.c calls, plus
/// `av_read_frame()` for the generic seek path.
///
/// Every method receives the [`SeekContext`] (the C `AVFormatContext *s`) and
/// the IO context (C reaches it as `s->pb`). [`SeekFormat::caps`] mirrors the
/// NULL checks on the C function pointers.
pub trait SeekFormat {
    /// Which callbacks are present.
    fn caps(&self) -> SeekCaps {
        SeekCaps::default()
    }

    /// `s->iformat->flags` (only the `AVFMT_NO*` bits are consulted).
    fn iformat_flags(&self) -> i32 {
        0
    }

    /// `read_seek()`.
    fn read_seek(
        &mut self,
        _s: &mut SeekContext,
        _io: &mut dyn SeekIo,
        _stream_index: i32,
        _timestamp: i64,
        _flags: i32,
    ) -> i32 {
        -1
    }

    /// `read_seek2()`.
    fn read_seek2(
        &mut self,
        _s: &mut SeekContext,
        _io: &mut dyn SeekIo,
        _stream_index: i32,
        _min_ts: i64,
        _ts: i64,
        _max_ts: i64,
        _flags: i32,
    ) -> i32 {
        -1
    }

    /// `read_timestamp()`: update `pos` in place, return the timestamp.
    fn read_timestamp(
        &mut self,
        _s: &mut SeekContext,
        _io: &mut dyn SeekIo,
        _stream_index: i32,
        _pos: &mut i64,
        _pos_limit: i64,
    ) -> i64 {
        AV_NOPTS_VALUE
    }

    /// `av_read_frame()`: return a packet (`>= 0`), `AVERROR(EAGAIN)`, or a
    /// negative error/EOF.
    fn read_packet(
        &mut self,
        _s: &mut SeekContext,
        _io: &mut dyn SeekIo,
        _pkt: &mut AVPacket,
    ) -> i32 {
        rustmpeg_util::error::AVERROR_EOF
    }
}

// ---------------------------------------------------------------------------
// timestamp wrap (same logic as demux.rs's ff_wrap_timestamp)
// ---------------------------------------------------------------------------

/// `wrap_timestamp()` for a [`SeekStream`] (demux.rs's version takes a
/// `DemuxStream`; the control flow is identical).
#[must_use]
pub fn ff_wrap_timestamp(st: &SeekStream, timestamp: i64) -> i64 {
    if st.pts_wrap_behavior != pts_wrap_behavior::IGNORE
        && st.pts_wrap_bits < 64
        && st.pts_wrap_reference != AV_NOPTS_VALUE
        && timestamp != AV_NOPTS_VALUE
    {
        if st.pts_wrap_behavior == pts_wrap_behavior::ADD_OFFSET
            && timestamp < st.pts_wrap_reference
        {
            return timestamp.wrapping_add((1u64 << st.pts_wrap_bits) as i64);
        } else if st.pts_wrap_behavior == pts_wrap_behavior::SUB_OFFSET
            && timestamp >= st.pts_wrap_reference
        {
            return timestamp.wrapping_sub((1u64 << st.pts_wrap_bits) as i64);
        }
    }
    timestamp
}

// ---------------------------------------------------------------------------
// index helpers
// ---------------------------------------------------------------------------

/// `avpriv_update_cur_dts()`: set every stream's `cur_dts` to `timestamp`
/// (a `ref_st` timestamp) rescaled into that stream's time base.
pub fn avpriv_update_cur_dts(s: &mut SeekContext, ref_st_index: usize, timestamp: i64) {
    let ref_tb = s.streams[ref_st_index].time_base;
    for st in &mut s.streams {
        st.cur_dts = av_rescale(
            timestamp,
            i64::from(st.time_base.den) * i64::from(ref_tb.num),
            i64::from(st.time_base.num) * i64::from(ref_tb.den),
        );
    }
}

/// `ff_reduce_index()`: halve the index keeping every other entry when it
/// grows past `max_index_size`.
pub fn ff_reduce_index(s: &mut SeekContext, stream_index: usize) {
    // C: unsigned max_entries = s->max_index_size / sizeof(AVIndexEntry);
    let max_entries = (s.max_index_size / AV_INDEX_ENTRY_SIZE as i32) as u32;
    let st = &mut s.streams[stream_index];

    if st.nb_index_entries as u32 >= max_entries {
        let mut i: i32 = 0;
        // C: for (i = 0; 2 * i < sti->nb_index_entries; i++)
        // The product overflows int for huge indexes; compared in i64 here.
        while 2 * i64::from(i) < i64::from(st.nb_index_entries) {
            st.index_entries[i as usize] = st.index_entries[(2 * i64::from(i)) as usize];
            i += 1;
        }
        st.nb_index_entries = i;
    }
}

/// `av_fast_realloc()` for the index-entry array: grow the allocation to at
/// least `min_size` bytes using the upstream `min_size + min_size/16 + 32`
/// slack. Returns false on the C `NULL`/`*size = 0` failure path.
fn fast_realloc_index_entries(
    entries: &mut Vec<AVIndexEntry>,
    allocated_size: &mut u32,
    min_size: usize,
) -> bool {
    if min_size <= *allocated_size as usize {
        return true;
    }
    let max_size = av_max_alloc_get().min(u32::MAX as usize);
    if min_size > max_size {
        *allocated_size = 0;
        return false;
    }
    let min_size = max_size.min(
        min_size
            .wrapping_add(min_size / 16)
            .wrapping_add(32)
            .max(min_size),
    );
    *allocated_size = min_size as u32;
    entries.resize(min_size / AV_INDEX_ENTRY_SIZE, AVIndexEntry::default());
    true
}

/// `ff_add_index_entry()`: insert (or update) an index entry.
///
/// The C `AVIndexEntry **index_entries`, `int *nb_index_entries` and
/// `unsigned *index_entries_allocated_size` are the three `&mut` arguments;
/// the C `NULL` allocation is `entries.is_empty()` with
/// `allocated_size == 0`.
pub fn ff_add_index_entry(
    index_entries: &mut Vec<AVIndexEntry>,
    nb_index_entries: &mut i32,
    index_entries_allocated_size: &mut u32,
    pos: i64,
    mut timestamp: i64,
    size: i32,
    mut distance: i32,
    flags: i32,
) -> i32 {
    if (*nb_index_entries as u32).wrapping_add(1) >= u32::MAX / AV_INDEX_ENTRY_SIZE as u32 {
        return -1;
    }

    if timestamp == AV_NOPTS_VALUE {
        return AVERROR_EINVAL;
    }

    if size < 0 || size > 0x3FFF_FFFF {
        return AVERROR_EINVAL;
    }

    if is_relative(timestamp) {
        timestamp = timestamp.wrapping_sub(RELATIVE_TS_BASE);
    }

    // C: (*nb_index_entries + 1) * sizeof(AVIndexEntry), with the int sum
    // wrapping and the result converted to size_t (so negative counts become
    // huge sizes and fail the av_fast_realloc check).
    let min_size = (((*nb_index_entries).wrapping_add(1) as i64) as u64 as usize)
        .wrapping_mul(AV_INDEX_ENTRY_SIZE);
    if !fast_realloc_index_entries(index_entries, index_entries_allocated_size, min_size) {
        return -1;
    }

    let mut index =
        ff_index_search_timestamp(index_entries, *nb_index_entries, timestamp, AVSEEK_FLAG_ANY);
    if index < 0 {
        index = *nb_index_entries;
        *nb_index_entries = (*nb_index_entries).wrapping_add(1);
        if index < 0 {
            // C reads entries[negative] (UB) for a negative count; reject.
            return -1;
        }
        assert!(index == 0 || index_entry(index_entries, index - 1).timestamp < timestamp);
    } else {
        let ie = index_entry(index_entries, index);
        if ie.timestamp != timestamp {
            if ie.timestamp <= timestamp {
                return -1;
            }
            // memmove(entries + index + 1, entries + index,
            //         sizeof(AVIndexEntry) * (*nb_index_entries - index));
            let nb = usize::try_from(*nb_index_entries).unwrap_or(0);
            let idx = index as usize;
            if index_entries.len() <= nb {
                index_entries.resize(nb + 1, AVIndexEntry::default());
            }
            for i in (idx..nb).rev() {
                index_entries[i + 1] = index_entries[i];
            }
            *nb_index_entries += 1;
        } else if ie.pos == pos && distance < ie.min_distance {
            // do not reduce the distance
            distance = ie.min_distance;
        }
    }

    if index_entries.len() <= index as usize {
        index_entries.resize(index as usize + 1, AVIndexEntry::default());
    }
    let ie = &mut index_entries[index as usize];
    ie.pos = pos;
    ie.timestamp = timestamp;
    ie.min_distance = distance;
    ie.set_size(size);
    ie.set_flags(flags);

    index
}

/// `av_add_index_entry()`: wraps the timestamp and adds it to the stream.
pub fn av_add_index_entry(
    st: &mut SeekStream,
    pos: i64,
    timestamp: i64,
    size: i32,
    distance: i32,
    flags: i32,
) -> i32 {
    let timestamp = ff_wrap_timestamp(st, timestamp);
    ff_add_index_entry(
        &mut st.index_entries,
        &mut st.nb_index_entries,
        &mut st.index_entries_allocated_size,
        pos,
        timestamp,
        size,
        distance,
        flags,
    )
}

/// Zeroed entry for the C out-of-bounds read (see module docs).
fn index_entry(entries: &[AVIndexEntry], index: i32) -> AVIndexEntry {
    entries
        .get(usize::try_from(index).unwrap_or(usize::MAX))
        .copied()
        .unwrap_or_default()
}

/// `ff_index_search_timestamp()`: binary search for `wanted_timestamp`.
///
/// Returns the index, or -1 when nothing matches. `AVSEEK_FLAG_BACKWARD`
/// selects the last entry `<= wanted`, otherwise the first `>= wanted`;
/// without `AVSEEK_FLAG_ANY` non-keyframe entries are skipped.
#[must_use]
pub fn ff_index_search_timestamp(
    entries: &[AVIndexEntry],
    nb_entries: i32,
    wanted_timestamp: i64,
    flags: i32,
) -> i32 {
    let mut a: i32 = -1;
    let mut b: i32 = nb_entries;

    // Optimize appending index entries at the end.
    if b != 0 && index_entry(entries, b - 1).timestamp < wanted_timestamp {
        a = b - 1;
    }

    while b - a > 1 {
        let mut m: i32 = (a + b) >> 1;

        // Search for the next non-discarded packet.
        while (index_entry(entries, m).flags & AVINDEX_DISCARD_FRAME) != 0
            && m < b
            && m < nb_entries - 1
        {
            m += 1;
            if m == b && index_entry(entries, m).timestamp >= wanted_timestamp {
                m = b - 1;
                break;
            }
        }

        let timestamp = index_entry(entries, m).timestamp;
        if timestamp >= wanted_timestamp {
            b = m;
        }
        if timestamp <= wanted_timestamp {
            a = m;
        }
    }
    let mut m: i32 = if flags & AVSEEK_FLAG_BACKWARD != 0 {
        a
    } else {
        b
    };

    if flags & AVSEEK_FLAG_ANY == 0 {
        while m >= 0 && m < nb_entries && (index_entry(entries, m).flags & AVINDEX_KEYFRAME) == 0 {
            m += if flags & AVSEEK_FLAG_BACKWARD != 0 {
                -1
            } else {
                1
            };
        }
    }

    if m == nb_entries { -1 } else { m }
}

/// `av_index_search_timestamp()`.
#[must_use]
pub fn av_index_search_timestamp(st: &SeekStream, wanted_timestamp: i64, flags: i32) -> i32 {
    ff_index_search_timestamp(
        &st.index_entries,
        st.nb_index_entries,
        wanted_timestamp,
        flags,
    )
}

/// `avformat_index_get_entries_count()`.
#[must_use]
pub fn avformat_index_get_entries_count(st: &SeekStream) -> i32 {
    st.nb_index_entries
}

/// `avformat_index_get_entry()`: `None` is the C `NULL`.
#[must_use]
pub fn avformat_index_get_entry(st: &SeekStream, idx: i32) -> Option<&AVIndexEntry> {
    if idx < 0 || idx >= st.nb_index_entries {
        return None;
    }
    st.index_entries.get(idx as usize)
}

/// `avformat_index_get_entry_from_timestamp()`: `None` is the C `NULL`.
#[must_use]
pub fn avformat_index_get_entry_from_timestamp(
    st: &SeekStream,
    wanted_timestamp: i64,
    flags: i32,
) -> Option<&AVIndexEntry> {
    let idx = ff_index_search_timestamp(
        &st.index_entries,
        st.nb_index_entries,
        wanted_timestamp,
        flags,
    );
    if idx < 0 {
        return None;
    }
    st.index_entries.get(idx as usize)
}

// ---------------------------------------------------------------------------
// binary search seeking
// ---------------------------------------------------------------------------

/// `read_timestamp()`: call the demuxer and wrap the result for the stream.
fn read_timestamp(
    s: &mut SeekContext,
    io: &mut dyn SeekIo,
    fmt: &mut dyn SeekFormat,
    stream_index: i32,
    ppos: &mut i64,
    pos_limit: i64,
) -> i64 {
    let mut ts = fmt.read_timestamp(s, io, stream_index, ppos, pos_limit);
    if stream_index >= 0 {
        ts = ff_wrap_timestamp(&s.streams[stream_index as usize], ts);
    }
    ts
}

/// `ff_seek_frame_binary()`: binary search using the demuxer's
/// `read_timestamp`, then seek the IO and reset demuxer state.
pub fn ff_seek_frame_binary(
    s: &mut SeekContext,
    stream_index: i32,
    target_ts: i64,
    flags: i32,
    io: &mut dyn SeekIo,
    fmt: &mut dyn SeekFormat,
) -> i32 {
    if stream_index < 0 {
        return -1;
    }

    let mut pos_min: i64 = 0;
    let mut pos_max: i64 = 0;
    let mut pos_limit: i64 = -1;
    let mut ts_min: i64 = AV_NOPTS_VALUE;
    let mut ts_max: i64 = AV_NOPTS_VALUE;

    let si = stream_index as usize;
    // C: if (sti->index_entries) -- non-NULL allocation.
    if s.streams[si].index_entries_allocated_size != 0 {
        let mut index =
            av_index_search_timestamp(&s.streams[si], target_ts, flags | AVSEEK_FLAG_BACKWARD);
        index = index.max(0);
        let e = index_entry(&s.streams[si].index_entries, index);

        if e.timestamp <= target_ts || e.pos == i64::from(e.min_distance) {
            pos_min = e.pos;
            ts_min = e.timestamp;
        } else {
            debug_assert_eq!(index, 0);
        }

        let index =
            av_index_search_timestamp(&s.streams[si], target_ts, flags & !AVSEEK_FLAG_BACKWARD);
        assert!(index < s.streams[si].nb_index_entries);
        if index >= 0 {
            let e = index_entry(&s.streams[si].index_entries, index);
            debug_assert!(e.timestamp >= target_ts);
            pos_max = e.pos;
            ts_max = e.timestamp;
            pos_limit = pos_max.wrapping_sub(i64::from(e.min_distance));
        }
    }

    let (pos, ts) = ff_gen_search(
        s,
        stream_index,
        target_ts,
        pos_min,
        pos_max,
        pos_limit,
        ts_min,
        ts_max,
        flags,
        io,
        fmt,
    );
    if pos < 0 {
        return -1;
    }

    // do the seek
    let ret = io.seek(pos, SEEK_SET);
    if ret < 0 {
        return ret as i32;
    }

    ff_read_frame_flush(s);
    avpriv_update_cur_dts(s, si, ts);

    0
}

/// `ff_find_last_ts()`: locate the last timestamp/position by probing
/// backwards in growing steps, then forwards. `ts`/`pos` are the C
/// `int64_t *ts`/`int64_t *pos` out parameters (NULL is not used by seek.c).
pub fn ff_find_last_ts(
    s: &mut SeekContext,
    stream_index: i32,
    io: &mut dyn SeekIo,
    fmt: &mut dyn SeekFormat,
    ts: &mut i64,
    pos: &mut i64,
) -> i32 {
    let mut step: i64 = 1024;
    let filesize = io.size();
    let mut pos_max: i64 = filesize.wrapping_sub(1);
    let mut ts_max: i64;
    loop {
        let limit = pos_max;
        pos_max = 0.max(pos_max.wrapping_sub(step));
        ts_max = read_timestamp(s, io, fmt, stream_index, &mut pos_max, limit);
        step = step.wrapping_add(step);
        // C: } while (ts_max == AV_NOPTS_VALUE && 2*limit > step);
        if !(ts_max == AV_NOPTS_VALUE && 2i64.wrapping_mul(limit) > step) {
            break;
        }
    }
    if ts_max == AV_NOPTS_VALUE {
        return -1;
    }

    loop {
        let mut tmp_pos = pos_max.wrapping_add(1);
        let tmp_ts = read_timestamp(s, io, fmt, stream_index, &mut tmp_pos, i64::MAX);
        if tmp_ts == AV_NOPTS_VALUE {
            break;
        }
        assert!(tmp_pos > pos_max);
        ts_max = tmp_ts;
        pos_max = tmp_pos;
        if tmp_pos >= filesize {
            break;
        }
    }

    *ts = ts_max;
    *pos = pos_max;

    0
}

/// `ff_gen_search()`: interpolated/bisected search for `target_ts`.
///
/// Returns `(pos, ts)`; `pos < 0` means failure (the C `-1`/error return).
/// `pos_limit < pos_min` is the C initial `-1` "not initialized" state and is
/// only consulted after `ts_max` was discovered.
#[allow(clippy::too_many_arguments)]
pub fn ff_gen_search(
    s: &mut SeekContext,
    stream_index: i32,
    target_ts: i64,
    mut pos_min: i64,
    mut pos_max: i64,
    mut pos_limit: i64,
    mut ts_min: i64,
    mut ts_max: i64,
    flags: i32,
    io: &mut dyn SeekIo,
    fmt: &mut dyn SeekFormat,
) -> (i64, i64) {
    if ts_min == AV_NOPTS_VALUE {
        pos_min = s.data_offset;
        ts_min = read_timestamp(s, io, fmt, stream_index, &mut pos_min, i64::MAX);
        if ts_min == AV_NOPTS_VALUE {
            return (-1, 0);
        }
    }

    if ts_min >= target_ts {
        return (pos_min, ts_min);
    }

    if ts_max == AV_NOPTS_VALUE {
        let ret = ff_find_last_ts(s, stream_index, io, fmt, &mut ts_max, &mut pos_max);
        if ret < 0 {
            return (i64::from(ret), 0);
        }
        pos_limit = pos_max;
    }

    if ts_max <= target_ts {
        return (pos_max, ts_max);
    }

    assert!(ts_min < ts_max);

    let mut no_change = 0i32;
    while pos_min < pos_limit {
        assert!(pos_limit <= pos_max);

        let mut pos: i64;
        if no_change == 0 {
            let approximate_keyframe_distance = pos_max.wrapping_sub(pos_limit);
            // interpolate position (better than dichotomy)
            pos = av_rescale(
                target_ts.wrapping_sub(ts_min),
                pos_max.wrapping_sub(pos_min),
                ts_max.wrapping_sub(ts_min),
            )
            .wrapping_add(pos_min)
            .wrapping_sub(approximate_keyframe_distance);
        } else if no_change == 1 {
            // bisection if interpolation did not change min / max pos last time
            pos = (pos_min.wrapping_add(pos_limit)) >> 1;
        } else {
            // linear search if bisection failed, can only happen if there
            // are very few or no keyframes between min/max
            pos = pos_min;
        }
        if pos <= pos_min {
            pos = pos_min + 1;
        } else if pos > pos_limit {
            pos = pos_limit;
        }
        let start_pos = pos;

        // May pass pos_limit instead of -1.
        let ts = read_timestamp(s, io, fmt, stream_index, &mut pos, i64::MAX);
        if pos == pos_max {
            no_change += 1;
        } else {
            no_change = 0;
        }
        if ts == AV_NOPTS_VALUE {
            return (-1, 0);
        }
        if target_ts <= ts {
            pos_limit = start_pos.wrapping_sub(1);
            pos_max = pos;
            ts_max = ts;
        }
        if target_ts >= ts {
            pos_min = pos;
            ts_min = ts;
        }
    }

    let (pos, ts) = if flags & AVSEEK_FLAG_BACKWARD != 0 {
        (pos_min, ts_min)
    } else {
        (pos_max, ts_max)
    };
    (pos, ts)
}

// ---------------------------------------------------------------------------
// generic seeking
// ---------------------------------------------------------------------------

/// `seek_frame_byte()`: clamp a byte position to the payload range and seek.
pub fn seek_frame_byte(
    s: &mut SeekContext,
    _stream_index: i32,
    pos: i64,
    _flags: i32,
    io: &mut dyn SeekIo,
) -> i32 {
    let pos_min = s.data_offset;
    let pos_max = io.size().wrapping_sub(1);

    let pos = if pos < pos_min {
        pos_min
    } else if pos > pos_max {
        pos_max
    } else {
        pos
    };

    // C ignores avio_seek()'s return value here.
    let _ = io.seek(pos, SEEK_SET);

    s.io_repositioned = true;

    0
}

/// `seek_frame_generic()`: seek via the index, falling back to reading
/// packets until a keyframe past the target is found.
pub fn seek_frame_generic(
    s: &mut SeekContext,
    stream_index: i32,
    timestamp: i64,
    flags: i32,
    io: &mut dyn SeekIo,
    fmt: &mut dyn SeekFormat,
) -> i32 {
    let si = stream_index as usize;
    let mut index = av_index_search_timestamp(&s.streams[si], timestamp, flags);

    if index < 0
        && s.streams[si].nb_index_entries != 0
        && timestamp < index_entry(&s.streams[si].index_entries, 0).timestamp
    {
        return -1;
    }

    if index < 0 || index == s.streams[si].nb_index_entries - 1 {
        let mut nonkey = 0i32;

        if s.streams[si].nb_index_entries != 0 {
            let ie = index_entry(
                &s.streams[si].index_entries,
                s.streams[si].nb_index_entries - 1,
            );
            let ret = io.seek(ie.pos, SEEK_SET);
            if ret < 0 {
                return ret as i32;
            }
            s.io_repositioned = true;
            avpriv_update_cur_dts(s, si, ie.timestamp);
        } else {
            let ret = io.seek(s.data_offset, SEEK_SET);
            if ret < 0 {
                return ret as i32;
            }
            s.io_repositioned = true;
        }

        // av_packet_unref(pkt): an AVPacket is an owned value here.
        s.pkt = AVPacket::default();
        let mut pkt = std::mem::take(&mut s.pkt);
        loop {
            let read_status = loop {
                let r = fmt.read_packet(s, io, &mut pkt);
                if r == AVERROR_EAGAIN {
                    continue;
                }
                break r;
            };
            if read_status < 0 {
                break;
            }
            if stream_index == pkt.stream_index && pkt.dts > timestamp {
                if pkt.flags & AV_PKT_FLAG_KEY != 0 {
                    pkt = AVPacket::default();
                    break;
                }
                let old = nonkey;
                nonkey += 1;
                if old > 1000 && s.streams[si].codec_id != AV_CODEC_ID_CDGRAPHICS {
                    pkt = AVPacket::default();
                    break;
                }
            }
            pkt = AVPacket::default();
        }
        s.pkt = pkt;

        index = av_index_search_timestamp(&s.streams[si], timestamp, flags);
    }

    if index < 0 {
        return -1;
    }

    ff_read_frame_flush(s);
    if fmt.caps().read_seek && fmt.read_seek(s, io, stream_index, timestamp, flags) >= 0 {
        return 0;
    }

    let ie = index_entry(&s.streams[si].index_entries, index);
    let ret = io.seek(ie.pos, SEEK_SET);
    if ret < 0 {
        return ret as i32;
    }
    s.io_repositioned = true;
    avpriv_update_cur_dts(s, si, ie.timestamp);

    0
}

/// `seek_frame_internal()`: try the demuxer's seek, then binary search, then
/// the generic path.
pub fn seek_frame_internal(
    s: &mut SeekContext,
    stream_index: i32,
    timestamp: i64,
    flags: i32,
    io: &mut dyn SeekIo,
    fmt: &mut dyn SeekFormat,
) -> i32 {
    if flags & AVSEEK_FLAG_BYTE != 0 {
        if fmt.iformat_flags() & AVFMT_NO_BYTE_SEEK != 0 {
            return -1;
        }
        ff_read_frame_flush(s);
        return seek_frame_byte(s, stream_index, timestamp, flags, io);
    }

    let mut stream_index = stream_index;
    let mut timestamp = timestamp;
    if stream_index < 0 {
        stream_index = av_find_default_stream_index(s);
        if stream_index < 0 {
            return -1;
        }
        let tb = s.streams[stream_index as usize].time_base;
        // timestamp for default must be expressed in AV_TIME_BASE units
        timestamp = av_rescale(
            timestamp,
            i64::from(tb.den),
            AV_TIME_BASE * i64::from(tb.num),
        );
    }

    // first, we try the format specific seek
    let ret = if fmt.caps().read_seek {
        ff_read_frame_flush(s);
        fmt.read_seek(s, io, stream_index, timestamp, flags)
    } else {
        -1
    };
    if ret >= 0 {
        return 0;
    }

    if fmt.caps().read_timestamp && fmt.iformat_flags() & AVFMT_NOBINSEARCH == 0 {
        ff_read_frame_flush(s);
        ff_seek_frame_binary(s, stream_index, timestamp, flags, io, fmt)
    } else if fmt.iformat_flags() & AVFMT_NOGENSEARCH == 0 {
        ff_read_frame_flush(s);
        seek_frame_generic(s, stream_index, timestamp, flags, io, fmt)
    } else {
        -1
    }
}

/// `av_seek_frame()`.
pub fn av_seek_frame(
    s: &mut SeekContext,
    stream_index: i32,
    timestamp: i64,
    flags: i32,
    io: &mut dyn SeekIo,
    fmt: &mut dyn SeekFormat,
) -> i32 {
    if stream_index < -1 || stream_index >= s.streams.len() as i32 {
        return AVERROR_EINVAL;
    }

    let caps = fmt.caps();
    if caps.read_seek2 && !caps.read_seek {
        let mut min_ts = i64::MIN;
        let mut max_ts = i64::MAX;
        if flags & AVSEEK_FLAG_BACKWARD != 0 {
            max_ts = timestamp;
        } else {
            min_ts = timestamp;
        }
        return avformat_seek_file(
            s,
            stream_index,
            min_ts,
            timestamp,
            max_ts,
            flags & !AVSEEK_FLAG_BACKWARD,
            io,
            fmt,
        );
    }

    let mut ret = seek_frame_internal(s, stream_index, timestamp, flags, io, fmt);
    if ret >= 0 {
        ret = avformat_queue_attached_pictures(s);
    }
    ret
}

/// `avformat_seek_file()`: seek with an interval (`min_ts <= ts <= max_ts`).
pub fn avformat_seek_file(
    s: &mut SeekContext,
    stream_index: i32,
    min_ts: i64,
    ts: i64,
    max_ts: i64,
    flags: i32,
    io: &mut dyn SeekIo,
    fmt: &mut dyn SeekFormat,
) -> i32 {
    if min_ts > ts || max_ts < ts {
        return -1;
    }
    if stream_index < -1 || stream_index >= s.streams.len() as i32 {
        return AVERROR_EINVAL;
    }

    let mut flags = flags;
    if s.seek2any > 0 {
        flags |= AVSEEK_FLAG_ANY;
    }
    flags &= !AVSEEK_FLAG_BACKWARD;

    if fmt.caps().read_seek2 {
        ff_read_frame_flush(s);

        let mut stream_index = stream_index;
        let mut min_ts = min_ts;
        let mut ts = ts;
        let mut max_ts = max_ts;
        if stream_index == -1 && s.streams.len() == 1 {
            ff_rescale_interval(
                AV_TIME_BASE_Q,
                s.streams[0].time_base,
                &mut min_ts,
                &mut ts,
                &mut max_ts,
            );
            stream_index = 0;
        }

        let mut ret = fmt.read_seek2(s, io, stream_index, min_ts, ts, max_ts, flags);
        if ret >= 0 {
            ret = avformat_queue_attached_pictures(s);
        }
        return ret;
    }

    // Fall back on old API if new is not implemented but old is.
    // Note the old API has somewhat different semantics.
    let dir = if (ts as u64).wrapping_sub(min_ts as u64) > (max_ts as u64).wrapping_sub(ts as u64) {
        AVSEEK_FLAG_BACKWARD
    } else {
        0
    };
    let mut ret = av_seek_frame(s, stream_index, ts, flags | dir, io, fmt);
    if ret < 0 && ts != min_ts && max_ts != ts {
        ret = av_seek_frame(
            s,
            stream_index,
            if dir != 0 { max_ts } else { min_ts },
            flags | dir,
            io,
            fmt,
        );
        if ret >= 0 {
            ret = av_seek_frame(
                s,
                stream_index,
                ts,
                flags | (dir ^ AVSEEK_FLAG_BACKWARD),
                io,
                fmt,
            );
        }
    }
    ret
}

/// `avformat_queue_attached_pictures()` (demux_utils.c): reference every
/// attached picture into the raw packet buffer.
pub fn avformat_queue_attached_pictures(s: &mut SeekContext) -> i32 {
    for i in 0..s.streams.len() {
        let st = &s.streams[i];
        if st.disposition & AV_DISPOSITION_ATTACHED_PIC != 0 && st.discard < AVDISCARD_ALL {
            if st.attached_pic.size() == 0 {
                // C: size <= 0 -> warning "Attached picture ... invalid size"
                continue;
            }
            // ff_packet_list_put(..., av_packet_ref, 0): Clone is the refcount
            // bump of the shared AVBuffer.
            let pkt = st.attached_pic.clone();
            s.raw_packet_buffer.push_back(pkt);
        }
    }
    0
}

/// `av_find_default_stream_index()` (avformat.c): pick the most useful
/// stream (video with dimensions, audio with a sample rate, non-discarded).
#[must_use]
pub fn av_find_default_stream_index(s: &SeekContext) -> i32 {
    let mut best_stream: i32 = 0;
    let mut best_score: i32 = i32::MIN;

    if s.streams.is_empty() {
        return -1;
    }
    for (i, st) in s.streams.iter().enumerate() {
        let mut score = 0;
        if st.codec_type == media_type::VIDEO {
            if st.disposition & AV_DISPOSITION_ATTACHED_PIC != 0 {
                score -= 400;
            }
            if st.width != 0 && st.height != 0 {
                score += 50;
            }
            score += 25;
        }
        if st.codec_type == media_type::AUDIO && st.sample_rate != 0 {
            score += 50;
        }
        if st.codec_info_nb_frames != 0 {
            score += 12;
        }
        if st.discard != AVDISCARD_ALL {
            score += 200;
        }
        if score > best_score {
            best_score = score;
            best_stream = i as i32;
        }
    }
    best_stream
}

/// `ff_read_frame_flush()`: drop queued packets and reset per-stream read
/// state (parser closed, timestamp buffers cleared).
pub fn ff_read_frame_flush(s: &mut SeekContext) {
    // ff_flush_packet_queue(): free the three packet lists.
    s.packet_buffer.clear();
    s.parse_queue.clear();
    s.raw_packet_buffer.clear();
    s.raw_packet_buffer_size = 0;

    // Reset read state for each stream.
    let max_probe_packets = s.max_probe_packets;
    for st in &mut s.streams {
        st.parser = false;
        st.last_IP_pts = AV_NOPTS_VALUE;
        st.last_dts_for_order_check = AV_NOPTS_VALUE;
        if st.first_dts == AV_NOPTS_VALUE {
            st.cur_dts = RELATIVE_TS_BASE;
        } else {
            // We set the current DTS to an unspecified origin.
            st.cur_dts = AV_NOPTS_VALUE;
        }
        st.probe_packets = max_probe_packets;
        st.pts_buffer = [AV_NOPTS_VALUE; MAX_REORDER_DELAY + 1];
        st.skip_samples = 0;
    }
}

/// `avformat_flush()`.
pub fn avformat_flush(s: &mut SeekContext) -> i32 {
    ff_read_frame_flush(s);
    0
}

/// `ff_rescale_interval()`: rescale `[min_ts, ts, max_ts]` from one time base
/// to another, rounding the interval bounds inwards.
pub fn ff_rescale_interval(
    tb_in: AVRational,
    tb_out: AVRational,
    min_ts: &mut i64,
    ts: &mut i64,
    max_ts: &mut i64,
) {
    *ts = av_rescale_q(*ts, tb_in, tb_out);
    *min_ts = av_rescale_rnd_raw(
        *min_ts,
        i64::from(tb_in.num) * i64::from(tb_out.den),
        i64::from(tb_out.num) * i64::from(tb_in.den),
        AvRounding::Up.as_i32() | AvRounding::PASS_MINMAX,
    );
    *max_ts = av_rescale_rnd_raw(
        *max_ts,
        i64::from(tb_in.num) * i64::from(tb_out.den),
        i64::from(tb_out.num) * i64::from(tb_in.den),
        AvRounding::Down.as_i32() | AvRounding::PASS_MINMAX,
    );
    // Rounding to the nearest can take the target out of the interval.
    *ts = (*ts).min(*max_ts).max(*min_ts);
}

/// `ff_configure_buffers_for_index()`: size the AVIO buffer from the maximum
/// index position delta between streams so a seek does not refetch.
pub fn ff_configure_buffers_for_index<O>(
    s: &SeekContext,
    pb: &mut AVIOContext<O>,
    registry: &UrlProtocolRegistry,
    time_tolerance: i64,
) {
    let mut pos_delta: i64 = 0;
    let mut skip: i64 = 0;
    // We could use URLProtocol flags here but as many user applications do not
    // use URLProtocols this would be unreliable
    let proto = avio_find_protocol_name(&s.url, registry);

    assert!(time_tolerance >= 0);

    // if (proto && !(strcmp(proto, "file") && strcmp(proto, "pipe") && strcmp(proto, "cache")))
    //     return;
    if proto.is_some_and(|p| p == "file" || p == "pipe" || p == "cache") {
        return;
    }

    for ist1 in 0..s.streams.len() {
        for ist2 in 0..s.streams.len() {
            if ist1 == ist2 {
                continue;
            }
            let st1 = &s.streams[ist1];
            let st2 = &s.streams[ist2];

            let mut i2: i32 = 0;
            for i1 in 0..st1.nb_index_entries {
                let e1 = index_entry(&st1.index_entries, i1);
                let e1_pts = av_rescale_q(e1.timestamp, st1.time_base, AV_TIME_BASE_Q);

                if e1.size < (1 << 23) {
                    skip = skip.max(i64::from(e1.size));
                }

                while i2 < st2.nb_index_entries {
                    let e2 = index_entry(&st2.index_entries, i2);
                    let e2_pts = av_rescale_q(e2.timestamp, st2.time_base, AV_TIME_BASE_Q);
                    // e2_pts - (uint64_t)e1_pts < time_tolerance
                    if e2_pts < e1_pts
                        || (e2_pts as u64).wrapping_sub(e1_pts as u64) < (time_tolerance as u64)
                    {
                        i2 += 1;
                        continue;
                    }
                    let cur_delta = e1.pos.wrapping_sub(e2.pos).wrapping_abs();
                    if cur_delta < (1 << 23) {
                        pos_delta = pos_delta.max(cur_delta);
                    }
                    break;
                }
            }
        }
    }

    pos_delta = pos_delta.wrapping_mul(2);
    // XXX This could be adjusted depending on protocol
    if i64::from(pb.buffer_size) < pos_delta {
        if pb.ffio_realloc_buf(pos_delta as i32) != 0 {
            return;
        }
        pb.short_seek_threshold = pb.short_seek_threshold.max((pos_delta / 2) as i32);
    }

    pb.short_seek_threshold = pb.short_seek_threshold.max(skip as i32);
}
