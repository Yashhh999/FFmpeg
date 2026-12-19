//! FLAC parser - literal port of `libavcodec/flac_parser.c` (release/9.1),
//! plus the frame-header decoder of `libavcodec/flac.c`
//! (`ff_flac_decode_frame_header`) and the `FLACFrameInfo` structure of
//! `libavcodec/flac_parse.h` that the parser relies on.
//!
//! The parser buffers input in a ring FIFO until `FLAC_MIN_HEADERS` frame
//! headers have been found. Each CRC-8 verified header is scored:
//! `FLAC_HEADER_BASE_SCORE` plus the best child score, penalised by changes
//! in sample rate, bps, channels, blocking strategy, frame/sample number and
//! failed CRC-16 footer checks. The highest scoring header's frame is
//! returned.
//!
//! Representation notes (same algorithm, Rust containers):
//! * The C doubly linked list of `FLACHeaderMarker` becomes an arena
//!   (`pool: Vec<HeaderMarker>` + free list) with `Option<usize>` links;
//!   mutable scalar fields are `Cell`s so scoring can walk the list with
//!   shared borrows exactly like the C pointer code.
//! * `flac_fifo_read_wrap` returns an owned copy instead of either a pointer
//!   into the FIFO or a reusable `wrap_buf`. Every C caller consumes the
//!   bytes before the FIFO can change, so the copies are observationally
//!   identical.
//! * All arithmetic that C performs on `int` is done on `i32` (offsets are
//!   `i64` to avoid debug-overflow panics); slicing is always clamped, so no
//!   input can panic. Log output is omitted (no `AVCodecContext`).
//! * `AV_RN32` is read little-endian; the zero-byte detection trick is
//!   endian-independent and the per-byte check uses `AV_RB16` semantics.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::similar_names
)]

use std::cell::Cell;

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FLAC;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::crc::{av_crc, av_crc_get_table, AvCrcId};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket};

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = -12;

/// `libavcodec/defs.h`: padding guaranteed after every input buffer.
pub const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `FLAC_MAX_CHANNELS` (`flac.h`).
const FLAC_MAX_CHANNELS: i32 = 8;
/// `FLAC_CHMODE_INDEPENDENT`.
const FLAC_CHMODE_INDEPENDENT: i32 = 0;
/// `FLAC_CHMODE_MID_SIDE`.
const FLAC_CHMODE_MID_SIDE: i32 = 3;

/// `flacdata.c` sample rate table.
const SAMPLE_RATE_TABLE: [i32; 16] =
    [0, 88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000, 0, 0, 0, 0];
/// `flacdata.c` block size table.
const BLOCKSIZE_TABLE: [i32; 16] =
    [0, 192, 576, 1152, 2304, 4608, 0, 0, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768];
/// `flac.c` sample size table.
const SAMPLE_SIZE_TABLE: [i32; 8] = [0, 8, 12, 0, 16, 20, 24, 32];

// flac_parser.c constants.
const FLAC_MAX_SEQUENTIAL_HEADERS: usize = 4;
const FLAC_MIN_HEADERS: i32 = 10;
const FLAC_AVG_FRAME_SIZE: i32 = 8192;
const FLAC_HEADER_BASE_SCORE: i32 = 10;
const FLAC_HEADER_CHANGED_PENALTY: i32 = 7;
const FLAC_HEADER_CRC_FAIL_PENALTY: i32 = 50;
const FLAC_HEADER_NOT_PENALIZED_YET: i32 = 100_000;
const FLAC_HEADER_NOT_SCORED_YET: i32 = -100_000;
const MAX_FRAME_HEADER_SIZE: usize = 16;
const MAX_FRAME_VERIFY_SIZE: usize = MAX_FRAME_HEADER_SIZE + 1;

/// `FLACFrameInfo` (`flac_parse.h`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlacFrameInfo {
    /// sample rate
    pub samplerate: i32,
    /// number of channels
    pub channels: i32,
    /// bits-per-sample
    pub bps: i32,
    /// block size of the frame
    pub blocksize: i32,
    /// channel decorrelation mode
    pub ch_mode: i32,
    /// frame number or sample number
    pub frame_or_sample_num: i64,
    /// variable block size stream; also the meaning of frame_or_sample_num
    pub is_var_size: i32,
}

/// `get_utf8()` (`flac.c`): `GET_UTF8(val, get_bits(gb, 8), return -1;)`.
fn get_utf8(gb: &mut GetBitContext) -> i64 {
    let mut val: i64 = i64::from(gb.get_bits(8));
    let mut top: u32 = ((val as u32) & 128) >> 1;
    if (val & 0xC0) == 0x80 || val >= 0xFE {
        return -1;
    }
    while val & i64::from(top) != 0 {
        let tmp: u32 = gb.get_bits(8).wrapping_sub(128);
        if tmp >> 6 != 0 {
            return -1;
        }
        val = (val << 6).wrapping_add(i64::from(tmp));
        top <<= 5;
    }
    val & i64::from((top << 1).wrapping_sub(1))
}

/// `ff_flac_decode_frame_header` (`flac.c`). Returns 0 on success,
/// `AVERROR_INVALIDDATA` on a malformed header (including the CRC-8 check).
pub fn flac_decode_frame_header(gb: &mut GetBitContext, fi: &mut FlacFrameInfo) -> i32 {
    // frame sync code
    if (gb.get_bits(15) & 0x7FFF) != 0x7FFC {
        return AVERROR_INVALIDDATA;
    }
    // variable block size stream code
    fi.is_var_size = gb.get_bits1() as i32;
    // block size and sample rate codes
    let bs_code = gb.get_bits(4) as i32;
    let sr_code = gb.get_bits(4) as i32;
    // channels and decorrelation
    fi.ch_mode = gb.get_bits(4) as i32;
    if fi.ch_mode < FLAC_MAX_CHANNELS {
        fi.channels = fi.ch_mode + 1;
        fi.ch_mode = FLAC_CHMODE_INDEPENDENT;
    } else if fi.ch_mode < FLAC_MAX_CHANNELS + FLAC_CHMODE_MID_SIDE {
        fi.channels = 2;
        fi.ch_mode -= FLAC_MAX_CHANNELS - 1;
    } else {
        return AVERROR_INVALIDDATA;
    }
    // bits per sample
    let bps_code = gb.get_bits(3) as i32;
    if bps_code == 3 {
        return AVERROR_INVALIDDATA;
    }
    fi.bps = SAMPLE_SIZE_TABLE[bps_code as usize];
    // reserved bit
    if gb.get_bits1() != 0 {
        return AVERROR_INVALIDDATA;
    }
    // sample or frame count
    fi.frame_or_sample_num = get_utf8(gb);
    if fi.frame_or_sample_num < 0 {
        return AVERROR_INVALIDDATA;
    }
    // blocksize
    if bs_code == 0 {
        return AVERROR_INVALIDDATA;
    } else if bs_code == 6 {
        fi.blocksize = gb.get_bits(8) as i32 + 1;
    } else if bs_code == 7 {
        fi.blocksize = gb.get_bits(16) as i32 + 1;
    } else {
        fi.blocksize = BLOCKSIZE_TABLE[bs_code as usize];
    }
    // sample rate
    if sr_code < 12 {
        fi.samplerate = SAMPLE_RATE_TABLE[sr_code as usize];
    } else if sr_code == 12 {
        fi.samplerate = gb.get_bits(8) as i32 * 1000;
    } else if sr_code == 13 {
        fi.samplerate = gb.get_bits(16) as i32;
    } else if sr_code == 14 {
        fi.samplerate = gb.get_bits(16) as i32 * 10;
    } else {
        return AVERROR_INVALIDDATA;
    }
    // header CRC-8 check
    gb.skip_bits(8);
    let bytes = (gb.get_bits_count() / 8).max(0) as usize;
    let buffer = gb.buffer();
    let n = bytes.min(buffer.len());
    let table = av_crc_get_table(AvCrcId::Crc8Atm).expect("CRC-8/ATM table exists");
    if av_crc(table, 0, &buffer[..n]) != 0 {
        return AVERROR_INVALIDDATA;
    }
    0
}

/// `frame_header_is_valid()`: parse the header plus one byte of the first
/// subframe and check the subframe type is a defined one.
fn frame_header_is_valid(buf: &[u8], fi: &mut FlacFrameInfo) -> bool {
    // The C caller always provides MAX_FRAME_VERIFY_SIZE(+padding) bytes.
    let avail = buf.len().min(MAX_FRAME_VERIFY_SIZE);
    let mut gb = GetBitContext::init_get_bits(&buf[..avail]);
    if flac_decode_frame_header(&mut gb, fi) != 0 {
        return false;
    }
    // subframe zero bit
    if gb.get_bits1() != 0 {
        return false;
    }
    // subframe type
    // 000000 : SUBFRAME_CONSTANT
    // 000001 : SUBFRAME_VERBATIM
    // 00001x : reserved
    // 0001xx : reserved
    // 001xxx : if(xxx <= 4) SUBFRAME_FIXED, xxx=order ; else reserved
    // 01xxxx : reserved
    // 1xxxxx : SUBFRAME_LPC, xxxxx=order-1
    let subframe_type = gb.get_bits(6);
    subframe_type == 0
        || subframe_type == 1
        || (8..=12).contains(&subframe_type)
        || subframe_type >= 32
}

// ---------------------------------------------------------------------------
// FifoBuffer
// ---------------------------------------------------------------------------

/// `FifoBuffer`: ring buffer with the C pointer fields as indices.
#[derive(Debug, Default)]
struct FifoBuffer {
    buffer: Vec<u8>,
    rptr: usize,
    wptr: usize,
    empty: bool,
}

impl FifoBuffer {
    fn alloc(size: usize) -> Self {
        Self { buffer: vec![0u8; size], rptr: 0, wptr: 0, empty: true }
    }

    fn capacity(&self) -> usize {
        self.buffer.len()
    }

    /// `flac_fifo_size` (`size_t` arithmetic: a wrapped ring with
    /// `empty` set can yield the huge `wptr - rptr` underflow C produces).
    fn size(&self) -> usize {
        if self.wptr <= self.rptr && !self.empty {
            self.wptr + (self.capacity() - self.rptr)
        } else {
            self.wptr.wrapping_sub(self.rptr)
        }
    }

    /// `flac_fifo_space`.
    fn space(&self) -> usize {
        self.capacity().wrapping_sub(self.size())
    }

    /// `flac_fifo_read_wrap`: contiguous bytes at `offset` for `len` bytes,
    /// wrapping around the ring end. Always returns exactly `len` bytes
    /// (C returns a FIFO pointer when contiguous, else fills `wrap_buf`).
    fn read_wrap(&self, offset: i64, len: usize) -> Vec<u8> {
        let cap = self.capacity();
        if cap == 0 || len == 0 {
            return Vec::new();
        }
        let start = ((self.rptr as i64 + offset).rem_euclid(cap as i64)) as usize;
        if cap - start >= len {
            return self.buffer[start..start + len].to_vec();
        }
        let mut out = Vec::with_capacity(len);
        let mut start = start;
        let mut remaining = len;
        while remaining > 0 {
            let seg = remaining.min(cap - start);
            out.extend_from_slice(&self.buffer[start..start + seg]);
            start = (start + seg) % cap;
            remaining -= seg;
        }
        out
    }

    /// `flac_fifo_read`: index of the contiguous run at `offset`, at most
    /// `len` bytes (returned as the second element; may be negative, exactly
    /// like the C `int *len`).
    fn read(&self, offset: i64, len: i32) -> (usize, i32) {
        let cap = self.capacity();
        if cap == 0 {
            return (0, 0);
        }
        let start = ((self.rptr as i64 + offset).rem_euclid(cap as i64)) as usize;
        let valid = len.min((cap - start) as i32);
        (start, valid)
    }

    /// `flac_fifo_grow`.
    fn grow(&mut self, inc: usize) -> Result<(), i32> {
        let size_old = self.capacity();
        if size_old > usize::MAX - inc {
            return Err(AVERROR_EINVAL);
        }
        let size_new = size_old + inc;
        let offset_r = self.rptr;
        let offset_w = self.wptr;
        self.buffer.try_reserve(size_new - size_old).map_err(|_| AVERROR_ENOMEM)?;
        self.buffer.resize(size_new, 0);

        // move the data from the beginning of the ring buffer
        // to the newly allocated space
        if offset_w <= offset_r && !self.empty {
            let copy = inc.min(offset_w);
            // memcpy(tmp + size_old, tmp, copy)
            self.buffer.copy_within(0..copy, size_old);
            if copy < offset_w {
                // memmove(tmp, tmp + copy, offset_w - copy)
                self.buffer.copy_within(copy..offset_w, 0);
                self.wptr = offset_w - copy;
            } else {
                self.wptr = size_old + copy;
            }
        }
        Ok(())
    }

    /// `flac_fifo_write`.
    fn write(&mut self, src: &[u8]) -> Result<(), i32> {
        if self.space() < src.len() {
            self.grow(self.size().max(src.len()))?;
        }
        if !src.is_empty() {
            self.empty = false;
        }
        let cap = self.capacity();
        if cap == 0 {
            return if src.is_empty() { Ok(()) } else { Err(AVERROR_ENOMEM) };
        }
        let mut written = 0usize;
        while written < src.len() {
            let len = (cap - self.wptr).min(src.len() - written);
            self.buffer[self.wptr..self.wptr + len].copy_from_slice(&src[written..written + len]);
            self.wptr = (self.wptr + len) % cap;
            written += len;
        }
        Ok(())
    }

    /// `flac_fifo_drain` (the C `av_assert0(size_cur >= size)` becomes a
    /// saturating clamp for the never-panic rule).
    fn drain(&mut self, size: usize) {
        let size_cur = self.size();
        let size = size.min(size_cur);
        if size_cur == size {
            self.empty = true;
        }
        let cap = self.capacity();
        if cap != 0 {
            self.rptr = (self.rptr + size) % cap;
        }
    }
}

// ---------------------------------------------------------------------------
// Header markers
// ---------------------------------------------------------------------------

/// `FLACHeaderMarker` with links as arena indices.
#[derive(Debug)]
struct HeaderMarker {
    /// byte offset from start of the ring buffer
    offset: Cell<i64>,
    /// local scores between this header and the one `index` headers later
    link_penalty: Cell<[i32; FLAC_MAX_SEQUENTIAL_HEADERS]>,
    /// maximum score found after checking each child with a valid CRC
    max_score: Cell<i32>,
    /// decoded frame header info
    fi: FlacFrameInfo,
    /// next CRC-8 verified header
    next: Cell<Option<usize>>,
    /// previous CRC-8 verified header
    prev: Cell<Option<usize>>,
    /// following frame header with which this frame has the best score
    best_child: Cell<Option<usize>>,
}

impl Default for HeaderMarker {
    fn default() -> Self {
        Self {
            offset: Cell::new(0),
            link_penalty: Cell::new([0; FLAC_MAX_SEQUENTIAL_HEADERS]),
            max_score: Cell::new(0),
            fi: FlacFrameInfo::default(),
            next: Cell::new(None),
            prev: Cell::new(None),
            best_child: Cell::new(None),
        }
    }
}

/// One `flac_parse()` return.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlacParseOutput {
    /// The C return value: bytes consumed from `buf` (can be negative on the
    /// EOF flush path, where it is the overread back from the returned
    /// frame's start to the FIFO end).
    pub index: i32,
    /// `poutbuf` / `poutbuf_size` as one owned buffer.
    pub packet: Option<Vec<u8>>,
}

/// `FLACParseContext` + the `AVCodecParserContext`/`AVCodecContext` fields the
/// C parser reads or writes.
pub struct FlacParser {
    headers: Option<usize>,
    best_header: Option<usize>,
    nb_headers_found: i32,
    nb_headers_buffered: i32,
    best_header_valid: bool,
    fifo_buf: FifoBuffer,
    end_padded: bool,
    last_fi: FlacFrameInfo,
    last_fi_valid: bool,
    pool: Vec<HeaderMarker>,
    free_list: Vec<usize>,
    /// `PARSER_FLAG_COMPLETE_FRAMES`.
    complete_frames: bool,
    /// `PARSER_FLAG_USE_CODEC_TS`.
    use_codec_ts: bool,
    /// `avctx->sample_rate`.
    sample_rate: i32,
    /// `avctx->ch_layout.nb_channels` (written by `ff_flac_set_channel_layout`).
    channels: i32,
    /// `AVCodecParserContext.duration`.
    duration: i32,
    /// `AVCodecParserContext.pts`.
    pts: i64,
}

impl std::fmt::Debug for FlacParser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlacParser")
            .field("nb_headers_buffered", &self.nb_headers_buffered)
            .field("end_padded", &self.end_padded)
            .field("sample_rate", &self.sample_rate)
            .field("channels", &self.channels)
            .field("duration", &self.duration)
            .finish_non_exhaustive()
    }
}

impl Default for FlacParser {
    fn default() -> Self {
        Self::new()
    }
}

impl FlacParser {
    #[must_use]
    pub fn new() -> Self {
        // flac_parse_init: (FLAC_MIN_HEADERS + 3) * FLAC_AVG_FRAME_SIZE
        let fifo_buf = FifoBuffer::alloc(((FLAC_MIN_HEADERS + 3) * FLAC_AVG_FRAME_SIZE) as usize);
        Self {
            headers: None,
            best_header: None,
            nb_headers_found: 0,
            nb_headers_buffered: 0,
            best_header_valid: false,
            fifo_buf,
            end_padded: false,
            last_fi: FlacFrameInfo::default(),
            last_fi_valid: false,
            pool: Vec::new(),
            free_list: Vec::new(),
            complete_frames: false,
            use_codec_ts: false,
            sample_rate: 0,
            channels: 0,
            duration: 0,
            pts: rustmpeg_util::AV_NOPTS_VALUE,
        }
    }

    /// Set `PARSER_FLAG_COMPLETE_FRAMES`.
    #[must_use]
    pub fn with_complete_frames(mut self, complete: bool) -> Self {
        self.complete_frames = complete;
        self
    }

    /// Set `PARSER_FLAG_USE_CODEC_TS`.
    #[must_use]
    pub fn with_use_codec_ts(mut self, use_ts: bool) -> Self {
        self.use_codec_ts = use_ts;
        self
    }

    /// `avctx->sample_rate` after the last parse.
    #[must_use]
    pub fn sample_rate(&self) -> i32 {
        self.sample_rate
    }

    /// Channel count derived from the last accepted frame header.
    #[must_use]
    pub fn channels(&self) -> i32 {
        self.channels
    }

    /// `s->duration` after the last parse.
    #[must_use]
    pub fn duration(&self) -> i32 {
        self.duration
    }

    /// `s->pts` after the last parse (`AV_NOPTS_VALUE` when unset).
    #[must_use]
    pub fn pts(&self) -> i64 {
        self.pts
    }

    /// Number of CRC-8 verified headers currently buffered.
    #[must_use]
    pub fn headers_buffered(&self) -> i32 {
        self.nb_headers_buffered
    }

    fn node(&self, idx: usize) -> &HeaderMarker {
        &self.pool[idx]
    }

    fn alloc_header(&mut self, fi: FlacFrameInfo, offset: i64) -> usize {
        let idx = match self.free_list.pop() {
            Some(i) => i,
            None => {
                self.pool.push(HeaderMarker::default());
                self.pool.len() - 1
            }
        };
        let n = &mut self.pool[idx];
        n.offset = Cell::new(offset);
        n.link_penalty = Cell::new([FLAC_HEADER_NOT_PENALIZED_YET; FLAC_MAX_SEQUENTIAL_HEADERS]);
        n.max_score = Cell::new(FLAC_HEADER_NOT_SCORED_YET);
        n.fi = fi;
        n.next = Cell::new(None);
        n.prev = Cell::new(None);
        n.best_child = Cell::new(None);
        idx
    }

    fn free_header(&mut self, idx: usize) {
        // Links of neighbours are fixed by the caller exactly as in C.
        self.free_list.push(idx);
    }

    /// `flac_fifo_read_wrap` with the context's (here stateless) wrap buffer.
    fn fifo_read_wrap(&self, offset: i64, len: usize) -> Vec<u8> {
        self.fifo_buf.read_wrap(offset, len)
    }

    // -----------------------------------------------------------------
    // Header search
    // -----------------------------------------------------------------

    /// `find_headers_search_validate`: append a verified header, returning
    /// the new list length (C counts the whole list).
    fn find_headers_search_validate(&mut self, offset: i32) -> i32 {
        let mut fi = FlacFrameInfo::default();
        let header_buf = self.fifo_read_wrap(
            i64::from(offset.max(0)),
            MAX_FRAME_VERIFY_SIZE + AV_INPUT_BUFFER_PADDING_SIZE,
        );
        if !frame_header_is_valid(&header_buf, &mut fi) {
            return 0;
        }

        let mut prev: Option<usize> = None;
        let mut size = 0i32;
        let mut curr = self.headers;
        while let Some(h) = curr {
            prev = Some(h);
            curr = self.node(h).next.get();
            size += 1;
        }
        let new = self.alloc_header(fi, i64::from(offset));
        self.node(new).prev.set(prev);
        match prev {
            Some(p) => self.node(p).next.set(Some(new)),
            None => self.headers = Some(new),
        }
        self.nb_headers_found += 1;
        size + 1
    }

    /// `AV_RB16` at byte offset `pos` of the FIFO ring (both bytes are within
    /// the contiguous run guaranteed by the caller).
    fn rb16(&self, pos: usize) -> u16 {
        let cap = self.fifo_buf.capacity();
        if cap == 0 {
            return 0;
        }
        let a = self.fifo_buf.buffer[pos % cap];
        let b = self.fifo_buf.buffer[(pos + 1) % cap];
        u16::from_be_bytes([a, b])
    }

    /// `AV_RN32` (native = little-endian read; only used for the
    /// endian-independent zero-byte test).
    fn rn32(&self, pos: usize) -> u32 {
        let cap = self.fifo_buf.capacity();
        if cap == 0 {
            return 0;
        }
        let mut b = [0u8; 4];
        for (k, slot) in b.iter_mut().enumerate() {
            *slot = self.fifo_buf.buffer[(pos + k) % cap];
        }
        u32::from_le_bytes(b)
    }

    /// `find_headers_search`.
    fn find_headers_search(&mut self, buf_start: usize, buf_size: i32, search_start: i32) -> i32 {
        let mut size = 0i32;
        let mod_offset = (buf_size.wrapping_sub(1)) % 4;
        let mut i: i32 = 0;
        while i < mod_offset {
            if self.rb16(buf_start + i as usize) & 0xFFFE == 0xFFF8 {
                let ret = self.find_headers_search_validate(search_start.wrapping_add(i));
                size = size.max(ret);
            }
            i += 1;
        }
        while i < buf_size.wrapping_sub(1) {
            let x = self.rn32(buf_start + i as usize);
            if x & !x.wrapping_add(0x0101_0101) & 0x8080_8080 != 0 {
                for j in 0..4 {
                    if self.rb16(buf_start + (i + j) as usize) & 0xFFFE == 0xFFF8 {
                        let ret = self
                            .find_headers_search_validate(search_start.wrapping_add(i).wrapping_add(j));
                        size = size.max(ret);
                    }
                }
            }
            i += 4;
        }
        size
    }

    /// `find_new_headers`.
    fn find_new_headers(&mut self, search_start: i32) -> i32 {
        self.nb_headers_found = 0;
        let mut search_start = search_start;

        // Search for a new header of at most 16 bytes.
        let search_end = (self.fifo_buf.size() as i32).wrapping_sub(MAX_FRAME_HEADER_SIZE as i32 - 1);
        let mut read_len = search_end.wrapping_sub(search_start).wrapping_add(1);
        let (start, valid) = self.fifo_buf.read(i64::from(search_start), read_len);
        read_len = valid;
        let mut size = self.find_headers_search(start, read_len, search_start);
        search_start = search_start.wrapping_add(read_len).wrapping_sub(1);

        // If fifo end was hit do the wrap around.
        if search_start != search_end {
            let wrap0 = if read_len > 0 {
                self.fifo_buf.buffer[(start + read_len as usize - 1) % self.fifo_buf.capacity()]
            } else {
                0
            };
            // search_start + 1 is the post-wrap offset in the fifo.
            read_len = search_end
                .wrapping_sub(search_start.wrapping_add(1))
                .wrapping_add(1);
            let (start2, valid2) = self
                .fifo_buf
                .read(i64::from(search_start.wrapping_add(1)), read_len);
            read_len = valid2;
            let wrap1 = if read_len > 0 && !self.fifo_buf.buffer.is_empty() {
                self.fifo_buf.buffer[start2]
            } else {
                0
            };
            let wrap = u16::from_be_bytes([wrap0, wrap1]);
            if wrap & 0xFFFE == 0xFFF8 {
                let temp = self.find_headers_search_validate(search_start);
                size = size.max(temp);
            }
            search_start = search_start.wrapping_add(1);

            // Continue to do the last half of the wrap.
            let temp = self.find_headers_search(start2, read_len, search_start);
            size = size.max(temp);
        }

        // Return the size even if no new headers were found.
        if size == 0 && self.headers.is_some() {
            let mut end = self.headers;
            while let Some(h) = end {
                size += 1;
                end = self.node(h).next.get();
            }
        }
        size
    }

    // -----------------------------------------------------------------
    // Scoring
    // -----------------------------------------------------------------

    /// `check_header_fi_mismatch` (logging omitted).
    fn check_header_fi_mismatch(&self, header_fi: &FlacFrameInfo, child_fi: &FlacFrameInfo) -> i32 {
        let mut deduction = 0;
        if child_fi.samplerate != header_fi.samplerate {
            deduction += FLAC_HEADER_CHANGED_PENALTY;
        }
        if child_fi.bps != header_fi.bps {
            deduction += FLAC_HEADER_CHANGED_PENALTY;
        }
        if child_fi.is_var_size != header_fi.is_var_size {
            // Changing blocking strategy not allowed per the spec
            deduction += FLAC_HEADER_BASE_SCORE;
        }
        if child_fi.channels != header_fi.channels {
            deduction += FLAC_HEADER_CHANGED_PENALTY;
        }
        deduction
    }

    /// `check_header_mismatch` (logging omitted).
    fn check_header_mismatch(&mut self, header: usize, child: usize, log_level_offset: i32) -> i32 {
        let _ = log_level_offset;
        let header_fi = self.node(header).fi;
        let child_fi = self.node(child).fi;
        let mut deduction = self.check_header_fi_mismatch(&header_fi, &child_fi);
        let mut deduction_expected = 0;

        // Check sample and frame numbers.
        if (child_fi.frame_or_sample_num - header_fi.frame_or_sample_num
            != i64::from(header_fi.blocksize))
            && (child_fi.frame_or_sample_num != header_fi.frame_or_sample_num + 1)
        {
            // If there are frames in the middle we expect this deduction,
            // as they are probably valid and this one follows it.
            let mut expected_frame_num: i64 = header_fi.frame_or_sample_num;
            let mut expected_sample_num: i64 = header_fi.frame_or_sample_num;
            let mut curr = header;
            while curr != child {
                let node = self.node(curr);
                for i in 0..FLAC_MAX_SEQUENTIAL_HEADERS {
                    if node.link_penalty.get()[i] < FLAC_HEADER_CRC_FAIL_PENALTY {
                        expected_frame_num += 1;
                        expected_sample_num += i64::from(node.fi.blocksize);
                        break;
                    }
                }
                match node.next.get() {
                    Some(n) => curr = n,
                    None => break,
                }
            }
            if expected_frame_num == child_fi.frame_or_sample_num
                || expected_sample_num == child_fi.frame_or_sample_num
            {
                deduction_expected = i32::from(deduction == 0);
            }
            deduction += FLAC_HEADER_CHANGED_PENALTY;
        }

        let check_crc;
        if self.last_fi.is_var_size == header_fi.is_var_size {
            if self.last_fi.is_var_size != 0
                && self.last_fi.frame_or_sample_num + i64::from(self.last_fi.blocksize)
                    == header_fi.frame_or_sample_num
            {
                check_crc = 0;
            } else if self.last_fi.is_var_size == 0
                && self.last_fi.frame_or_sample_num + 1 == header_fi.frame_or_sample_num
            {
                check_crc = 0;
            } else {
                check_crc = i32::from(deduction == 0 && deduction_expected == 0);
            }
        } else {
            check_crc = i32::from(deduction == 0 && deduction_expected == 0);
        }

        // If we have suspicious headers, check the CRC between them.
        if check_crc != 0 || (deduction != 0 && deduction_expected == 0) {
            let mut inverted_test = 0;

            // Since CRC is expensive only do it if we haven't yet.
            // This assumes a CRC penalty is greater than all other check penalties.
            let mut curr = self.node(header).next.get();
            let mut i = 0usize;
            while i < FLAC_MAX_SEQUENTIAL_HEADERS && curr != Some(child) {
                curr = match curr {
                    Some(c) => self.node(c).next.get(),
                    None => None,
                };
                i += 1;
            }
            let i = i.min(FLAC_MAX_SEQUENTIAL_HEADERS - 1);

            let mut crc: u32 = 1;
            let lp = self.node(header).link_penalty.get()[i];
            if lp < FLAC_HEADER_CRC_FAIL_PENALTY || lp == FLAC_HEADER_NOT_PENALIZED_YET {
                let mut start = header;
                let mut end = child;

                // Although overlapping chains are scored, the crc should never
                // have to be computed twice for a single byte.
                if i > 0 && self.node(header).link_penalty.get()[i - 1] >= FLAC_HEADER_CRC_FAIL_PENALTY
                {
                    while self.node(start).next.get() != Some(child) {
                        match self.node(start).next.get() {
                            Some(n) => start = n,
                            None => break,
                        }
                    }
                    inverted_test = 1;
                } else if i > 0 {
                    let next = self.node(header).next.get();
                    let next_node_lp = match next {
                        Some(n) => self.node(n).link_penalty.get()[i - 1],
                        None => FLAC_HEADER_NOT_PENALIZED_YET,
                    };
                    if next_node_lp >= FLAC_HEADER_CRC_FAIL_PENALTY {
                        end = next.unwrap_or(header);
                        inverted_test = 1;
                    }
                }

                let total = (self.node(end).offset.get() - self.node(start).offset.get()).max(0) as usize;
                let start_off = self.node(start).offset.get().max(0);
                let (s, mut n) = self.fifo_buf.read(start_off, total as i32);
                let table = av_crc_get_table(AvCrcId::Crc16Ansi).expect("CRC-16/ANSI table exists");
                let cap = self.fifo_buf.capacity();
                let take = (n.max(0) as usize).min(cap.saturating_sub(s));
                crc = av_crc(table, 0, &self.fifo_buf.buffer[s..s + take]);
                n = total as i32 - take as i32;
                if n > 0 {
                    let off2 = (start_off + take as i64).max(0);
                    let (s2, n2) = self.fifo_buf.read(off2, n);
                    let take2 = (n2.max(0) as usize).min(cap.saturating_sub(s2));
                    crc = av_crc(table, crc, &self.fifo_buf.buffer[s2..s2 + take2]);
                }
            }

            if (crc == 0) != (inverted_test == 0) {
                deduction += FLAC_HEADER_CRC_FAIL_PENALTY;
            }
        }
        deduction
    }

    /// `score_header`.
    fn score_header(&mut self, header: usize) -> i32 {
        if self.node(header).max_score.get() != FLAC_HEADER_NOT_SCORED_YET {
            return self.node(header).max_score.get();
        }
        let mut base_score = FLAC_HEADER_BASE_SCORE;
        // Modify the base score with changes from the last output header.
        if self.last_fi_valid {
            let last = self.last_fi;
            let fi = self.node(header).fi;
            base_score -= self.check_header_fi_mismatch(&last, &fi);
        }
        self.node(header).max_score.set(base_score);

        // Check and compute the children's scores.
        let mut child = self.node(header).next.get();
        for dist in 0..FLAC_MAX_SEQUENTIAL_HEADERS {
            let Some(child_idx) = child else { break };
            // Look at the child's frame header info and penalize suspicious
            // changes between the headers.
            if self.node(header).link_penalty.get()[dist] == FLAC_HEADER_NOT_PENALIZED_YET {
                let penalty = self.check_header_mismatch(header, child_idx, 0);
                let mut lp = self.node(header).link_penalty.get();
                lp[dist] = penalty;
                self.node(header).link_penalty.set(lp);
            }
            let penalty = self.node(header).link_penalty.get()[dist];
            let child_score = self.score_header(child_idx) - penalty;
            if FLAC_HEADER_BASE_SCORE + child_score > self.node(header).max_score.get() {
                // Keep the child because the frame scoring is dynamic.
                self.node(header).best_child.set(Some(child_idx));
                self.node(header).max_score.set(base_score + child_score);
            }
            child = self.node(child_idx).next.get();
        }
        self.node(header).max_score.get()
    }

    /// `score_sequences`.
    fn score_sequences(&mut self) {
        let mut last: Option<usize> = None;
        // First pass to clear all old scores.
        let mut curr = self.headers;
        while let Some(h) = curr {
            self.node(h).max_score.set(FLAC_HEADER_NOT_SCORED_YET);
            last = Some(h);
            curr = self.node(h).next.get();
        }

        // Score from the last header backwards, so the children of each header
        // are already scored and score_header() does not recurse.
        let mut best_score = FLAC_HEADER_NOT_SCORED_YET;
        let mut curr = last;
        while let Some(h) = curr {
            if self.score_header(h) >= best_score {
                self.best_header = Some(h);
                best_score = self.node(h).max_score.get();
            }
            curr = self.node(h).prev.get();
        }
    }

    /// `get_best_header`.
    fn get_best_header(&mut self) -> FlacParseOutput {
        let Some(header) = self.best_header else {
            // C would dereference NULL here; never reachable through the
            // parser state machine.
            return FlacParseOutput { index: 0, packet: None };
        };
        let child = self.node(header).best_child.get();
        let out_size = match child {
            None => self.fifo_buf.size() as i64 - self.node(header).offset.get(),
            Some(c) => {
                // If the child has suspicious changes, log them (omitted).
                self.check_header_mismatch(header, c, 0);
                self.node(c).offset.get() - self.node(header).offset.get()
            }
        };
        let out_size = out_size.max(0) as usize;
        let fi = self.node(header).fi;
        // ff_flac_set_channel_layout(avctx, header->fi.channels)
        self.channels = fi.channels;
        self.sample_rate = fi.samplerate;
        self.duration = fi.blocksize;
        let packet = self.fifo_read_wrap(self.node(header).offset.get(), out_size);

        if self.use_codec_ts {
            if fi.is_var_size != 0 {
                self.pts = fi.frame_or_sample_num;
            } else if child.is_some() {
                self.pts = fi.frame_or_sample_num * i64::from(fi.blocksize);
            }
        }

        self.best_header_valid = false;
        self.last_fi_valid = true;
        self.last_fi = fi;

        // Return the negative overread index so the client can compute pos.
        // This should be the amount overread to the beginning of the child.
        if let Some(c) = child {
            let offset = self.node(c).offset.get() - self.fifo_buf.size() as i64;
            if offset > -(1i64 << 28) {
                return FlacParseOutput { index: offset as i32, packet: Some(packet) };
            }
        }
        FlacParseOutput { index: 0, packet: Some(packet) }
    }

    // -----------------------------------------------------------------
    // flac_parse
    // -----------------------------------------------------------------

    /// `flac_parse` (`AVCodecParserContext.parse`). Returns the C index and
    /// packet.
    pub fn parse_ex(&mut self, buf: &[u8]) -> FlacParseOutput {
        let buf_size = buf.len() as i32;
        let mut read_end: i32 = 0;
        let mut read_start: i32 = 0;

        if self.complete_frames {
            let mut fi = FlacFrameInfo::default();
            if frame_header_is_valid(buf, &mut fi) {
                self.duration = fi.blocksize;
                if self.sample_rate == 0 {
                    self.sample_rate = fi.samplerate;
                }
                if self.use_codec_ts {
                    self.pts = fi.frame_or_sample_num;
                    if fi.is_var_size == 0 {
                        self.pts *= i64::from(fi.blocksize);
                    }
                }
            }
            return FlacParseOutput { index: buf_size, packet: Some(buf.to_vec()) };
        }

        if self.best_header_valid && self.nb_headers_buffered >= FLAC_MIN_HEADERS {
            return self.get_best_header();
        }

        // If a best_header was found last call remove it with the buffer data.
        if let Some(bh) = self.best_header {
            if let Some(best_child) = self.node(bh).best_child.get() {
                // Remove headers in list until the end of the best_header.
                let mut curr = self.headers;
                while let Some(h) = curr {
                    if h == best_child {
                        break;
                    }
                    let temp = self.node(h).next.get();
                    self.free_header(h);
                    self.nb_headers_buffered -= 1;
                    curr = temp;
                }
                // Release returned data from ring buffer.
                let child_off = self.node(best_child).offset.get().max(0) as usize;
                self.fifo_buf.drain(child_off);

                // Fix the offset for the headers remaining to match the new buffer.
                let mut curr = self.node(best_child).next.get();
                while let Some(h) = curr {
                    let n = self.node(h);
                    n.offset.set(n.offset.get() - self.node(best_child).offset.get());
                    curr = n.next.get();
                }

                self.node(best_child).offset.set(0);
                self.node(best_child).prev.set(None);
                self.headers = Some(best_child);
                if self.nb_headers_buffered >= FLAC_MIN_HEADERS {
                    self.best_header = Some(best_child);
                    return self.get_best_header();
                }
                self.best_header = None;
            } else {
                // No end frame: no need to delete the buffer; probably eof.
                let mut curr = self.headers;
                while let Some(h) = curr {
                    if h == bh {
                        break;
                    }
                    let temp = self.node(h).next.get();
                    self.free_header(h);
                    self.nb_headers_buffered -= 1;
                    curr = temp;
                }
                self.headers = self.node(bh).next.get();
                if let Some(h) = self.headers {
                    self.node(h).prev.set(None);
                }
                self.free_header(bh);
                self.nb_headers_buffered -= 1;
                // C: av_freep(&fpc->best_header)
                self.best_header = None;

                // Without a child, get_best_header() already returned
                // everything from this header to the end of the FIFO. At EOF
                // there can be no further frames, so any header still queued
                // is a false sync inside that frame. Drop them and drain the
                // FIFO, or the next flush emits part of the final frame a
                // second time.
                if self.end_padded {
                    let mut curr = self.headers;
                    while let Some(h) = curr {
                        let temp = self.node(h).next.get();
                        self.free_header(h);
                        self.nb_headers_buffered -= 1;
                        curr = temp;
                    }
                    self.headers = None;
                    let sz = self.fifo_buf.size();
                    self.fifo_buf.drain(sz);
                }
            }
        }

        // Find and score new headers.
        // buf_size is zero when flushing, so check for this since we do
        // not want to try to read more input once we have found the end.
        // Also note that buf can't be NULL.
        'main: {
            while (buf_size != 0 && read_end < buf_size && self.nb_headers_buffered < FLAC_MIN_HEADERS)
                || (buf_size == 0 && !self.end_padded)
            {
                // Pad the end once if EOF, to check the final region for headers.
                if buf_size == 0 {
                    self.end_padded = true;
                    read_end = read_start + MAX_FRAME_HEADER_SIZE as i32;
                } else {
                    // The maximum read size is the upper-bound of what the parser
                    // needs to have the required number of frames buffered.
                    let nb_desired = FLAC_MIN_HEADERS.wrapping_sub(self.nb_headers_buffered).wrapping_add(1);
                    read_end +=
                        (buf_size - read_end).min(nb_desired.wrapping_mul(FLAC_AVG_FRAME_SIZE));
                }

                if self.fifo_buf.space() == 0
                    && self.fifo_buf.size() / FLAC_AVG_FRAME_SIZE as usize
                        > (self.nb_headers_buffered.wrapping_mul(20) as i64) as usize
                {
                    // There is less than one valid flac header buffered for 20
                    // headers buffered. Therefore the fifo is most likely filled
                    // with invalid data and the input is not a flac file.
                    break 'main;
                }

                // Fill the buffer.
                let ret = if buf_size != 0 {
                    let lo = (read_start.max(0) as usize).min(buf.len());
                    let hi = (read_end.max(0) as usize).min(buf.len()).max(lo);
                    self.fifo_buf.write(&buf[lo..hi])
                } else {
                    let pad = [0u8; MAX_FRAME_HEADER_SIZE];
                    self.fifo_buf.write(&pad)
                };
                if ret.is_err() {
                    break 'main;
                }

                // Tag headers and update sequences.
                let mut start_offset = (self.fifo_buf.size() as i32)
                    .wrapping_sub((read_end - read_start) + (MAX_FRAME_HEADER_SIZE as i32 - 1));
                start_offset = start_offset.max(0);
                let nb_headers = self.find_new_headers(start_offset);

                self.nb_headers_buffered = nb_headers;
                // Wait till FLAC_MIN_HEADERS to output a valid frame.
                if !self.end_padded && self.nb_headers_buffered < FLAC_MIN_HEADERS {
                    if read_end < buf_size {
                        read_start = read_end;
                        continue;
                    }
                    break 'main;
                }

                // If headers found, update the scores since we have longer chains.
                if self.end_padded || self.nb_headers_found != 0 {
                    self.score_sequences();
                }

                // restore the state pre-padding
                // (only in the EOF iteration that wrote the padding: C would
                // subtract the 16 bytes from a data write as well and then
                // loop forever when more input arrives after a flush, which
                // is API misuse - documented safety guard.)
                if self.end_padded && buf_size == 0 {
                    let empty = self.fifo_buf.size() == MAX_FRAME_HEADER_SIZE;
                    let warp = self.fifo_buf.wptr < MAX_FRAME_HEADER_SIZE;
                    // HACK: drain the tail of the fifo
                    let cap = self.fifo_buf.capacity() as i64;
                    let mut w = self.fifo_buf.wptr as i64 - MAX_FRAME_HEADER_SIZE as i64;
                    if warp {
                        w += cap;
                    }
                    self.fifo_buf.wptr = w.max(0) as usize % cap.max(1) as usize;
                    self.fifo_buf.empty = empty;
                    read_start = 0;
                    read_end = 0;
                }
            }

            let mut curr = self.headers;
            while let Some(h) = curr {
                let (score, next) = {
                    let node = self.node(h);
                    (node.max_score.get(), node.next.get())
                };
                let better = match self.best_header {
                    None => true,
                    Some(bh) => score > self.node(bh).max_score.get(),
                };
                if better {
                    self.best_header = Some(h);
                }
                curr = next;
            }

            if let Some(bh) = self.best_header {
                if self.node(bh).max_score.get() <= 0 {
                    // Only accept a bad header if there is no other option to continue
                    if buf_size == 0 || read_end != 0 || self.nb_headers_buffered < FLAC_MIN_HEADERS
                    {
                        self.best_header = None;
                    }
                }
            }

            if let Some(bh) = self.best_header {
                self.best_header_valid = true;
                let off = self.node(bh).offset.get();
                if off > 0 {
                    // Output a junk frame.
                    // Set duration to 0. It is unknown or invalid in a junk frame.
                    self.duration = 0;
                    let packet = self.fifo_read_wrap(0, off as usize);
                    let index = if buf_size != 0 {
                        read_end
                    } else {
                        (off - self.fifo_buf.size() as i64) as i32
                    };
                    return FlacParseOutput { index, packet: Some(packet) };
                }
                if buf_size == 0 {
                    return self.get_best_header();
                }
            }
        }

        FlacParseOutput {
            index: if buf_size != 0 { read_end } else { 0 },
            packet: None,
        }
    }
}

impl Parser for FlacParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let out = self.parse_ex(data);
        let packet = out.packet.map(|bytes| {
            let mut pkt = AVPacket::new(&bytes);
            pkt.duration = i64::from(self.duration);
            pkt.pts = self.pts;
            pkt
        });
        Ok((out.index.max(0) as usize, packet))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_FLAC
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A valid FLAC frame header: fixed-blocksize, bs code 12 (4096),
    /// 44100 Hz (code 9), stereo independent, 16 bps, frame number 0.
    fn frame_header() -> Vec<u8> {
        // FF F8 | 0xC9 | 0x18 | 0x00 : sync, fixed, bs=12, sr=9, ch=1, bps=4,
        // frame number 0.
        let mut h = vec![0xFF, 0xF8, 0xC9, 0x18, 0x00, 0x00];
        let crc = {
            let table = av_crc_get_table(AvCrcId::Crc8Atm).unwrap();
            av_crc(table, 0, &h[..5]) as u8
        };
        h[5] = crc;
        h
    }

    #[test]
    fn frame_header_decodes() {
        let h = frame_header();
        let mut gb = GetBitContext::init_get_bits(&h);
        let mut fi = FlacFrameInfo::default();
        assert_eq!(flac_decode_frame_header(&mut gb, &mut fi), 0);
        assert_eq!(fi.blocksize, 4096);
        assert_eq!(fi.samplerate, 44100);
        assert_eq!(fi.channels, 2);
        assert_eq!(fi.bps, 16);
        assert_eq!(fi.ch_mode, FLAC_CHMODE_INDEPENDENT);
        assert_eq!(fi.is_var_size, 0);
        assert_eq!(fi.frame_or_sample_num, 0);
    }

    #[test]
    fn frame_header_crc_rejected() {
        let mut h = frame_header();
        h[5] ^= 0xFF;
        let mut gb = GetBitContext::init_get_bits(&h);
        let mut fi = FlacFrameInfo::default();
        assert_eq!(flac_decode_frame_header(&mut gb, &mut fi), AVERROR_INVALIDDATA);
    }

    #[test]
    fn frame_header_is_valid_checks_subframe_type() {
        let mut h = frame_header();
        // subframe zero bit + type 8 (fixed, order 0) -> valid
        h.push(0x10);
        let mut fi = FlacFrameInfo::default();
        assert!(frame_header_is_valid(&h, &mut fi));
        // type 2 is reserved
        h.pop();
        h.push(0x04);
        assert!(!frame_header_is_valid(&h, &mut fi));
    }

    #[test]
    fn fifo_wraps_and_grows() {
        let mut f = FifoBuffer::alloc(8);
        assert_eq!(f.size(), 0);
        assert_eq!(f.space(), 8);
        f.write(b"abcdef").unwrap();
        f.write(b"gh").unwrap();
        assert_eq!(f.size(), 8);
        assert_eq!(f.space(), 0);
        assert_eq!(f.read_wrap(0, 8), b"abcdefgh");
        assert_eq!(f.read_wrap(6, 4), b"ghab");
        f.drain(6);
        assert_eq!(f.size(), 2);
        assert_eq!(f.read_wrap(0, 2), b"gh");
        // grow with a wrapped ring: [gh] then write more
        f.write(b"ijklmnop").unwrap();
        assert_eq!(f.size(), 10);
        let all = f.read_wrap(0, 10);
        assert_eq!(all, b"ghijklmnop");
        f.drain(10);
        assert_eq!(f.size(), 0);
        assert!(f.empty);
    }

    #[test]
    fn fifo_read_limits_to_contiguous_run() {
        let mut f = FifoBuffer::alloc(8);
        f.write(b"01234567").unwrap();
        f.drain(6);
        f.write(b"ab").unwrap();
        // rptr = 6, wptr = 0 (wrapped)
        assert_eq!(f.size(), 4);
        let (s, n) = f.read(0, 4);
        assert_eq!((s, n), (6, 2));
        let (s, n) = f.read(2, 2);
        assert_eq!((s, n), (0, 2));
    }

    #[test]
    fn truncation_and_garbage_never_panic() {
        // Every prefix of a valid-looking header, then random data in many
        // chunk sizes, through the full parser.
        let h = frame_header();
        for n in 0..=h.len() {
            let mut p = FlacParser::new();
            let _ = p.parse_ex(&h[..n]);
            let _ = p.parse_ex(&[]);
        }
        let mut state = 0x1234_5678u32;
        for chunk in [1usize, 2, 3, 5, 7, 16, 64, 1000] {
            let mut p = FlacParser::new();
            for _ in 0..200 {
                let data: Vec<u8> = (0..chunk)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        state as u8
                    })
                    .collect();
                let _ = p.parse_ex(&data);
            }
            let _ = p.parse_ex(&[]);
        }
    }

    #[test]
    fn complete_frames_passthrough() {
        let mut p = FlacParser::new().with_complete_frames(true);
        let h = frame_header();
        let out = p.parse_ex(&h);
        assert_eq!(out.index, h.len() as i32);
        assert_eq!(out.packet.as_deref(), Some(&h[..]));
        assert_eq!(p.duration(), 4096);
        assert_eq!(p.sample_rate(), 44100);
    }
}
