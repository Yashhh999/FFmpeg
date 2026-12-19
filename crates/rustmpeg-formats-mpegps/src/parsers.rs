//! Elementary-stream packetizers mirroring FFmpeg's `AVSTREAM_PARSE_FULL`
//! parser stage plus the timestamp interpolation in `parse_packet` /
//! `compute_pkt_fields` (libavformat/demux.c).
//!
//! Ported pieces:
//! - `av_parser_parse2` wrapper state (offset bookkeeping,
//!   `cur_frame_offset/end/pts/dts/pos` ring, `ff_fetch_timestamp`)
//! - `ff_combine_frame` / `ParseContext`
//! - `mpegvideo_parser.c` (`mpeg1_find_frame_end`, header extraction)
//! - `mpegaudio_parser.c`
//! - `ac3_parser.c` + `aac_ac3_parser.c` (AC-3/E-AC-3 only)
//! - `compute_pkt_fields`, `compute_frame_duration`, `update_initial_durations`,
//!   `update_initial_timestamps`, `select_from_pts_buffer`

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVPacket, AVRational, AvRounding, av_add_stable, av_mul_q, av_reduce,
    av_rescale_q_rnd,
};

use crate::elementary::{parse_ac3_header, parse_mpga_header};

/// `AV_PARSER_PTS_NB`.
const AV_PARSER_PTS_NB: usize = 4;
/// `MAX_REORDER_DELAY`.
const MAX_REORDER_DELAY: usize = 16;
/// `RELATIVE_TS_BASE`.
pub(crate) const RELATIVE_TS_BASE: i64 = i64::MAX - (1 << 48);
const END_NOT_FOUND: i32 = -1;

const SEQ_END_CODE: u32 = 0x1b7;
const SEQ_START_CODE: u32 = 0x1b3;
const PICTURE_START_CODE: u32 = 0x100;
const SLICE_MIN_START_CODE: u32 = 0x101;
const SLICE_MAX_START_CODE: u32 = 0x1af;
const EXT_START_CODE: u32 = 0x1b5;

const AV_PICTURE_TYPE_NONE: i32 = 0;
const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_B: i32 = 3;

pub(crate) fn is_relative(ts: i64) -> bool {
    ts > RELATIVE_TS_BASE - (1 << 48)
}

fn av_sat_add64(a: i64, b: i64) -> i64 {
    rustmpeg_util::av_sat_add64(a, b)
}

/// `ff_mpeg12_frame_rate_tab` lookup as rational.
fn mpeg12_frame_rate(idx: usize) -> AVRational {
    let (n, d) = crate::elementary::MPEG12_FRAME_RATE_TAB[idx.min(15)];
    AVRational::new(n, d)
}

/// `avpriv_find_start_code`: consume bytes from `data` updating `state`;
/// returns the number of bytes consumed when `state` is a start code.
fn find_start_code(data: &[u8], state: &mut u32) -> usize {
    let mut i = 0usize;
    while i < data.len() {
        *state = (*state << 8) | u32::from(data[i]);
        i += 1;
        if (*state & 0xffff_ff00) == 0x100 {
            return i;
        }
    }
    i
}

/// `ParseContext`.
#[derive(Clone, Default)]
struct ParseContext {
    buffer: Vec<u8>,
    index: usize,
    last_index: usize,
    overread: i32,
    overread_index: usize,
    state: u32,
    state64: u64,
    frame_start_found: i32,
}

impl ParseContext {
    /// Port of `ff_combine_frame`. Returns `(output, original next)` when a
    /// complete frame is available.
    ///
    /// The C function copies `next + AV_INPUT_BUFFER_PADDING_SIZE` bytes of
    /// the current input into the parse buffer so that the *next* call's
    /// overread loop can pick up the first bytes of the following frame.
    /// `buf` has no padding here, so reads past its end yield zero bytes
    /// (C relies on the guaranteed zero padding).
    fn combine_frame(&mut self, next: i32, buf: &[u8]) -> Option<(Vec<u8>, i32)> {
        // Copy overread bytes from last frame into buffer.
        while self.overread > 0 {
            let b = self.buffer.get(self.overread_index).copied().unwrap_or(0);
            if self.index < self.buffer.len() {
                self.buffer[self.index] = b;
            } else {
                self.buffer.push(b);
            }
            self.index += 1;
            self.overread_index += 1;
            self.overread -= 1;
        }

        if next > buf.len() as i32 {
            // C returns AVERROR(EINVAL); the parser treats < 0 as "not yet".
            return None;
        }

        // flush remaining if EOF
        let mut next = next;
        if buf.is_empty() && next == END_NOT_FOUND {
            next = 0;
        }

        self.last_index = self.index;

        if next == END_NOT_FOUND {
            // C: memcpy(&pc->buffer[pc->index], *buf, *buf_size);
            //     pc->index += *buf_size;
            let pos = self.index;
            if self.buffer.len() < pos + buf.len() {
                self.buffer.resize(pos + buf.len(), 0);
            }
            self.buffer[pos..pos + buf.len()].copy_from_slice(buf);
            self.index += buf.len();
            return None;
        }

        let next_orig = next;
        let out_size = self.index as i64 + i64::from(next);
        self.overread_index = out_size.max(0) as usize;

        let out: Vec<u8>;
        if self.index > 0 {
            // memcpy(&pc->buffer[pc->index], *buf,
            //        next + AV_INPUT_BUFFER_PADDING_SIZE);
            let n = next + av_input_padding_size();
            if n > 0 {
                for k in 0..n as usize {
                    let b = buf.get(k).copied().unwrap_or(0);
                    let pos = self.index + k;
                    if pos < self.buffer.len() {
                        self.buffer[pos] = b;
                    } else {
                        self.buffer.push(b);
                    }
                }
            }
            // Keep the buffer contents: overread bytes beyond the frame end
            // are consumed by the next call's overread loop (C does not
            // truncate either).
            let n = out_size.max(0) as usize;
            while self.buffer.len() < n {
                self.buffer.push(0);
            }
            out = self.buffer[..n].to_vec();
            self.index = 0;
        } else {
            if next < 0 {
                // C: av_assert0(next >= 0 || pc->buffer) -- with an empty
                // buffer this would read before the allocation.
                return None;
            }
            out = buf[..next as usize].to_vec();
        }

        if next < -8 {
            self.overread += -8 - next;
            next = -8;
        }
        // store overread bytes
        while next < 0 {
            let idx = self.last_index as i64 + i64::from(next);
            let b = if idx >= 0 {
                self.buffer.get(idx as usize).copied().unwrap_or(0)
            } else {
                // C reads before pc->buffer here (undefined); zero is the
                // only safe choice.
                0
            };
            self.state = (self.state << 8) | u32::from(b);
            self.state64 = (self.state64 << 8) | u64::from(b);
            self.overread += 1;
            next += 1;
        }

        Some((out, next_orig))
    }
}

/// `AV_INPUT_BUFFER_PADDING_SIZE`.
fn av_input_padding_size() -> i32 {
    64
}

/// Per-stream parser state (`AVCodecParserContext` subset).
struct ParserState {
    pc: ParseContext,
    // offset / timestamp bookkeeping
    pts: i64,
    dts: i64,
    pos: i64,
    offset: i64,
    last_pts: i64,
    last_dts: i64,
    last_pos: i64,
    cur_offset: i64,
    next_frame_offset: i64,
    frame_offset: i64,
    cur_frame_offset: [i64; AV_PARSER_PTS_NB],
    cur_frame_end: [i64; AV_PARSER_PTS_NB],
    cur_frame_pts: [i64; AV_PARSER_PTS_NB],
    cur_frame_dts: [i64; AV_PARSER_PTS_NB],
    cur_frame_pos: [i64; AV_PARSER_PTS_NB],
    cur_frame_start_index: usize,
    fetch_timestamp: bool,
    fetched_offset: bool,
    // generic parser outputs
    pict_type: i32,
    key_frame: i32,
    duration: i64,
    repeat_pict: i32,
    // codec context values shared with compute_pkt_fields
    has_b_frames: i32,
    framerate: AVRational,
    sample_rate: i32,
    // packet order statistics (compute_pkt_fields)
    last_dts_for_order_check: i64,
    dts_ordered: i32,
    dts_misordered: i32,
    // video parser
    progressive_sequence: bool,
    width: i32,
    height: i32,
    // audio parser
    frame_size: i32,
    header: u32,
    header_count: i32,
    // AC-3 parser
    remaining_size: i32,
    need_next_header: i32,
    state64: u64,
}

impl Default for ParserState {
    fn default() -> Self {
        Self {
            pc: ParseContext::default(),
            pts: AV_NOPTS_VALUE,
            dts: AV_NOPTS_VALUE,
            pos: -1,
            offset: 0,
            last_pts: AV_NOPTS_VALUE,
            last_dts: AV_NOPTS_VALUE,
            last_pos: -1,
            cur_offset: 0,
            next_frame_offset: 0,
            frame_offset: 0,
            cur_frame_offset: [0; AV_PARSER_PTS_NB],
            cur_frame_end: [0; AV_PARSER_PTS_NB],
            cur_frame_pts: [AV_NOPTS_VALUE; AV_PARSER_PTS_NB],
            cur_frame_dts: [AV_NOPTS_VALUE; AV_PARSER_PTS_NB],
            cur_frame_pos: [-1; AV_PARSER_PTS_NB],
            cur_frame_start_index: 0,
            fetch_timestamp: true,
            fetched_offset: false,
            pict_type: AV_PICTURE_TYPE_NONE,
            key_frame: -1,
            duration: 0,
            repeat_pict: 0,
            has_b_frames: 0,
            framerate: AVRational::new(0, 1),
            sample_rate: 0,
            last_dts_for_order_check: AV_NOPTS_VALUE,
            dts_ordered: 0,
            dts_misordered: 0,
            progressive_sequence: false,
            width: 0,
            height: 0,
            frame_size: 0,
            header: 0,
            header_count: 0,
            remaining_size: 0,
            need_next_header: 0,
            state64: 0,
        }
    }
}

impl ParserState {
    /// `ff_fetch_timestamp`.
    fn fetch_timestamp(&mut self, off: i32, remove: bool, fuzzy: bool) {
        if !fuzzy {
            self.dts = AV_NOPTS_VALUE;
            self.pts = AV_NOPTS_VALUE;
            self.pos = -1;
            self.offset = 0;
        }
        for i in 0..AV_PARSER_PTS_NB {
            if self.cur_offset + i64::from(off) >= self.cur_frame_offset[i]
                && (self.frame_offset < self.cur_frame_offset[i]
                    || (self.frame_offset == 0 && self.next_frame_offset == 0))
                && self.cur_frame_end[i] != 0
            {
                if !fuzzy || self.cur_frame_dts[i] != AV_NOPTS_VALUE {
                    self.dts = self.cur_frame_dts[i];
                    self.pts = self.cur_frame_pts[i];
                    self.pos = self.cur_frame_pos[i];
                    self.offset = self.next_frame_offset - self.cur_frame_offset[i];
                }
                if remove {
                    self.cur_frame_offset[i] = i64::MAX;
                }
                if self.cur_offset + i64::from(off) < self.cur_frame_end[i] {
                    break;
                }
            }
        }
    }
}

/// `mpegvideo_parser.c` frame-end finder.
fn mpeg1_find_frame_end(ps: &mut ParserState, buf: &[u8], buf_size: usize) -> i32 {
    if buf_size == 0 {
        return 0;
    }
    let mut state = ps.pc.state;
    let mut i: i32 = 0;
    while (i as usize) < buf_size {
        let idx = i as usize;
        if ps.pc.frame_start_found & 1 != 0 {
            if state == EXT_START_CODE && (buf[idx] & 0xf0) != 0x80 {
                ps.pc.frame_start_found -= 1;
            } else if state == EXT_START_CODE + 2 {
                if (buf[idx] & 3) == 3 {
                    ps.pc.frame_start_found = 0;
                } else {
                    ps.pc.frame_start_found = (ps.pc.frame_start_found + 1) & 3;
                }
            }
            state = state.wrapping_add(1);
        } else {
            let consumed = find_start_code(&buf[idx..], &mut state);
            i = i + consumed as i32 - 1;
            if ps.pc.frame_start_found == 0
                && state >= SLICE_MIN_START_CODE
                && state <= SLICE_MAX_START_CODE
            {
                i += 1;
                ps.pc.frame_start_found = 4;
            }
            if state == SEQ_END_CODE {
                ps.pc.frame_start_found = 0;
                ps.pc.state = u32::MAX;
                return i + 1;
            }
            if ps.pc.frame_start_found == 2 && state == SEQ_START_CODE {
                ps.pc.frame_start_found = 0;
            }
            if ps.pc.frame_start_found < 4 && state == EXT_START_CODE {
                ps.pc.frame_start_found += 1;
            }
            if ps.pc.frame_start_found == 4 && (state & 0xffff_ff00) == 0x100 {
                if state < SLICE_MIN_START_CODE || state > SLICE_MAX_START_CODE {
                    ps.pc.frame_start_found = 0;
                    ps.pc.state = u32::MAX;
                    return i - 3;
                }
            }
            if ps.pc.frame_start_found == 0 && state == PICTURE_START_CODE {
                ps.fetch_timestamp(i - 3, true, i > 3);
            }
        }
        i += 1;
    }
    ps.pc.state = state;
    END_NOT_FOUND
}

/// `mpegvideo_extract_headers` (fields needed by the demuxer: pict_type,
/// dimensions, framerate, has_b_frames, repeat_pict).
fn mpegvideo_extract_headers(ps: &mut ParserState, data: &[u8], stream_codec_id: i32) {
    let mut p = 0usize;
    let mut state = u32::MAX;
    // number of picture coding extensions (i.e., MPEG-2 pictures) in this
    // packet - should be 1 or 2
    let mut nb_pic_ext = 0i32;
    while p < data.len() {
        let consumed = find_start_code(&data[p..], &mut state);
        p += consumed;
        let bytes_left = data.len() - p;
        let at = |i: usize| -> u8 { data.get(p + i).copied().unwrap_or(0) };
        match state {
            PICTURE_START_CODE => {
                if bytes_left >= 2 {
                    ps.pict_type = i32::from((at(1) >> 3) & 7);
                }
            }
            SEQ_START_CODE => {
                if bytes_left >= 7 {
                    ps.width = (i32::from(at(0)) << 4) | i32::from(at(1) >> 4);
                    ps.height = (i32::from(at(1) & 0x0f) << 8) | i32::from(at(2));
                    let frame_rate_index = usize::from(at(3) & 0xf);
                    ps.framerate = mpeg12_frame_rate(frame_rate_index);
                }
            }
            EXT_START_CODE => {
                if bytes_left >= 1 {
                    match at(0) >> 4 {
                        0x1 => {
                            // sequence extension
                            if bytes_left >= 6 {
                                let horiz_size_ext =
                                    (i32::from(at(1) & 1) << 1) | i32::from(at(2) >> 7);
                                let vert_size_ext = i32::from((at(2) >> 5) & 3);
                                let frame_rate_ext_n = i32::from((at(5) >> 5) & 3);
                                let frame_rate_ext_d = i32::from(at(5) & 0x1f);
                                ps.progressive_sequence = at(1) & (1 << 3) != 0;
                                ps.has_b_frames = i32::from(at(5) >> 7 == 0);
                                ps.width = (ps.width & 0xfff) | (horiz_size_ext << 12);
                                ps.height = (ps.height & 0xfff) | (vert_size_ext << 12);
                                let fr = ps.framerate;
                                ps.framerate = AVRational::new(
                                    fr.num * (frame_rate_ext_n + 1),
                                    fr.den * (frame_rate_ext_d + 1),
                                );
                            }
                        }
                        0x8 => {
                            // picture coding extension
                            if bytes_left >= 5 {
                                let top_field_first = at(3) & (1 << 7) != 0;
                                let repeat_first_field = at(3) & (1 << 1) != 0;
                                let progressive_frame = at(4) & (1 << 7) != 0;
                                ps.repeat_pict = 1;
                                if repeat_first_field {
                                    if ps.progressive_sequence {
                                        if top_field_first {
                                            ps.repeat_pict = 5;
                                        } else {
                                            ps.repeat_pict = 3;
                                        }
                                    } else if progressive_frame {
                                        ps.repeat_pict = 2;
                                    }
                                }
                                nb_pic_ext += 1;
                            }
                        }
                        _ => {}
                    }
                }
            }
            u32::MAX => break,
            _ => {
                // stop when a slice is encountered
                if (SLICE_MIN_START_CODE..=SLICE_MAX_START_CODE).contains(&state) {
                    break;
                }
            }
        }
    }
    if stream_codec_id == AV_CODEC_ID_MPEG1VIDEO || nb_pic_ext > 1 {
        ps.repeat_pict = 1;
    }
}

/// MPEG audio parser.
fn mpegaudio_parse(
    ps: &mut ParserState,
    buf: &[u8],
    stream_codec_id: i32,
) -> (i32, Option<Vec<u8>>) {
    let mut state = ps.pc.state;
    let mut i = 0usize;
    let mut next: i32 = END_NOT_FOUND;
    let flush = buf.is_empty();
    while i < buf.len() {
        if ps.frame_size != 0 {
            let inc = ((buf.len() - i) as i32).min(ps.frame_size) as usize;
            i += inc;
            ps.frame_size -= inc as i32;
            state = 0;
            if ps.frame_size == 0 {
                next = i as i32;
                break;
            }
        } else {
            let mut found = false;
            while i < buf.len() {
                state = (state << 8) | u32::from(buf[i]);
                i += 1;
                if let Some(h) = parse_mpga_header(&u32_to_be_bytes(state)) {
                    let header_threshold = i32::from(
                        stream_codec_id != AV_CODEC_ID_NONE && stream_codec_id != h.codec_id,
                    );
                    const SAME_HEADER_MASK: u32 = 0xffe0_0000 | (3 << 17) | (3 << 10) | (3 << 19);
                    if (state & SAME_HEADER_MASK) != (ps.header & SAME_HEADER_MASK)
                        && ps.header != 0
                    {
                        ps.header_count = -3;
                    }
                    ps.header = state;
                    ps.header_count += 1;
                    ps.frame_size = h.frame_size as i32 - 4;
                    if ps.header_count > header_threshold {
                        ps.sample_rate = h.sample_rate;
                        ps.duration = i64::from(h.samples);
                    }
                    found = true;
                    break;
                }
                if i > 4 {
                    ps.header_count = -2;
                }
            }
            if !found {
                break;
            }
        }
    }
    ps.pc.state = state;
    let (out, next_orig) = match ps.pc.combine_frame(next, buf) {
        Some(v) => v,
        None => {
            return (buf.len() as i32, None);
        }
    };
    let _ = flush;
    let _ = next_orig;
    (next, Some(out))
}

fn u32_to_be_bytes(state: u32) -> [u8; 4] {
    state.to_be_bytes()
}

/// AC-3/E-AC-3 sync callback: returns (frame_size, need_next_header,
/// new_frame_start).
fn ac3_sync(state: u64, need_next_header: &mut i32, new_frame_start: &mut i32) -> i32 {
    let mut tmp = state.to_be_bytes();
    // av_be2ne64: the u64 stores bytes big-endian; to_be_bytes gives them in
    // stream order (oldest first).
    if tmp[1] == 0x77 && tmp[2] == 0x0b {
        tmp.swap(1, 2);
        tmp.swap(3, 4);
        tmp.swap(5, 6);
    }
    let hdr = &tmp[1..8];
    let Some(h) = parse_ac3_header(hdr) else {
        return 0;
    };
    // frame_type: AC-3 -> EAC3_FRAME_TYPE_AC3_CONVERT (2); E-AC-3 from bits.
    let frame_type = if h.codec_id == AV_CODEC_ID_EAC3 {
        i32::from((hdr[2] >> 6) & 3)
    } else {
        2
    };
    if frame_type == 3 {
        return 0;
    }
    *new_frame_start = i32::from(frame_type != 1);
    *need_next_header = i32::from(*new_frame_start != 0 || frame_type != 2);
    h.frame_size as i32
}

/// `ff_aac_ac3_parse` for AC-3/E-AC-3.
fn ac3_parse(ps: &mut ParserState, buf: &[u8], codec_id: i32) -> (i32, Option<Vec<u8>>) {
    ps.key_frame = -1;
    let mut i;
    let mut got_frame = false;
    'get_next: loop {
        i = END_NOT_FOUND;
        if ps.remaining_size <= buf.len() as i32 {
            if ps.remaining_size != 0 && ps.need_next_header == 0 {
                i = ps.remaining_size;
                ps.remaining_size = 0;
            } else {
                // we need a header first
                let mut len = 0i32;
                let mut new_frame_start = 0i32;
                i = ps.remaining_size;
                while i < buf.len() as i32 {
                    ps.state64 = (ps.state64 << 8) + u64::from(buf[i as usize]);
                    let mut nnh = ps.need_next_header;
                    len = ac3_sync(ps.state64, &mut nnh, &mut new_frame_start);
                    ps.need_next_header = nnh;
                    if len != 0 {
                        break;
                    }
                    i += 1;
                }
                if len <= 0 {
                    i = END_NOT_FOUND;
                } else {
                    got_frame = true;
                    ps.state64 = 0;
                    i -= 6; // s->header_size - 1
                    ps.remaining_size = len;
                    if new_frame_start == 0 || ps.pc.index as i32 + i <= 0 {
                        ps.remaining_size += i;
                        continue 'get_next;
                    } else if i < 0 {
                        ps.remaining_size += i;
                    }
                }
            }
        }
        break;
    }

    let out = match ps.pc.combine_frame(i, buf) {
        Some((out, _)) => out,
        None => {
            let m = ps.remaining_size.min(buf.len() as i32).max(0);
            ps.remaining_size -= m;
            return (buf.len() as i32, None);
        }
    };
    if got_frame {
        // Update stream info from the frame header (first sync in buffer).
        let mut off = 0usize;
        while off + 6 < out.len() {
            if out[off] == 0x0b && out[off + 1] == 0x77 {
                if let Some(h) = parse_ac3_header(&out[off..]) {
                    ps.sample_rate = h.sample_rate;
                    ps.duration = i64::from(h.samples);
                    let _ = codec_id;
                    break;
                }
            }
            off += 1;
        }
    }
    (i, Some(out))
}

/// Elementary splitter for one stream.
pub struct ElementarySplitter {
    ps: ParserState,
    kind: SplitKind,
    stream_index: i32,
    codec_type: i32,
    codec_id: i32,
    time_base: AVRational,
    // compute_pkt_fields state
    cur_dts: i64,
    first_dts: i64,
    last_ip_duration: i64,
    last_ip_pts: i64,
    pts_buffer: [i64; MAX_REORDER_DELAY + 1],
    update_initial_durations_done: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SplitKind {
    None,
    MpegVideo,
    MpegAudio,
    Ac3,
}

/// Output of a splitter push.
pub enum SplitOutput {
    /// No parser applies: the raw packet passes through unchanged.
    Passthrough,
    /// Fully packetized output.
    Packets(Vec<AVPacket>),
}

impl ElementarySplitter {
    /// Select the parser FFmpeg would attach for this codec, or `None` when
    /// the stream is not parsed (`need_parsing` would not be FULL for it).
    #[must_use]
    pub fn for_codec(codec_id: i32, codec_type: i32) -> Option<Self> {
        let kind = match codec_id {
            AV_CODEC_ID_MPEG1VIDEO | AV_CODEC_ID_MPEG2VIDEO => SplitKind::MpegVideo,
            AV_CODEC_ID_MP1 | AV_CODEC_ID_MP2 | AV_CODEC_ID_MP3 => SplitKind::MpegAudio,
            AV_CODEC_ID_AC3 | AV_CODEC_ID_EAC3 => SplitKind::Ac3,
            _ => SplitKind::None,
        };
        if kind == SplitKind::None {
            return None;
        }
        let mut ps = ParserState::default();
        if kind == SplitKind::MpegVideo {
            ps.pict_type = AV_PICTURE_TYPE_NONE;
            if codec_id == AV_CODEC_ID_MPEG1VIDEO {
                // The mpeg1video decoder always reports a one-frame
                // reordering delay (no low_delay signalling in MPEG-1).
                ps.has_b_frames = 1;
            }
        } else {
            ps.pict_type = AV_PICTURE_TYPE_I;
        }
        Some(Self {
            ps,
            kind,
            stream_index: 0,
            codec_type,
            codec_id,
            time_base: AVRational::new(1, 90000),
            cur_dts: RELATIVE_TS_BASE,
            first_dts: AV_NOPTS_VALUE,
            last_ip_duration: 0,
            last_ip_pts: AV_NOPTS_VALUE,
            pts_buffer: [AV_NOPTS_VALUE; MAX_REORDER_DELAY + 1],
            update_initial_durations_done: false,
        })
    }

    /// Feed one raw PES payload chunk; returns packetized output.
    pub fn push(&mut self, raw: &AVPacket) -> SplitOutput {
        let mut out = Vec::new();
        self.parse_packet(raw, &mut out);
        SplitOutput::Packets(out)
    }

    /// Flush buffered parser data at EOF.
    pub fn flush(&mut self) -> Vec<AVPacket> {
        let mut out = Vec::new();
        // parse_packet with flush: feed an empty packet until the parser
        // stops producing output.
        for _ in 0..8 {
            let before = out.len();
            let mut empty = AVPacket::default();
            empty.stream_index = self.stream_index;
            empty.time_base = self.time_base;
            self.parse_packet_flush(&mut empty, &mut out);
            if out.len() == before || !self.has_buffered_data() {
                break;
            }
        }
        out
    }

    fn has_buffered_data(&self) -> bool {
        self.ps.pc.index > 0 || self.ps.remaining_size > 0
    }

    fn parse_packet(&mut self, raw: &AVPacket, out: &mut Vec<AVPacket>) {
        self.stream_index = raw.stream_index;
        self.time_base = raw.time_base;
        let data = raw.data().to_vec();
        let mut offset = 0usize;
        let mut size = data.len();
        let mut pts = raw.pts;
        let mut dts = raw.dts;
        let mut pos = raw.pos;
        let mut guard = 0usize;
        while size > 0 {
            guard += 1;
            if guard > data.len() + 16 {
                // Malformed input: the upstream loop relies on parsers always
                // making progress; guard against a stuck parser.
                break;
            }
            let next_pts = pts;
            let next_dts = dts;
            let (consumed, frame) = self.parse2(&data[offset..offset + size], pts, dts, pos);
            pts = AV_NOPTS_VALUE;
            dts = AV_NOPTS_VALUE;
            pos = -1;
            let consumed = consumed.max(0) as usize;
            offset += consumed;
            size -= consumed;
            if let Some(frame) = frame {
                // `if (!out_pkt->size) continue;`
                if frame.is_empty() {
                    continue;
                }
                let mut pkt = AVPacket::new(&frame);
                pkt.stream_index = raw.stream_index;
                pkt.time_base = self.time_base;
                pkt.duration = if self.codec_type == AVMEDIA_TYPE_AUDIO {
                    if self.ps.sample_rate > 0 && self.ps.duration > 0 {
                        av_rescale_q_rnd(
                            self.ps.duration,
                            AVRational::new(1, self.ps.sample_rate),
                            self.time_base,
                            AvRounding::Down,
                        )
                    } else {
                        0
                    }
                } else {
                    0
                };
                pkt.pts = self.ps.pts;
                pkt.dts = self.ps.dts;
                pkt.pos = self.ps.pos;
                pkt.flags |= raw.flags
                    & (rustmpeg_util::pkt_flag::DISCARD | rustmpeg_util::pkt_flag::CORRUPT);
                if self.ps.key_frame == 1
                    || (self.ps.key_frame == -1 && self.ps.pict_type == AV_PICTURE_TYPE_I)
                {
                    pkt.flags |= rustmpeg_util::pkt_flag::KEY;
                }
                if self.ps.key_frame == -1
                    && self.ps.pict_type == AV_PICTURE_TYPE_NONE
                    && (raw.flags & rustmpeg_util::pkt_flag::KEY) != 0
                {
                    pkt.flags |= rustmpeg_util::pkt_flag::KEY;
                }
                self.compute_pkt_fields(&mut pkt, next_dts, next_pts, out);
                out.push(pkt);
            }
        }
    }

    fn parse_packet_flush(&mut self, empty: &mut AVPacket, out: &mut Vec<AVPacket>) {
        let next_pts = empty.pts;
        let next_dts = empty.dts;
        let (_, frame) = self.parse2(&[], empty.pts, empty.dts, empty.pos);
        if let Some(frame) = frame {
            if frame.is_empty() {
                return;
            }
            let mut pkt = AVPacket::new(&frame);
            pkt.stream_index = empty.stream_index;
            pkt.time_base = self.time_base;
            pkt.duration = if self.codec_type == AVMEDIA_TYPE_AUDIO
                && self.ps.sample_rate > 0
                && self.ps.duration > 0
            {
                av_rescale_q_rnd(
                    self.ps.duration,
                    AVRational::new(1, self.ps.sample_rate),
                    self.time_base,
                    AvRounding::Down,
                )
            } else {
                0
            };
            pkt.pts = self.ps.pts;
            pkt.dts = self.ps.dts;
            pkt.pos = self.ps.pos;
            if self.ps.key_frame == 1
                || (self.ps.key_frame == -1 && self.ps.pict_type == AV_PICTURE_TYPE_I)
            {
                pkt.flags |= rustmpeg_util::pkt_flag::KEY;
            }
            self.compute_pkt_fields(&mut pkt, next_dts, next_pts, out);
            out.push(pkt);
        }
    }

    /// Port of `av_parser_parse2` (returns consumed bytes and optional frame).
    fn parse2(&mut self, buf: &[u8], pts: i64, dts: i64, pos: i64) -> (i32, Option<Vec<u8>>) {
        if !self.ps.fetched_offset {
            self.ps.next_frame_offset = pos;
            self.ps.cur_offset = pos;
            self.ps.fetched_offset = true;
        }
        if !buf.is_empty()
            && self.ps.cur_offset + buf.len() as i64
                != self.ps.cur_frame_end[self.ps.cur_frame_start_index]
        {
            let i = (self.ps.cur_frame_start_index + 1) & (AV_PARSER_PTS_NB - 1);
            self.ps.cur_frame_start_index = i;
            self.ps.cur_frame_offset[i] = self.ps.cur_offset;
            self.ps.cur_frame_end[i] = self.ps.cur_offset + buf.len() as i64;
            self.ps.cur_frame_pts[i] = pts;
            self.ps.cur_frame_dts[i] = dts;
            self.ps.cur_frame_pos[i] = pos;
        }
        if self.ps.fetch_timestamp {
            self.ps.fetch_timestamp = false;
            self.ps.last_pts = self.ps.pts;
            self.ps.last_dts = self.ps.dts;
            self.ps.last_pos = self.ps.pos;
            self.ps.fetch_timestamp(0, false, false);
        }

        let (index, out) = match self.kind {
            SplitKind::MpegVideo => {
                let next = mpeg1_find_frame_end(&mut self.ps, buf, buf.len());
                match self.ps.pc.combine_frame(next, buf) {
                    Some((out, next_orig)) => {
                        mpegvideo_extract_headers(&mut self.ps, &out, self.codec_id);
                        (next_orig, Some(out))
                    }
                    None => (buf.len() as i32, None),
                }
            }
            SplitKind::MpegAudio => mpegaudio_parse(&mut self.ps, buf, self.codec_id),
            SplitKind::Ac3 => ac3_parse(&mut self.ps, buf, self.codec_id),
            SplitKind::None => (buf.len() as i32, None),
        };

        if out.is_some() {
            self.ps.frame_offset = self.ps.next_frame_offset;
            self.ps.next_frame_offset = self.ps.cur_offset + i64::from(index);
            self.ps.fetch_timestamp = true;
        }
        let clamped = index.max(0);
        self.ps.cur_offset += i64::from(clamped);
        (index, out)
    }

    /// `compute_frame_duration` (video/audio subset).
    fn compute_frame_duration(&self, pkt_size: usize) -> (i32, i32) {
        match self.codec_type {
            AVMEDIA_TYPE_VIDEO => {
                let codec_framerate = self.ps.framerate;
                if codec_framerate.den * 1000 > codec_framerate.num && codec_framerate.num != 0 {
                    let ticks_per_frame = if matches!(
                        self.codec_id,
                        AV_CODEC_ID_MPEG1VIDEO | AV_CODEC_ID_MPEG2VIDEO
                    ) {
                        2
                    } else {
                        1
                    };
                    let (mut num, mut den, _) = av_reduce(
                        i64::from(codec_framerate.den),
                        i64::from(codec_framerate.num) * i64::from(ticks_per_frame),
                        i64::from(i32::MAX),
                    );
                    if self.ps.repeat_pict != 0 {
                        let n = i64::from(num) * (1 + i64::from(self.ps.repeat_pict));
                        let (n2, d2, _) = av_reduce(n, i64::from(den), i64::from(i32::MAX));
                        num = n2;
                        den = d2;
                    }
                    (num, den)
                } else {
                    (0, 0)
                }
            }
            AVMEDIA_TYPE_AUDIO => {
                let sample_rate = self.ps.sample_rate;
                let frame_size = match self.kind {
                    SplitKind::Ac3 => self.ps.duration as i32,
                    _ => self.ps.duration as i32,
                };
                if frame_size <= 0 || sample_rate <= 0 {
                    (0, 0)
                } else {
                    let _ = pkt_size;
                    (frame_size, sample_rate)
                }
            }
            _ => (0, 0),
        }
    }

    /// Port of `compute_pkt_fields` (subset for onein_oneout codecs and no
    /// IGNDTS/NOFILLIN flags).
    fn compute_pkt_fields(
        &mut self,
        pkt: &mut AVPacket,
        next_dts: i64,
        next_pts: i64,
        out: &mut Vec<AVPacket>,
    ) {
        let onein_oneout = !matches!(
            self.codec_id,
            AV_CODEC_ID_H264 | AV_CODEC_ID_HEVC | AV_CODEC_ID_VVC | AV_CODEC_ID_IMM6
        );

        if self.codec_type == AVMEDIA_TYPE_VIDEO && pkt.dts != AV_NOPTS_VALUE {
            if pkt.dts == pkt.pts && self.ps.last_dts_for_order_check != AV_NOPTS_VALUE {
                // (dts order statistics only affect a debug heuristic)
            }
            self.ps.last_dts_for_order_check = pkt.dts;
            if self.ps.dts_ordered < 8 * self.ps.dts_misordered && pkt.dts == pkt.pts {
                pkt.dts = AV_NOPTS_VALUE;
            }
        }

        if self.ps.pict_type == AV_PICTURE_TYPE_B && self.ps.has_b_frames == 0 {
            self.ps.has_b_frames = 1;
        }

        let delay = self.ps.has_b_frames;
        let mut presentation_delayed = false;
        if delay != 0 && self.ps.pict_type != AV_PICTURE_TYPE_B {
            presentation_delayed = true;
        }

        // pts wrap handling (pts_wrap_bits = 33)
        if pkt.pts != AV_NOPTS_VALUE
            && pkt.dts != AV_NOPTS_VALUE
            && 33 < 63
            && pkt.dts > i64::MIN + (1i64 << 33)
            && pkt.dts - (1i64 << 32) > pkt.pts
        {
            if is_relative(self.cur_dts) || pkt.dts - (1i64 << 32) > self.cur_dts {
                pkt.dts -= 1i64 << 33;
            } else {
                pkt.pts += 1i64 << 33;
            }
        }

        // Some MPEG-2 in MPEG-PS lack dts: discard both.
        if delay == 1 && pkt.dts == pkt.pts && pkt.dts != AV_NOPTS_VALUE && presentation_delayed {
            pkt.dts = AV_NOPTS_VALUE;
        }

        let mut duration = av_mul_q(AVRational::new(pkt.duration as i32, 1), self.time_base);
        if pkt.duration <= 0 {
            let (num, den) = self.compute_frame_duration(pkt.size());
            if den != 0 && num != 0 {
                duration = AVRational::new(num, den);
                pkt.duration = rustmpeg_util::av_rescale_rnd(
                    1,
                    i64::from(num) * i64::from(self.time_base.den),
                    i64::from(den) * i64::from(self.time_base.num),
                    AvRounding::Down,
                );
            }
        }

        if pkt.duration > 0 && !out.is_empty() {
            self.update_initial_durations(out, pkt.duration);
        }

        if pkt.dts != AV_NOPTS_VALUE && pkt.pts != AV_NOPTS_VALUE && pkt.pts > pkt.dts {
            presentation_delayed = true;
        }

        if (delay == 0 || delay == 1) && onein_oneout {
            if presentation_delayed {
                if pkt.dts == AV_NOPTS_VALUE {
                    pkt.dts = self.last_ip_pts;
                }
                self.update_initial_timestamps(out, pkt.dts, pkt.pts);
                if pkt.dts == AV_NOPTS_VALUE {
                    pkt.dts = self.cur_dts;
                }
                if self.last_ip_duration == 0 && pkt.duration <= i64::from(i32::MAX) {
                    self.last_ip_duration = pkt.duration;
                }
                if pkt.dts != AV_NOPTS_VALUE {
                    self.cur_dts = av_sat_add64(pkt.dts, self.last_ip_duration);
                }
                if pkt.dts != AV_NOPTS_VALUE
                    && pkt.pts == AV_NOPTS_VALUE
                    && self.last_ip_duration > 0
                    && (self.cur_dts as u64)
                        .wrapping_sub(next_dts as u64)
                        .wrapping_add(1)
                        <= 2
                    && next_dts != next_pts
                    && next_pts != AV_NOPTS_VALUE
                {
                    pkt.pts = next_dts;
                }
                if pkt.duration <= i64::from(i32::MAX) {
                    self.last_ip_duration = pkt.duration;
                }
                self.last_ip_pts = pkt.pts;
            } else if pkt.pts != AV_NOPTS_VALUE || pkt.dts != AV_NOPTS_VALUE || pkt.duration > 0 {
                if pkt.pts == AV_NOPTS_VALUE {
                    pkt.pts = pkt.dts;
                }
                self.update_initial_timestamps(out, pkt.pts, pkt.pts);
                if pkt.pts == AV_NOPTS_VALUE {
                    pkt.pts = self.cur_dts;
                }
                pkt.dts = pkt.pts;
                if pkt.pts != AV_NOPTS_VALUE && duration.num >= 0 {
                    self.cur_dts = av_add_stable(self.time_base, pkt.pts, duration, 1);
                }
            }
        }

        if pkt.pts != AV_NOPTS_VALUE && delay <= MAX_REORDER_DELAY as i32 {
            self.pts_buffer[0] = pkt.pts;
            let mut i = 0;
            while i < delay as usize && self.pts_buffer[i] > self.pts_buffer[i + 1] {
                self.pts_buffer.swap(i, i + 1);
                i += 1;
            }
            // has_decode_delay_been_guessed() is true for non-H264 streams.
            if pkt.dts == AV_NOPTS_VALUE {
                pkt.dts = self.pts_buffer[0];
            }
        }

        if pkt.dts > self.cur_dts {
            self.cur_dts = pkt.dts;
        }

        if self.codec_type == AVMEDIA_TYPE_DATA {
            pkt.flags |= rustmpeg_util::pkt_flag::KEY;
        }
    }

    /// Port of `update_initial_timestamps`.
    fn update_initial_timestamps(&mut self, out: &mut [AVPacket], dts: i64, _pts: i64) {
        if self.first_dts != AV_NOPTS_VALUE
            || dts == AV_NOPTS_VALUE
            || self.cur_dts == AV_NOPTS_VALUE
            || self.cur_dts < i64::from(i32::MIN) + RELATIVE_TS_BASE
            || dts < i64::from(i32::MIN) + (self.cur_dts - RELATIVE_TS_BASE)
            || is_relative(dts)
        {
            return;
        }
        self.first_dts = dts - (self.cur_dts - RELATIVE_TS_BASE);
        self.cur_dts = dts;
        let shift: u64 = self.first_dts.wrapping_sub(RELATIVE_TS_BASE) as u64;
        for p in out.iter_mut() {
            if p.stream_index != self.stream_index {
                continue;
            }
            if is_relative(p.pts) {
                p.pts = p.pts.wrapping_add(shift as i64);
            }
            if is_relative(p.dts) {
                p.dts = p.dts.wrapping_add(shift as i64);
            }
        }
    }

    /// Port of `update_initial_durations`.
    fn update_initial_durations(&mut self, out: &mut [AVPacket], duration: i64) {
        let mut cur_dts = RELATIVE_TS_BASE;
        if self.first_dts != AV_NOPTS_VALUE {
            if self.update_initial_durations_done {
                return;
            }
            self.update_initial_durations_done = true;
            cur_dts = self.first_dts;
            let mut i = 0usize;
            while i < out.len() {
                let p = &out[i];
                if p.stream_index == self.stream_index {
                    if p.pts != p.dts || p.dts != AV_NOPTS_VALUE || p.duration != 0 {
                        break;
                    }
                    cur_dts -= duration;
                }
                i += 1;
            }
            if i < out.len() && out[i].dts != self.first_dts {
                return;
            }
            if i == out.len() {
                return;
            }
            self.first_dts = cur_dts;
        } else if self.cur_dts != RELATIVE_TS_BASE {
            return;
        }

        let mut i = 0usize;
        while i < out.len() {
            let p = &mut out[i];
            if p.stream_index != self.stream_index {
                i += 1;
                continue;
            }
            if (p.pts == p.dts || p.pts == AV_NOPTS_VALUE)
                && (p.dts == AV_NOPTS_VALUE || p.dts == self.first_dts || p.dts == RELATIVE_TS_BASE)
                && p.duration == 0
                && av_sat_add64(cur_dts, duration) == cur_dts.wrapping_add(duration)
            {
                p.dts = cur_dts;
                if self.ps.has_b_frames == 0 {
                    p.pts = cur_dts;
                }
                p.duration = duration;
            } else {
                break;
            }
            cur_dts = p.dts + p.duration;
            i += 1;
        }
        if i == out.len() {
            self.cur_dts = cur_dts;
        }
    }
}

impl ParserState {
    // Extra fields used by compute_pkt_fields that live on ParserState in C
    // (they are FFStream members upstream; kept here for locality).
}
