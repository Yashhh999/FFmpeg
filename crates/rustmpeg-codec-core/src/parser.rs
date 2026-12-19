//! `libavcodec/parser.c` - literal port of FFmpeg release/9.1, plus the
//! `AVCodecParserContext` / `AVCodecParser` framework of `avcodec.h`.
//!
//! # Coverage
//!
//! * [`AVCodecParserContext`] with every field of the C struct,
//!   [`av_parser_init`], [`av_parser_parse2`], [`av_parser_close`],
//!   [`av_parser_iterate`] and [`ff_fetch_timestamp`].
//! * [`ParseContext`] + [`ff_combine_frame`] (`parser.c` /
//!   `parser_internal.h`) and [`ff_parse_close`].
//! * The parser "list": [`ParserRegistry`] holds the registered
//!   [`AVCodecParser`] descriptors (C's `parser_list[]` from parsers.c). In C
//!   the list is global; here it is explicit, like
//!   [`crate::traits::CodecRegistry`].
//!
//! # Mapping onto the local parser traits
//!
//! C parsers are callback tables operating on `AVCodecParserContext`.
//! [`crate::traits::Parser`] is the local callback boundary:
//! `parse(&[u8]) -> (consumed, Option<AVPacket>)`. [`ParserImpl`] is the
//! context-aware form used by [`av_parser_parse2`]; [`SimpleParser`] adapts
//! any local `Parser` implementation to it.
//!
//! # Documented limits
//!
//! * `parser_init` cannot fail in the local model: the registry factory
//!   ([`AVCodecParser::create`]) is the constructor *and* the init callback,
//!   so C's `ffparser->init(s)` error path is not representable.
//! * The local `Parser` trait does not expose `AVCodecParserContext`, so
//!   side info a C parser writes there (`duration`, `pict_type`, `format`,
//!   `width`, ...) is not propagated by [`SimpleParser`]; the concrete parser
//!   structs expose it through their own accessors instead. The
//!   `AVCodecParserContext` fields exist and the `av_parser_parse2` FILL
//!   block below is literal, so a native [`ParserImpl`] can set them.
//! * The C parse callback may return a negative index; [`ParserImpl`] keeps
//!   the `i32` return for that, but `crate::traits::Parser` returns `usize`,
//!   so `SimpleParser` can only produce non-negative indices. The
//!   `av_assert0(index > -0x20000000)` check and the final `index < 0`
//!   clamp are still ported.
//! * `AVCodecParserContext.priv_data` is called with `&mut AVCodecParserContext`
//!   split out of the context around the call (C aliases through a raw
//!   pointer); the observable behavior is the same.
//! * The C parser list also contains parsers that are not implemented in this
//!   workspace. The registry only holds what the caller registers.
//!
//! # Traps
//!
//! * `av_parser_init()` leaves `pts`/`dts` at 0 until the first
//!   `av_parser_parse2()` call runs `ff_fetch_timestamp`, which resets them to
//!   `AV_NOPTS_VALUE`. This is literal C behavior.
//! * `ff_combine_frame` keeps bytes past the returned frame in its buffer for
//!   the next call (`overread`); never truncate `ParseContext::buffer`.

// Casts mirror the C implicit conversions of the original code.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use rustmpeg_util::frame::picture_type;
use rustmpeg_util::{AVERROR_BUG, AV_NOPTS_VALUE, AVPacket, averror};

use crate::avcodec::AVCodecContext;
use crate::codec_desc::avcodec_descriptor_get;
use crate::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_NONE};
use crate::codec_par::AV_INPUT_BUFFER_PADDING_SIZE;
use crate::traits::Parser;

/// `END_NOT_FOUND` (`libavcodec/parser.h`).
pub const END_NOT_FOUND: i32 = -100;

/// `AV_PARSER_PTS_NB` (`avcodec.h`).
pub const AV_PARSER_PTS_NB: usize = 4;

/// `PARSER_FLAG_COMPLETE_FRAMES`.
pub const PARSER_FLAG_COMPLETE_FRAMES: i32 = 0x0001;
/// `PARSER_FLAG_ONCE`.
pub const PARSER_FLAG_ONCE: i32 = 0x0002;
/// `PARSER_FLAG_FETCHED_OFFSET`.
pub const PARSER_FLAG_FETCHED_OFFSET: i32 = 0x0004;
/// `PARSER_FLAG_USE_CODEC_TS`.
pub const PARSER_FLAG_USE_CODEC_TS: i32 = 0x1000;

// ===========================================================================
// ParseContext / ff_combine_frame (parser.c)
// ===========================================================================

/// `ParseContext` (`parser_internal.h`).
#[derive(Debug, Clone, Default)]
pub struct ParseContext {
    /// `buffer`: accumulated frame bytes (never truncated - overread bytes of
    /// the next frame live past `index`).
    pub buffer: Vec<u8>,
    /// `index`: bytes buffered for the current frame.
    pub index: i32,
    /// `last_index`: `index` at entry of the last `ff_combine_frame` call.
    pub last_index: i32,
    /// `buffer_size`: allocation size tracked by `av_fast_realloc`.
    pub buffer_size: u32,
    /// `state`: last few bytes in MSB order.
    pub state: u32,
    /// `frame_start_found`.
    pub frame_start_found: i32,
    /// `overread`: bytes irreversibly read from the next frame.
    pub overread: i32,
    /// `overread_index`: index of the overread bytes in `buffer`.
    pub overread_index: i32,
    /// `state64`: last 8 bytes in MSB order.
    pub state64: u64,
}

impl ParseContext {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn set_buffer_byte(&mut self, pos: usize, byte: u8) {
        if self.buffer.len() <= pos {
            self.buffer.resize(pos + 1, 0);
        }
        self.buffer[pos] = byte;
    }

    /// `av_fast_realloc(pc->buffer, &pc->buffer_size, min_size)`: grow with
    /// 1/16 + 32 slack. Allocation failure aborts in Rust, so this cannot
    /// report the C NULL.
    fn fast_realloc(&mut self, min_size: usize) {
        if min_size as u64 <= u64::from(self.buffer_size) {
            return;
        }
        let new_size = min_size
            .saturating_add(min_size / 16)
            .saturating_add(32);
        self.buffer.resize(new_size, 0);
        self.buffer_size = u32::try_from(new_size).unwrap_or(u32::MAX);
    }
}

/// `ff_combine_frame()` (`libavcodec/parser.c`).
///
/// C takes `const uint8_t **buf, int *buf_size` and returns -1 (buffered),
/// 0 (frame ready; `*buf`/`*buf_size` describe it) or an error. The Rust port
/// returns `(return_value, frame)` where `frame` is the C `*buf[..*buf_size]`
/// view (copied) when the return value is 0.
///
/// # Errors
///
/// `AVERROR(EINVAL)` when `next > buf.len()`; `AVERROR(ENOMEM)` for the C
/// reallocation-failure path (only reachable for a negative `next` beyond the
/// buffered data); `AVERROR_INVALIDDATA` where C would produce a negative
/// frame size or index out of bounds (the C code trusts the parser there).
pub fn ff_combine_frame(
    pc: &mut ParseContext,
    next: i32,
    buf: &[u8],
) -> Result<(i32, Option<Vec<u8>>), i32> {
    // Copy overread bytes from the last frame into the buffer.
    while pc.overread > 0 {
        let byte = pc
            .buffer
            .get(pc.overread_index.max(0) as usize)
            .copied()
            .unwrap_or(0);
        let index = pc.index.max(0) as usize;
        pc.set_buffer_byte(index, byte);
        pc.index += 1;
        pc.overread_index += 1;
        pc.overread -= 1;
    }

    if i64::from(next) > buf.len() as i64 {
        return Err(averror(22)); // AVERROR(EINVAL)
    }

    let mut next = next;
    // Flush remaining data if EOF.
    if buf.is_empty() && next == END_NOT_FOUND {
        next = 0;
    }

    pc.last_index = pc.index;

    // Copy into buffer and return.
    if next == END_NOT_FOUND {
        let start = pc.index.max(0) as usize;
        let needed = buf
            .len()
            .saturating_add(start)
            .saturating_add(AV_INPUT_BUFFER_PADDING_SIZE);
        pc.fast_realloc(needed);
        pc.buffer[start..start + buf.len()].copy_from_slice(buf);
        for b in &mut pc.buffer[start + buf.len()..needed] {
            *b = 0;
        }
        pc.index = pc.index.saturating_add(buf.len() as i32);
        return Ok((-1, None));
    }

    // av_assert0(next >= 0 || pc->buffer): pc->buffer always exists here.
    let packet_size = i64::from(pc.index) + i64::from(next);
    if packet_size < 0 {
        // C would set a negative *buf_size / overread_index and then index
        // before the buffer; report a safe error instead.
        return Err(rustmpeg_util::AVERROR_INVALIDDATA);
    }
    pc.overread_index = packet_size as i32;

    let frame: Option<Vec<u8>>;
    if pc.index != 0 {
        let start = pc.index as usize;
        let needed = packet_size as usize + AV_INPUT_BUFFER_PADDING_SIZE;
        pc.fast_realloc(needed);
        if next > -(AV_INPUT_BUFFER_PADDING_SIZE as i32) {
            let n = (next + AV_INPUT_BUFFER_PADDING_SIZE as i32) as usize;
            let avail = buf.len().min(n);
            pc.buffer[start..start + avail].copy_from_slice(&buf[..avail]);
            // C reads the input padding (zeros) past buf; zero-fill instead.
            for b in &mut pc.buffer[start + avail..start + n] {
                *b = 0;
            }
        }
        pc.index = 0;
        frame = Some(pc.buffer[..packet_size as usize].to_vec());
    } else {
        frame = Some(buf[..packet_size as usize].to_vec());
    }

    if next < -8 {
        pc.overread += -8 - next;
        next = -8;
    }
    // Store overread bytes.
    while next < 0 {
        let pos = i64::from(pc.last_index) + i64::from(next);
        let byte = if pos >= 0 {
            pc.buffer.get(pos as usize).copied().unwrap_or(0)
        } else {
            0
        };
        pc.state = (pc.state << 8) | u32::from(byte);
        pc.state64 = (pc.state64 << 8) | u64::from(byte);
        pc.overread += 1;
        next += 1;
    }

    Ok((0, frame))
}

// ===========================================================================
// AVCodecParserContext
// ===========================================================================

/// `AVCodecParser` (`avcodec.h`): the static parser descriptor. In C it is a
/// prefix of `FFCodecParser`; the local model keeps the factory in the same
/// struct.
#[derive(Clone, Copy)]
pub struct AVCodecParser {
    /// `codec_ids[7]`: codec IDs handled (`AV_CODEC_ID_NONE` padded).
    pub codec_ids: [i32; 7],
    /// Parser name (C: `FFCodecParser.p.name`).
    pub name: &'static str,
    /// Creates the private parser state (C: `priv_data_size` + `init`).
    pub create: fn() -> Box<dyn ParserImpl + Send>,
}

impl AVCodecParser {
    /// Build a descriptor (codec id list is zero-padded with
    /// `AV_CODEC_ID_NONE`).
    #[must_use]
    pub fn new(
        codec_ids: &[i32],
        name: &'static str,
        create: fn() -> Box<dyn ParserImpl + Send>,
    ) -> Self {
        let mut ids = [AV_CODEC_ID_NONE; 7];
        for (dst, src) in ids.iter_mut().zip(codec_ids.iter()) {
            *dst = *src;
        }
        Self {
            codec_ids: ids,
            name,
            create,
        }
    }

    /// Whether this parser handles `codec_id` (C's seven-way compare).
    #[must_use]
    pub fn handles(&self, codec_id: i32) -> bool {
        self.codec_ids.contains(&codec_id)
    }
}

/// Context-aware parser callback (`AVCodecParserContext.parse`).
///
/// The local [`Parser`] trait is the simple form; [`SimpleParser`] adapts it.
pub trait ParserImpl: Send {
    /// Parse `buf`; returns the C `index` (may be negative) and the parsed
    /// packet, if any.
    ///
    /// # Errors
    ///
    /// Parser-specific `AVERROR` codes.
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32>;

    /// `FFCodecParser.close`.
    fn close(&mut self) {}

    /// Codec ID of the parser state.
    fn codec_id(&self) -> i32;
}

/// Adapter from [`Parser`] to [`ParserImpl`].
pub struct SimpleParser<T: Parser + Send> {
    pub inner: T,
}

impl<T: Parser + Send> SimpleParser<T> {
    pub fn new(inner: T) -> Self {
        Self { inner }
    }
}

impl<T: Parser + Send> ParserImpl for SimpleParser<T> {
    fn parse(
        &mut self,
        _s: &mut AVCodecParserContext,
        _avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let (consumed, pkt) = self.inner.parse(buf)?;
        Ok((i32::try_from(consumed).unwrap_or(i32::MAX), pkt))
    }

    fn codec_id(&self) -> i32 {
        self.inner.codec_id()
    }
}

/// `AVCodecParserContext` (`avcodec.h`), every field of the C struct.
pub struct AVCodecParserContext {
    /// Parser private state (C: `void *priv_data`).
    pub priv_data: Option<Box<dyn ParserImpl + Send>>,
    /// The parser this context was created from (C: `const AVCodecParser *`).
    pub parser: Option<AVCodecParser>,
    /// Offset of the current frame.
    pub frame_offset: i64,
    /// Current offset, incremented by every `av_parser_parse2`.
    pub cur_offset: i64,
    /// Offset of the next frame.
    pub next_frame_offset: i64,
    /// Picture type (`AVPictureType`).
    pub pict_type: i32,
    /// Frame duration multiplier (telecine).
    pub repeat_pict: i32,
    /// PTS of the current frame.
    pub pts: i64,
    /// DTS of the current frame.
    pub dts: i64,
    /// Previous PTS.
    pub last_pts: i64,
    /// Previous DTS.
    pub last_dts: i64,
    /// Fetch timestamps on the next call.
    pub fetch_timestamp: i32,
    /// Ring buffer position of the current packet descriptor.
    pub cur_frame_start_index: i32,
    /// `cur_frame_offset[AV_PARSER_PTS_NB]`.
    pub cur_frame_offset: [i64; AV_PARSER_PTS_NB],
    /// `cur_frame_pts[AV_PARSER_PTS_NB]`.
    pub cur_frame_pts: [i64; AV_PARSER_PTS_NB],
    /// `cur_frame_dts[AV_PARSER_PTS_NB]`.
    pub cur_frame_dts: [i64; AV_PARSER_PTS_NB],
    /// `PARSER_FLAG_*` bitmask.
    pub flags: i32,
    /// Byte offset from the starting packet start.
    pub offset: i64,
    /// `cur_frame_end[AV_PARSER_PTS_NB]`.
    pub cur_frame_end: [i64; AV_PARSER_PTS_NB],
    /// -1 = unset, else key frame flag.
    pub key_frame: i32,
    /// Timestamp sync point (`INT_MIN` = unused).
    pub dts_sync_point: i32,
    /// Offset of the current timestamp against the last sync point.
    pub dts_ref_dts_delta: i32,
    /// Presentation delay of the current frame.
    pub pts_dts_delta: i32,
    /// `cur_frame_pos[AV_PARSER_PTS_NB]`.
    pub cur_frame_pos: [i64; AV_PARSER_PTS_NB],
    /// Byte position of the currently parsed frame.
    pub pos: i64,
    /// Previous frame byte position.
    pub last_pos: i64,
    /// Duration of the current frame.
    pub duration: i32,
    /// `AVFieldOrder`.
    pub field_order: i32,
    /// `AVPictureStructure`.
    pub picture_structure: i32,
    /// Picture number in output order.
    pub output_picture_number: i32,
    /// Dimensions intended for presentation.
    pub width: i32,
    /// Dimensions intended for presentation.
    pub height: i32,
    /// Dimensions of the coded video.
    pub coded_width: i32,
    /// Dimensions of the coded video.
    pub coded_height: i32,
    /// Format of the coded data (`AVPixelFormat` / `AVSampleFormat`).
    pub format: i32,
}

impl AVCodecParserContext {
    /// `av_mallocz(sizeof(AVCodecParserContext))` plus the field
    /// initializations of `av_parser_init`.
    #[must_use]
    pub fn new(parser: AVCodecParser) -> Self {
        Self {
            priv_data: None,
            parser: Some(parser),
            frame_offset: 0,
            cur_offset: 0,
            next_frame_offset: 0,
            pict_type: picture_type::I,
            repeat_pict: 0,
            pts: 0,
            dts: 0,
            last_pts: 0,
            last_dts: 0,
            fetch_timestamp: 1,
            cur_frame_start_index: 0,
            cur_frame_offset: [0; AV_PARSER_PTS_NB],
            cur_frame_pts: [0; AV_PARSER_PTS_NB],
            cur_frame_dts: [0; AV_PARSER_PTS_NB],
            flags: 0,
            offset: 0,
            cur_frame_end: [0; AV_PARSER_PTS_NB],
            key_frame: -1,
            dts_sync_point: i32::MIN,
            dts_ref_dts_delta: i32::MIN,
            pts_dts_delta: i32::MIN,
            cur_frame_pos: [0; AV_PARSER_PTS_NB],
            pos: 0,
            last_pos: 0,
            duration: 0,
            field_order: 0,
            picture_structure: 0,
            output_picture_number: 0,
            width: 0,
            height: 0,
            coded_width: 0,
            coded_height: 0,
            format: -1,
        }
    }
}

// ===========================================================================
// Parser list / registry (parsers.c)
// ===========================================================================

/// The registered parser list (C's `parser_list[]`).
#[derive(Clone, Default)]
pub struct ParserRegistry {
    parsers: Vec<AVCodecParser>,
}

impl ParserRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a parser descriptor.
    pub fn register(&mut self, parser: AVCodecParser) {
        self.parsers.push(parser);
    }

    /// The registered descriptors in registration order.
    #[must_use]
    pub fn parsers(&self) -> &[AVCodecParser] {
        &self.parsers
    }
}

/// `av_parser_iterate()` (`parsers.c`): iterate over the registered parsers.
///
/// `opaque` is the C `void **opaque` iteration state (start at 0).
#[must_use]
pub fn av_parser_iterate(registry: &ParserRegistry, opaque: &mut usize) -> Option<AVCodecParser> {
    let parser = registry.parsers.get(*opaque).copied();
    if parser.is_some() {
        *opaque += 1;
    }
    parser
}

/// `av_parser_init()`: first registered parser handling `codec_id`.
#[must_use]
pub fn av_parser_init(registry: &ParserRegistry, codec_id: i32) -> Option<AVCodecParserContext> {
    if codec_id == AV_CODEC_ID_NONE {
        return None;
    }
    let parser = registry
        .parsers
        .iter()
        .copied()
        .find(|p| p.handles(codec_id))?;

    let mut s = AVCodecParserContext::new(parser);
    // s->priv_data = av_mallocz(ffparser->priv_data_size); ... ffparser->init(s)
    s.priv_data = Some((parser.create)());
    // s->key_frame ... s->format are set by AVCodecParserContext::new().
    Some(s)
}

/// `av_parser_close()`.
pub fn av_parser_close(s: &mut Option<AVCodecParserContext>) {
    if let Some(mut ctx) = s.take() {
        if let Some(mut priv_data) = ctx.priv_data.take() {
            priv_data.close();
        }
    }
}

/// `ff_parse_close()`: frees the `ParseContext` buffer of the private data.
///
/// In the local model the buffer is owned by the parser state, so dropping
/// `priv_data` is the free.
pub fn ff_parse_close(s: &mut AVCodecParserContext) {
    s.priv_data = None;
}

/// `ff_fetch_timestamp()` (`parser.c`).
pub fn ff_fetch_timestamp(s: &mut AVCodecParserContext, off: i32, remove: i32, fuzzy: i32) {
    if fuzzy == 0 {
        s.dts = AV_NOPTS_VALUE;
        s.pts = AV_NOPTS_VALUE;
        s.pos = -1;
        s.offset = 0;
    }
    for i in 0..AV_PARSER_PTS_NB {
        if s.cur_offset + i64::from(off) >= s.cur_frame_offset[i]
            && (s.frame_offset < s.cur_frame_offset[i]
                || (s.frame_offset == 0 && s.next_frame_offset == 0))
            && s.cur_frame_end[i] != 0
        {
            if fuzzy == 0 || s.cur_frame_dts[i] != AV_NOPTS_VALUE {
                s.dts = s.cur_frame_dts[i];
                s.pts = s.cur_frame_pts[i];
                s.pos = s.cur_frame_pos[i];
                s.offset = s.next_frame_offset - s.cur_frame_offset[i];
            }
            if remove != 0 {
                s.cur_frame_offset[i] = i64::MAX;
            }
            if s.cur_offset + i64::from(off) < s.cur_frame_end[i] {
                break;
            }
        }
    }
}

/// `av_parser_parse2()` (`parser.c`).
///
/// Returns `(index, packet)`: the number of input bytes used (C's return,
/// clamped to >= 0) and the parsed frame (`poutbuf`/`poutbuf_size`; `None`
/// when C sets `*poutbuf = NULL`).
///
/// # Errors
///
/// `AVERROR_BUG` where C has an `av_assert1()` (no/mismatched codec id,
/// invalid index); the parser's own error otherwise.
pub fn av_parser_parse2(
    s: &mut AVCodecParserContext,
    avctx: &mut AVCodecContext,
    buf: &[u8],
    pts: i64,
    dts: i64,
    pos: i64,
) -> Result<(i32, Option<AVPacket>), i32> {
    if avctx.codec_id == AV_CODEC_ID_NONE {
        return Err(AVERROR_BUG); // av_assert1(avctx->codec_id != AV_CODEC_ID_NONE)
    }
    let parser = s.parser.ok_or(AVERROR_BUG)?;
    if !parser.handles(avctx.codec_id) {
        return Err(AVERROR_BUG); // av_assert1(codec_id is one of parser->codec_ids)
    }
    let desc = avcodec_descriptor_get(avctx.codec_id);

    let buf_size = buf.len() as i32;

    if s.flags & PARSER_FLAG_FETCHED_OFFSET == 0 {
        s.next_frame_offset = pos;
        s.cur_offset = pos;
        s.flags |= PARSER_FLAG_FETCHED_OFFSET;
    }

    if buf_size == 0 {
        // C substitutes a zero-filled dummy buffer; the local parsers receive
        // an empty slice (they are tested against the EOF flush call).
    } else if s.cur_offset + i64::from(buf_size)
        != s.cur_frame_end[s.cur_frame_start_index as usize]
    {
        // Add a new packet descriptor.
        let i = (s.cur_frame_start_index + 1) & (AV_PARSER_PTS_NB as i32 - 1);
        s.cur_frame_start_index = i;
        s.cur_frame_offset[i as usize] = s.cur_offset;
        s.cur_frame_end[i as usize] = s.cur_offset + i64::from(buf_size);
        s.cur_frame_pts[i as usize] = pts;
        s.cur_frame_dts[i as usize] = dts;
        s.cur_frame_pos[i as usize] = pos;
    }

    if s.fetch_timestamp != 0 {
        s.fetch_timestamp = 0;
        s.last_pts = s.pts;
        s.last_dts = s.dts;
        s.last_pos = s.pos;
        ff_fetch_timestamp(s, 0, 0, 0);
    }

    // C calls ffcodecparser(s->parser)->parse(s, ...) with s aliasing the
    // private data pointer; split the fields around the call instead.
    let mut priv_data = s.priv_data.take().ok_or(AVERROR_BUG)?;
    let ret = priv_data.parse(s, avctx, buf);
    s.priv_data = Some(priv_data);
    let (mut index, pkt) = ret?;

    // av_assert0(index > -0x20000000): the API does not allow AVERROR codes.
    if index <= -0x2000_0000 {
        return Err(AVERROR_BUG);
    }

    // #define FILL(name) if (s->name > 0 && avctx->name <= 0) avctx->name = s->name
    if avctx.codec_type == AVMEDIA_TYPE_VIDEO {
        if s.field_order > 0 && avctx.option_int("field_order") <= 0 {
            avctx.set_option_int("field_order", i64::from(s.field_order));
        }
        if s.coded_width > 0 && avctx.coded_width <= 0 {
            avctx.coded_width = s.coded_width;
        }
        if s.coded_height > 0 && avctx.coded_height <= 0 {
            avctx.coded_height = s.coded_height;
        }
        let mut width = avctx.width();
        let mut height = avctx.height();
        if s.width > 0 && width <= 0 {
            width = s.width;
        }
        if s.height > 0 && height <= 0 {
            height = s.height;
        }
        if width != avctx.width() || height != avctx.height() {
            avctx.set_width_height(width, height);
        }
        if desc.is_some_and(|d| d.props & crate::codec_desc::AV_CODEC_PROP_ENHANCEMENT != 0)
            && s.format >= 0
            && avctx.pix_fmt() < 0
        {
            avctx.set_pix_fmt(s.format);
        }
    }

    // Update the file pointer.
    let pkt = pkt.filter(|p| p.size() > 0);
    if pkt.is_some() {
        // Fill the data for the current frame.
        s.frame_offset = s.next_frame_offset;
        // Offset of the next frame.
        s.next_frame_offset = s.cur_offset + i64::from(index);
        s.fetch_timestamp = 1;
    }
    if index < 0 {
        index = 0;
    }
    s.cur_offset += i64::from(index);
    Ok((index, pkt))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::avcodec::avcodec_alloc_context3;
    use crate::codec_id::{AV_CODEC_ID_MP3, AV_CODEC_ID_PCM_S16LE};

    /// Emits a 2-byte packet for every complete pair, consuming exactly two.
    struct PairParser {
        id: i32,
    }

    impl Parser for PairParser {
        fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
            if data.len() >= 2 {
                Ok((2, Some(AVPacket::new(&data[..2]))))
            } else {
                Ok((data.len(), None))
            }
        }

        fn codec_id(&self) -> i32 {
            self.id
        }
    }

    fn create_pair() -> Box<dyn ParserImpl + Send> {
        Box::new(SimpleParser::new(PairParser { id: AV_CODEC_ID_MP3 }))
    }

    fn registry() -> ParserRegistry {
        let mut reg = ParserRegistry::new();
        reg.register(AVCodecParser::new(&[AV_CODEC_ID_MP3], "pair", create_pair));
        reg
    }

    #[test]
    fn iterate_and_init() {
        let reg = registry();
        let mut opaque = 0usize;
        assert_eq!(av_parser_iterate(&reg, &mut opaque).unwrap().name, "pair");
        assert!(av_parser_iterate(&reg, &mut opaque).is_none());
        assert!(av_parser_init(&reg, AV_CODEC_ID_NONE).is_none());
        assert!(av_parser_init(&reg, AV_CODEC_ID_PCM_S16LE).is_none());
        let s = av_parser_init(&reg, AV_CODEC_ID_MP3).unwrap();
        assert_eq!(s.fetch_timestamp, 1);
        assert_eq!(s.pict_type, picture_type::I);
        assert_eq!(s.key_frame, -1);
        assert_eq!(s.dts_sync_point, i32::MIN);
        assert_eq!(s.format, -1);
        assert_eq!(s.parser.unwrap().name, "pair");
        assert!(s.priv_data.is_some());
    }

    #[test]
    fn parse2_timestamp_bookkeeping() {
        let reg = registry();
        let mut s = av_parser_init(&reg, AV_CODEC_ID_MP3).unwrap();
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_MP3;

        // call 1: pos 100, pts 10, dts 9
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, b"ab", 10, 9, 100).unwrap();
        assert_eq!(index, 2);
        assert_eq!(pkt.unwrap().data(), b"ab");
        assert_eq!(s.cur_offset, 102);
        assert_eq!(s.frame_offset, 100);
        assert_eq!(s.next_frame_offset, 102);
        assert_eq!((s.pts, s.dts, s.pos), (10, 9, 100));
        assert_eq!(s.last_pts, 0); // s->pts was 0 before the first fetch
        assert_eq!(s.offset, 0);

        // call 2: a new descriptor (cur_offset + buf_size != the previous
        // descriptor end), so the timestamp ring provides the new values.
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, b"cd", 20, 19, 102).unwrap();
        assert_eq!(index, 2);
        assert!(pkt.is_some());
        assert_eq!(s.cur_offset, 104);
        assert_eq!(s.frame_offset, 102);
        assert_eq!(s.next_frame_offset, 104);
        assert_eq!((s.pts, s.dts, s.pos), (20, 19, 102));
        assert_eq!(s.last_pts, 10);

        // call 3
        let (_, _) = av_parser_parse2(&mut s, &mut avctx, b"ef", 30, 29, 104).unwrap();
        assert_eq!((s.pts, s.dts, s.pos), (30, 29, 104));
        assert_eq!(s.cur_offset, 106);
        assert_eq!(s.last_pts, 20);
    }

    #[test]
    fn parse2_rejects_foreign_codec() {
        let reg = registry();
        let mut s = av_parser_init(&reg, AV_CODEC_ID_MP3).unwrap();
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_PCM_S16LE;
        assert_eq!(
            av_parser_parse2(&mut s, &mut avctx, b"ab", 0, 0, 0).err(),
            Some(AVERROR_BUG)
        );
        avctx.codec_id = AV_CODEC_ID_NONE;
        assert_eq!(
            av_parser_parse2(&mut s, &mut avctx, b"ab", 0, 0, 0).err(),
            Some(AVERROR_BUG)
        );
    }

    #[test]
    fn parse2_eof_flushes() {
        let reg = registry();
        let mut s = av_parser_init(&reg, AV_CODEC_ID_MP3).unwrap();
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_MP3;
        // one dangling byte, then EOF: PairParser returns it as consumed
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, b"x", 0, 0, 0).unwrap();
        assert_eq!(index, 1);
        assert!(pkt.is_none());
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, b"", 0, 0, 0).unwrap();
        assert_eq!(index, 0);
        assert!(pkt.is_none());
    }

    #[test]
    fn close_drops_private_data() {
        let reg = registry();
        let mut s = Some(av_parser_init(&reg, AV_CODEC_ID_MP3).unwrap());
        av_parser_close(&mut s);
        assert!(s.is_none());
    }

    #[test]
    fn combine_frame_buffers_and_replays() {
        let mut pc = ParseContext::new();
        // buffer "abc"
        assert_eq!(ff_combine_frame(&mut pc, END_NOT_FOUND, b"abc"), Ok((-1, None)));
        assert_eq!(pc.index, 3);
        // "de" completes a frame ending 2 bytes into the new data
        let (ret, frame) = ff_combine_frame(&mut pc, 2, b"de").unwrap();
        assert_eq!(ret, 0);
        assert_eq!(frame.unwrap(), b"abcde");
        // "de" was consumed as frame data, nothing overread
        assert_eq!(pc.overread, 0);
        assert_eq!(pc.index, 0);

        // negative next: last 2 bytes belong to the next frame
        let mut pc = ParseContext::new();
        ff_combine_frame(&mut pc, END_NOT_FOUND, b"abcdef").unwrap();
        let (_, frame) = ff_combine_frame(&mut pc, -2, b"").unwrap();
        assert_eq!(frame.unwrap(), b"abcd");
        assert_eq!(pc.overread, 2);
        assert_eq!(pc.state64, 0x6566);
        ff_combine_frame(&mut pc, END_NOT_FOUND, b"XY").unwrap();
        let (_, frame) = ff_combine_frame(&mut pc, END_NOT_FOUND, b"").unwrap();
        assert_eq!(frame.unwrap(), b"efXY");
    }

    #[test]
    fn combine_frame_errors() {
        let mut pc = ParseContext::new();
        assert_eq!(ff_combine_frame(&mut pc, 5, b"abc"), Err(averror(22)));
        // negative next beyond the buffered data: C would index before the
        // buffer
        let mut pc = ParseContext::new();
        ff_combine_frame(&mut pc, END_NOT_FOUND, b"ab").unwrap();
        assert_eq!(
            ff_combine_frame(&mut pc, -5, b""),
            Err(rustmpeg_util::AVERROR_INVALIDDATA)
        );
    }
}
