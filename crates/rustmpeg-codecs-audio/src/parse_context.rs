//! `ParseContext` / `ff_combine_frame` port — `libavcodec/parser.c` +
//! `libavcodec/parser_internal.h`.
//!
//! Shared by the audio parsers in this crate (SBC, G.723.1, ADX). The
//! semantics are the C ones verbatim: input is accumulated in `buffer` until
//! a parser reports a frame end at `next`, the frame is returned as
//! `buffer[0..index + next]`, and bytes past that point ("overread") are kept
//! for the next frame.
//!
//! Two details matter for bit-exactness:
//! * `AV_INPUT_BUFFER_PADDING_SIZE` (64) zero bytes follow every input buffer
//!   upstream; the C `memcpy` in `ff_combine_frame` reads into that padding.
//!   Here the tail is zero-filled explicitly instead of reading out of bounds.
//! * `next` may be negative: the last `-next` bytes of the buffered frame are
//!   handed back through `overread` and re-enter the stream on the next call.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

/// `END_NOT_FOUND` (`libavcodec/parser.h`).
pub const END_NOT_FOUND: i32 = -100;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (`libavcodec/defs.h`).
pub const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = -22;

/// Outcome of [`ParseContext::combine_frame`] (mirrors the C return value:
/// `-1` = buffered, `0` = frame ready, `<0` error otherwise).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CombineResult {
    /// C returned -1: all input was appended to the internal buffer.
    Buffered,
    /// C returned 0: a frame is ready (may be empty when `next == 0` and
    /// nothing was buffered).
    Frame(Vec<u8>),
    /// C returned an error (EINVAL for `next > buf_size`, ENOMEM).
    Error(i32),
}

/// Port of `ParseContext` from `libavcodec/parser_internal.h`.
#[derive(Debug, Default)]
pub struct ParseContext {
    buffer: Vec<u8>,
    index: usize,
    last_index: usize,
    overread: usize,
    overread_index: usize,
    /// Last few bytes in MSB order (`pc->state`).
    pub state: u32,
    /// Last 8 bytes in MSB order (`pc->state64`).
    pub state64: u64,
}

impl ParseContext {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `pc->index` (bytes buffered for the current frame).
    #[must_use]
    pub fn index(&self) -> usize {
        self.index
    }

    /// `pc->overread` (bytes already consumed from the next frame).
    #[must_use]
    pub fn overread(&self) -> usize {
        self.overread
    }

    /// Overwrite `pc->overread` (parsers like TAK reset it to
    /// `FFMAX(0, -next)` after a frame end).
    pub fn set_overread(&mut self, overread: usize) {
        self.overread = overread;
    }

    /// Read-only view of the internal buffer (`pc->buffer`).
    #[must_use]
    pub fn buffer(&self) -> &[u8] {
        &self.buffer
    }

    fn set_buffer_byte(&mut self, pos: usize, byte: u8) {
        if self.buffer.len() <= pos {
            self.buffer.resize(pos + 1, 0);
        }
        self.buffer[pos] = byte;
    }

    /// Move one overread byte back in front of the current buffer position.
    ///
    /// This is the loop body `ff_combine_frame` uses to replay bytes that were
    /// handed back by a negative `next`; parsers that manage the overread
    /// themselves (mlp_parser.c) run the same loop before peeking at
    /// `buffer[0..2]`.
    pub fn replay_overread_byte(&mut self) {
        if self.overread == 0 {
            return;
        }
        let byte = self.buffer.get(self.overread_index).copied().unwrap_or(0);
        self.set_buffer_byte(self.index, byte);
        self.index += 1;
        self.overread_index += 1;
        self.overread -= 1;
    }

    /// Port of `ff_combine_frame` (`libavcodec/parser.c`).
    ///
    /// `next` is the offset of the frame end inside `buf` (or
    /// [`END_NOT_FOUND`]); negative values carry the last bytes of the frame
    /// over into the next call.
    pub fn combine_frame(&mut self, next: i32, buf: &[u8]) -> CombineResult {
        // Copy overread bytes from the last frame into the buffer.
        while self.overread > 0 {
            let byte = self.buffer.get(self.overread_index).copied().unwrap_or(0);
            self.set_buffer_byte(self.index, byte);
            self.index += 1;
            self.overread_index += 1;
            self.overread -= 1;
        }

        if next as i64 > buf.len() as i64 {
            return CombineResult::Error(AVERROR_EINVAL);
        }

        let mut next = next;

        // Flush remaining data if EOF.
        if buf.is_empty() && next == END_NOT_FOUND {
            next = 0;
        }

        self.last_index = self.index;

        // Copy into buffer and return.
        if next == END_NOT_FOUND {
            let start = self.index;
            let new_len = start + buf.len() + AV_INPUT_BUFFER_PADDING_SIZE;
            if self.buffer.len() < new_len {
                self.buffer.resize(new_len, 0);
            }
            self.buffer[start..start + buf.len()].copy_from_slice(buf);
            for b in &mut self.buffer[start + buf.len()..new_len] {
                *b = 0;
            }
            self.index += buf.len();
            return CombineResult::Buffered;
        }

        // av_assert0(next >= 0 || pc->buffer) in C: a negative next without
        // buffered data would index before the buffer. Cannot happen through
        // the parsers here; report a safe error instead of panicking.
        if next < 0 && self.buffer.is_empty() {
            return CombineResult::Error(rustmpeg_util::AVERROR_INVALIDDATA);
        }

        let packet_size = self.index as i64 + next as i64;
        if packet_size < 0 {
            return CombineResult::Error(rustmpeg_util::AVERROR_INVALIDDATA);
        }
        let packet_size = packet_size as usize;
        self.overread_index = packet_size;

        let packet: Vec<u8> = if self.index != 0 {
            // Append to buffer.
            if next > -(AV_INPUT_BUFFER_PADDING_SIZE as i32) {
                let n = (next + AV_INPUT_BUFFER_PADDING_SIZE as i32) as usize;
                let start = self.index;
                let new_len = start + n;
                if self.buffer.len() < new_len {
                    self.buffer.resize(new_len, 0);
                }
                let avail = buf.len().min(n);
                self.buffer[start..start + avail].copy_from_slice(&buf[..avail]);
                for b in &mut self.buffer[start + avail..new_len] {
                    *b = 0;
                }
            }
            self.index = 0;
            self.buffer[..packet_size].to_vec()
        } else {
            buf[..packet_size].to_vec()
        };

        if next < -8 {
            self.overread += (-8 - next) as usize;
            next = -8;
        }
        // Store overread bytes.
        while next < 0 {
            let pos = self.last_index as i64 + next as i64;
            let byte = if pos >= 0 {
                self.buffer.get(pos as usize).copied().unwrap_or(0)
            } else {
                0
            };
            self.state = (self.state << 8) | u32::from(byte);
            self.state64 = (self.state64 << 8) | u64::from(byte);
            self.overread += 1;
            next += 1;
        }

        CombineResult::Frame(packet)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffers_until_next_call() {
        let mut pc = ParseContext::new();
        assert_eq!(
            pc.combine_frame(END_NOT_FOUND, b"abc"),
            CombineResult::Buffered
        );
        assert_eq!(pc.index(), 3);
        assert_eq!(
            pc.combine_frame(2, b"de"),
            CombineResult::Frame(b"abcde".to_vec())
        );
        assert_eq!(pc.index(), 0);
    }

    #[test]
    fn eof_flush_emits_remaining() {
        let mut pc = ParseContext::new();
        assert_eq!(
            pc.combine_frame(END_NOT_FOUND, b"xyz"),
            CombineResult::Buffered
        );
        assert_eq!(
            pc.combine_frame(END_NOT_FOUND, b""),
            CombineResult::Frame(b"xyz".to_vec())
        );
        assert_eq!(
            pc.combine_frame(END_NOT_FOUND, b""),
            CombineResult::Frame(Vec::new())
        );
    }

    #[test]
    fn negative_next_overreads_tail() {
        let mut pc = ParseContext::new();
        assert_eq!(
            pc.combine_frame(END_NOT_FOUND, b"abcdef"),
            CombineResult::Buffered
        );
        // next = -2: the last two buffered bytes belong to the next frame.
        assert_eq!(
            pc.combine_frame(-2, b""),
            CombineResult::Frame(b"abcd".to_vec())
        );
        assert_eq!(pc.overread(), 2);
        assert_eq!(
            pc.combine_frame(END_NOT_FOUND, b"XY"),
            CombineResult::Buffered
        );
        // "ef" were seeded back in front of "XY".
        assert_eq!(
            pc.combine_frame(END_NOT_FOUND, b""),
            CombineResult::Frame(b"efXY".to_vec())
        );
    }

    #[test]
    fn state_tracks_overread_bytes() {
        let mut pc = ParseContext::new();
        assert_eq!(
            pc.combine_frame(END_NOT_FOUND, b"\x01\x02\x03\x04"),
            CombineResult::Buffered
        );
        // next = -2: the last two buffered bytes belong to the next frame.
        assert_eq!(
            pc.combine_frame(-2, b""),
            CombineResult::Frame(b"\x01\x02".to_vec())
        );
        assert_eq!(pc.state64, 0x0304);
        assert_eq!(pc.overread(), 2);
    }

    #[test]
    fn next_past_buffer_is_einval() {
        let mut pc = ParseContext::new();
        assert_eq!(
            pc.combine_frame(5, b"abc"),
            CombineResult::Error(AVERROR_EINVAL)
        );
    }

    #[test]
    fn zero_length_frame_is_distinct_from_buffered() {
        let mut pc = ParseContext::new();
        assert_eq!(pc.combine_frame(0, b""), CombineResult::Frame(Vec::new()));
    }
}
