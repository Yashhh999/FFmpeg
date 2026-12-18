//! PNG parser — port of `libavcodec/png_parser.c`.
//!
//! Scans for the PNG/APNG signature, then walks chunk headers (4-byte length,
//! 4-byte type, payload, 4-byte CRC) until the `IEND` chunk completes the
//! frame. Chunk state survives across input buffers, so a frame split over
//! several `parse()` calls is reassembled by [`ParseContext`].

use crate::parse_context::{CombineResult, END_NOT_FOUND, ParseContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PNG;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `PNGSIG` (`libavcodec/png.h`).
const PNGSIG: u64 = 0x8950_4e47_0d0a_1a0a;
/// `MNGSIG` (MNG signature, also accepted by the parser).
const MNGSIG: u64 = 0x8a4d_4e47_0d0a_1a0a;
/// `MKBETAG('I','E','N','D')`.
const IEND: u32 = 0x4945_4e44;

/// PNG parser (`png_parser.c`).
#[derive(Debug)]
pub struct PngParser {
    pc: ParseContext,
    /// position inside the current chunk (wraps to `u32::MAX` for a pending
    /// `IEND` that spans buffers, like the C `uint32_t chunk_pos = -1`).
    chunk_pos: u32,
    chunk_length: u32,
    remaining_size: u32,
    /// `PARSER_FLAG_COMPLETE_FRAMES`.
    complete_frames: bool,
}

impl Default for PngParser {
    fn default() -> Self {
        Self::new()
    }
}

impl PngParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            chunk_pos: 0,
            chunk_length: 0,
            remaining_size: 0,
            complete_frames: false,
        }
    }

    /// Set `PARSER_FLAG_COMPLETE_FRAMES` behaviour.
    #[must_use]
    pub fn with_complete_frames(mut self, complete: bool) -> Self {
        self.complete_frames = complete;
        self
    }

    fn flush(&mut self, next: i32, data: &[u8]) -> (usize, Option<AVPacket>) {
        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                self.chunk_pos = 0;
                self.pc.frame_start_found = false;
                let consumed = next.max(0) as usize;
                if frame.is_empty() {
                    (consumed, None)
                } else {
                    (consumed, Some(AVPacket::new(&frame)))
                }
            }
            // ff_combine_frame() < 0: upstream returns buf_size unchanged.
            CombineResult::Buffered | CombineResult::Error(_) => (data.len(), None),
        }
    }
}

impl Parser for PngParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        if self.complete_frames {
            let pkt = if data.is_empty() {
                None
            } else {
                Some(AVPacket::new(data))
            };
            return Ok((data.len(), pkt));
        }

        let buf_size = data.len();
        let mut next: i32 = END_NOT_FOUND;
        let mut i: usize = 0;

        if !self.pc.frame_start_found {
            let mut state64 = self.pc.state64;
            while i < buf_size {
                state64 = (state64 << 8) | u64::from(data[i]);
                i += 1;
                if state64 == PNGSIG || state64 == MNGSIG {
                    self.pc.frame_start_found = true;
                    break;
                }
            }
            self.pc.state64 = state64;
        } else if self.remaining_size != 0 {
            i = (self.remaining_size as usize).min(buf_size);
            self.remaining_size = self.remaining_size.wrapping_sub(i as u32);
            if self.remaining_size != 0 {
                return Ok(self.flush(next, data));
            }
            if self.chunk_pos == u32::MAX {
                next = i as i32;
                return Ok(self.flush(next, data));
            }
        }

        while self.pc.frame_start_found && i < buf_size {
            self.pc.state = (self.pc.state << 8) | u32::from(data[i]);
            if self.chunk_pos == 3 {
                self.chunk_length = self.pc.state;
                if self.chunk_length > 0x7fff_ffff {
                    self.chunk_pos = 0;
                    self.pc.frame_start_found = false;
                    return Ok(self.flush(next, data));
                }
                self.chunk_length = self.chunk_length.wrapping_add(4);
            } else if self.chunk_pos == 7 {
                if self.chunk_length >= (buf_size - i) as u32 {
                    self.remaining_size = self
                        .chunk_length
                        .wrapping_sub(buf_size as u32)
                        .wrapping_add(i as u32)
                        .wrapping_add(1);
                }
                if self.pc.state == IEND {
                    if self.remaining_size != 0 {
                        self.chunk_pos = u32::MAX;
                    } else {
                        next = self.chunk_length.wrapping_add(i as u32).wrapping_add(1) as i32;
                    }
                    break;
                } else {
                    self.chunk_pos = 0;
                    if self.remaining_size != 0 {
                        break;
                    }
                    i = i.wrapping_add(self.chunk_length as usize);
                }
                // C `continue`: the for-loop increment still runs.
                i += 1;
                continue;
            }
            self.chunk_pos = self.chunk_pos.wrapping_add(1);
            i += 1;
        }

        Ok(self.flush(next, data))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_PNG
    }
}
