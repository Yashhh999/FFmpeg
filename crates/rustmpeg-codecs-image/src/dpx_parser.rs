//! DPX parser - port of `libavcodec/dpx_parser.c`.
//!
//! Scans for the `SDPX` magic (big- or little-endian), then reads the 32-bit
//! file size at offset 16 of the header and skips the rest of the frame (or
//! counts it down across input buffers when the frame spans reads). Frames are
//! delimited by the next `SDPX` magic.
//!
//! All arithmetic is the C `uint32_t`/`int` mix: the file-size comparisons and
//! the remaining-size subtraction wrap, and `state` persists in
//! [`ParseContext`] exactly like `d->pc.state`.

use crate::parse_context::{CombineResult, END_NOT_FOUND, ParseContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DPX;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `MKBETAG('S','D','P','X')`.
const SDPX_BE: u32 = 0x5344_5058;
/// `MKTAG('S','D','P','X')`.
const SDPX_LE: u32 = 0x5850_4453;

/// DPX parser (`dpx_parser.c`).
#[derive(Debug)]
pub struct DpxParser {
    pc: ParseContext,
    index: u32,
    fsize: u32,
    remaining_size: u32,
    is_be: i32,
    /// The C `d->pc.frame_start_found` counter (0/1 here).
    frame_start_found: i32,
}

impl Default for DpxParser {
    fn default() -> Self {
        Self::new()
    }
}

impl DpxParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            index: 0,
            fsize: 0,
            remaining_size: 0,
            is_be: 0,
            frame_start_found: 0,
        }
    }

    fn flush(&mut self, next: i32, data: &[u8]) -> (usize, Option<AVPacket>) {
        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                self.frame_start_found = 0;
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

impl Parser for DpxParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let buf_size = data.len() as i32;
        let mut state = self.pc.state;
        let mut next = END_NOT_FOUND;
        let mut i: i32 = 0;

        if buf_size == 0 {
            next = 0;
        }

        if self.frame_start_found == 0 {
            while i < buf_size {
                state = (state << 8) | u32::from(data[i as usize]);
                if state == SDPX_BE || state == SDPX_LE {
                    self.frame_start_found = 1;
                    self.is_be = i32::from(state == SDPX_BE);
                    self.index = 0;
                    break;
                }
                i += 1;
            }
            self.pc.state = state;
        } else if self.remaining_size != 0 {
            i = self.remaining_size.min(buf_size as u32) as i32;
            self.remaining_size = self.remaining_size.wrapping_sub(i as u32);
            if self.remaining_size != 0 {
                return Ok(self.flush(next, data));
            }
        }

        while self.frame_start_found != 0 && i < buf_size {
            self.pc.state = (self.pc.state << 8) | u32::from(data[i as usize]);
            self.index = self.index.wrapping_add(1);
            if self.index == 17 {
                self.fsize = if self.is_be != 0 {
                    self.pc.state
                } else {
                    self.pc.state.swap_bytes()
                };
                if self.fsize <= 1664 {
                    self.frame_start_found = 0;
                    return Ok(self.flush(next, data));
                }
                // C compares uint32_t against int: the int side converts.
                if self.fsize > buf_size.wrapping_sub(i).wrapping_add(19) as u32 {
                    self.remaining_size = self
                        .fsize
                        .wrapping_sub(buf_size as u32)
                        .wrapping_add(i as u32)
                        .wrapping_sub(19);
                } else {
                    i = i.wrapping_add((self.fsize - 19) as i32);
                    // C keeps the advanced scan index in a local that is not
                    // read after the loop; touch it to keep the port literal.
                    let _ = i;
                }
                break;
            } else if self.index > 17
                && (self.pc.state == SDPX_BE || self.pc.state == SDPX_LE)
            {
                next = i - 3;
                break;
            }
            i += 1;
        }

        Ok(self.flush(next, data))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DPX
    }
}
