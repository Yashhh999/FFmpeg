//! XWD parser — port of `libavcodec/xwd_parser.c`.
//!
//! XWD files are a 100-byte big-endian header followed by an optional colour
//! map and the pixel data. The parser slides a 100-byte window over the input
//! until it sees `version == 7` at offset 4, then computes
//! `header_size + ncolors * 12 + height * linesize` (32-bit wrapping, like the
//! C `uint32_t` arithmetic) and counts that many bytes.
//!
//! Note the upstream off-by-one: `left = size - XWD_HEADER_SIZE + 1` and the
//! loop stops at the byte *after* the frame (`next = i`), so that byte is not
//! part of the packet; it is re-fed as the first byte of the next frame. A
//! stream that ends exactly at a frame end therefore needs one EOF flush to
//! emit the last packet.

use crate::parse_context::{CombineResult, END_NOT_FOUND, ParseContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XWD;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `XWD_HEADER_SIZE` (`libavcodec/xwd.h`).
const XWD_HEADER_SIZE: usize = 100;
/// `XWD_CMAP_SIZE` (`libavcodec/xwd.h`).
const XWD_CMAP_SIZE: u32 = 12;
/// `XWD_VERSION` (`libavcodec/xwd.h`).
const XWD_VERSION: u32 = 7;

fn be32(d: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

/// XWD parser (`xwd_parser.c`).
#[derive(Debug)]
pub struct XwdParser {
    pc: ParseContext,
    left: i32,
    idx: i32,
    hdr: [u8; XWD_HEADER_SIZE],
    /// `PARSER_FLAG_COMPLETE_FRAMES`.
    complete_frames: bool,
}

impl Default for XwdParser {
    fn default() -> Self {
        Self::new()
    }
}

impl XwdParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            left: 0,
            idx: 0,
            hdr: [0; XWD_HEADER_SIZE],
            complete_frames: false,
        }
    }

    /// Set `PARSER_FLAG_COMPLETE_FRAMES` behaviour.
    #[must_use]
    pub fn with_complete_frames(mut self, complete: bool) -> Self {
        self.complete_frames = complete;
        self
    }

    fn finish(&mut self, next: i32, data: &[u8]) -> (usize, Option<AVPacket>) {
        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                let consumed = next.max(0) as usize;
                if frame.is_empty() {
                    (consumed, None)
                } else {
                    (consumed, Some(AVPacket::new(&frame)))
                }
            }
            CombineResult::Buffered | CombineResult::Error(_) => (data.len(), None),
        }
    }
}

impl Parser for XwdParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        if self.complete_frames {
            let pkt = if data.is_empty() {
                None
            } else {
                Some(AVPacket::new(data))
            };
            return Ok((data.len(), pkt));
        }

        let mut next = END_NOT_FOUND;
        for (i, &b) in data.iter().enumerate() {
            if self.left > 0 {
                self.left -= 1;
                if self.left == 0 {
                    next = i as i32;
                    break;
                }
                continue;
            }

            if self.idx >= XWD_HEADER_SIZE as i32 {
                self.idx = (XWD_HEADER_SIZE - 1) as i32;
                self.hdr.copy_within(1..XWD_HEADER_SIZE, 0);
            }

            self.hdr[self.idx as usize] = b;
            self.idx += 1;

            if self.idx >= XWD_HEADER_SIZE as i32 && be32(&self.hdr, 4) == XWD_VERSION {
                let header_size = be32(&self.hdr, 0);
                let height = be32(&self.hdr, 20);
                let lsize = be32(&self.hdr, 48);
                let ncolors = be32(&self.hdr, 76);
                let size = header_size
                    .wrapping_add(ncolors.wrapping_mul(XWD_CMAP_SIZE))
                    .wrapping_add(height.wrapping_mul(lsize));
                self.pc.frame_start_found = true;
                self.left = size.wrapping_sub(XWD_HEADER_SIZE as u32).wrapping_add(1) as i32;
                self.idx = 0;
                self.hdr = [0; XWD_HEADER_SIZE];
            }
        }

        Ok(self.finish(next, data))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_XWD
    }
}
