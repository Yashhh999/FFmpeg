//! MJPEG parser — port of `libavcodec/mjpeg_parser.c`.
//!
//! Scans for SOI+SOF (`FF D8 FF C0..FF`) to find the start of a frame and
//! tracks marker segment lengths so that marker-like bytes inside entropy
//! data are not mistaken for a new frame. State (`pc->state`,
//! `pc->frame_start_found` and the pending segment size) survives across
//! input buffers.

use crate::parse_context::{CombineResult, END_NOT_FOUND, ParseContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MJPEG;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// MJPEG parser (`mjpeg_parser.c`).
#[derive(Debug)]
pub struct MjpegParser {
    pc: ParseContext,
    /// Bytes left in the marker segment currently being skipped.
    size: i32,
    /// `PARSER_FLAG_COMPLETE_FRAMES`.
    complete_frames: bool,
}

impl Default for MjpegParser {
    fn default() -> Self {
        Self::new()
    }
}

impl MjpegParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            size: 0,
            complete_frames: false,
        }
    }

    /// Set `PARSER_FLAG_COMPLETE_FRAMES` behaviour.
    #[must_use]
    pub fn with_complete_frames(mut self, complete: bool) -> Self {
        self.complete_frames = complete;
        self
    }

    /// Port of `find_frame_end()`.
    fn find_frame_end(&mut self, buf: &[u8]) -> i32 {
        let buf_size = buf.len() as i32;
        let mut vop_found = self.pc.frame_start_found;
        let mut state = self.pc.state;
        let mut i: i32 = 0;

        if !vop_found {
            while i < buf_size {
                state = (state << 8) | u32::from(buf[i as usize]);
                if (0xFFC0_0000..=0xFFFE_FFFF).contains(&state) {
                    if (0xFFD8_FFC0..=0xFFD8_FFFF).contains(&state) {
                        i += 1;
                        vop_found = true;
                        break;
                    } else if state < 0xFFD0_0000 || state > 0xFFD9_FFFF {
                        self.size = (state & 0xFFFF) as i32 - 1;
                    }
                }
                if self.size > 0 {
                    let size = (buf_size - i).min(self.size);
                    i += size;
                    self.size -= size;
                    state = 0;
                    continue;
                }
                i += 1;
            }
        }

        if vop_found {
            // EOF is considered the end of the frame.
            if buf_size == 0 {
                return 0;
            }
            while i < buf_size {
                state = (state << 8) | u32::from(buf[i as usize]);
                if (0xFFC0_0000..=0xFFFE_FFFF).contains(&state) {
                    if (0xFFD8_FFC0..=0xFFD8_FFFF).contains(&state) {
                        self.pc.frame_start_found = false;
                        self.pc.state = 0;
                        return i - 3;
                    } else if (state >> 16) == 0xFFD9 && (state & 0xFFFF) != 0xFFD8 {
                        state = 0xFFD9_00 | (state & 0xFF);
                    } else if state < 0xFFD0_0000 || state > 0xFFD9_FFFF {
                        self.size = (state & 0xFFFF) as i32 - 1;
                    }
                }
                if self.size > 0 {
                    let size = (buf_size - i).min(self.size);
                    i += size;
                    self.size -= size;
                    state = 0;
                    continue;
                }
                i += 1;
            }
        }

        self.pc.frame_start_found = vop_found;
        self.pc.state = state;
        END_NOT_FOUND
    }

    fn finish(&mut self, next: i32, data: &[u8]) -> (usize, Option<AVPacket>) {
        match self.pc.combine_frame(next, data) {
            // av_parser_parse2() clamps a negative index to 0.
            CombineResult::Frame(frame) => {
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

impl Parser for MjpegParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        if self.complete_frames {
            let pkt = if data.is_empty() {
                None
            } else {
                Some(AVPacket::new(data))
            };
            return Ok((data.len(), pkt));
        }
        let next = self.find_frame_end(data);
        Ok(self.finish(next, data))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MJPEG
    }
}
