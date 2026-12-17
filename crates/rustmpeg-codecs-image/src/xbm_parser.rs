//! XBM parser — port of `libavcodec/xbm_parser.c`.
//!
//! XBM is C source text: every image ends with `};` + newline and the next
//! one starts with `#define`. The parser keeps an 8-byte window (`state64`)
//! and a 2-byte window (`state16`) across calls:
//! * the first image ends at the `;\n` sequence (`count` starts at 1),
//! * after that, a `\n#define` window marks the beginning of the next image
//!   and the packet ends 6 bytes before the end of that window
//!   (`next = i - 6`, which can be negative and then overreads into the
//!   previous frame's buffer).

use crate::parse_context::{CombineResult, END_NOT_FOUND, ParseContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XBM;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

const KEY: u64 = ((b'\n' as u64) << 56)
    | ((b'#' as u64) << 48)
    | ((b'd' as u64) << 40)
    | ((b'e' as u64) << 32)
    | ((b'f' as u64) << 24)
    | ((b'i' as u64) << 16)
    | ((b'n' as u64) << 8)
    | (b'e' as u64);

const END: u16 = ((b';' as u16) << 8) | (b'\n' as u16);

/// XBM parser (`xbm_parser.c`).
#[derive(Debug)]
pub struct XbmParser {
    pc: ParseContext,
    state16: u16,
    /// `bpc->count`, initialised to 1 by `xbm_init`.
    count: i32,
}

impl Default for XbmParser {
    fn default() -> Self {
        Self::new()
    }
}

impl XbmParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            state16: 0,
            count: 1,
        }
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

impl Parser for XbmParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let mut state = self.pc.state64;
        let mut state16 = self.state16;
        let mut next = END_NOT_FOUND;

        for (i, &b) in data.iter().enumerate() {
            state = (state << 8) | u64::from(b);
            state16 = (state16 << 8) | u16::from(b);

            if state == KEY {
                self.count = self.count.wrapping_add(1);
            }

            if state == KEY && self.count == 1 {
                next = (i as i32).wrapping_sub(6);
                break;
            } else if state16 == END {
                next = i as i32 + 1;
                self.count = 0;
                break;
            }
        }

        self.pc.state64 = state;
        self.state16 = state16;
        Ok(self.finish(next, data))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_XBM
    }
}
