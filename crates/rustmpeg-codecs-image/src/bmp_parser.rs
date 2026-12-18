//! BMP parser - port of `libavcodec/bmp_parser.c`.
//!
//! Scans for the `BM` magic, reads the 32-bit little-endian file size and
//! validates the DIB header size (12..=200) 14 bytes later, then counts the
//! frame down across input buffers. `frame_start_found` is the C counter
//! (0..=11), and the `goto restart` paths are reproduced literally, including
//! the fact that the local `state` window is *not* cleared when
//! `pc.state64` is.

use crate::parse_context::{CombineResult, END_NOT_FOUND, ParseContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_BMP;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// BMP parser (`bmp_parser.c`).
#[derive(Debug)]
pub struct BmpParser {
    pc: ParseContext,
    fsize: u32,
    remaining_size: u32,
    /// The C `bpc->pc.frame_start_found` counter.
    frame_start_found: i32,
}

impl Default for BmpParser {
    fn default() -> Self {
        Self::new()
    }
}

impl BmpParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            fsize: 0,
            remaining_size: 0,
            frame_start_found: 0,
        }
    }
}

impl Parser for BmpParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let buf_size = data.len() as i32;
        let mut state = self.pc.state64;
        let mut next = END_NOT_FOUND;
        let mut i: i32 = 0;

        'restart: loop {
            if self.frame_start_found <= 2 + 4 + 4 {
                while i < buf_size {
                    state = (state << 8) | u64::from(data[i as usize]);
                    if self.frame_start_found == 0 {
                        if (state >> 48) == ((u64::from(b'B') << 8) | u64::from(b'M')) {
                            self.fsize = ((state >> 16) as u32).swap_bytes();
                            if self.fsize > 17 {
                                self.frame_start_found = 1;
                            }
                        }
                    } else if self.frame_start_found == 2 + 4 + 4 {
                        // unsigned hsize = av_bswap32(state>>32);
                        let ihsize = (state as u32).swap_bytes();
                        if ihsize < 12 || ihsize > 200 {
                            self.frame_start_found = 0;
                            i += 1;
                            continue;
                        }
                        self.frame_start_found += 1;
                        self.remaining_size = self.fsize.wrapping_add(i as u32).wrapping_sub(17);
                        if self.pc.index() as i64 + i as i64 > 17 {
                            next = i - 17;
                            state = 0;
                            break;
                        } else {
                            self.pc.state64 = 0;
                            continue 'restart;
                        }
                    } else if self.frame_start_found != 0 {
                        self.frame_start_found += 1;
                    }
                    i += 1;
                }
                self.pc.state64 = state;
                break 'restart;
            } else {
                if self.remaining_size != 0 {
                    i = self.remaining_size.min(buf_size as u32) as i32;
                    self.remaining_size = self.remaining_size.wrapping_sub(i as u32);
                    if self.remaining_size != 0 {
                        break 'restart; // goto flush
                    }
                    self.frame_start_found = 0;
                    continue 'restart;
                }
                break 'restart;
            }
        }

        // flush:
        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                if next != END_NOT_FOUND && next < 0 {
                    self.frame_start_found = self
                        .frame_start_found
                        .wrapping_sub(i)
                        .wrapping_sub(1)
                        .max(0);
                } else {
                    self.frame_start_found = 0;
                }
                let consumed = next.max(0) as usize;
                if frame.is_empty() {
                    Ok((consumed, None))
                } else {
                    Ok((consumed, Some(AVPacket::new(&frame))))
                }
            }
            // ff_combine_frame() < 0: upstream returns buf_size unchanged.
            CombineResult::Buffered | CombineResult::Error(_) => Ok((data.len(), None)),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_BMP
    }
}
