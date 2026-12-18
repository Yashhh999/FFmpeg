//! GIF parser - port of `libavcodec/gif_parser.c`.
//!
//! Byte state machine over the GIF block structure: header (logical screen
//! descriptor + global colour table), extension blocks (skipping their
//! sub-block chain and tracking the Graphic Control Extension delay), image
//! descriptors (local colour table) and image data sub-blocks. A frame ends at
//! the first image separator (or extension introducer) seen after a completed
//! image, and at the trailer.
//!
//! Signature comparisons read six bytes at the current position; like the C
//! `memcmp` over an `AV_INPUT_BUFFER_PADDING_SIZE`-padded buffer, bytes past
//! the end of input read as zero.

use crate::parse_context::{CombineResult, END_NOT_FOUND, ParseContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_GIF;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

const GIF87A_SIG: [u8; 6] = *b"GIF87a";
const GIF89A_SIG: [u8; 6] = *b"GIF89a";
const GIF_TRAILER: u8 = 0x3b;
const GIF_EXTENSION_INTRODUCER: u8 = 0x21;
const GIF_IMAGE_SEPARATOR: u8 = 0x2c;
const GIF_GCE_EXT_LABEL: u8 = 0xf9;

// gif_states
const GIF_HEADER: i32 = 1;
const GIF_EXTENSION: i32 = 2;
const GIF_EXTENSION_BLOCK: i32 = 3;
const GIF_IMAGE: i32 = 4;
const GIF_IMAGE_BLOCK: i32 = 5;

/// `memcmp(buf + index, sig, 6)` against a zero-padded input buffer.
fn match_sig(buf: &[u8], index: usize, sig: &[u8; 6]) -> bool {
    (0..6).all(|k| buf.get(index + k).copied().unwrap_or(0) == sig[k])
}

/// GIF parser (`gif_parser.c`).
#[derive(Debug)]
pub struct GifParser {
    pc: ParseContext,
    found_sig: u32,
    found_start: i32,
    found_end: i32,
    index: i32,
    state: i32,
    gct_flag: i32,
    gct_size: i32,
    block_size: i32,
    etype: i32,
    delay: i32,
    keyframe: i32,
    /// `PARSER_FLAG_COMPLETE_FRAMES`.
    complete_frames: bool,
}

impl Default for GifParser {
    fn default() -> Self {
        Self::new()
    }
}

impl GifParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            found_sig: 0,
            found_start: 0,
            found_end: 0,
            index: 0,
            state: 0,
            gct_flag: 0,
            gct_size: 0,
            block_size: 0,
            etype: 0,
            delay: 0,
            keyframe: 0,
            complete_frames: false,
        }
    }

    /// Set `PARSER_FLAG_COMPLETE_FRAMES` behaviour.
    #[must_use]
    pub fn with_complete_frames(mut self, complete: bool) -> Self {
        self.complete_frames = complete;
        self
    }

    /// `s->duration = g->delay ? g->delay : 10` (last GCE delay seen).
    #[must_use]
    pub fn duration(&self) -> i32 {
        if self.delay != 0 { self.delay } else { 10 }
    }

    /// `gif_find_frame_end()`.
    fn find_frame_end(&mut self, buf: &[u8]) -> i32 {
        let mut next = END_NOT_FOUND;
        let mut i = 0usize;

        while i < buf.len() {
            let byte = buf[i];

            if self.state == 0 {
                if match_sig(buf, i, &GIF87A_SIG) || match_sig(buf, i, &GIF89A_SIG) {
                    self.state = GIF_HEADER;
                    self.found_sig = self.found_sig.wrapping_add(1);
                    self.keyframe = 1;
                } else if byte == GIF_EXTENSION_INTRODUCER {
                    self.state = GIF_EXTENSION;
                    self.found_start = 1;
                    self.pc.frame_start_found = true;
                } else if byte == GIF_IMAGE_SEPARATOR {
                    if self.state != GIF_EXTENSION_BLOCK
                        && self.found_start != 0
                        && self.found_end != 0
                        && self.found_sig != 0
                    {
                        next = i as i32;
                        self.found_start = 1;
                        self.pc.frame_start_found = true;
                        self.found_end = 0;
                        self.index = 0;
                        self.gct_flag = 0;
                        self.gct_size = 0;
                        self.state = GIF_IMAGE;
                        break;
                    }
                    self.state = GIF_IMAGE;
                } else if byte == GIF_TRAILER {
                    self.state = 0;
                    self.found_end = 1;
                    self.found_sig = 0;
                } else {
                    self.found_sig = 0;
                }
            }

            if self.state == GIF_HEADER {
                if self.index == 10 {
                    self.gct_flag = i32::from(byte & 0x80 != 0);
                    self.gct_size = 3 * (1 << ((byte & 0x07) + 1));
                }
                if self.index >= 12 + self.gct_flag * self.gct_size {
                    self.state = 0;
                    self.index = 0;
                    self.gct_flag = 0;
                    self.gct_size = 0;
                    i += 1;
                    continue;
                }
                self.index += 1;
            } else if self.state == GIF_EXTENSION {
                if self.found_start != 0 && self.found_end != 0 && self.found_sig != 0 {
                    next = i as i32;
                    self.found_start = 0;
                    self.pc.frame_start_found = false;
                    self.found_end = 0;
                    self.index = 0;
                    self.gct_flag = 0;
                    self.gct_size = 0;
                    self.state = 0;
                    break;
                }
                if self.index == 1 {
                    self.etype = i32::from(byte);
                }
                if self.index >= 2 {
                    self.block_size = i32::from(byte);
                    self.index = 0;
                    self.state = GIF_EXTENSION_BLOCK;
                    i += 1;
                    continue;
                }
                self.index += 1;
            } else if self.state == GIF_IMAGE_BLOCK {
                if self.index == 0 {
                    self.block_size = i32::from(byte);
                }
                if self.index >= self.block_size {
                    self.index = 0;
                    if self.block_size == 0 {
                        self.state = 0;
                        self.found_end = 1;
                    }
                    i += 1;
                    continue;
                }
                self.index += 1;
            } else if self.state == GIF_EXTENSION_BLOCK {
                if self.etype == i32::from(GIF_GCE_EXT_LABEL) {
                    if self.index == 0 {
                        self.delay = 0;
                    }
                    if (1..=2).contains(&self.index) {
                        self.delay |= i32::from(byte) << (8 * (self.index - 1));
                    }
                }
                if self.index >= self.block_size {
                    self.block_size = i32::from(byte);
                    self.index = 0;
                    if self.block_size == 0 {
                        self.state = 0;
                    }
                    i += 1;
                    continue;
                }
                self.index += 1;
            } else if self.state == GIF_IMAGE {
                if self.index == 9 {
                    self.gct_flag = i32::from(byte & 0x80 != 0);
                    self.gct_size = 3 * (1 << ((byte & 0x07) + 1));
                }
                if self.index >= 10 + self.gct_flag * self.gct_size {
                    self.state = GIF_IMAGE_BLOCK;
                    self.index = 0;
                    self.gct_flag = 0;
                    self.gct_size = 0;
                    i += 1;
                    continue;
                }
                self.index += 1;
            }

            i += 1;
        }

        next
    }
}

impl Parser for GifParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        if self.complete_frames {
            self.keyframe = 0;
            return Ok(if data.is_empty() {
                (0, None)
            } else {
                (data.len(), Some(AVPacket::new(data)))
            });
        }

        let next = self.find_frame_end(data);
        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                // s->duration/s->key_frame/s->pict_type are set, then the
                // keyframe flag is cleared for the next frame.
                self.keyframe = 0;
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
        AV_CODEC_ID_GIF
    }
}
