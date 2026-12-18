//! JPEG 2000 parser — port of `libavcodec/jpeg2000_parser.c`.
//!
//! Handles both raw J2K codestreams (SOC `FF4F` … EOC `FFD9`) and JP2 files
//! (12-byte signature box `00 00 00 0C 6A 50 20 20 0D 0A 87 0A` wrapping boxed
//! codestreams). Marker segment lengths, tile-part headers and the packet
//! codestream body are skipped so marker-like bytes inside entropy data never
//! split a frame. All state survives across `parse()` calls.

use crate::parse_context::{CombineResult, END_NOT_FOUND, ParseContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_JPEG2000;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `enum frame_type { jp2_file = 1, j2k_cstream }`.
const JP2_FILE: u32 = 1;
const J2K_CSTREAM: u32 = 2;

/// JPEG 2000 parser (`jpeg2000_parser.c`).
#[derive(Debug)]
pub struct Jpeg2000Parser {
    pc: ParseContext,
    bytes_read: u64,
    /// `skip_bytes` in the C context: bytes to skip inside codestream data.
    skip_bytes: u32,
    /// `enum frame_type`: 0 unknown, [`JP2_FILE`] or [`J2K_CSTREAM`].
    ft: u32,
    /// Countdown while reading the 12-byte JP2 signature box.
    fheader_read: u8,
    skipped_codestream: u8,
    read_tp: u8,
    in_codestream: u8,
    skip_to_eoc: u8,
    /// `PARSER_FLAG_COMPLETE_FRAMES`.
    complete_frames: bool,
}

impl Default for Jpeg2000Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl Jpeg2000Parser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            bytes_read: 0,
            skip_bytes: 0,
            ft: 0,
            fheader_read: 0,
            skipped_codestream: 0,
            read_tp: 0,
            in_codestream: 0,
            skip_to_eoc: 0,
            complete_frames: false,
        }
    }

    /// Set `PARSER_FLAG_COMPLETE_FRAMES` behaviour.
    #[must_use]
    pub fn with_complete_frames(mut self, complete: bool) -> Self {
        self.complete_frames = complete;
        self
    }

    /// Port of `reset_context()`: note it clears `pc->state64` but not
    /// `pc->state` (upstream quirk).
    fn reset_context(&mut self) {
        self.pc.frame_start_found = false;
        self.pc.state64 = 0;
        self.bytes_read = 0;
        self.ft = 0;
        self.skipped_codestream = 0;
        self.fheader_read = 0;
        self.skip_bytes = 0;
        self.read_tp = 0;
        self.in_codestream = 0;
        self.skip_to_eoc = 0;
    }

    /// Port of `find_frame_end()`.
    fn find_frame_end(&mut self, buf: &[u8]) -> i32 {
        let buf_size = buf.len() as i32;
        let mut state64 = self.pc.state64;
        let mut bytes_read = self.bytes_read;

        if buf_size == 0 {
            return 0;
        }

        let mut i: i32 = 0;
        while i < buf_size {
            state64 = (state64 << 8) | u64::from(buf[i as usize]);
            bytes_read += 1;
            if self.skip_bytes != 0 {
                // Handle long skips.
                if self.skip_bytes > 8 {
                    // Need -9: else buf_size - i == 8 means i == buf_size
                    // after this iteration and i == buf_size + 1 after the
                    // loop increment.
                    let skip = (i64::from(self.skip_bytes) - 8)
                        .min(i64::from(buf_size) - i64::from(i) - 9)
                        .min(i64::from(i32::MAX));
                    if skip > 0 {
                        self.skip_bytes -= skip as u32;
                        i += skip as i32;
                        bytes_read += skip as u64;
                    }
                }
                self.skip_bytes -= 1;
                i += 1;
                continue;
            }
            if self.read_tp != 0 {
                // Find out how many bytes inside the tile-part codestream to
                // skip.
                if self.read_tp == 1 {
                    let len = (state64 & 0xFFFF_FFFF) as u32;
                    self.skip_bytes = if len > 9 { len - 9 } else { 0 };
                }
                self.read_tp -= 1;
                i += 1;
                continue;
            }
            if self.skip_to_eoc != 0 {
                if (state64 & 0xFFFF) == 0xFF91 {
                    self.skip_bytes = 5;
                }
                if (state64 & 0xFFFF) != 0xFFD9 {
                    i += 1;
                    continue;
                }
            }
            if self.fheader_read != 0 {
                if self.fheader_read == 1 && state64 == 0x6A50_2020_0D0A_870A {
                    // JP2 signature box value.
                    if self.pc.frame_start_found {
                        self.pc.frame_start_found = false;
                        self.reset_context();
                        return i - 11;
                    }
                    self.pc.frame_start_found = true;
                    self.ft = JP2_FILE;
                }
                self.fheader_read -= 1;
            }
            if (state64 & 0xFFFF_FFFF) == 0x0000_000C && bytes_read >= 3 {
                // Start of a JP2 file: check the signature next.
                self.fheader_read = 8;
            } else if (state64 & 0xFFFF) == 0xFF4F {
                self.in_codestream = 1;
                if !self.pc.frame_start_found {
                    self.pc.frame_start_found = true;
                    self.ft = J2K_CSTREAM;
                } else if self.pc.frame_start_found && self.ft == JP2_FILE && self.skipped_codestream != 0
                {
                    self.reset_context();
                    return i - 1;
                }
            } else if (state64 & 0xFFFF) == 0xFFD9 {
                if self.pc.frame_start_found && self.ft == JP2_FILE {
                    self.skipped_codestream = 1;
                } else if self.pc.frame_start_found && self.ft == J2K_CSTREAM {
                    self.reset_context();
                    return i + 1; // End of frame detected.
                }
                self.in_codestream = 0;
                self.skip_to_eoc = 0;
            } else if self.in_codestream != 0 {
                if (state64 & 0xFFFF) == 0xFF90 {
                    // Tile-part header.
                    self.read_tp = 8;
                } else if (state64 & 0xFFFF) == 0xFF93 {
                    self.skip_to_eoc = 1;
                } else if info_marker(((state64 & 0xFFFF_0000) >> 16) as u16) != 0
                    && self.pc.frame_start_found
                    && (state64 & 0xFFFF) != 0
                {
                    // Bytes to skip to reach the end of the next marker.
                    self.skip_bytes = ((state64 & 0xFFFF) - 1) as u32;
                    // If the next marker is an info marker, skip to the end
                    // of the marker length as well.
                    let pos = i64::from(i) + i64::from(self.skip_bytes);
                    if pos + 1 < i64::from(buf_size) {
                        let next_state = (u32::from(buf[pos as usize]) << 8)
                            | u32::from(buf[pos as usize + 1]);
                        if info_marker(next_state as u16) != 0 {
                            self.skip_bytes += 2;
                        }
                    }
                }
            }
            i += 1;
        }

        self.pc.state64 = state64;
        self.bytes_read = bytes_read;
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

impl Parser for Jpeg2000Parser {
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
        AV_CODEC_ID_JPEG2000
    }
}

/// Port of `info_marker()`: returns true for markers that carry a length
/// field. The 256-entry LUT mirrors the C one (0 for `FF4F`, `FF90`, `FF92`,
/// `FF93` and `FFD9`).
fn info_marker(marker: u16) -> u8 {
    const LUT: [u8; 256] = [
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 0x00
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, // 0xFF4F
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 0xFF90 0xFF92 0xFF93
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, // 0xFFD9
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    ];
    if marker < 0xFF00 {
        0
    } else {
        LUT[(marker & 0xFF) as usize]
    }
}
