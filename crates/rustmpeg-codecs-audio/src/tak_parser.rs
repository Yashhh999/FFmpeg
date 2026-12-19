//! `tak_parser.c` - TAK frame parser.
//!
//! Literal port of `libavcodec/tak_parser.c`: it accumulates input in a
//! [`ParseContext`], scans for `0xFF 0xA0` TAK sync words whose frame header
//! parses and whose CRC-24 matches, and emits one frame per boundary. The
//! bitstream is little-endian (`BITSTREAM_READER_LE`), matching `tak.rs`.
//!
//! `PARSER_FLAG_COMPLETE_FRAMES` short-circuits the splitter and only reports
//! the frame duration, exactly like C.
//!
//! Oracle: `tests/oracle_audio_batch19.rs` splices the embedded TAK frames
//! into a stream, parses it back into frames and decodes every frame against
//! the embedded ffmpeg 9.1 references (sample-exact).

use rustmpeg_bitstream::GetBitContext;

use crate::parse_context::{CombineResult, ParseContext, END_NOT_FOUND};
use crate::tak::{check_crc, decode_frame_header, StreamInfo, TAK_MAX_FRAME_HEADER_BYTES};

/// `PARSER_FLAG_COMPLETE_FRAMES`.
pub const PARSER_FLAG_COMPLETE_FRAMES: i32 = 0x0002;

/// `TAK_FRAME_FLAG_HAS_INFO`.
const TAK_FRAME_FLAG_HAS_INFO: i32 = 0x2;

/// `TAKParseContext`: parser state (the C `AVCodecParserContext` fields
/// `duration`/`key_frame` are exposed directly).
#[derive(Debug, Default)]
pub struct TakParser {
    pc: ParseContext,
    ti: StreamInfo,
    index: usize,
    frame_start_found: bool,
    /// `AVCodecParserContext.duration`.
    pub duration: i32,
    /// `AVCodecParserContext.key_frame`.
    pub key_frame: bool,
}

/// What one `tak_parse()` call returns: `out` is `*poutbuf/*poutbuf_size`
/// (`None` = NULL) and `consumed` is the return value (`next`, which can be
/// negative for overread).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TakParseResult {
    pub out: Option<Vec<u8>>,
    pub consumed: i32,
}

impl TakParser {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `tak_parse()`.
    pub fn parse(&mut self, input: &[u8], flags: i32) -> TakParseResult {
        let mut buf: &[u8] = input;
        let mut next: i32 = END_NOT_FOUND;
        let mut consumed: usize = 0;
        let needed: usize = if buf.is_empty() {
            8
        } else {
            TAK_MAX_FRAME_HEADER_BYTES
        };

        if flags & PARSER_FLAG_COMPLETE_FRAMES != 0 {
            let mut ti = StreamInfo::default();
            let mut gb = GetBitContext::init_get_bits(buf);
            if decode_frame_header(&mut ti, &mut gb).is_ok() {
                self.duration = if self.ti.last_frame_samples != 0 {
                    self.ti.last_frame_samples
                } else {
                    self.ti.frame_samples
                };
            }
            return TakParseResult {
                out: Some(buf.to_vec()),
                consumed: buf.len() as i32,
            };
        }

        // while (buf_size || t->index + needed <= pc->index)
        'found: loop {
            if buf.is_empty() && self.index + needed > self.pc.index() {
                break;
            }
            if !buf.is_empty() && self.index + TAK_MAX_FRAME_HEADER_BYTES > self.pc.index() {
                let tmp = TAK_MAX_FRAME_HEADER_BYTES.min(buf.len());
                if let CombineResult::Error(_) = self.pc.combine_frame(END_NOT_FOUND, &buf[..tmp]) {
                    return TakParseResult {
                        out: None,
                        consumed: (consumed + buf.len()) as i32,
                    };
                }
                consumed += tmp;
                buf = &buf[tmp..];
            }

            while self.index + needed <= self.pc.index() {
                if self.pc.buffer().get(self.index) == Some(&0xFF)
                    && self.pc.buffer().get(self.index + 1) == Some(&0xA0)
                {
                    let mut ti = StreamInfo::default();
                    let hdr = &self.pc.buffer()[self.index..self.pc.index()];
                    let mut gb = GetBitContext::init_get_bits(hdr);
                    let target = if self.frame_start_found {
                        &mut ti
                    } else {
                        &mut self.ti
                    };
                    let header_ok = decode_frame_header(target, &mut gb).is_ok();
                    // get_bits_count(&gb) without an accessor: index is
                    // size_in_bits - bits_left.
                    let bits = hdr.len() as i32 * 8 - gb.bits_left();
                    let bytes = (bits / 8).max(0) as usize;
                    let crc_ok = check_crc(&hdr[..bytes.min(hdr.len())]);
                    if header_ok && crc_ok {
                        if !self.frame_start_found {
                            self.frame_start_found = true;
                            self.duration = if self.ti.last_frame_samples != 0 {
                                self.ti.last_frame_samples
                            } else {
                                self.ti.frame_samples
                            };
                            self.key_frame = self.ti.flags & TAK_FRAME_FLAG_HAS_INFO != 0;
                        } else {
                            self.frame_start_found = false;
                            next = self.index as i32 - self.pc.index() as i32;
                            self.index = 0;
                            break 'found;
                        }
                    }
                }
                self.index += 1;
            }
        }

        if consumed > 0 && buf.is_empty() && next == END_NOT_FOUND {
            return TakParseResult {
                out: None,
                consumed: consumed as i32,
            };
        }
        match self.pc.combine_frame(next, buf) {
            CombineResult::Frame(packet) => {
                let mut ret = next;
                if next != END_NOT_FOUND {
                    ret = next.wrapping_add(consumed as i32);
                    self.pc.set_overread(if ret < 0 { (-ret) as usize } else { 0 });
                }
                TakParseResult {
                    out: Some(packet),
                    consumed: ret,
                }
            }
            _ => TakParseResult {
                out: None,
                consumed: (consumed + buf.len()) as i32,
            },
        }
    }
}
