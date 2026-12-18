//! JPEG XS parser — port of `libavcodec/jpegxs_parser.c`.
//!
//! Finds frame boundaries by tracking SOC (`FF10`) / EOC (`FF11`) marker
//! pairs, and parses the picture header (PIH) plus component table (CDT) to
//! fill width/height/pixel format. State survives across `parse()` calls.

use crate::parse_context::{CombineResult, END_NOT_FOUND, ParseContext};
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_JPEGXS;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `JPEGXS_MARKER_SOC` (`libavcodec/jpegxs.h`).
const JPEGXS_MARKER_SOC: u16 = 0xFF10;
/// `JPEGXS_MARKER_EOC`.
const JPEGXS_MARKER_EOC: u16 = 0xFF11;
/// `JPEGXS_MARKER_PIH`.
const JPEGXS_MARKER_PIH: u16 = 0xFF12;
/// `JPEGXS_MARKER_CDT`.
const JPEGXS_MARKER_CDT: u16 = 0xFF13;
/// `JPEGXS_MARKER_CAP`.
const JPEGXS_MARKER_CAP: u16 = 0xFF50;

/// `AV_PICTURE_TYPE_I` (`libavutil/avutil.h`): enum values are
/// NONE=0, I=1, P=2, B=3, S=4, SI=5, SP=6, BI=7.
const AV_PICTURE_TYPE_I: i32 = 1;

/// Pixel format classification from the CDT marker. The C code assigns
/// `s->format = AV_PIX_FMT_*`; this crate's `rustmpeg-util` only defines a
/// subset of the pixel format constants, so the classification is kept as an
/// enum whose [`JxsPixelFormat::name`] matches FFmpeg's `av_get_pix_fmt_name`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum JxsPixelFormat {
    /// `AV_PIX_FMT_NONE`.
    #[default]
    None,
    /// `AV_PIX_FMT_GRAY8`.
    Gray8,
    /// `AV_PIX_FMT_YUV444P`.
    Yuv444P,
    /// `AV_PIX_FMT_YUV422P`.
    Yuv422P,
    /// `AV_PIX_FMT_YUV420P`.
    Yuv420P,
    /// `AV_PIX_FMT_GRAY10`.
    Gray10,
    /// `AV_PIX_FMT_YUV444P10`.
    Yuv444P10,
    /// `AV_PIX_FMT_YUV422P10`.
    Yuv422P10,
    /// `AV_PIX_FMT_YUV420P10`.
    Yuv420P10,
    /// `AV_PIX_FMT_GRAY12`.
    Gray12,
    /// `AV_PIX_FMT_YUV444P12`.
    Yuv444P12,
    /// `AV_PIX_FMT_YUV422P12`.
    Yuv422P12,
    /// `AV_PIX_FMT_YUV420P12`.
    Yuv420P12,
    /// `AV_PIX_FMT_GRAY14`.
    Gray14,
    /// `AV_PIX_FMT_YUV444P14`.
    Yuv444P14,
    /// `AV_PIX_FMT_YUV422P14`.
    Yuv422P14,
    /// `AV_PIX_FMT_YUV420P14`.
    Yuv420P14,
}

impl JxsPixelFormat {
    /// FFmpeg pixel format name (`av_get_pix_fmt_name`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Gray8 => "gray",
            Self::Yuv444P => "yuv444p",
            Self::Yuv422P => "yuv422p",
            Self::Yuv420P => "yuv420p",
            Self::Gray10 => "gray10le",
            Self::Yuv444P10 => "yuv444p10le",
            Self::Yuv422P10 => "yuv422p10le",
            Self::Yuv420P10 => "yuv420p10le",
            Self::Gray12 => "gray12le",
            Self::Yuv444P12 => "yuv444p12le",
            Self::Yuv422P12 => "yuv422p12le",
            Self::Yuv420P12 => "yuv420p12le",
            Self::Gray14 => "gray14le",
            Self::Yuv444P14 => "yuv444p14le",
            Self::Yuv422P14 => "yuv422p14le",
            Self::Yuv420P14 => "yuv420p14le",
        }
    }
}

/// Minimal `GetByteContext` (big-endian reads, clamped skips).
struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn skip(&mut self, size: u32) {
        self.pos += (size as usize).min(self.bytes_left());
    }

    fn get_be16(&mut self) -> u16 {
        if self.bytes_left() >= 2 {
            let v = u16::from_be_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
            self.pos += 2;
            v
        } else {
            self.pos = self.buf.len();
            0
        }
    }

    fn get_byte(&mut self) -> u8 {
        if self.bytes_left() > 0 {
            let v = self.buf[self.pos];
            self.pos += 1;
            v
        } else {
            0
        }
    }
}

/// JPEG XS parser (`jpegxs_parser.c`).
#[derive(Debug)]
pub struct JpegXsParser {
    pc: ParseContext,
    /// `eoc_found` in the C context.
    eoc_found: bool,
    // Fields filled by jpegxs_parse_frame().
    key_frame: bool,
    pict_type: i32,
    width: i32,
    height: i32,
    format: JxsPixelFormat,
}

impl Default for JpegXsParser {
    fn default() -> Self {
        Self::new()
    }
}

impl JpegXsParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            eoc_found: false,
            key_frame: false,
            pict_type: 0,
            width: 0,
            height: 0,
            format: JxsPixelFormat::None,
        }
    }

    /// Parsed picture width (`s->width`), 0 until a PIH was seen.
    #[must_use]
    pub fn width(&self) -> i32 {
        self.width
    }

    /// Parsed picture height (`s->height`), 0 until a PIH was seen.
    #[must_use]
    pub fn height(&self) -> i32 {
        self.height
    }

    /// Parsed pixel format (`s->format`).
    #[must_use]
    pub fn format(&self) -> JxsPixelFormat {
        self.format
    }

    /// `s->key_frame` after the last header parse.
    #[must_use]
    pub fn key_frame(&self) -> bool {
        self.key_frame
    }

    /// `s->pict_type` after the last header parse.
    #[must_use]
    pub fn pict_type(&self) -> i32 {
        self.pict_type
    }

    /// Port of `jpegxs_find_frame_end()`.
    fn find_frame_end(&mut self, buf: &[u8]) -> i32 {
        let buf_size = buf.len() as i32;
        let mut i: i32 = 0;
        let mut pic_found = self.pc.frame_start_found;
        let mut state = self.pc.state;

        if !pic_found {
            while i < buf_size {
                state = (state << 8) | u32::from(buf[i as usize]);
                i += 1;
                if (state as u16) == JPEGXS_MARKER_SOC {
                    pic_found = true;
                    break;
                }
            }
        }

        if buf_size == 0 {
            if self.eoc_found {
                self.pc.frame_start_found = false;
                self.eoc_found = false;
                self.pc.state = u32::MAX; // C: pc->state = -1
            }
            return 0;
        }

        while pic_found && i < buf_size {
            if self.eoc_found {
                while i < buf_size {
                    state = (state << 8) | u32::from(buf[i as usize]);
                    if (state >> 16) == u32::from(JPEGXS_MARKER_EOC) {
                        if (state as u16) == JPEGXS_MARKER_SOC {
                            // New image.
                            self.pc.frame_start_found = false;
                            self.eoc_found = false;
                            self.pc.state = u32::MAX; // C: pc->state = -1
                            return i - 1;
                        }
                        // False positive.
                        i += 1;
                        self.eoc_found = false;
                        break;
                    }
                    i += 1;
                }
            }

            while i < buf_size {
                state = (state << 8) | u32::from(buf[i as usize]);
                if (state as u16) == JPEGXS_MARKER_EOC {
                    // EOC candidate.
                    i += 1;
                    self.eoc_found = true;
                    break;
                }
                i += 1;
            }
        }

        self.pc.frame_start_found = pic_found;
        self.pc.state = state;
        END_NOT_FOUND
    }

    /// Port of `jpegxs_parse_frame()`: fills width/height/format from the
    /// PIH and CDT markers. Always returns 0 upstream; the return value is
    /// kept for fidelity.
    fn parse_frame(&mut self, buf: &[u8]) -> i32 {
        self.key_frame = true;
        self.pict_type = AV_PICTURE_TYPE_I;

        if buf.len() < 4 {
            return 0;
        }
        let mut gbc = ByteReader::new(buf);
        let mut marker = gbc.get_be16();
        if marker != JPEGXS_MARKER_SOC {
            return 0;
        }
        marker = gbc.get_be16();
        if marker != JPEGXS_MARKER_CAP {
            return 0;
        }
        let mut size = i32::from(gbc.get_be16());
        gbc.skip(size.saturating_sub(2) as u32);

        marker = gbc.get_be16();
        if marker != JPEGXS_MARKER_PIH {
            return 0;
        }
        size = i32::from(gbc.get_be16());
        gbc.skip(4); // Lcod
        gbc.skip(2); // Ppih
        gbc.skip(2); // Plev
        size -= 8;

        self.width = i32::from(gbc.get_be16());
        self.height = i32::from(gbc.get_be16());
        size -= 4;

        gbc.skip(2); // Cw
        gbc.skip(2); // Hsl
        size -= 4;

        let components = i32::from(gbc.get_byte());
        if components != 1 && components != 3 {
            return 0;
        }
        size -= 1;

        gbc.skip(size.saturating_sub(2) as u32);

        while gbc.bytes_left() > 0 {
            marker = gbc.get_be16();
            match marker {
                JPEGXS_MARKER_CDT => {
                    size = i32::from(gbc.get_be16());
                    let len = size
                        .saturating_sub(2)
                        .max(0)
                        .min(gbc.bytes_left() as i32);
                    let data = &gbc.buf[gbc.pos..gbc.pos + len as usize];
                    let mut gb = GetBitContext::init_get_bits(data);

                    let mut bpc = [0i32; 3];
                    let mut log2_chroma_w = [0i32; 3];
                    let mut log2_chroma_h = [0i32; 3];
                    for i in 0..components as usize {
                        bpc[i] = gb.get_bits(8) as i32;
                        if i != 0 && bpc[i] != bpc[i - 1] {
                            return 0;
                        }
                        log2_chroma_w[i] = gb.get_bits(4) as i32;
                        log2_chroma_h[i] = gb.get_bits(4) as i32;

                        if log2_chroma_h[i] > log2_chroma_w[i] {
                            return 0;
                        }
                        if i == 2
                            && (log2_chroma_h[2] != log2_chroma_h[1]
                                || log2_chroma_w[2] != log2_chroma_w[1])
                        {
                            return 0;
                        }
                    }

                    self.format = match bpc[0] {
                        8 => {
                            if components == 1 {
                                JxsPixelFormat::Gray8
                            } else if log2_chroma_w[1] == 1 && log2_chroma_h[1] == 1 {
                                JxsPixelFormat::Yuv444P
                            } else if log2_chroma_w[1] == 2 && log2_chroma_h[1] == 1 {
                                JxsPixelFormat::Yuv422P
                            } else {
                                JxsPixelFormat::Yuv420P
                            }
                        }
                        10 => {
                            if components == 1 {
                                JxsPixelFormat::Gray10
                            } else if log2_chroma_w[1] == 1 && log2_chroma_h[1] == 1 {
                                JxsPixelFormat::Yuv444P10
                            } else if log2_chroma_w[1] == 2 && log2_chroma_h[1] == 1 {
                                JxsPixelFormat::Yuv422P10
                            } else {
                                JxsPixelFormat::Yuv420P10
                            }
                        }
                        12 => {
                            if components == 1 {
                                JxsPixelFormat::Gray12
                            } else if log2_chroma_w[1] == 1 && log2_chroma_h[1] == 1 {
                                JxsPixelFormat::Yuv444P12
                            } else if log2_chroma_w[1] == 2 && log2_chroma_h[1] == 1 {
                                JxsPixelFormat::Yuv422P12
                            } else {
                                JxsPixelFormat::Yuv420P12
                            }
                        }
                        14 => {
                            if components == 1 {
                                JxsPixelFormat::Gray14
                            } else if log2_chroma_w[1] == 1 && log2_chroma_h[1] == 1 {
                                JxsPixelFormat::Yuv444P14
                            } else if log2_chroma_w[1] == 2 && log2_chroma_h[1] == 1 {
                                JxsPixelFormat::Yuv422P14
                            } else {
                                JxsPixelFormat::Yuv420P14
                            }
                        }
                        _ => JxsPixelFormat::None,
                    };
                    return 0;
                }
                _ => {
                    size = i32::from(gbc.get_be16());
                    gbc.skip(size.saturating_sub(2) as u32);
                }
            }
        }

        0
    }
}

impl Parser for JpegXsParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let next = self.find_frame_end(data);
        match self.pc.combine_frame(next, data) {
            // av_parser_parse2() clamps a negative index to 0.
            CombineResult::Frame(frame) => {
                self.parse_frame(&frame);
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
        AV_CODEC_ID_JPEGXS
    }
}
