//! PNM parser — port of `libavcodec/pnm_parser.c` together with the
//! `ff_pnm_decode_header` reader it depends on (`libavcodec/pnm.c`) and the
//! bits of `libavutil/imgutils.c` it uses (`av_image_check_size`,
//! `av_image_get_buffer_size`).
//!
//! The parser finds the start of the next image by re-running the PNM header
//! parser, then (for binary formats) computes the exact payload size from the
//! pixel format and dimensions. ASCII formats (P1/P2/P3) are scanned for the
//! next `P` instead, skipping `#` comments. Any leftover payload that does not
//! fit in the current input is remembered in `remaining_bytes` across calls.

use crate::parse_context::{AVERROR_EINVAL, CombineResult, END_NOT_FOUND, ParseContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PGMYUV;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, av_image_get_buffer_size, av_pix_fmt_desc_get};

/// `AV_PIX_FMT_GRAY8A` (alias of `AV_PIX_FMT_YA8`).
const AV_PIX_FMT_GRAY8A: i32 = 56;

#[cfg(target_endian = "big")]
const AV_PIX_FMT_GBRPF32: i32 = 174;
#[cfg(target_endian = "little")]
const AV_PIX_FMT_GBRPF32: i32 = 175;
#[cfg(target_endian = "big")]
const AV_PIX_FMT_GRAYF32: i32 = 182;
#[cfg(target_endian = "little")]
const AV_PIX_FMT_GRAYF32: i32 = 183;
#[cfg(target_endian = "big")]
const AV_PIX_FMT_GRAY16: i32 = 29;
#[cfg(target_endian = "little")]
const AV_PIX_FMT_GRAY16: i32 = 30;
#[cfg(target_endian = "big")]
const AV_PIX_FMT_RGB48: i32 = 34;
#[cfg(target_endian = "little")]
const AV_PIX_FMT_RGB48: i32 = 35;
#[cfg(target_endian = "big")]
const AV_PIX_FMT_YA16: i32 = 109;
#[cfg(target_endian = "little")]
const AV_PIX_FMT_YA16: i32 = 110;
#[cfg(target_endian = "big")]
const AV_PIX_FMT_RGBA64: i32 = 104;
#[cfg(target_endian = "little")]
const AV_PIX_FMT_RGBA64: i32 = 105;
#[cfg(target_endian = "big")]
const AV_PIX_FMT_YUV420P9: i32 = 59;
#[cfg(target_endian = "little")]
const AV_PIX_FMT_YUV420P9: i32 = 60;
#[cfg(target_endian = "big")]
const AV_PIX_FMT_YUV420P10: i32 = 61;
#[cfg(target_endian = "little")]
const AV_PIX_FMT_YUV420P10: i32 = 62;
#[cfg(target_endian = "big")]
const AV_PIX_FMT_YUV420P16: i32 = 46;
#[cfg(target_endian = "little")]
const AV_PIX_FMT_YUV420P16: i32 = 45;

/// `pnm_space` (`libavcodec/pnm.c`).
fn pnm_space(c: u8) -> bool {
    c == b' ' || c == b'\n' || c == b'\r' || c == b'\t'
}

/// `pnm_get` (`libavcodec/pnm.c`): skip spaces/comments, read one token.
fn pnm_get(data: &[u8], pos: &mut usize, end: usize, out: &mut [u8; 32]) {
    let end = end.min(data.len());
    let mut bs = *pos;
    let mut c: u8 = 0;
    while bs < end {
        c = data[bs];
        bs += 1;
        if c == b'#' {
            while c != b'\n' && bs < end {
                c = data[bs];
                bs += 1;
            }
        } else if !pnm_space(c) {
            break;
        }
    }

    let mut n = 0usize;
    while bs < end && !pnm_space(c) && n < out.len() - 1 {
        out[n] = c;
        n += 1;
        c = data[bs];
        bs += 1;
    }
    out[n] = 0;
    *pos = bs;
}

/// `atoi`/`strtol(.., 10)` on a NUL-terminated token: leading sign + digits,
/// 0 when no digits, clamped to the 32-bit `long` range (Windows LLP64/LP64
/// with 32-bit `long` truncation as in the C `int` assignment).
fn strtol10(s: &[u8]) -> i32 {
    let mut i = 0usize;
    while i < s.len() && s[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut negative = false;
    if i < s.len() && (s[i] == b'-' || s[i] == b'+') {
        negative = s[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    let mut any = false;
    while i < s.len() && s[i].is_ascii_digit() {
        any = true;
        v = v.saturating_mul(10).saturating_add(i64::from(s[i] - b'0'));
        i += 1;
    }
    if !any {
        return 0;
    }
    if negative {
        v = -v;
    }
    if v > i32::MAX as i64 {
        i32::MAX
    } else if v < i32::MIN as i64 {
        i32::MIN
    } else {
        v as i32
    }
}

/// `av_sscanf(buf, "%f", &f)` for the prefix of `s` that forms a float.
fn parse_float_prefix(s: &[u8]) -> Option<f32> {
    let mut i = 0usize;
    while i < s.len() && s[i].is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        i += 1;
    }
    let mut digits = false;
    while i < s.len() && s[i].is_ascii_digit() {
        i += 1;
        digits = true;
    }
    if i < s.len() && s[i] == b'.' {
        i += 1;
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
            digits = true;
        }
    }
    if !digits {
        return None;
    }
    if i < s.len() && (s[i] == b'e' || s[i] == b'E') {
        let mut j = i + 1;
        if j < s.len() && (s[j] == b'+' || s[j] == b'-') {
            j += 1;
        }
        let d0 = j;
        while j < s.len() && s[j].is_ascii_digit() {
            j += 1;
        }
        if j > d0 {
            i = j;
        }
    }
    core::str::from_utf8(&s[start..i]).ok()?.parse::<f32>().ok()
}

/// `av_image_check_size(w, h, 0, NULL)` with `max_pixels = INT64_MAX`.
/// `w`/`h` are the C `unsigned int` arguments (caller does the int->unsigned
/// conversion). Returns true when valid.
fn av_image_check_size(w: u32, h: u32) -> bool {
    // av_image_get_linesize(AV_PIX_FMT_NONE, w, 0) fails -> stride = 8LL*w.
    let mut stride: i64 = 8 * i64::from(w);
    stride += 128 * 8;
    !(w == 0
        || h == 0
        || w > i32::MAX as u32
        || h > i32::MAX as u32
        || stride >= i64::from(i32::MAX)
        || stride * (i64::from(h) + 128) >= i64::from(i32::MAX))
}

/// State that `ff_pnm_decode_header` writes into `AVCodecContext` /
/// `PNMContext` and that the parser consumes afterwards.
#[derive(Debug, Clone)]
pub struct PnmHeaderCtx {
    pub width: i32,
    pub height: i32,
    pub pix_fmt: i32,
    pub type_: i32,
    pub half: bool,
    pub maxval: i32,
    pub endian: bool,
    pub scale: f32,
    /// `PNMContext.bytestream` after the header was read.
    pub bytestream: usize,
}

impl PnmHeaderCtx {
    fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            pix_fmt: AV_PIX_FMT_NONE,
            type_: 0,
            half: false,
            maxval: 0,
            endian: false,
            scale: 0.0,
            bytestream: 0,
        }
    }
}

fn token_eq(buf: &[u8; 32], s: &[u8]) -> bool {
    let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    &buf[..n] == s
}

/// Port of `ff_pnm_decode_header` (`libavcodec/pnm.c`). Returns `Ok(())` on a
/// complete header, `Err(AVERROR_INVALIDDATA)` otherwise; `pos` always ends at
/// the C `s->bytestream` position (the caller's retry logic depends on it).
///
/// # Errors
///
/// Returns `AVERROR_INVALIDDATA` for a malformed/truncated header, exactly
/// where the C reader does.
pub fn pnm_decode_header(
    ctx: &mut PnmHeaderCtx,
    codec_id: i32,
    data: &[u8],
    pos: &mut usize,
    end: usize,
) -> Result<(), i32> {
    let mut p = *pos;
    let r = pnm_decode_header_inner(ctx, codec_id, data, &mut p, end.min(data.len()));
    ctx.bytestream = p;
    *pos = p;
    r
}

fn pnm_decode_header_inner(
    ctx: &mut PnmHeaderCtx,
    codec_id: i32,
    data: &[u8],
    pos: &mut usize,
    end: usize,
) -> Result<(), i32> {
    let mut p = *pos;
    let c0 = data.get(p).copied().unwrap_or(0);
    let c1 = data.get(p + 1).copied().unwrap_or(0);
    if end.saturating_sub(p) < 3
        || c0 != b'P'
        || c1 < b'1'
        || (c1 > b'7' && c1 != b'f' && c1 != b'F' && c1 != b'H' && c1 != b'h')
    {
        if end > p {
            p += 1;
        }
        if end > p {
            p += 1;
        }
        *pos = p;
        return Err(AVERROR_INVALIDDATA);
    }
    let mut buf1 = [0u8; 32];
    pnm_get(data, &mut p, end, &mut buf1);
    ctx.type_ = i32::from(buf1[1]) - i32::from(b'0');
    ctx.half = false;

    if buf1[1] == b'F' {
        ctx.pix_fmt = AV_PIX_FMT_GBRPF32;
    } else if buf1[1] == b'f' {
        ctx.pix_fmt = AV_PIX_FMT_GRAYF32;
    } else if buf1[1] == b'H' {
        ctx.pix_fmt = AV_PIX_FMT_GBRPF32;
        ctx.half = true;
    } else if buf1[1] == b'h' {
        ctx.pix_fmt = AV_PIX_FMT_GRAYF32;
        ctx.half = true;
    } else if ctx.type_ == 1 || ctx.type_ == 4 {
        ctx.pix_fmt = AV_PIX_FMT_MONOWHITE;
    } else if ctx.type_ == 2 || ctx.type_ == 5 {
        if codec_id == AV_CODEC_ID_PGMYUV {
            ctx.pix_fmt = AV_PIX_FMT_YUV420P;
        } else {
            ctx.pix_fmt = AV_PIX_FMT_GRAY8;
        }
    } else if ctx.type_ == 3 || ctx.type_ == 6 {
        ctx.pix_fmt = AV_PIX_FMT_RGB24;
    } else if ctx.type_ == 7 {
        let mut w: i32 = -1;
        let mut h: i32 = -1;
        let mut maxval: i32 = -1;
        let mut depth: i32 = -1;
        let mut tuple_type = [0u8; 32];
        loop {
            pnm_get(data, &mut p, end, &mut buf1);
            if token_eq(&buf1, b"WIDTH") {
                pnm_get(data, &mut p, end, &mut buf1);
                w = strtol10(&buf1);
            } else if token_eq(&buf1, b"HEIGHT") {
                pnm_get(data, &mut p, end, &mut buf1);
                h = strtol10(&buf1);
            } else if token_eq(&buf1, b"DEPTH") {
                pnm_get(data, &mut p, end, &mut buf1);
                depth = strtol10(&buf1);
            } else if token_eq(&buf1, b"MAXVAL") {
                pnm_get(data, &mut p, end, &mut buf1);
                maxval = strtol10(&buf1);
            } else if token_eq(&buf1, b"TUPLTYPE") || token_eq(&buf1, b"TUPLETYPE") {
                pnm_get(data, &mut p, end, &mut tuple_type);
            } else if token_eq(&buf1, b"ENDHDR") {
                break;
            } else {
                *pos = p;
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if p == 0 || !pnm_space(data[p - 1]) {
            *pos = p;
            return Err(AVERROR_INVALIDDATA);
        }
        if w <= 0
            || h <= 0
            || maxval <= 0
            || maxval > i32::from(u16::MAX)
            || depth <= 0
            || tuple_type[0] == 0
            || !av_image_check_size(w as u32, h as u32)
            || p >= end
        {
            *pos = p;
            return Err(AVERROR_INVALIDDATA);
        }
        ctx.width = w;
        ctx.height = h;
        ctx.maxval = maxval;
        if depth == 1 {
            if maxval == 1 {
                ctx.pix_fmt = AV_PIX_FMT_MONOBLACK;
            } else if maxval < 256 {
                ctx.pix_fmt = AV_PIX_FMT_GRAY8;
            } else {
                ctx.pix_fmt = AV_PIX_FMT_GRAY16;
            }
        } else if depth == 2 {
            if maxval < 256 {
                ctx.pix_fmt = AV_PIX_FMT_GRAY8A;
            } else {
                ctx.pix_fmt = AV_PIX_FMT_YA16;
            }
        } else if depth == 3 {
            if maxval < 256 {
                ctx.pix_fmt = AV_PIX_FMT_RGB24;
            } else {
                ctx.pix_fmt = AV_PIX_FMT_RGB48;
            }
        } else if depth == 4 {
            if maxval < 256 {
                ctx.pix_fmt = AV_PIX_FMT_RGBA;
            } else {
                ctx.pix_fmt = AV_PIX_FMT_RGBA64;
            }
        } else {
            *pos = p;
            return Err(AVERROR_INVALIDDATA);
        }
        *pos = p;
        return Ok(());
    } else {
        // av_assert0(0): the initial check only admits P1..P7 and f/F/H/h.
        *pos = p;
        return Err(AVERROR_INVALIDDATA);
    }

    pnm_get(data, &mut p, end, &mut buf1);
    let w = strtol10(&buf1);
    pnm_get(data, &mut p, end, &mut buf1);
    let h = strtol10(&buf1);
    if w <= 0 || h <= 0 || !av_image_check_size(w as u32, h as u32) || p >= end {
        *pos = p;
        return Err(AVERROR_INVALIDDATA);
    }
    ctx.width = w;
    ctx.height = h;

    if ctx.pix_fmt == AV_PIX_FMT_GBRPF32 || ctx.pix_fmt == AV_PIX_FMT_GRAYF32 {
        pnm_get(data, &mut p, end, &mut buf1);
        match parse_float_prefix(&buf1) {
            Some(scale) if scale != 0.0 && scale.is_finite() => {
                ctx.scale = scale;
            }
            _ => {
                *pos = p;
                return Err(AVERROR_INVALIDDATA);
            }
        }
        ctx.endian = ctx.scale < 0.0;
        ctx.scale = ctx.scale.abs();
        // s->maxval = (1ULL << 32) - 1; (int) truncation.
        ctx.maxval = -1;
    } else if ctx.pix_fmt != AV_PIX_FMT_MONOWHITE && ctx.pix_fmt != AV_PIX_FMT_MONOBLACK {
        pnm_get(data, &mut p, end, &mut buf1);
        ctx.maxval = strtol10(&buf1);
        if ctx.maxval <= 0 || ctx.maxval > i32::from(u16::MAX) {
            ctx.maxval = 255;
        }
        if ctx.maxval >= 256 {
            if ctx.pix_fmt == AV_PIX_FMT_GRAY8 {
                ctx.pix_fmt = AV_PIX_FMT_GRAY16;
            } else if ctx.pix_fmt == AV_PIX_FMT_RGB24 {
                ctx.pix_fmt = AV_PIX_FMT_RGB48;
            } else if ctx.pix_fmt == AV_PIX_FMT_YUV420P && ctx.maxval < 65536 {
                ctx.pix_fmt = if ctx.maxval < 512 {
                    AV_PIX_FMT_YUV420P9
                } else if ctx.maxval < 1024 {
                    AV_PIX_FMT_YUV420P10
                } else {
                    AV_PIX_FMT_YUV420P16
                };
            } else {
                ctx.pix_fmt = AV_PIX_FMT_NONE;
                *pos = p;
                return Err(AVERROR_INVALIDDATA);
            }
        }
    } else {
        ctx.maxval = 1;
    }

    if p == 0 || !pnm_space(data[p - 1]) {
        *pos = p;
        return Err(AVERROR_INVALIDDATA);
    }

    // More checks for planar formats (YUV420P; GBRPF32 is excluded).
    let planar =
        av_pix_fmt_desc_get(ctx.pix_fmt).is_some_and(|d| d.flags & AV_PIX_FMT_FLAG_PLANAR != 0);
    if planar && ctx.pix_fmt != AV_PIX_FMT_GBRPF32 {
        if ctx.width & 1 != 0 {
            *pos = p;
            return Err(AVERROR_INVALIDDATA);
        }
        let mut hh = ctx.height.wrapping_mul(2);
        if hh % 3 != 0 {
            *pos = p;
            return Err(AVERROR_INVALIDDATA);
        }
        hh /= 3;
        ctx.height = hh;
    }
    *pos = p;
    Ok(())
}

/// PNM parser (`pnm_parser.c`), registered for PGM/PGMYUV/PPM/PBM/PAM/PFM/PHM.
#[derive(Debug)]
pub struct PnmParser {
    pc: ParseContext,
    remaining_bytes: i32,
    ascii_scan: i32,
    codec_id: i32,
}

impl PnmParser {
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        Self {
            pc: ParseContext::new(),
            remaining_bytes: 0,
            ascii_scan: 0,
            codec_id,
        }
    }

    /// `ff_combine_frame` + the tail shared by all four parsers.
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
            // C: parser returns buf_size when ff_combine_frame fails.
            CombineResult::Buffered | CombineResult::Error(_) => (data.len(), None),
        }
    }
}

/// What one iteration of `pnm_parse` decided to do.
enum Step {
    RetryFromBuffer,
    RetrySkip(i32),
    Done {
        next: i32,
        ascii_scan: Option<i32>,
        start_is_buffer: bool,
    },
}

impl Parser for PnmParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let buf_size = data.len() as i32;
        let mut next = END_NOT_FOUND;
        let mut skip: i32 = 0;

        if self.pc.overread() > 0 {
            self.pc.move_overread();
        }

        if self.remaining_bytes != 0 {
            let inc = self.remaining_bytes.min(buf_size);
            skip += inc;
            self.remaining_bytes -= inc;
            if self.remaining_bytes == 0 {
                next = skip;
            }
            return Ok(self.finish(next, data));
        }

        loop {
            let step = {
                let buffered = self.pc.index() != 0;
                let (slice, start_pos, end): (&[u8], usize, usize) = if buffered {
                    (self.pc.buffer(), 0, self.pc.index())
                } else {
                    let s = skip.max(0) as usize;
                    (data, s.min(data.len()), data.len().saturating_sub(s))
                };
                let mut pos = start_pos;
                let mut ctx = PnmHeaderCtx::new();
                let ret = pnm_decode_header(&mut ctx, self.codec_id, slice, &mut pos, end);
                if ret.is_err() {
                    if pos < end {
                        if buffered {
                            Step::RetryFromBuffer
                        } else {
                            let step = (pos as i32).wrapping_sub(start_pos as i32).max(1);
                            Step::RetrySkip(step)
                        }
                    } else {
                        Step::Done {
                            next: END_NOT_FOUND,
                            ascii_scan: None,
                            start_is_buffer: buffered,
                        }
                    }
                } else if ctx.type_ < 4 {
                    let mut bs = pos;
                    let mut sync = bs;
                    let mut found = END_NOT_FOUND;
                    let mut new_ascii = None;
                    if buffered {
                        // av_assert0(ascii_scan <= end - bs)
                        let a = self.ascii_scan.max(0) as usize;
                        bs = bs.saturating_add(a).min(end);
                    }
                    while bs < end {
                        sync = bs;
                        let c = slice[bs];
                        bs += 1;
                        if c == b'#' {
                            match slice[bs..end].iter().position(|&x| x == b'\n') {
                                Some(k) => bs += k + 1,
                                None => break,
                            }
                        } else if c == b'P' {
                            found = (bs as i32)
                                .wrapping_sub(start_pos as i32)
                                .wrapping_add(skip)
                                .wrapping_sub(1);
                            new_ascii = Some(0);
                            break;
                        }
                    }
                    if found == END_NOT_FOUND {
                        new_ascii = Some((sync as i32).wrapping_sub(pos as i32).wrapping_add(skip));
                    }
                    Step::Done {
                        next: found,
                        ascii_scan: new_ascii,
                        start_is_buffer: buffered,
                    }
                } else {
                    let mut ret =
                        match av_image_get_buffer_size(ctx.pix_fmt, ctx.width, ctx.height, 1) {
                            Ok(v) if v <= i64::from(i32::MAX) => v as i32,
                            _ => AVERROR_EINVAL,
                        };
                    let mut n = (pos as i32)
                        .wrapping_sub(start_pos as i32)
                        .wrapping_add(skip);
                    if ret > 0 && ctx.half {
                        ret >>= 1;
                    }
                    if ret >= 0 && i64::from(n) + i64::from(ret) <= i64::from(i32::MAX) {
                        n = n.wrapping_add(ret);
                    }
                    Step::Done {
                        next: n,
                        ascii_scan: None,
                        start_is_buffer: buffered,
                    }
                }
            };

            match step {
                Step::RetryFromBuffer => {
                    self.pc.set_index(0);
                    self.ascii_scan = 0;
                }
                Step::RetrySkip(s) => {
                    skip = skip.wrapping_add(s);
                }
                Step::Done {
                    next: n,
                    ascii_scan,
                    start_is_buffer,
                } => {
                    next = n;
                    if let Some(a) = ascii_scan {
                        self.ascii_scan = a;
                    }
                    if next != END_NOT_FOUND && start_is_buffer {
                        next = next.wrapping_sub(self.pc.index() as i32);
                    }
                    if next > buf_size {
                        self.remaining_bytes = next.wrapping_sub(buf_size);
                        next = END_NOT_FOUND;
                    }
                    break;
                }
            }
        }

        Ok(self.finish(next, data))
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }
}
