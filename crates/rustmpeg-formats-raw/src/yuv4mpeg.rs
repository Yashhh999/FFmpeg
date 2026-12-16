//! YUV4MPEG2 demuxer & muxer — port of `libavformat/yuv4mpegdec.c`
//! (`yuv4_read_header`, `yuv4_read_packet`, `yuv4_read_seek`, `yuv4_probe`),
//! `libavformat/yuv4mpegenc.c` (`yuv4_init`, `yuv4_write_header`,
//! `yuv4_write_packet`) and `libavformat/yuv4mpeg.h` (magic strings).
//!
//! Scope notes / upstream traps:
//! - 9.1 has a single demuxer and a single muxer, both named
//!   `yuv4mpegpipe` (`ffmpeg -muxers`/`-demuxers` confirm). There is no
//!   separate `yuv4mpeg` entry: the pre-2003 magic `"YUV4MPEG "` (no `2`)
//!   is *not* accepted by 9.1 (`yuv4_probe` compares 9 bytes of
//!   `Y4M_MAGIC`, `yuv4_read_header` rejects it with `EINVAL`).
//! - Stream header parsing is byte-oriented like the C code: tags
//!   `W H F I A C X` are handled, everything else is skipped; `C` is
//!   matched by *prefix* against an ordered table (`444alpha` before
//!   `444`, `420p16` before `420`, ...), `X` understands `YSCSS=` and
//!   `COLORRANGE=` vendor extensions.
//! - Per-frame parameters (`FRAME XtYt...`) are not parsed upstream: only
//!   the `FRAME` prefix is checked and the rest of the line is discarded;
//!   the payload always starts after the newline.
//! - Packet PTS is *derived from the file position*
//!   `(off - data_offset) / packet_size`, not from a counter, so a frame
//!   with a longer per-frame header shifts later positions (upstream
//!   behaviour, covered by the `hdr_frame_params` oracle fixture).
//! - Truncated frames are dropped: `av_get_packet` returns a short read and
//!   the demuxer reports `AVERROR_EOF` (the bytes are not emitted).
//! - `avpriv_set_pts_info` stores `time_base = rated/raten` after
//!   `av_reduce(..., 2^31-1)`; unknown/invalid `F` falls back to 25/1 and
//!   `A0:0` becomes SAR 0:1 (`A` absent leaves 0:0 -> 0:1 as well).
//! - `read_seek` mirrors `yuv4_read_seek`: the trait has no
//!   `AVSEEK_FLAG_BACKWARD`, and upstream ignores `AVSEEK_FLAG_BYTE`, so
//!   `by_bytes` is informational only (same convention as the AU port).
//! - Muxer: `yuv4_init`'s strictness check is folded into `write_header`;
//!   the port has no `strict_std_compliance` on `AVFormatContext`, so
//!   [`Yuv4mpegMuxer::strict`] is the stand-in for `-strict -1`.
//! - `yuv4_write_packet`'s non-rawvideo branch treats `pkt->data` as an
//!   `AVFrame` (`AV_CODEC_ID_WRAPPED_AVFRAME`); an `AVPacket` here only
//!   carries bytes, so that path is exposed as
//!   [`Yuv4mpegMuxer::write_frame`] and `write_packet` returns
//!   `AVERROR_PATCHWELCOME` for wrapped-frame packets.
//! - `AVERROR(ENOTSUP)` for `Im` (mixed interlace) is the POSIX value used
//!   by this workspace's errno table (`-95`); Windows binaries use `-129`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{color, field_order};
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::imgutils::{av_image_get_buffer_size, ceil_rshift};
use rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_NONE, AV_PIX_FMT_YUV411P, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P,
    AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUVA444P, AV_PIX_FMT_YUVJ420P,
};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket, AVRational,
    av_reduce,
};

/// `Y4M_MAGIC` (yuv4mpeg.h).
pub const Y4M_MAGIC: &[u8] = b"YUV4MPEG2";
/// `Y4M_FRAME_MAGIC` (yuv4mpeg.h).
pub const Y4M_FRAME_MAGIC: &[u8] = b"FRAME";
/// `Y4M_FRAME_MAGIC_LEN`.
pub const Y4M_FRAME_MAGIC_LEN: i64 = 6;
/// `MAX_YUV4_HEADER`.
const MAX_YUV4_HEADER: usize = 128;
/// `MAX_FRAME_HEADER`.
const MAX_FRAME_HEADER: usize = 80;

/// `AVERROR(ENOTSUP)` with the POSIX errno used by this workspace (`95`).
pub const AVERROR_ENOTSUP: i32 = -95;

/// `AVPROBE_SCORE_MAX` (avformat.h).
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// Pixel formats the 9.1 yuv4mpeg tables reference but `rustmpeg-util` does
/// not export as named constants (values are the fixed upstream
/// `AVPixelFormat` enum integers; `*_native` aliases are the little-endian
/// members, matching the existing LE-host aliases in `rustmpeg-util`).
mod pix {
    pub const YUV420P9: i32 = 60;
    pub const YUV422P9: i32 = 70;
    pub const YUV444P9: i32 = 66;
    pub const YUV420P10: i32 = 62;
    pub const YUV422P10: i32 = 64;
    pub const YUV444P10: i32 = 68;
    pub const YUV420P12: i32 = 123;
    pub const YUV422P12: i32 = 127;
    pub const YUV444P12: i32 = 131;
    pub const YUV420P14: i32 = 125;
    pub const YUV422P14: i32 = 129;
    pub const YUV444P14: i32 = 133;
    pub const YUV420P16: i32 = 45;
    pub const YUV422P16: i32 = 47;
    pub const YUV444P16: i32 = 49;
    pub const GRAY9: i32 = 173;
    pub const GRAY10: i32 = 168;
    pub const GRAY12: i32 = 166;
    pub const GRAY16: i32 = 30;
    pub const YUVJ422P: i32 = 13;
}

/// One entry of yuv4mpegdec.c's `C` tag table.
#[derive(Debug, Clone, Copy)]
struct ChromaTag {
    name: &'static str,
    pix_fmt: i32,
    chroma_loc: i32,
}

/// `pix_fmt_array[]` of the `C` case, in upstream order (prefix match).
const C_TAGS: &[ChromaTag] = &[
    ChromaTag {
        name: "420jpeg",
        pix_fmt: AV_PIX_FMT_YUV420P,
        chroma_loc: color::CHROMA_LOC_CENTER,
    },
    ChromaTag {
        name: "420mpeg2",
        pix_fmt: AV_PIX_FMT_YUV420P,
        chroma_loc: color::CHROMA_LOC_LEFT,
    },
    ChromaTag {
        name: "420paldv",
        pix_fmt: AV_PIX_FMT_YUV420P,
        chroma_loc: color::CHROMA_LOC_TOPLEFT,
    },
    ChromaTag {
        name: "420p16",
        pix_fmt: pix::YUV420P16,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "422p16",
        pix_fmt: pix::YUV422P16,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "444p16",
        pix_fmt: pix::YUV444P16,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "420p14",
        pix_fmt: pix::YUV420P14,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "422p14",
        pix_fmt: pix::YUV422P14,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "444p14",
        pix_fmt: pix::YUV444P14,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "420p12",
        pix_fmt: pix::YUV420P12,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "422p12",
        pix_fmt: pix::YUV422P12,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "444p12",
        pix_fmt: pix::YUV444P12,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "420p10",
        pix_fmt: pix::YUV420P10,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "422p10",
        pix_fmt: pix::YUV422P10,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "444p10",
        pix_fmt: pix::YUV444P10,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "420p9",
        pix_fmt: pix::YUV420P9,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "422p9",
        pix_fmt: pix::YUV422P9,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "444p9",
        pix_fmt: pix::YUV444P9,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "420",
        pix_fmt: AV_PIX_FMT_YUV420P,
        chroma_loc: color::CHROMA_LOC_CENTER,
    },
    ChromaTag {
        name: "411",
        pix_fmt: AV_PIX_FMT_YUV411P,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "422",
        pix_fmt: AV_PIX_FMT_YUV422P,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "444alpha",
        pix_fmt: AV_PIX_FMT_YUVA444P,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "444",
        pix_fmt: AV_PIX_FMT_YUV444P,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "mono16",
        pix_fmt: pix::GRAY16,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "mono12",
        pix_fmt: pix::GRAY12,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "mono10",
        pix_fmt: pix::GRAY10,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "mono9",
        pix_fmt: pix::GRAY9,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
    ChromaTag {
        name: "mono",
        pix_fmt: AV_PIX_FMT_GRAY8,
        chroma_loc: color::CHROMA_LOC_UNSPECIFIED,
    },
];

/// One entry of the `XYSCSS=` table (older nonstandard `pix_fmt` spelling).
const X_TAGS: &[(&str, i32)] = &[
    ("420JPEG", AV_PIX_FMT_YUV420P),
    ("420MPEG2", AV_PIX_FMT_YUV420P),
    ("420PALDV", AV_PIX_FMT_YUV420P),
    ("420P9", pix::YUV420P9),
    ("422P9", pix::YUV422P9),
    ("444P9", pix::YUV444P9),
    ("420P10", pix::YUV420P10),
    ("444P10", pix::YUV444P10),
    ("420P12", pix::YUV420P12),
    ("422P12", pix::YUV422P12),
    ("444P12", pix::YUV444P12),
    ("420P14", pix::YUV420P14),
    ("422P14", pix::YUV422P14),
    ("444P14", pix::YUV444P14),
    ("420P16", pix::YUV420P16),
    ("422P16", pix::YUV422P16),
    ("444P16", pix::YUV444P16),
    ("411", AV_PIX_FMT_YUV411P),
    ("422", AV_PIX_FMT_YUV422P),
    ("444", AV_PIX_FMT_YUV444P),
];

/// Parsed `YUV4MPEG2` stream header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Yuv4mpegHeader {
    pub width: i32,
    pub height: i32,
    pub pix_fmt: i32,
    /// `st->time_base` = `rated/raten` (reduced with `av_reduce(..., 2^31-1)`).
    pub time_base: AVRational,
    /// `st->sample_aspect_ratio`.
    pub sample_aspect_ratio: AVRational,
    pub chroma_location: i32,
    pub color_range: i32,
    pub field_order: i32,
}

fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// C `strtol(s, &end, 10)`: returns (value, consumed). On no conversion the
/// value is 0 and `consumed` is 0 (endptr = nptr, like C). Values saturate at
/// the `i64` limits; the C caller then truncates to `int` (`as i32`).
fn c_strtol(s: &[u8]) -> (i64, usize) {
    let mut i = 0usize;
    while i < s.len() && is_space(s[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    let mut val: i64 = 0;
    let mut any = false;
    while i < s.len() && s[i].is_ascii_digit() {
        any = true;
        val = val
            .saturating_mul(10)
            .saturating_add(i64::from(s[i] - b'0'));
        i += 1;
    }
    if !any {
        return (0, 0);
    }
    (if neg { -val } else { val }, i)
}

/// One `%d` conversion of C `sscanf`: skips whitespace, optional sign,
/// decimal digits. On failure `pos` is left untouched and `None` returned.
fn scan_int(s: &[u8], pos: &mut usize) -> Option<i32> {
    let mut i = *pos;
    while i < s.len() && is_space(s[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    let mut val: i64 = 0;
    let mut any = false;
    while i < s.len() && s[i].is_ascii_digit() {
        any = true;
        val = val
            .saturating_mul(10)
            .saturating_add(i64::from(s[i] - b'0'));
        i += 1;
    }
    if !any {
        return None;
    }
    *pos = i;
    let v = if neg { -val } else { val };
    Some(v as i32)
}

/// C `sscanf(s, "%d:%d", &a, &b)`: each output is only updated when its
/// conversion succeeds; `b` is only attempted when `a` matched and the
/// literal `:` follows.
fn scan_ratio(s: &[u8]) -> (Option<i32>, Option<i32>) {
    let mut p = 0usize;
    let a = scan_int(s, &mut p);
    let mut b = None;
    if a.is_some() && p < s.len() && s[p] == b':' {
        p += 1;
        b = scan_int(s, &mut p);
    }
    (a, b)
}

/// `yuv4_read_header`'s tag parser. `content` is the header line without the
/// trailing newline (the C code appends a space + NUL after it).
///
/// Returns the parsed header or the exact upstream error: `EINVAL` for bad
/// magic / bad interlace char / too-long line, `AVERROR_INVALIDDATA` for an
/// unknown `C` tag or missing width/height, `AVERROR(ENOTSUP)` for `Im`.
///
/// # Errors
/// See above; the value is the upstream C return code.
pub fn parse_header(content: &[u8]) -> Result<Yuv4mpegHeader, i32> {
    // header line + the space/NUL the C code appends after the newline.
    let mut h = Vec::with_capacity(content.len() + 2);
    h.extend_from_slice(content);
    h.push(b' ');
    h.push(0);
    let end = content.len(); // header_end: index of the appended space

    if !content.starts_with(Y4M_MAGIC) {
        return Err(-22); // EINVAL
    }

    let mut width = -1i32;
    let mut height = -1i32;
    let mut raten = 0i32;
    let mut rated = 0i32;
    let mut aspectn = 0i32;
    let mut aspectd = 0i32;
    let mut pix_fmt = AV_PIX_FMT_NONE;
    let mut alt_pix_fmt = AV_PIX_FMT_NONE;
    let mut chroma_sample_location = color::CHROMA_LOC_UNSPECIFIED;
    let mut field_order = field_order::UNKNOWN;
    let mut color_range = color::RANGE_UNSPECIFIED;

    let mut i = Y4M_MAGIC.len() + 1;
    while i < end {
        // for-loop `if (*tokstart == 0x20) continue;` (the ++ still runs)
        if h[i] == b' ' {
            i += 1;
            continue;
        }
        let tag = h[i];
        i += 1;
        match tag {
            b'W' => {
                let (v, n) = c_strtol(&h[i..]);
                width = v as i32;
                i += n;
            }
            b'H' => {
                let (v, n) = c_strtol(&h[i..]);
                height = v as i32;
                i += n;
            }
            b'C' => {
                let mut matched = false;
                for e in C_TAGS {
                    if h[i..].starts_with(e.name.as_bytes()) {
                        pix_fmt = e.pix_fmt;
                        if e.chroma_loc != color::CHROMA_LOC_UNSPECIFIED {
                            chroma_sample_location = e.chroma_loc;
                        }
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    return Err(AVERROR_INVALIDDATA);
                }
                while i < end && h[i] != b' ' {
                    i += 1;
                }
            }
            b'I' => {
                let c = h.get(i).copied().unwrap_or(0);
                i += 1;
                match c {
                    b'?' => field_order = field_order::UNKNOWN,
                    b'p' => field_order = field_order::PROGRESSIVE,
                    b't' => field_order = field_order::TT,
                    b'b' => field_order = field_order::BB,
                    b'm' => return Err(AVERROR_ENOTSUP),
                    _ => return Err(-22), // EINVAL
                }
            }
            b'F' => {
                let (a, b) = scan_ratio(&h[i..]);
                if let Some(v) = a {
                    raten = v;
                }
                if let Some(v) = b {
                    rated = v;
                }
                while i < end && h[i] != b' ' {
                    i += 1;
                }
            }
            b'A' => {
                let (a, b) = scan_ratio(&h[i..]);
                if let Some(v) = a {
                    aspectn = v;
                }
                if let Some(v) = b {
                    aspectd = v;
                }
                while i < end && h[i] != b' ' {
                    i += 1;
                }
            }
            b'X' => {
                if h[i..].starts_with(b"YSCSS=") {
                    i += 6;
                    for &(name, fmt) in X_TAGS {
                        if h[i..].starts_with(name.as_bytes()) {
                            alt_pix_fmt = fmt;
                            break;
                        }
                    }
                } else if h[i..].starts_with(b"COLORRANGE=") {
                    i += 11;
                    if h[i..].starts_with(b"FULL") {
                        color_range = color::RANGE_JPEG;
                    } else if h[i..].starts_with(b"LIMITED") {
                        color_range = color::RANGE_MPEG;
                    }
                }
                while i < end && h[i] != b' ' {
                    i += 1;
                }
            }
            _ => {} // unknown tags are skipped by the outer for-loop
        }
    }

    if width == -1 || height == -1 {
        return Err(AVERROR_INVALIDDATA);
    }

    if pix_fmt == AV_PIX_FMT_NONE {
        pix_fmt = if alt_pix_fmt == AV_PIX_FMT_NONE {
            AV_PIX_FMT_YUV420P
        } else {
            alt_pix_fmt
        };
    }

    if raten <= 0 || rated <= 0 {
        // Frame rate unknown.
        raten = 25;
        rated = 1;
    }

    if aspectn == 0 && aspectd == 0 {
        // Pixel aspect unknown.
        aspectd = 1;
    }

    let (raten, rated, _) = av_reduce(i64::from(raten), i64::from(rated), (1i64 << 31) - 1);

    Ok(Yuv4mpegHeader {
        width,
        height,
        pix_fmt,
        time_base: AVRational::new(rated, raten),
        sample_aspect_ratio: AVRational::new(aspectn, aspectd),
        chroma_location: chroma_sample_location,
        color_range,
        field_order,
    })
}

/// `yuv4_probe`: `AVPROBE_SCORE_MAX` when the buffer starts with
/// `Y4M_MAGIC`, else 0. (No separate old-`YUV4MPEG` demuxer exists in 9.1.)
#[must_use]
pub fn yuv4mpeg_probe(data: &[u8]) -> i32 {
    if data.len() >= Y4M_MAGIC.len() && &data[..Y4M_MAGIC.len()] == Y4M_MAGIC {
        AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// Read one byte, `avio_r8`-style: EOF yields 0 and reports it.
fn read_byte(io: &mut dyn AvioRead) -> Result<(u8, bool), i32> {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(0) => Ok((0, true)),
        Ok(_) => Ok((b[0], false)),
        Err(e) => Err(e),
    }
}

/// YUV4MPEG2 demuxer state (`YUV4MPEGContext` analogue).
#[derive(Debug, Default)]
pub struct Yuv4mpegDemuxer {
    packet_size: i64,
    data_offset: i64,
}

impl Yuv4mpegDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `s->packet_size` = raw frame size + `Y4M_FRAME_MAGIC_LEN`.
    #[must_use]
    pub fn packet_size(&self) -> i64 {
        self.packet_size
    }

    /// `fformatcontext(s)->data_offset`, the position after the stream header.
    #[must_use]
    pub fn data_offset(&self) -> i64 {
        self.data_offset
    }
}

impl InputFormat for Yuv4mpegDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        yuv4mpeg_probe(data)
    }

    fn name(&self) -> &'static str {
        "yuv4mpegpipe"
    }

    fn long_name(&self) -> &'static str {
        "YUV4MPEG pipe"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // Read the header line: max MAX_YUV4_HEADER bytes, newline excluded
        // from the parsed content (the C buffer stores it, then the parser
        // stops at header_end).
        let mut content: Vec<u8> = Vec::with_capacity(MAX_YUV4_HEADER);
        loop {
            let (b, _eof) = read_byte(io)?;
            if b == b'\n' {
                break;
            }
            content.push(b);
            if content.len() == MAX_YUV4_HEADER {
                return Err(-22); // EINVAL: "Header too large."
            }
        }

        let hdr = parse_header(&content)?;

        let st = ctx.new_stream();
        st.codecpar.width = hdr.width;
        st.codecpar.height = hdr.height;
        // avpriv_set_pts_info(st, 64, rated, raten) -> time_base = rated/raten.
        st.time_base = hdr.time_base;
        st.avg_frame_rate = hdr.time_base.inv_q();
        st.codecpar.format = hdr.pix_fmt;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
        st.sample_aspect_ratio = hdr.sample_aspect_ratio;
        st.codecpar.chroma_location = hdr.chroma_location;
        st.codecpar.color_range = hdr.color_range;
        st.codecpar.field_order = hdr.field_order;

        let frame_size = match av_image_get_buffer_size(hdr.pix_fmt, hdr.width, hdr.height, 1) {
            // C returns int: truncate the port's i64 exactly like the ABI does.
            Ok(v) => i64::from(v as i32),
            Err(e) => i64::from(e.code()),
        };
        self.packet_size = frame_size + Y4M_FRAME_MAGIC_LEN;
        // `if ((int) s->packet_size < 0) return s->packet_size;`
        if (self.packet_size as i32) < 0 {
            return Err(self.packet_size as i32);
        }

        let data_offset = io.avio_tell();
        self.data_offset = data_offset;
        let file_size = io.avio_size();

        // (avio_size - data_offset) / packet_size, in frames. packet_size can
        // only be 0 for absurd dimensions where C would divide by zero; keep
        // the division defined there (documented defensive divergence).
        st.duration = if self.packet_size != 0 {
            (file_size - data_offset) / self.packet_size
        } else {
            0
        };

        ctx.format_name = "yuv4mpegpipe".to_string();
        ctx.format_long_name = "YUV4MPEG pipe".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let off = io.avio_tell();

        let mut header = [0u8; MAX_FRAME_HEADER + 1];
        let mut eof = false;
        let mut i = 0usize;
        while i < MAX_FRAME_HEADER {
            let (b, e) = read_byte(io)?;
            eof |= e;
            header[i] = b;
            if b == b'\n' {
                header[i + 1] = 0;
                break;
            }
            i += 1;
        }
        // Upstream checks pb->error first; a read error is propagated here.
        if eof {
            return Err(AVERROR_EOF);
        }
        if i == MAX_FRAME_HEADER {
            return Err(AVERROR_INVALIDDATA);
        }
        if &header[..5] != Y4M_FRAME_MAGIC {
            return Err(AVERROR_INVALIDDATA);
        }
        let header_len = i + 1; // includes the newline

        // `av_get_packet(pb, pkt, s->packet_size - Y4M_FRAME_MAGIC_LEN)`
        let payload_size = self.packet_size - Y4M_FRAME_MAGIC_LEN;
        if payload_size < 0 {
            return Err(-22); // C would pass a negative size to av_get_packet
        }
        if payload_size > i64::from(i32::MAX) {
            return Err(AVERROR_INVALIDDATA); // int truncation territory
        }
        let payload_size = payload_size as usize;
        let mut buf = vec![0u8; payload_size];
        let mut got = 0usize;
        let mut read_eof = false;
        while got < payload_size {
            match io.avio_read(&mut buf[got..]) {
                Ok(0) => {
                    read_eof = true;
                    break;
                }
                Ok(n) => got += n,
                Err(e) => {
                    if got == 0 {
                        return Err(e);
                    }
                    break; // partial data + error: upstream reports INVALIDDATA
                }
            }
        }
        if got != payload_size {
            return Err(if read_eof {
                AVERROR_EOF
            } else {
                AVERROR_INVALIDDATA
            });
        }
        buf.truncate(got);

        let mut pkt = AVPacket::new(&buf);
        pkt.stream_index = 0;
        pkt.pts = (off - self.data_offset) / self.packet_size;
        pkt.dts = pkt.pts;
        pkt.duration = 1;
        pkt.pos = off + header_len as i64;
        pkt.flags = rustmpeg_util::pkt_flag::KEY;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |s| s.time_base);
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // yuv4_read_seek: AVSEEK_FLAG_BACKWARD (not representable here) would
        // clamp to pts-1; AVSEEK_FLAG_BYTE is ignored upstream.
        if ts < 0 {
            return Err(-1);
        }
        let pos = ts.wrapping_mul(self.packet_size);
        io.avio_seek(pos.wrapping_add(self.data_offset), 0)
            .map(|_| ())
            .map_err(|_| -1)
    }
}

/// `AV_FIELD_*` -> y4m interlace char (`yuv4_write_header` switch).
#[must_use]
fn yuv4mpeg_interlace(field_order: i32) -> char {
    match field_order {
        field_order::TB | field_order::TT => 't',
        field_order::BT | field_order::BB => 'b',
        _ => 'p',
    }
}

/// `yuv4_write_header`'s `colorspace` switch, exact strings (leading space).
#[must_use]
fn yuv4mpeg_colorspace(format: i32, chroma_location: i32) -> &'static str {
    match format {
        AV_PIX_FMT_GRAY8 => " Cmono",
        pix::GRAY9 => " Cmono9",
        pix::GRAY10 => " Cmono10",
        pix::GRAY12 => " Cmono12",
        pix::GRAY16 => " Cmono16",
        AV_PIX_FMT_YUV411P => " C411 XYSCSS=411",
        AV_PIX_FMT_YUVJ420P => " C420jpeg XYSCSS=420JPEG",
        pix::YUVJ422P => " C422 XYSCSS=422",
        rustmpeg_util::pixfmt::AV_PIX_FMT_YUVJ444P => " C444 XYSCSS=444",
        AV_PIX_FMT_YUV420P => match chroma_location {
            color::CHROMA_LOC_TOPLEFT => " C420paldv XYSCSS=420PALDV",
            color::CHROMA_LOC_LEFT => " C420mpeg2 XYSCSS=420MPEG2",
            _ => " C420jpeg XYSCSS=420JPEG",
        },
        AV_PIX_FMT_YUV422P => " C422 XYSCSS=422",
        AV_PIX_FMT_YUV444P => " C444 XYSCSS=444",
        AV_PIX_FMT_YUVA444P => " C444alpha XYSCSS=444",
        pix::YUV420P9 => " C420p9 XYSCSS=420P9",
        pix::YUV422P9 => " C422p9 XYSCSS=422P9",
        pix::YUV444P9 => " C444p9 XYSCSS=444P9",
        pix::YUV420P10 => " C420p10 XYSCSS=420P10",
        pix::YUV422P10 => " C422p10 XYSCSS=422P10",
        pix::YUV444P10 => " C444p10 XYSCSS=444P10",
        pix::YUV420P12 => " C420p12 XYSCSS=420P12",
        pix::YUV422P12 => " C422p12 XYSCSS=422P12",
        pix::YUV444P12 => " C444p12 XYSCSS=444P12",
        pix::YUV420P14 => " C420p14 XYSCSS=420P14",
        pix::YUV422P14 => " C422p14 XYSCSS=422P14",
        pix::YUV444P14 => " C444p14 XYSCSS=444P14",
        pix::YUV420P16 => " C420p16 XYSCSS=420P16",
        pix::YUV422P16 => " C422p16 XYSCSS=422P16",
        pix::YUV444P16 => " C444p16 XYSCSS=444P16",
        _ => "",
    }
}

/// Full `yuv4_write_header` line for a stream.
#[must_use]
fn header_string(st: &rustmpeg_format_core::context::AVStream) -> Vec<u8> {
    let width = st.codecpar.width;
    let height = st.codecpar.height;
    // Upstream deliberately uses time_base here (it carries a TODO to switch
    // to avg_frame_rate); ported as-is.
    let (raten, rated, _) = av_reduce(
        i64::from(st.time_base.den),
        i64::from(st.time_base.num),
        (1i64 << 31) - 1,
    );
    let aspectn = st.sample_aspect_ratio.num;
    let mut aspectd = st.sample_aspect_ratio.den;
    if aspectn == 0 && aspectd == 1 {
        aspectd = 0; // 0:0 means unknown
    }
    let inter = yuv4mpeg_interlace(st.codecpar.field_order);
    let colorspace = yuv4mpeg_colorspace(st.codecpar.format, st.codecpar.chroma_location);
    let colorrange = match st.codecpar.color_range {
        color::RANGE_MPEG => " XCOLORRANGE=LIMITED",
        color::RANGE_JPEG => " XCOLORRANGE=FULL",
        _ => "",
    };
    format!(
        "YUV4MPEG2 W{} H{} F{}:{} I{} A{}:{}{}{}\n",
        width, height, raten, rated, inter, aspectn, aspectd, colorspace, colorrange
    )
    .into_bytes()
}

/// `yuv4_init` checks (folded into `write_header` in this port).
fn yuv4_init(codec_id: i32, format: i32, strict: bool) -> Result<(), i32> {
    if codec_id != AV_CODEC_ID_WRAPPED_AVFRAME && codec_id != AV_CODEC_ID_RAWVIDEO {
        return Err(AVERROR_INVALIDDATA);
    }
    match format {
        AV_PIX_FMT_YUV411P
        | AV_PIX_FMT_GRAY8
        | AV_PIX_FMT_YUV420P
        | AV_PIX_FMT_YUV422P
        | AV_PIX_FMT_YUV444P
        | AV_PIX_FMT_YUVJ420P
        | pix::YUVJ422P
        | rustmpeg_util::pixfmt::AV_PIX_FMT_YUVJ444P => Ok(()),
        pix::GRAY9
        | pix::GRAY10
        | pix::GRAY12
        | pix::GRAY16
        | pix::YUV420P9
        | pix::YUV422P9
        | pix::YUV444P9
        | pix::YUV420P10
        | pix::YUV422P10
        | pix::YUV444P10
        | pix::YUV420P12
        | pix::YUV422P12
        | pix::YUV444P12
        | pix::YUV420P14
        | pix::YUV422P14
        | pix::YUV444P14
        | pix::YUV420P16
        | pix::YUV422P16
        | pix::YUV444P16
        | AV_PIX_FMT_YUVA444P => {
            if strict {
                Ok(())
            } else {
                Err(-22) // EINVAL: not an official yuv4mpegpipe pixel format
            }
        }
        _ => Err(AVERROR_INVALIDDATA),
    }
}

/// YUV4MPEG muxer (`ff_yuv4mpegpipe_muxer`).
#[derive(Debug, Default)]
pub struct Yuv4mpegMuxer {
    /// Port stand-in for `s->strict_std_compliance < FF_COMPLIANCE_NORMAL`:
    /// `true` allows the non-standard pixel formats (upstream `-strict -1`).
    pub strict: bool,
}

impl Yuv4mpegMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_strict(strict: bool) -> Self {
        Self { strict }
    }

    /// Port of the non-`RAWVIDEO` branch of `yuv4_write_packet`: upstream
    /// casts `pkt->data` to `AVFrame`; here the frame is passed directly.
    /// Planes are written top-down as `plane_width` bytes per row using
    /// `frame->linesize[k]` (negative strides walk backwards from
    /// `data[k]`, bounds-checked against the plane pool).
    ///
    /// # Errors
    /// `EINVAL` for a missing stream or frame/stream dimension mismatch;
    /// `AVERROR_INVALIDDATA` if a plane row falls outside the frame buffer.
    pub fn write_frame(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        frame: &AVFrame,
    ) -> Result<(), i32> {
        io.avio_write(Y4M_FRAME_MAGIC)?;
        io.avio_write(b"\n")?;
        let st = ctx.streams.first().ok_or(-22)?;
        let width = st.codecpar.width;
        let height = st.codecpar.height;
        if frame.width != width || frame.height != height {
            return Err(-22); // EINVAL
        }
        let desc = av_pix_fmt_desc_get(st.codecpar.format).ok_or(-22)?;
        for k in 0..desc.nb_components.max(0) as usize {
            let mut plane_height = height;
            let mut plane_width = width;
            if desc.nb_components >= 3 && (k == 1 || k == 2) {
                // chroma
                plane_width = ceil_rshift(i64::from(plane_width), desc.log2_chroma_w) as i32;
                plane_height = ceil_rshift(i64::from(plane_height), desc.log2_chroma_h) as i32;
            }
            plane_width = plane_width.wrapping_mul(desc.comp[k].step);
            if plane_width <= 0 || plane_height <= 0 {
                continue;
            }
            let linesize = i64::from(frame.linesize[k]);
            let pool: &[u8] = frame.buf[k].as_ref().map_or(&[], |b| b.as_slice());
            let base = frame.data_offset[k] as i64;
            let row_len = plane_width as usize;
            for row in 0..i64::from(plane_height) {
                let start = row
                    .checked_mul(linesize)
                    .and_then(|d| base.checked_add(d))
                    .ok_or(AVERROR_INVALIDDATA)?;
                if start < 0 || (start as u64).saturating_add(row_len as u64) > pool.len() as u64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                io.avio_write(&pool[start as usize..start as usize + row_len])?;
            }
        }
        Ok(())
    }
}

impl OutputFormat for Yuv4mpegMuxer {
    fn name(&self) -> &'static str {
        "yuv4mpegpipe"
    }

    fn long_name(&self) -> &'static str {
        "YUV4MPEG pipe"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let st = ctx.streams.first().ok_or(-22)?;
        yuv4_init(st.codecpar.codec_id, st.codecpar.format, self.strict)?;
        let header = header_string(st);
        io.avio_write(&header)?;
        ctx.format_name = "yuv4mpegpipe".to_string();
        ctx.format_long_name = "YUV4MPEG pipe".to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let st = ctx
            .streams
            .get(usize::try_from(pkt.stream_index).unwrap_or(usize::MAX))
            .ok_or(-22)?;
        io.avio_write(Y4M_FRAME_MAGIC)?;
        io.avio_write(b"\n")?;
        if st.codecpar.codec_id == AV_CODEC_ID_RAWVIDEO {
            io.avio_write(pkt.data())?;
            return Ok(());
        }
        // AV_CODEC_ID_WRAPPED_AVFRAME: upstream reads an AVFrame out of
        // pkt->data; an AVPacket in this port carries bytes only.
        Err(AVERROR_PATCHWELCOME)
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        io.avio_flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AVBuffer;
    use rustmpeg_util::pixfmt::{
        AV_PIX_FMT_GRAY8, AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV411P, AV_PIX_FMT_YUV420P,
        AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUVA444P, AV_PIX_FMT_YUVJ420P,
    };

    fn hdr(s: &str) -> Yuv4mpegHeader {
        parse_header(s.as_bytes()).unwrap()
    }

    fn stream_ctx(time_base: AVRational, format: i32) -> AVFormatContext {
        let mut ctx = AVFormatContext::new("t.y4m");
        let st = ctx.new_stream();
        st.time_base = time_base;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
        st.codecpar.format = format;
        st.codecpar.width = 64;
        st.codecpar.height = 48;
        ctx
    }

    #[test]
    fn probe_magic() {
        assert_eq!(yuv4mpeg_probe(b"YUV4MPEG2 W2 H2\n"), AVPROBE_SCORE_MAX);
        assert_eq!(yuv4mpeg_probe(b"YUV4MPEG2"), AVPROBE_SCORE_MAX);
        // The old pre-2003 magic is not accepted by 9.1 (no separate entry).
        assert_eq!(yuv4mpeg_probe(b"YUV4MPEG "), 0);
        assert_eq!(yuv4mpeg_probe(b"YUV4MPEG"), 0);
        assert_eq!(yuv4mpeg_probe(b""), 0);
    }

    #[test]
    fn header_basic_and_defaults() {
        let h = hdr("YUV4MPEG2 W64 H48 F25:1 Ip A1:1 C420jpeg XYSCSS=420JPEG");
        assert_eq!((h.width, h.height, h.pix_fmt), (64, 48, AV_PIX_FMT_YUV420P));
        assert_eq!(h.time_base, AVRational::new(1, 25));
        assert_eq!(h.sample_aspect_ratio, AVRational::new(1, 1));
        assert_eq!(h.chroma_location, color::CHROMA_LOC_CENTER);
        assert_eq!(h.field_order, field_order::PROGRESSIVE);
        assert_eq!(h.color_range, color::RANGE_UNSPECIFIED);

        // Defaults: no C -> yuv420p, no F -> 25/1, no A -> 0/1.
        let h = hdr("YUV4MPEG2 W2 H2");
        assert_eq!((h.width, h.height, h.pix_fmt), (2, 2, AV_PIX_FMT_YUV420P));
        assert_eq!(h.time_base, AVRational::new(1, 25));
        assert_eq!(h.sample_aspect_ratio, AVRational::new(0, 1));

        // A0:0 -> aspectd forced to 1.
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 A0:0").sample_aspect_ratio,
            AVRational::new(0, 1)
        );
        // A2 (no colon): aspectd stays 0.
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 A2").sample_aspect_ratio,
            AVRational::new(2, 0)
        );
    }

    #[test]
    fn header_frame_rates() {
        assert_eq!(hdr("YUV4MPEG2 W2 H2 F25").time_base, AVRational::new(1, 25));
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 F0:0").time_base,
            AVRational::new(1, 25)
        );
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 F-25:1").time_base,
            AVRational::new(1, 25)
        );
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 F50:abc").time_base,
            AVRational::new(1, 25)
        );
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 F30000:1001").time_base,
            AVRational::new(1001, 30000)
        );
        // av_reduce: 50/2 -> 25/1 -> time_base 1/25
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 F50:2").time_base,
            AVRational::new(1, 25)
        );
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 F:25").time_base,
            AVRational::new(1, 25)
        );
    }

    #[test]
    fn header_chroma_table() {
        // Prefix-match order traps.
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 C444alpha").pix_fmt,
            AV_PIX_FMT_YUVA444P
        );
        assert_eq!(hdr("YUV4MPEG2 W2 H2 C444").pix_fmt, AV_PIX_FMT_YUV444P);
        assert_eq!(hdr("YUV4MPEG2 W2 H2 C420p16").pix_fmt, pix::YUV420P16);
        assert_eq!(hdr("YUV4MPEG2 W2 H2 C420p10").pix_fmt, pix::YUV420P10);
        assert_eq!(hdr("YUV4MPEG2 W2 H2 C420xyz").pix_fmt, AV_PIX_FMT_YUV420P);
        assert_eq!(hdr("YUV4MPEG2 W2 H2 Cmono16").pix_fmt, pix::GRAY16);
        assert_eq!(hdr("YUV4MPEG2 W2 H2 Cmono").pix_fmt, AV_PIX_FMT_GRAY8);
        assert_eq!(hdr("YUV4MPEG2 W2 H2 C411").pix_fmt, AV_PIX_FMT_YUV411P);
        assert_eq!(hdr("YUV4MPEG2 W2 H2 C422").pix_fmt, AV_PIX_FMT_YUV422P);
        assert_eq!(
            parse_header(b"YUV4MPEG2 W2 H2 C999").unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn header_chroma_locations() {
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 C420jpeg").chroma_location,
            color::CHROMA_LOC_CENTER
        );
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 C420mpeg2").chroma_location,
            color::CHROMA_LOC_LEFT
        );
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 C420paldv").chroma_location,
            color::CHROMA_LOC_TOPLEFT
        );
        // A later C tag overrides pix_fmt, but UNSPECIFIED chroma loc keeps
        // the earlier location (only non-UNSPECIFIED entries assign).
        let h = hdr("YUV4MPEG2 W2 H2 C420jpeg C444");
        assert_eq!(
            (h.pix_fmt, h.chroma_location),
            (AV_PIX_FMT_YUV444P, color::CHROMA_LOC_CENTER)
        );
    }

    #[test]
    fn header_vendor_extensions() {
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 XYSCSS=444").pix_fmt,
            AV_PIX_FMT_YUV444P
        );
        // C wins over XYSCSS.
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 C422 XYSCSS=444").pix_fmt,
            AV_PIX_FMT_YUV422P
        );
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 XYSCSS=bogus").pix_fmt,
            AV_PIX_FMT_YUV420P
        );
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 XCOLORRANGE=FULL").color_range,
            color::RANGE_JPEG
        );
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 XCOLORRANGE=LIMITED").color_range,
            color::RANGE_MPEG
        );
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 XCOLORRANGE=WEIRD").color_range,
            color::RANGE_UNSPECIFIED
        );
        // Unknown tags (X vendor included) are skipped.
        let h = hdr("YUV4MPEG2 Qfoo=bar W3 H4 Xfoo=bar A1:2");
        assert_eq!(
            (h.width, h.height, h.sample_aspect_ratio),
            (3, 4, AVRational::new(1, 2))
        );
    }

    #[test]
    fn header_interlace() {
        assert_eq!(
            hdr("YUV4MPEG2 W2 H2 Ip").field_order,
            field_order::PROGRESSIVE
        );
        assert_eq!(hdr("YUV4MPEG2 W2 H2 It").field_order, field_order::TT);
        assert_eq!(hdr("YUV4MPEG2 W2 H2 Ib").field_order, field_order::BB);
        assert_eq!(hdr("YUV4MPEG2 W2 H2 I?").field_order, field_order::UNKNOWN);
        assert_eq!(
            parse_header(b"YUV4MPEG2 W2 H2 Im").unwrap_err(),
            AVERROR_ENOTSUP
        );
        assert_eq!(parse_header(b"YUV4MPEG2 W2 H2 Ix").unwrap_err(), -22);
        assert_eq!(parse_header(b"YUV4MPEG2 W2 H2 I").unwrap_err(), -22);
    }

    #[test]
    fn header_errors_and_strtol_traps() {
        assert_eq!(parse_header(b"YUV4MPEG3 W2 H2").unwrap_err(), -22);
        assert_eq!(
            parse_header(b"YUV4MPEG2 W2").unwrap_err(),
            AVERROR_INVALIDDATA
        );
        assert_eq!(
            parse_header(b"YUV4MPEG2 H2").unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // strtol without digits yields 0 (not -1): accepted!
        assert_eq!(hdr("YUV4MPEG2 Wfoo H2").width, 0);
        // ... but an explicit -1 is indistinguishable from "missing".
        assert_eq!(
            parse_header(b"YUV4MPEG2 W-1 H2").unwrap_err(),
            AVERROR_INVALIDDATA
        );
        assert_eq!(hdr("YUV4MPEG2 W-5 H2").width, -5);
        // Missing space after magic: parsing starts at index 10, so the 'W'
        // at index 9 is skipped and width stays -1 -> INVALIDDATA.
        assert_eq!(
            parse_header(b"YUV4MPEG2W2 H2").unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    fn make_y4m(header: &str, frames: &[&[u8]]) -> Vec<u8> {
        let mut v = header.as_bytes().to_vec();
        v.push(b'\n');
        for f in frames {
            v.extend_from_slice(b"FRAME\n");
            v.extend_from_slice(f);
        }
        v
    }

    #[test]
    fn demux_packets_and_eof() {
        let data = make_y4m(
            "YUV4MPEG2 W2 H2 F10:1 Ip C420",
            &[&[1, 2, 3, 4, 5, 6], &[7, 8, 9, 10, 11, 12]],
        );
        let mut d = Yuv4mpegDemuxer::new();
        let mut ctx = AVFormatContext::new("t.y4m");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].duration, 2);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 10));
        assert_eq!(ctx.streams[0].avg_frame_rate, AVRational::new(10, 1));
        assert_eq!(d.packet_size(), 12);
        let p0 = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(
            (p0.pts, p0.dts, p0.duration, p0.size(), p0.flags),
            (0, 0, 1, 6, 1)
        );
        let p1 = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(
            (p1.pts, p1.duration, p1.data()),
            (1, 1, &[7u8, 8, 9, 10, 11, 12][..])
        );
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn demux_truncated_and_bad_frame() {
        let full = make_y4m(
            "YUV4MPEG2 W2 H2 C420",
            &[&[1, 2, 3, 4, 5, 6], &[7, 8, 9, 10, 11, 12]],
        );
        let hdr_len = full.iter().position(|&b| b == b'\n').unwrap() + 1;

        // Truncated payload: partial frame is dropped, EOF reported.
        let trunc = &full[..hdr_len + 12 + 3];
        let mut d = Yuv4mpegDemuxer::new();
        let mut ctx = AVFormatContext::new("t.y4m");
        let mut io = MemoryIo::from_slice(trunc);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert!(d.read_packet(&mut ctx, &mut io).is_ok());
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);

        // Truncated frame header line: EOF (checked before the 80-byte limit).
        let trunc = &full[..hdr_len + 12 + 3];
        let mut d = Yuv4mpegDemuxer::new();
        let mut ctx = AVFormatContext::new("t.y4m");
        let mut io = MemoryIo::from_slice(trunc);
        d.read_header(&mut ctx, &mut io).unwrap();
        let _ = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);

        // Bad frame magic -> INVALIDDATA.
        let mut bad = full.clone();
        bad[hdr_len + 4] = b'X';
        let mut d = Yuv4mpegDemuxer::new();
        let mut ctx = AVFormatContext::new("t.y4m");
        let mut io = MemoryIo::from_slice(&bad);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn demux_header_line_limits() {
        let mut base = b"YUV4MPEG2 W2 H2 ".to_vec();
        // 127 content bytes + newline: accepted.
        while base.len() < 127 {
            base.push(b'Q');
        }
        base.push(b'\n');
        let mut d = Yuv4mpegDemuxer::new();
        let mut ctx = AVFormatContext::new("t.y4m");
        let mut io = MemoryIo::from_slice(&base);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].codecpar.width, 2);

        // 128 content bytes + newline: EINVAL ("Header too large").
        let mut base = b"YUV4MPEG2 W2 H2 ".to_vec();
        while base.len() < 128 {
            base.push(b'Q');
        }
        base.push(b'\n');
        let mut d = Yuv4mpegDemuxer::new();
        let mut ctx = AVFormatContext::new("t.y4m");
        let mut io = MemoryIo::from_slice(&base);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), -22);
    }

    #[test]
    fn demux_frame_header_line_limits() {
        let header = b"YUV4MPEG2 W2 H2 C420\n";
        // 79 content bytes + newline: accepted.
        let mut ok = header.to_vec();
        ok.extend_from_slice(b"FRAME");
        ok.extend(std::iter::repeat_n(b'A', 74));
        ok.push(b'\n');
        ok.extend_from_slice(&[1u8; 6]);
        let mut d = Yuv4mpegDemuxer::new();
        let mut ctx = AVFormatContext::new("t.y4m");
        let mut io = MemoryIo::from_slice(&ok);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().size(), 6);

        // 80 content bytes + newline: INVALIDDATA.
        let mut too_long = header.to_vec();
        too_long.extend_from_slice(b"FRAME");
        too_long.extend(std::iter::repeat_n(b'A', 75));
        too_long.push(b'\n');
        let mut d = Yuv4mpegDemuxer::new();
        let mut ctx = AVFormatContext::new("t.y4m");
        let mut io = MemoryIo::from_slice(&too_long);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        // "FRAME" at EOF without newline: EOF.
        let mut eof = header.to_vec();
        eof.extend_from_slice(b"FRAME");
        let mut d = Yuv4mpegDemuxer::new();
        let mut ctx = AVFormatContext::new("t.y4m");
        let mut io = MemoryIo::from_slice(&eof);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn mux_header_strings() {
        let mut ctx = stream_ctx(AVRational::new(1, 25), AV_PIX_FMT_YUV420P);
        {
            let st = &mut ctx.streams[0];
            st.sample_aspect_ratio = AVRational::new(1, 1);
            st.codecpar.chroma_location = color::CHROMA_LOC_LEFT;
            st.codecpar.field_order = field_order::TT;
            st.codecpar.color_range = color::RANGE_JPEG;
        }
        assert_eq!(
            String::from_utf8(header_string(&ctx.streams[0])).unwrap(),
            "YUV4MPEG2 W64 H48 F25:1 It A1:1 C420mpeg2 XYSCSS=420MPEG2 XCOLORRANGE=FULL\n"
        );

        // SAR 0:1 is written as A0:0 ("unknown").
        ctx.streams[0].sample_aspect_ratio = AVRational::new(0, 1);
        assert_eq!(
            String::from_utf8(header_string(&ctx.streams[0])).unwrap(),
            "YUV4MPEG2 W64 H48 F25:1 It A0:0 C420mpeg2 XYSCSS=420MPEG2 XCOLORRANGE=FULL\n"
        );

        // NTSC time base: av_reduce(30000, 1001).
        let mut ctx = stream_ctx(AVRational::new(1001, 30000), AV_PIX_FMT_YUV444P);
        ctx.streams[0].sample_aspect_ratio = AVRational::new(2, 1);
        assert_eq!(
            String::from_utf8(header_string(&ctx.streams[0])).unwrap(),
            "YUV4MPEG2 W64 H48 F30000:1001 Ip A2:1 C444 XYSCSS=444\n"
        );
    }

    #[test]
    fn mux_colorspace_table() {
        let cases: &[(i32, &str)] = &[
            (AV_PIX_FMT_GRAY8, " Cmono"),
            (pix::GRAY9, " Cmono9"),
            (pix::GRAY10, " Cmono10"),
            (pix::GRAY12, " Cmono12"),
            (pix::GRAY16, " Cmono16"),
            (AV_PIX_FMT_YUV411P, " C411 XYSCSS=411"),
            (AV_PIX_FMT_YUVJ420P, " C420jpeg XYSCSS=420JPEG"),
            (pix::YUVJ422P, " C422 XYSCSS=422"),
            (
                rustmpeg_util::pixfmt::AV_PIX_FMT_YUVJ444P,
                " C444 XYSCSS=444",
            ),
            (AV_PIX_FMT_YUV422P, " C422 XYSCSS=422"),
            (AV_PIX_FMT_YUV444P, " C444 XYSCSS=444"),
            (AV_PIX_FMT_YUVA444P, " C444alpha XYSCSS=444"),
            (pix::YUV420P9, " C420p9 XYSCSS=420P9"),
            (pix::YUV422P9, " C422p9 XYSCSS=422P9"),
            (pix::YUV444P9, " C444p9 XYSCSS=444P9"),
            (pix::YUV420P10, " C420p10 XYSCSS=420P10"),
            (pix::YUV422P10, " C422p10 XYSCSS=422P10"),
            (pix::YUV444P10, " C444p10 XYSCSS=444P10"),
            (pix::YUV420P12, " C420p12 XYSCSS=420P12"),
            (pix::YUV422P12, " C422p12 XYSCSS=422P12"),
            (pix::YUV444P12, " C444p12 XYSCSS=444P12"),
            (pix::YUV420P14, " C420p14 XYSCSS=420P14"),
            (pix::YUV422P14, " C422p14 XYSCSS=422P14"),
            (pix::YUV444P14, " C444p14 XYSCSS=444P14"),
            (pix::YUV420P16, " C420p16 XYSCSS=420P16"),
            (pix::YUV422P16, " C422p16 XYSCSS=422P16"),
            (pix::YUV444P16, " C444p16 XYSCSS=444P16"),
            (AV_PIX_FMT_RGB24, ""),
        ];
        for &(fmt, exp) in cases {
            assert_eq!(
                yuv4mpeg_colorspace(fmt, color::CHROMA_LOC_UNSPECIFIED),
                exp,
                "fmt {fmt}"
            );
        }
        assert_eq!(
            yuv4mpeg_colorspace(AV_PIX_FMT_YUV420P, color::CHROMA_LOC_CENTER),
            " C420jpeg XYSCSS=420JPEG"
        );
        assert_eq!(
            yuv4mpeg_colorspace(AV_PIX_FMT_YUV420P, color::CHROMA_LOC_LEFT),
            " C420mpeg2 XYSCSS=420MPEG2"
        );
        assert_eq!(
            yuv4mpeg_colorspace(AV_PIX_FMT_YUV420P, color::CHROMA_LOC_TOPLEFT),
            " C420paldv XYSCSS=420PALDV"
        );
    }

    #[test]
    fn mux_interlace_table() {
        assert_eq!(yuv4mpeg_interlace(field_order::TT), 't');
        assert_eq!(yuv4mpeg_interlace(field_order::TB), 't');
        assert_eq!(yuv4mpeg_interlace(field_order::BB), 'b');
        assert_eq!(yuv4mpeg_interlace(field_order::BT), 'b');
        assert_eq!(yuv4mpeg_interlace(field_order::PROGRESSIVE), 'p');
        assert_eq!(yuv4mpeg_interlace(field_order::UNKNOWN), 'p');
    }

    #[test]
    fn mux_init_checks() {
        assert_eq!(
            yuv4_init(AV_CODEC_ID_RAWVIDEO, AV_PIX_FMT_YUV420P, false),
            Ok(())
        );
        assert_eq!(
            yuv4_init(AV_CODEC_ID_WRAPPED_AVFRAME, AV_PIX_FMT_YUV420P, false),
            Ok(())
        );
        assert_eq!(
            yuv4_init(
                rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264,
                AV_PIX_FMT_YUV420P,
                false
            ),
            Err(AVERROR_INVALIDDATA)
        );
        assert_eq!(
            yuv4_init(AV_CODEC_ID_RAWVIDEO, AV_PIX_FMT_RGB24, false),
            Err(AVERROR_INVALIDDATA)
        );
        assert_eq!(
            yuv4_init(AV_CODEC_ID_RAWVIDEO, pix::YUV420P10, false),
            Err(-22)
        );
        assert_eq!(
            yuv4_init(AV_CODEC_ID_RAWVIDEO, pix::YUV420P10, true),
            Ok(())
        );
        assert_eq!(
            yuv4_init(AV_CODEC_ID_RAWVIDEO, AV_PIX_FMT_YUVA444P, false),
            Err(-22)
        );
    }

    #[test]
    fn mux_write_packets_and_trailer() {
        let mut ctx = stream_ctx(AVRational::new(1, 25), AV_PIX_FMT_YUV420P);
        ctx.streams[0].sample_aspect_ratio = AVRational::new(1, 1);
        let mut mux = Yuv4mpegMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        let pkt = AVPacket::new(&[9u8; 6]);
        mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
        mux.write_trailer(&mut ctx, &mut out).unwrap();
        let bytes = out.into_bytes();
        assert_eq!(&bytes[..40], b"YUV4MPEG2 W64 H48 F25:1 Ip A1:1 C420jpeg");
        assert_eq!(
            &bytes[bytes.len() - 12..],
            b"FRAME\n\x09\x09\x09\x09\x09\x09"
        );
    }

    #[test]
    fn mux_wrapped_frame_packet_not_representable() {
        let mut ctx = stream_ctx(AVRational::new(1, 25), AV_PIX_FMT_YUV420P);
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_WRAPPED_AVFRAME;
        let mut mux = Yuv4mpegMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        let pkt = AVPacket::new(&[0u8; 6]);
        assert_eq!(
            mux.write_packet(&mut ctx, &mut out, &pkt).unwrap_err(),
            AVERROR_PATCHWELCOME
        );
        // The frame header was already written, like upstream's write order.
        assert!(out.into_bytes().ends_with(b"FRAME\n"));
    }

    #[test]
    fn mux_write_frame_planes() {
        let mut ctx = stream_ctx(AVRational::new(1, 25), AV_PIX_FMT_YUV420P);
        {
            let st = &mut ctx.streams[0];
            st.codecpar.width = 4;
            st.codecpar.height = 2;
        }
        let mut f = AVFrame::new();
        f.width = 4;
        f.height = 2;
        f.format = AV_PIX_FMT_YUV420P;
        f.buf[0] = Some(AVBuffer::from_bytes(&[0, 1, 2, 3, 4, 5, 6, 7]));
        f.linesize[0] = 4;
        f.buf[1] = Some(AVBuffer::from_bytes(&[10, 11]));
        f.linesize[1] = 2;
        f.buf[2] = Some(AVBuffer::from_bytes(&[20, 21]));
        f.linesize[2] = 2;
        let mut mux = Yuv4mpegMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_frame(&mut ctx, &mut out, &f).unwrap();
        let bytes = out.into_bytes();
        assert_eq!(&bytes[..6], b"FRAME\n");
        assert_eq!(&bytes[6..], &[0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 20, 21]);

        // Negative linesize walks rows backwards from data[0] (bottom-up).
        let mut g = AVFrame::new();
        g.width = 4;
        g.height = 2;
        g.format = AV_PIX_FMT_YUV420P;
        g.buf[0] = Some(AVBuffer::from_bytes(&[0, 1, 2, 3, 4, 5, 6, 7]));
        g.data_offset[0] = 4; // data[0] points at the second row
        g.linesize[0] = -4;
        g.buf[1] = Some(AVBuffer::from_bytes(&[10, 11]));
        g.linesize[1] = 2;
        g.buf[2] = Some(AVBuffer::from_bytes(&[20, 21]));
        g.linesize[2] = 2;
        let mut out = MemoryIo::new_writable();
        mux.write_frame(&mut ctx, &mut out, &g).unwrap();
        assert_eq!(
            &out.into_bytes()[6..],
            &[4, 5, 6, 7, 0, 1, 2, 3, 10, 11, 20, 21]
        );

        // Dimension mismatch is EINVAL.
        let mut bad = f.clone();
        bad.width = 2;
        let mut out = MemoryIo::new_writable();
        assert_eq!(mux.write_frame(&mut ctx, &mut out, &bad).unwrap_err(), -22);
    }

    #[test]
    fn demux_seek() {
        let data = make_y4m(
            "YUV4MPEG2 W2 H2 F10:1 C420",
            &[
                &[1, 2, 3, 4, 5, 6],
                &[7, 8, 9, 10, 11, 12],
                &[13, 14, 15, 16, 17, 18],
            ],
        );
        let mut d = Yuv4mpegDemuxer::new();
        let mut ctx = AVFormatContext::new("t.y4m");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        d.read_seek(&mut ctx, &mut io, 2, false).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 2);
        assert_eq!(p.data(), &[13u8, 14, 15, 16, 17, 18]);
        assert_eq!(d.read_seek(&mut ctx, &mut io, -1, false).unwrap_err(), -1);
        // AVSEEK_FLAG_BYTE is ignored upstream.
        d.read_seek(&mut ctx, &mut io, 1, true).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 1);
    }
}
