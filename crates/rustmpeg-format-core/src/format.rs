//! `libavformat/format.c` -- format registration/lookup and input probing.
//!
//! Ported literally from FFmpeg release/9.1:
//! - [`av_match_ext`], [`av_guess_format`], [`av_guess_codec`]
//! - `probe_input_format_internal` / [`av_probe_input_format`],
//!   [`av_probe_input_format2`], [`av_probe_input_format3`]
//! - [`av_probe_input_buffer2`], [`av_probe_input_buffer`]
//!
//! The ID3v2 strip loop uses local ports of `ff_id3v2_match` and
//! `ff_id3v2_tag_len` (`libavformat/id3v2.c`, 15 lines).
//!
//! # Documented limits
//!
//! * `av_guess_format`'s `CONFIG_IMAGE2_MUXER` special case
//!   (`av_filename_number_test` + `ff_guess_image2_codec`) and
//!   `av_guess_codec`'s image2 pipe codec lookup are compile-time optional
//!   paths that need the image2 muxer; they are not reproduced here.
//! * `av_probe_input_buffer2`'s MIME type option lookup
//!   (`av_opt_get(pb, "mime_type", ...)`) is skipped because the local
//!   [`AVIOContext`] carries no AVOption table; pass the MIME type through
//!   [`ProbeData`] directly when calling the probe functions.
//! * Formats are plain descriptors ([`ProbeInputFormat`],
//!   [`OutputFormatDesc`]) instead of `AVInputFormat`/`AVOutputFormat`
//!   structs with `.next` chains; iteration order is the slice order, which
//!   is the registration order upstream uses.

use crate::aviobuf::AVIOContext;
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_INVALIDDATA, averror};
use rustmpeg_util::opt::av_match_name;

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;
/// `AVPROBE_SCORE_RETRY` = MAX/4.
pub const AVPROBE_SCORE_RETRY: i32 = AVPROBE_SCORE_MAX / 4;
/// `AVPROBE_SCORE_STREAM_RETRY` = MAX/4-1.
pub const AVPROBE_SCORE_STREAM_RETRY: i32 = AVPROBE_SCORE_MAX / 4 - 1;
/// `AVPROBE_SCORE_EXTENSION`.
pub const AVPROBE_SCORE_EXTENSION: i32 = 50;
/// `AVPROBE_SCORE_MIME_BONUS`.
pub const AVPROBE_SCORE_MIME_BONUS: i32 = 30;
/// `AVPROBE_PADDING_SIZE`.
pub const AVPROBE_PADDING_SIZE: usize = 32;

/// `PROBE_BUF_MIN` (internal.h).
pub const PROBE_BUF_MIN: usize = 2048;
/// `PROBE_BUF_MAX` (internal.h).
pub const PROBE_BUF_MAX: usize = 1 << 20;

/// `AVFMT_NOFILE`.
pub const AVFMT_NOFILE: i32 = 0x0001;
/// `AVFMT_NEEDNUMBER`.
pub const AVFMT_NEEDNUMBER: i32 = 0x0002;
/// `AVFMT_EXPERIMENTAL`.
pub const AVFMT_EXPERIMENTAL: i32 = 0x0004;
/// `AVFMT_SHOW_IDS`.
pub const AVFMT_SHOW_IDS: i32 = 0x0008;
/// `AVFMT_GLOBALHEADER`.
pub const AVFMT_GLOBALHEADER: i32 = 0x0040;
/// `AVFMT_NOTIMESTAMPS`.
pub const AVFMT_NOTIMESTAMPS: i32 = 0x0080;
/// `AVFMT_GENERIC_INDEX`.
pub const AVFMT_GENERIC_INDEX: i32 = 0x0100;
/// `AVFMT_TS_DISCONT`.
pub const AVFMT_TS_DISCONT: i32 = 0x0200;
/// `AVFMT_VARIABLE_FPS`.
pub const AVFMT_VARIABLE_FPS: i32 = 0x0400;
/// `AVFMT_NODIMENSIONS`.
pub const AVFMT_NODIMENSIONS: i32 = 0x0800;
/// `AVFMT_NOSTREAMS`.
pub const AVFMT_NOSTREAMS: i32 = 0x1000;
/// `AVFMT_NOBINSEARCH`.
pub const AVFMT_NOBINSEARCH: i32 = 0x2000;
/// `AVFMT_NOGENSEARCH`.
pub const AVFMT_NOGENSEARCH: i32 = 0x4000;
/// `AVFMT_NO_BYTE_SEEK`.
pub const AVFMT_NO_BYTE_SEEK: i32 = 0x8000;
/// `AVFMT_TS_NONSTRICT`.
pub const AVFMT_TS_NONSTRICT: i32 = 0x2_0000;
/// `AVFMT_TS_NEGATIVE`.
pub const AVFMT_TS_NEGATIVE: i32 = 0x4_0000;

/// `AVERROR(EAGAIN)`: probe callback "need more data" sentinel.
/// `EAGAIN` is 11 on the platforms this workspace targets (Linux and
/// Windows both use 11).
pub const AVERROR_EAGAIN: i32 = averror(11);

/// `AVProbeData`: probe input. `buf` must have [`AVPROBE_PADDING_SIZE`]
/// zero bytes after `buf_size` in C; callers here pass an exact slice and
/// the probe helpers that read padding receive the zero-filled tail.
#[derive(Debug, Clone, Copy)]
pub struct ProbeData<'a> {
    pub filename: &'a str,
    pub buf: &'a [u8],
    pub mime_type: Option<&'a str>,
}

/// Input format descriptor (the probe-relevant subset of `AVInputFormat`).
#[derive(Clone)]
pub struct ProbeInputFormat {
    pub name: &'static str,
    pub extensions: Option<&'static str>,
    pub mime_type: Option<&'static str>,
    pub flags: i32,
    /// `read_probe` callback (C function pointer).
    pub read_probe: Option<fn(&ProbeData<'_>) -> i32>,
}

impl ProbeInputFormat {
    #[must_use]
    pub const fn new(name: &'static str, flags: i32) -> Self {
        Self {
            name,
            extensions: None,
            mime_type: None,
            flags,
            read_probe: None,
        }
    }
}

/// Output format descriptor (the lookup-relevant subset of
/// `AVOutputFormat`).
#[derive(Debug, Clone, Copy)]
pub struct OutputFormatDesc {
    pub name: &'static str,
    pub extensions: Option<&'static str>,
    pub mime_type: Option<&'static str>,
    pub flags: i32,
    pub video_codec: i32,
    pub audio_codec: i32,
    pub subtitle_codec: i32,
}

impl OutputFormatDesc {
    #[must_use]
    pub const fn new(name: &'static str) -> Self {
        Self {
            name,
            extensions: None,
            mime_type: None,
            flags: 0,
            video_codec: 0,
            audio_codec: 0,
            subtitle_codec: 0,
        }
    }
}

/// `av_match_ext()`: match a filename's extension against a
/// comma-separated list.
#[must_use]
pub fn av_match_ext(filename: Option<&str>, extensions: &str) -> i32 {
    let Some(filename) = filename else { return 0 };
    match filename.rfind('.') {
        Some(pos) => i32::from(av_match_name(&filename[pos + 1..], extensions)),
        None => 0,
    }
}

/// `av_match_name()` with C's NULL semantics (either side NULL -> 0).
fn match_name_opt(name: Option<&str>, names: Option<&str>) -> bool {
    match (name, names) {
        (Some(name), Some(names)) => av_match_name(name, names),
        _ => false,
    }
}

/// `av_guess_format()`: highest score wins, ties keep the earlier
/// registration (`score > score_max` comparison), experimental formats are
/// only considered when `short_name` is set.
#[must_use]
pub fn av_guess_format(
    short_name: Option<&str>,
    filename: Option<&str>,
    mime_type: Option<&str>,
    muxers: &[OutputFormatDesc],
) -> Option<usize> {
    let mut score_max = 0;
    let mut fmt_found = None;

    for (i, fmt) in muxers.iter().enumerate() {
        if fmt.flags & AVFMT_EXPERIMENTAL != 0 && short_name.is_none() {
            continue;
        }
        let mut score = 0;
        if short_name.is_some_and(|sn| av_match_name(sn, fmt.name)) {
            score += 100;
        }
        if let (Some(mime), Some(fmt_mime)) = (mime_type, fmt.mime_type) {
            if mime == fmt_mime {
                score += 10;
            }
        }
        if let Some(extensions) = fmt.extensions {
            if av_match_ext(filename, extensions) != 0 {
                score += 5;
            }
        }
        if score > score_max {
            score_max = score;
            fmt_found = Some(i);
        }
    }
    fmt_found
}

/// Media types (`AVMediaType`).
pub mod media_type {
    pub const UNKNOWN: i32 = -1;
    pub const VIDEO: i32 = 0;
    pub const AUDIO: i32 = 1;
    pub const DATA: i32 = 2;
    pub const SUBTITLE: i32 = 3;
    pub const ATTACHMENT: i32 = 4;
    pub const NB: i32 = 5;
}

/// `av_guess_codec()`: default codec for a muxer and media type. The
/// image2pipe special case is not reproduced (see module docs).
#[must_use]
pub fn av_guess_codec(
    fmt: &OutputFormatDesc,
    short_name: Option<&str>,
    filename: Option<&str>,
    mime_type: Option<&str>,
    media: i32,
    muxers: &[OutputFormatDesc],
) -> i32 {
    let mut fmt = *fmt;
    if av_match_name("segment", fmt.name) || av_match_name("ssegment", fmt.name) {
        if let Some(idx) = av_guess_format(None, filename, None, muxers) {
            fmt = muxers[idx];
        }
    }
    let _ = (short_name, mime_type);

    if media == media_type::VIDEO {
        fmt.video_codec
    } else if media == media_type::AUDIO {
        fmt.audio_codec
    } else if media == media_type::SUBTITLE {
        fmt.subtitle_codec
    } else {
        0 // AV_CODEC_ID_NONE
    }
}

// ---------------------------------------------------------------------------
// ID3v2 helpers (libavformat/id3v2.c)
// ---------------------------------------------------------------------------

/// `ID3v2_HEADER_SIZE`.
pub const ID3V2_HEADER_SIZE: i32 = 10;
/// `ID3v2_DEFAULT_MAGIC`.
pub const ID3V2_DEFAULT_MAGIC: &[u8; 4] = b"ID3\0";

/// `ff_id3v2_match()`.
#[must_use]
pub fn ff_id3v2_match(buf: &[u8], magic: &[u8; 4]) -> bool {
    buf.len() >= 10
        && buf[0] == magic[0]
        && buf[1] == magic[1]
        && buf[2] == magic[2]
        && buf[3] != 0xff
        && buf[4] != 0xff
        && (buf[6] & 0x80) == 0
        && (buf[7] & 0x80) == 0
        && (buf[8] & 0x80) == 0
        && (buf[9] & 0x80) == 0
}

/// `ff_id3v2_tag_len()`.
#[must_use]
pub fn ff_id3v2_tag_len(buf: &[u8]) -> i32 {
    let mut len = (i32::from(buf[6] & 0x7f) << 21)
        + (i32::from(buf[7] & 0x7f) << 14)
        + (i32::from(buf[8] & 0x7f) << 7)
        + i32::from(buf[9] & 0x7f)
        + ID3V2_HEADER_SIZE;
    if buf[5] & 0x10 != 0 {
        len += ID3V2_HEADER_SIZE;
    }
    len
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NoData {
    NoId3,
    Id3AlmostGreaterProbe,
    Id3GreaterProbe,
    Id3GreaterMaxProbe,
}

/// `probe_input_format_internal()`: returns the winning format index (or
/// `None` on score ties / no candidate) plus the max score.
fn probe_input_format_internal(
    pd: &ProbeData<'_>,
    is_opened: bool,
    formats: &[ProbeInputFormat],
    mut undecided: Option<&mut bool>,
) -> (Option<usize>, i32) {
    static ZEROBUFFER: [u8; AVPROBE_PADDING_SIZE] = [0; AVPROBE_PADDING_SIZE];

    let mut buf = if pd.buf.is_empty() {
        &ZEROBUFFER[..]
    } else {
        pd.buf
    };
    let mut buf_size = pd.buf.len() as i64;
    let mut nodat = NoData::NoId3;

    while buf_size > 10 && ff_id3v2_match(buf, ID3V2_DEFAULT_MAGIC) {
        let id3len = ff_id3v2_tag_len(buf);
        if buf_size > i64::from(id3len) + 16 {
            if buf_size < 2 * i64::from(id3len) + 16 {
                nodat = NoData::Id3AlmostGreaterProbe;
            }
            buf = &buf[id3len as usize..];
            buf_size -= i64::from(id3len);
        } else if id3len >= PROBE_BUF_MAX as i32 {
            nodat = NoData::Id3GreaterMaxProbe;
            break;
        } else {
            nodat = NoData::Id3GreaterProbe;
            break;
        }
    }

    let mut fmt_idx: Option<usize> = None;
    let mut score_max = 0;

    for (i, fmt1) in formats.iter().enumerate() {
        if fmt1.flags & AVFMT_EXPERIMENTAL != 0 {
            continue;
        }
        // C: if (!is_opened == !(fmt1->flags & AVFMT_NOFILE) && strcmp(name, "image2"))
        if u8::from(!is_opened) == u8::from(fmt1.flags & AVFMT_NOFILE == 0) && fmt1.name != "image2"
        {
            continue;
        }
        let mut score = 0;
        if let Some(read_probe) = fmt1.read_probe {
            score = read_probe(&ProbeData {
                filename: pd.filename,
                buf,
                mime_type: pd.mime_type,
            });
            if score == AVERROR_EAGAIN {
                if let Some(u) = undecided.as_deref_mut() {
                    *u = true;
                }
                score = 0;
            }
            if let Some(extensions) = fmt1.extensions {
                if av_match_ext(Some(pd.filename), extensions) != 0 {
                    score = match nodat {
                        NoData::NoId3 => score.max(1),
                        NoData::Id3GreaterProbe | NoData::Id3AlmostGreaterProbe => {
                            score.max(AVPROBE_SCORE_EXTENSION / 2 - 1)
                        }
                        NoData::Id3GreaterMaxProbe => score.max(AVPROBE_SCORE_EXTENSION),
                    };
                }
            }
        } else if let Some(extensions) = fmt1.extensions {
            if av_match_ext(Some(pd.filename), extensions) != 0 {
                score = AVPROBE_SCORE_EXTENSION;
            }
        }
        if match_name_opt(pd.mime_type, fmt1.mime_type) {
            score += AVPROBE_SCORE_MIME_BONUS;
            if score > AVPROBE_SCORE_MAX {
                score = AVPROBE_SCORE_MAX;
            }
        }
        if score > score_max {
            score_max = score;
            fmt_idx = Some(i);
        } else if score == score_max {
            fmt_idx = None;
        }
    }

    if nodat == NoData::Id3GreaterProbe {
        score_max = (AVPROBE_SCORE_EXTENSION / 2 - 1).min(score_max);
    }

    (fmt_idx, score_max)
}

/// `av_probe_input_format3()`.
#[must_use]
pub fn av_probe_input_format3(
    pd: &ProbeData<'_>,
    is_opened: bool,
    formats: &[ProbeInputFormat],
) -> (Option<usize>, i32) {
    probe_input_format_internal(pd, is_opened, formats, None)
}

/// `av_probe_input_format2()`: only returns a format when its score beats
/// `*score_max` (which is updated on success).
#[must_use]
pub fn av_probe_input_format2(
    pd: &ProbeData<'_>,
    is_opened: bool,
    score_max: &mut i32,
    formats: &[ProbeInputFormat],
) -> Option<usize> {
    let (fmt, score_ret) = probe_input_format_internal(pd, is_opened, formats, None);
    if score_ret > *score_max {
        *score_max = score_ret;
        fmt
    } else {
        None
    }
}

/// `av_probe_input_format()`.
#[must_use]
pub fn av_probe_input_format(
    pd: &ProbeData<'_>,
    is_opened: bool,
    formats: &[ProbeInputFormat],
) -> Option<usize> {
    probe_input_format_internal(pd, is_opened, formats, None).0
}

/// `av_probe_input_buffer2()`: grow the probe buffer from
/// [`PROBE_BUF_MIN`] to `max_probe_size` and keep the best-scoring format.
/// Returns the score (>= 0) or a negative error. The IO context is rewound
/// through `ffio_rewind_with_probe_data`, so the probed bytes stay readable.
pub fn av_probe_input_buffer2<O>(
    pb: &mut AVIOContext<O>,
    fmt: &mut Option<usize>,
    filename: Option<&str>,
    offset: usize,
    max_probe_size: usize,
    formats: &[ProbeInputFormat],
) -> i32 {
    let max_probe_size = if max_probe_size == 0 {
        PROBE_BUF_MAX
    } else if max_probe_size < PROBE_BUF_MIN {
        return averror(22); // AVERROR(EINVAL)
    } else {
        max_probe_size
    };

    if offset >= max_probe_size {
        return averror(22);
    }

    let filename = filename.unwrap_or("");
    let mut buf: Vec<u8> = Vec::new();
    let mut ret: i32 = 0;
    let mut probe_size = PROBE_BUF_MIN;
    let mut buf_offset: usize = 0;
    let mut score: i32 = 0;
    let mut eof = false;

    while probe_size <= max_probe_size && fmt.is_none() && !eof {
        score = if probe_size < max_probe_size {
            AVPROBE_SCORE_RETRY
        } else {
            0
        };

        buf.resize(probe_size + AVPROBE_PADDING_SIZE, 0);
        let to_read = probe_size - buf_offset;
        let r = pb.avio_read(&mut buf[buf_offset..buf_offset + to_read]);
        if r < 0 {
            if r != AVERROR_EOF {
                ret = r;
                // goto fail
                let ret2 = pb.ffio_rewind_with_probe_data(&mut buf, buf_offset as i32);
                if ret >= 0 {
                    ret = ret2;
                }
                return ret;
            }
            score = 0;
            ret = 0;
            eof = true;
        } else {
            ret = r;
        }
        buf_offset += ret as usize;
        if buf_offset < offset {
            probe_size = (probe_size << 1).min(max_probe_size.max(probe_size + 1));
            continue;
        }
        let buf_size = buf_offset - offset;
        // memset(pd.buf + pd.buf_size, 0, AVPROBE_PADDING_SIZE)
        for b in &mut buf[buf_offset..buf_offset + AVPROBE_PADDING_SIZE] {
            *b = 0;
        }
        let pd = ProbeData {
            filename,
            buf: &buf[offset..offset + buf_size],
            mime_type: None,
        };

        let mut undecided = false;
        let (fmt_new, score_new) =
            probe_input_format_internal(&pd, true, formats, Some(&mut undecided));

        if undecided && probe_size < max_probe_size && !eof {
            // Retry undecided formats as long as we have more data to feed.
        } else if score_new > score {
            score = score_new;
            *fmt = fmt_new;
        }

        probe_size = (probe_size << 1).min(max_probe_size.max(probe_size + 1));
    }

    if fmt.is_none() {
        ret = AVERROR_INVALIDDATA;
    }

    // fail:
    let ret2 = pb.ffio_rewind_with_probe_data(&mut buf, buf_offset as i32);
    if ret >= 0 {
        ret = ret2;
    }
    if ret < 0 { ret } else { score }
}

/// `av_probe_input_buffer()`.
pub fn av_probe_input_buffer<O>(
    pb: &mut AVIOContext<O>,
    fmt: &mut Option<usize>,
    filename: Option<&str>,
    offset: usize,
    max_probe_size: usize,
    formats: &[ProbeInputFormat],
) -> i32 {
    let ret = av_probe_input_buffer2(pb, fmt, filename, offset, max_probe_size, formats);
    if ret < 0 { ret } else { 0 }
}
