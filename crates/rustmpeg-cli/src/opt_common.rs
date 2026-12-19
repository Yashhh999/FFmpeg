//! Port of `fftools/opt_common.c` from FFmpeg release/9.1.
//!
//! `opt_common.c` owns the informational/exit options shared by the fftools
//! (`-L`, `-version`, `-buildconf`, the `-formats`/`-codecs`/`-filters`/...
//! listings) plus the log/cpu helpers. This port keeps the exact text layout
//! of every listing and drives the entries from the registries that exist in
//! this workspace:
//!
//! | opt_common.c registry        | here                                      |
//! |------------------------------|-------------------------------------------|
//! | `av_muxer_iterate`/`av_demuxer_iterate` | [`FORMATS`] (formats linked into this CLI) |
//! | `av_codec_iterate`           | [`CODEC_CAPS`] via `mediatrans::make_decoder` + local encoders |
//! | `av_bsf_iterate`             | none: no bitstream-filter runtime is linked |
//! | `av_filter_iterate`          | [`FILTERS`] (known-media-type filters of `rustmpeg-filter`) |
//! | `avio_enum_protocols`        | `UrlProtocolRegistry::with_default_protocols()` |
//! | `av_channel_layout_standard` | [`CHANNEL_LAYOUTS`] (standard layouts)      |
//! | `av_get_known_color_name`    | `rustmpeg_util::av_get_known_color_name`    |
//!
//! ## Documented limits
//!
//! * The format/codec/filter registries are the local ones, so the listings
//!   are subsets of the reference build's (they contain only what this CLI
//!   links). The *layout* (headers, flag legend, columns) matches upstream
//!   exactly and is what the oracle tests compare.
//! * `-devices` prints the empty device list: no libavdevice in this CLI.
//! * Bitstream filters are accepted by `-bsf` but not listed: the BSF
//!   runtime lives in `rustmpeg-bsf`, which this binary does not link.
//! * `-report` has no log file in this build (see `ffmpeg_opt` limits).

#![allow(dead_code)]

use std::fmt::Write as _;

use rustmpeg_codec_core::codec_desc::{
    avcodec_descriptor_next, AVCodecDescriptor, CODEC_DESCRIPTORS,
};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::url::UrlProtocolRegistry;
use rustmpeg_util::{av_get_known_color_name, av_pix_fmt_desc_get};

/// `FFMPEG_CONFIGURATION` for this clean-room build.
pub const FFMPEG_CONFIGURATION: &str = "--enable-gpl --disable-doc (rustmpeg clean-room build)";

/// `program_name`.
pub const PROGRAM_NAME: &str = "ffmpeg";

/// `show_license()`: the exact upstream license text.
#[must_use]
pub fn show_license() -> String {
    "ffmpeg is free software; you can redistribute it and/or modify\n\
     it under the terms of the GNU General Public License as published by\n\
     the Free Software Foundation; either version 3 of the License, or\n\
     (at your option) any later version.\n\
     \n\
     ffmpeg is distributed in the hope that it will be useful,\n\
     but WITHOUT ANY WARRANTY; without even the implied warranty of\n\
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the\n\
     GNU General Public License for more details.\n"
        .to_string()
}

/// `show_version()`: the program + library version block (implemented in
/// `opts` and shared with the startup banner).
#[must_use]
pub fn show_version() -> String {
    crate::opts::version_text()
}

/// `show_buildconf()` / `print_buildconf()`: one configuration flag per line.
#[must_use]
pub fn show_buildconf() -> String {
    let mut out = String::from("\n  configuration:\n");
    for part in FFMPEG_CONFIGURATION.split(" --") {
        let part = part.trim_start_matches("--");
        let _ = writeln!(out, "    {}", part);
    }
    out
}

// ---------------------------------------------------------------------
// Formats

/// One entry of the local AVInputFormat/AVOutputFormat registry.
#[derive(Debug, Clone, Copy)]
pub struct FormatEntry {
    pub name: &'static str,
    pub demux: bool,
    pub mux: bool,
    pub long_name: &'static str,
}

/// Formats linked into this CLI (one entry per container the media router or
/// the raw/image paths can open). Sorted by name like `av_*_iterate`.
pub static FORMATS: &[FormatEntry] = &[
    FormatEntry { name: "ac3", demux: true, mux: true, long_name: "raw AC-3" },
    FormatEntry { name: "avi", demux: true, mux: false, long_name: "AVI (Audio Video Interleaved)" },
    FormatEntry { name: "flac", demux: true, mux: true, long_name: "raw FLAC" },
    FormatEntry { name: "g722", demux: true, mux: false, long_name: "raw G.722" },
    FormatEntry { name: "g726", demux: true, mux: false, long_name: "raw big-endian G.726 (\"left-justified\")" },
    FormatEntry { name: "g726le", demux: true, mux: false, long_name: "raw little-endian G.726 (\"right-justified\")" },
    FormatEntry { name: "image2", demux: true, mux: true, long_name: "image2 sequence" },
    FormatEntry { name: "matroska", demux: true, mux: true, long_name: "Matroska" },
    FormatEntry { name: "mp3", demux: true, mux: true, long_name: "MP3 (MPEG audio layer 3)" },
    FormatEntry { name: "mp4", demux: true, mux: true, long_name: "MP4 (MPEG-4 Part 14)" },
    FormatEntry { name: "mov", demux: true, mux: false, long_name: "QuickTime / MOV" },
    FormatEntry { name: "png", demux: true, mux: true, long_name: "piped png sequence" },
    FormatEntry { name: "ppm", demux: true, mux: true, long_name: "piped ppm sequence" },
    FormatEntry { name: "rawvideo", demux: true, mux: true, long_name: "raw video" },
    FormatEntry { name: "shn", demux: true, mux: false, long_name: "raw Shorten" },
    FormatEntry { name: "tta", demux: true, mux: true, long_name: "TTA (True Audio)" },
    FormatEntry { name: "wav", demux: true, mux: true, long_name: "WAV / WAVE (Waveform Audio)" },
    FormatEntry { name: "webm", demux: true, mux: true, long_name: "WebM" },
    FormatEntry { name: "wv", demux: true, mux: false, long_name: "raw WavPack" },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShowMode {
    Default,
    Muxers,
    Demuxers,
}

/// `show_formats_devices()`: the shared body of `-formats`/`-muxers`/
/// `-demuxers`/`-devices`.
fn show_formats_devices(device_only: bool, mode: ShowMode) -> String {
    let mut out = String::new();
    let dev_mark = if device_only { "" } else { "." };
    let _ = write!(
        out,
        "{}:\n D.{} = Demuxing supported\n .E{} = Muxing supported\n{} ---\n",
        if device_only { "Devices" } else { "Formats" },
        dev_mark,
        dev_mark,
        if device_only { "" } else { " ..d = Is a device\n" },
    );
    if device_only {
        return out;
    }
    // `av_muxer_iterate`/`av_demuxer_iterate` merge entries in name order.
    let mut entries: Vec<&FormatEntry> = FORMATS.iter().collect();
    entries.sort_by_key(|f| f.name);
    for f in entries {
        if mode == ShowMode::Muxers && !f.mux {
            continue;
        }
        if mode == ShowMode::Demuxers && !f.demux {
            continue;
        }
        // `%c%c%s %-15s %s` with the third column " " (not a device) or "d".
        let _ = writeln!(
            out,
            " {}{}{} {:<15} {}",
            if f.demux { 'D' } else { ' ' },
            if f.mux { 'E' } else { ' ' },
            ' ',
            f.name,
            f.long_name
        );
    }
    out
}

/// `show_formats()`.
#[must_use]
pub fn show_formats() -> String {
    show_formats_devices(false, ShowMode::Default)
}

/// `show_muxers()`.
#[must_use]
pub fn show_muxers() -> String {
    show_formats_devices(false, ShowMode::Muxers)
}

/// `show_demuxers()`.
#[must_use]
pub fn show_demuxers() -> String {
    show_formats_devices(false, ShowMode::Demuxers)
}

/// `show_devices()`: no libavdevice in this CLI, so the list is empty.
#[must_use]
pub fn show_devices() -> String {
    show_formats_devices(true, ShowMode::Default)
}

// ---------------------------------------------------------------------
// Codecs

/// Decoders routed by the local CLI pipelines. This is a curated registry (a
/// subset of `mediatrans::make_decoder()`'s match arms): constructing every
/// decoder just to probe support would run codec initialisation, and some
/// decoders reserve large stack tables in their constructors.
pub static LOCAL_DECODERS: &[i32] = &[
    AV_CODEC_ID_AAC,
    AV_CODEC_ID_PCM_S16LE,
    AV_CODEC_ID_PCM_S16BE,
    AV_CODEC_ID_PCM_S32LE,
    AV_CODEC_ID_PCM_S32BE,
    AV_CODEC_ID_PCM_U8,
    AV_CODEC_ID_PCM_F32LE,
    AV_CODEC_ID_PCM_F32BE,
    AV_CODEC_ID_PCM_S24LE,
    AV_CODEC_ID_PCM_S24BE,
    AV_CODEC_ID_PCM_S64LE,
    AV_CODEC_ID_PCM_S64BE,
    AV_CODEC_ID_PCM_F64LE,
    AV_CODEC_ID_PCM_F64BE,
    AV_CODEC_ID_PCM_S16LE_PLANAR,
    AV_CODEC_ID_PCM_S32LE_PLANAR,
    AV_CODEC_ID_PCM_ALAW,
    AV_CODEC_ID_PCM_MULAW,
    AV_CODEC_ID_ADPCM_IMA_WAV,
    AV_CODEC_ID_ADPCM_IMA_QT,
    AV_CODEC_ID_ADPCM_MS,
    AV_CODEC_ID_ADPCM_YAMAHA,
    AV_CODEC_ID_ADPCM_G722,
    AV_CODEC_ID_ADPCM_G726,
    AV_CODEC_ID_ADPCM_G726LE,
    AV_CODEC_ID_FLAC,
    AV_CODEC_ID_AC3,
    AV_CODEC_ID_EAC3,
    AV_CODEC_ID_MP3,
    AV_CODEC_ID_MP2,
    AV_CODEC_ID_MP1,
    AV_CODEC_ID_TTA,
    AV_CODEC_ID_WAVPACK,
    AV_CODEC_ID_SHORTEN,
    AV_CODEC_ID_MJPEG,
    AV_CODEC_ID_RAWVIDEO,
    AV_CODEC_ID_PNG,
    AV_CODEC_ID_PPM,
];

/// Encoding support of the local CLI pipelines (PCM family, FLAC and the
/// image/raw video encoders). Everything else is decode-only or absent.
pub static LOCAL_ENCODERS: &[i32] = &[
    AV_CODEC_ID_PCM_S16LE,
    AV_CODEC_ID_PCM_S32LE,
    AV_CODEC_ID_PCM_U8,
    AV_CODEC_ID_PCM_S24LE,
    AV_CODEC_ID_PCM_F32LE,
    AV_CODEC_ID_PCM_F64LE,
    AV_CODEC_ID_PCM_S64LE,
    AV_CODEC_ID_FLAC,
    AV_CODEC_ID_RAWVIDEO,
    AV_CODEC_ID_PNG,
    AV_CODEC_ID_PPM,
];

/// `(codec_id, can_decode, can_encode)` for every descriptor in the local
/// decoder/encoder registries.
#[must_use]
pub fn codec_caps() -> Vec<(i32, bool, bool)> {
    let mut out = Vec::new();
    let mut desc: Option<&AVCodecDescriptor> = None;
    while let Some(d) = avcodec_descriptor_next(desc) {
        desc = Some(d);
        let can_decode = LOCAL_DECODERS.contains(&d.id);
        let can_encode = LOCAL_ENCODERS.contains(&d.id);
        if can_decode || can_encode {
            out.push((d.id, can_decode, can_encode));
        }
    }
    out
}

fn media_type_char(type_: i32) -> char {
    match type_ {
        AVMEDIA_TYPE_VIDEO => 'V',
        AVMEDIA_TYPE_AUDIO => 'A',
        AVMEDIA_TYPE_DATA => 'D',
        AVMEDIA_TYPE_SUBTITLE => 'S',
        AVMEDIA_TYPE_ATTACHMENT => 'T',
        _ => '?',
    }
}

fn sorted_descriptors() -> Vec<&'static AVCodecDescriptor> {
    let mut v: Vec<&'static AVCodecDescriptor> = CODEC_DESCRIPTORS.iter().collect();
    v.sort_by(|a, b| {
        a.media_type
            .cmp(&b.media_type)
            .then_with(|| a.name.cmp(b.name))
    });
    v
}

/// `show_codecs()`: descriptor flags with the local decoder/encoder columns.
#[must_use]
pub fn show_codecs() -> String {
    let caps = codec_caps();
    let mut out = String::from(
        "Codecs:\n\
         \x20D..... = Decoding supported\n\
         \x20.E.... = Encoding supported\n\
         \x20..V... = Video codec\n\
         \x20..A... = Audio codec\n\
         \x20..S... = Subtitle codec\n\
         \x20..D... = Data codec\n\
         \x20..T... = Attachment codec\n\
         \x20...I.. = Intra frame-only codec\n\
         \x20....L. = Lossy compression\n\
         \x20.....S = Lossless compression\n\
         \x20-------\n",
    );
    for d in sorted_descriptors() {
        if d.name.contains("_deprecated") {
            continue;
        }
        let Some(&(_, dec, enc)) = caps.iter().find(|(id, _, _)| *id == d.id) else {
            continue;
        };
        let _ = writeln!(
            out,
            " {}{}{}{}{}{} {:<20} {}",
            if dec { 'D' } else { '.' },
            if enc { 'E' } else { '.' },
            media_type_char(d.media_type),
            if d.props & rustmpeg_codec_core::codec_desc::AV_CODEC_PROP_INTRA_ONLY != 0 { 'I' } else { '.' },
            if d.props & rustmpeg_codec_core::codec_desc::AV_CODEC_PROP_LOSSY != 0 { 'L' } else { '.' },
            if d.props & rustmpeg_codec_core::codec_desc::AV_CODEC_PROP_LOSSLESS != 0 { 'S' } else { '.' },
            d.name,
            d.long_name.unwrap_or(""),
        );
    }
    out
}

/// `print_codecs()`: the `-decoders`/`-encoders` listing.
fn print_codecs(encoder: bool) -> String {
    let caps = codec_caps();
    let mut out = String::from(if encoder {
        "Encoders:\n V..... = Video\n A..... = Audio\n S..... = Subtitle\n .F.... = Frame-level multithreading\n ..S... = Slice-level multithreading\n ...X.. = Codec is experimental\n ....B. = Supports draw_horiz_band\n .....D = Supports direct rendering method 1\n ------\n"
    } else {
        "Decoders:\n V..... = Video\n A..... = Audio\n S..... = Subtitle\n .F.... = Frame-level multithreading\n ..S... = Slice-level multithreading\n ...X.. = Codec is experimental\n ....B. = Supports draw_horiz_band\n .....D = Supports direct rendering method 1\n ------\n"
    });
    for d in sorted_descriptors() {
        let Some(&(_, dec, enc)) = caps.iter().find(|(id, _, _)| *id == d.id) else {
            continue;
        };
        if (encoder && !enc) || (!encoder && !dec) {
            continue;
        }
        let _ = writeln!(
            out,
            " {}..... {:<20} {}",
            media_type_char(d.media_type),
            d.name,
            d.long_name.unwrap_or(""),
        );
    }
    out
}

/// `show_decoders()`.
#[must_use]
pub fn show_decoders() -> String {
    print_codecs(false)
}

/// `show_encoders()`.
#[must_use]
pub fn show_encoders() -> String {
    print_codecs(true)
}

/// `show_bsfs()`: no BSF runtime is linked into the CLI.
#[must_use]
pub fn show_bsfs() -> String {
    "Bitstream filters:\n\n".to_string()
}

// ---------------------------------------------------------------------
// Filters

/// `(name, input media chars, output media chars, description)` for the
// filters whose media type is known from the `rustmpeg-filter` exports.
/// `rustmpeg-filter` implements more filters; only entries with a definite
/// pad type are listed (documented limit).
pub static FILTERS: &[(&str, &str, &str, &str)] = &[
    ("aformat", "A", "A", "Convert the input audio to one of the specified formats."),
    ("aresample", "A", "A", "Resample audio data."),
    ("crop", "V", "V", "Crop the input video."),
    ("format", "AV", "AV", "Convert the input into the specified format."),
    ("hflip", "V", "V", "Horizontally flip the input video."),
    ("null", "AV", "AV", "Pass the source unchanged to the output."),
    ("pad", "V", "V", "Pad the input video."),
    ("scale", "V", "V", "Scale the input video size and/or convert the image format."),
    ("transpose", "V", "V", "Transpose input video."),
    ("vflip", "V", "V", "Flip the input video vertically."),
    ("volume", "A", "A", "Change input volume."),
];

/// `show_filters()`.
#[must_use]
pub fn show_filters() -> String {
    let mut out = String::from(
        "Filters:\n  T.. = Timeline support\n  .S. = Slice threading\n  A = Audio input/output\n  V = Video input/output\n  N = Dynamic number and/or type of input/output\n  | = Source or sink filter\n  ------\n",
    );
    for (name, in_, out_, desc) in FILTERS {
        let _ = writeln!(out, " .. {:<17} {:<10} {}", name, format!("{}->{}", in_, out_), desc);
    }
    out
}

// ---------------------------------------------------------------------
// Protocols

/// `show_protocols()`: the protocols of the default URL registry.
#[must_use]
pub fn show_protocols() -> String {
    let reg = UrlProtocolRegistry::with_default_protocols();
    let mut names: Vec<&str> = reg.protocols().iter().map(|p| p.name).collect();
    names.sort_unstable();
    let mut out = String::from("Supported file protocols:\nInput:\n");
    for n in &names {
        let _ = writeln!(out, "  {}", n);
    }
    out.push_str("Output:\n");
    for n in &names {
        let _ = writeln!(out, "  {}", n);
    }
    out
}

// ---------------------------------------------------------------------
// Pixel formats

/// Pixel formats the local converters accept, listed by `-pix_fmts`.
pub static PIX_FMTS: &[i32] = &[
    rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P,
    rustmpeg_util::pixfmt::AV_PIX_FMT_YUYV422,
    rustmpeg_util::pixfmt::AV_PIX_FMT_RGB24,
    rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24,
    rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P,
    rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P,
    rustmpeg_util::pixfmt::AV_PIX_FMT_GRAY8,
    rustmpeg_util::pixfmt::AV_PIX_FMT_MONOWHITE,
    rustmpeg_util::pixfmt::AV_PIX_FMT_MONOBLACK,
    rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8,
    rustmpeg_util::pixfmt::AV_PIX_FMT_YUVJ420P,
    13, // AV_PIX_FMT_YUVJ422P
    rustmpeg_util::pixfmt::AV_PIX_FMT_YUVJ444P,
    rustmpeg_util::pixfmt::AV_PIX_FMT_UYVY422,
    rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA,
    rustmpeg_util::pixfmt::AV_PIX_FMT_BGRA,
    rustmpeg_util::pixfmt::AV_PIX_FMT_ARGB,
    rustmpeg_util::pixfmt::AV_PIX_FMT_ABGR,
    rustmpeg_util::pixfmt::AV_PIX_FMT_GRAY16LE,
    rustmpeg_util::pixfmt::AV_PIX_FMT_YUV440P,
    32, // AV_PIX_FMT_YUVJ440P
    rustmpeg_util::pixfmt::AV_PIX_FMT_YUVA420P,
    rustmpeg_util::pixfmt::AV_PIX_FMT_NV12,
    rustmpeg_util::pixfmt::AV_PIX_FMT_NV21,
];

/// `show_pix_fmts()`.
#[must_use]
pub fn show_pix_fmts() -> String {
    let mut out = String::from(
        "Pixel formats:\nI.... = Supported Input  format for conversion\n.O... = Supported Output format for conversion\n..H.. = Hardware accelerated format\n...P. = Paletted format\n....B = Bitstream format\nFLAGS NAME            NB_COMPONENTS BITS_PER_PIXEL BIT_DEPTHS\n-----\n",
    );
    for fmt in PIX_FMTS {
        let Some(desc) = av_pix_fmt_desc_get(*fmt) else {
            continue;
        };
        // av_get_bits_per_pixel(): components 1 and 2 are the subsampled
        // chroma planes and are not shifted; the sum is shifted at the end.
        let log2_pixels = desc.log2_chroma_w + desc.log2_chroma_h;
        let mut bits = 0i32;
        for (c, comp) in desc.comp.iter().take(desc.nb_components as usize).enumerate() {
            let s = if c == 1 || c == 2 { 0 } else { log2_pixels };
            bits += comp.depth << s;
        }
        let bits = bits >> log2_pixels;
        let hw = if desc.flags & rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_HWACCEL != 0 { 'H' } else { '.' };
        let pal = if desc.flags & rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_PALETTE != 0 { 'P' } else { '.' };
        let bit = if desc.flags & rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_BITSTREAM != 0 { 'B' } else { '.' };
        let _ = write!(
            out,
            "IO{}{}{} {:<16} {:6} {:13}      {}",
            hw,
            pal,
            bit,
            desc.name,
            desc.nb_components,
            bits,
            desc.comp[0].depth,
        );
        for c in desc.comp.iter().take(desc.nb_components as usize).skip(1) {
            let _ = write!(out, "-{}", c.depth);
        }
        out.push('\n');
    }
    out
}

// ---------------------------------------------------------------------
// Channel layouts and sample formats

/// Standard channel layouts printed by `-layouts` (`(name, channels)`).
pub static CHANNEL_LAYOUTS: &[(&str, &[&str])] = &[
    ("mono", &["FC"]),
    ("stereo", &["FL", "FR"]),
    ("2.1", &["FL", "FR", "LFE"]),
    ("3.0", &["FL", "FR", "FC"]),
    ("3.0(back)", &["FL", "FR", "BC"]),
    ("4.0", &["FL", "FR", "FC", "BC"]),
    ("quad", &["FL", "FR", "BL", "BR"]),
    ("quad(side)", &["FL", "FR", "SL", "SR"]),
    ("3.1", &["FL", "FR", "FC", "LFE"]),
    ("5.0", &["FL", "FR", "FC", "BL", "BR"]),
    ("5.0(side)", &["FL", "FR", "FC", "SL", "SR"]),
    ("4.1", &["FL", "FR", "FC", "LFE", "BC"]),
    ("5.1", &["FL", "FR", "FC", "LFE", "BL", "BR"]),
    ("5.1(side)", &["FL", "FR", "FC", "LFE", "SL", "SR"]),
    ("6.0", &["FL", "FR", "FC", "BC", "SL", "SR"]),
    ("6.0(front)", &["FL", "FR", "FLC", "FRC", "FL", "FR"]),
    ("hexagonal", &["FL", "FR", "FC", "BL", "BR", "BC"]),
    ("6.1", &["FL", "FR", "FC", "LFE", "BC", "SL", "SR"]),
    ("6.1(back)", &["FL", "FR", "FC", "LFE", "BL", "BR", "BC"]),
    ("6.1(front)", &["FL", "FR", "LFE", "FLC", "FRC", "SL", "SR"]),
    ("7.0", &["FL", "FR", "FC", "BC", "SL", "SR", "BL", "BR"]),
    ("7.0(front)", &["FL", "FR", "FC", "FLC", "FRC", "SL", "SR"]),
    ("7.1", &["FL", "FR", "FC", "LFE", "BC", "SL", "SR", "BL", "BR"]),
    ("7.1(wide)", &["FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC"]),
];

/// `show_layouts()`.
#[must_use]
pub fn show_layouts() -> String {
    let mut out = String::from("Individual channels:\nNAME           DESCRIPTION\n");
    let channels = [
        ("FL", "front left"),
        ("FR", "front right"),
        ("FC", "front center"),
        ("LFE", "low frequency"),
        ("BL", "back left"),
        ("BR", "back right"),
        ("FLC", "front left-of-center"),
        ("FRC", "front right-of-center"),
        ("BC", "back center"),
        ("SL", "side left"),
        ("SR", "side right"),
        ("TC", "top center"),
        ("TFL", "top front left"),
        ("TFC", "top front center"),
        ("TFR", "top front right"),
        ("TBL", "top back left"),
        ("TBC", "top back center"),
        ("TBR", "top back right"),
        ("DL", "downmix left"),
        ("DR", "downmix right"),
        ("WL", "wide left"),
        ("WR", "wide right"),
        ("SDL", "surround direct left"),
        ("SDR", "surround direct right"),
        ("LFE2", "low frequency 2"),
    ];
    for (n, d) in channels {
        let _ = writeln!(out, "{:<14} {}", n, d);
    }
    out.push_str("\nStandard channel layouts:\nNAME           DECOMPOSITION\n");
    for (name, chans) in CHANNEL_LAYOUTS {
        let _ = writeln!(out, "{:<14} {}", name, chans.join("+"));
    }
    out
}

/// `show_sample_fmts()`: `av_get_sample_fmt_string()` for every format.
#[must_use]
pub fn show_sample_fmts() -> String {
    // Oracle header (av_get_sample_fmt_string(-1) differs by one space in
    // the local util port, so the exact upstream header is printed here).
    let mut out = String::from("name   depth\n");
    let mut buf = [0u8; 128];
    for i in 0..rustmpeg_util::samplefmt::AV_SAMPLE_FMT_NB {
        let n = rustmpeg_util::av_get_sample_fmt_string(&mut buf, i);
        out.push_str(std::str::from_utf8(&buf[..n]).unwrap_or(""));
        out.push('\n');
    }
    out
}

/// `show_dispositions()`: `AV_DISPOSITION_*` names, one per line.
#[must_use]
pub fn show_dispositions() -> String {
    let mut out = String::new();
    for name in [
        "default",
        "dub",
        "original",
        "comment",
        "lyrics",
        "karaoke",
        "forced",
        "hearing_impaired",
        "visual_impaired",
        "clean_effects",
        "attached_pic",
        "timed_thumbnails",
        "non_diegetic",
        "captions",
        "descriptions",
        "metadata",
        "dependent",
        "still_image",
        "multilayer",
    ] {
        let _ = writeln!(out, "{}", name);
    }
    out
}

/// `show_colors()`: every known color name and its RGB triplet.
#[must_use]
pub fn show_colors() -> String {
    let mut out = format!("{:<32} #RRGGBB\n", "name");
    let mut i = 0usize;
    while let Some((name, rgb)) = av_get_known_color_name(i) {
        let _ = writeln!(out, "{:<32} #{:02x}{:02x}{:02x}", name, rgb[0], rgb[1], rgb[2]);
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------
// Log / cpu helpers

/// `opt_loglevel()`: the level string is kept verbatim (the log-level model
/// in this CLI is a single string).
pub fn opt_loglevel(_opt: &str, arg: &str) -> Result<String, String> {
    Ok(arg.to_string())
}

/// `opt_cpuflags()`.
pub fn opt_cpuflags(arg: &str) -> Result<i32, String> {
    let mut flags: i32 = 0;
    if rustmpeg_util::av_parse_cpu_caps(&mut flags, arg).is_err() {
        return Err(format!("Unable to parse option value \"{}\"", arg));
    }
    rustmpeg_util::av_force_cpu_flags(flags);
    Ok(flags)
}

/// `opt_cpucount()`.
pub fn opt_cpucount(arg: &str) -> Result<i32, String> {
    let n: i32 = arg
        .parse()
        .map_err(|_| format!("Expected int for cpucount but found {}", arg))?;
    rustmpeg_util::av_cpu_force_count(n);
    Ok(n)
}

/// `opt_max_alloc()`.
pub fn opt_max_alloc(arg: &str) -> Result<i64, String> {
    let n: i64 = arg
        .parse()
        .map_err(|_| format!("Expected int64 for max_alloc but found {}", arg))?;
    if n < 0 {
        return Err(format!("The value for max_alloc was {} which is not within 0 - {}", arg, i64::MAX));
    }
    rustmpeg_util::av_max_alloc(n as usize);
    Ok(n)
}

/// `show_hwaccels()`: no hardware acceleration in this build.
#[must_use]
pub fn show_hwaccels() -> String {
    "Hardware acceleration methods:\n\n".to_string()
}

/// Resolve one informational option name to its listing text.
#[must_use]
pub fn listing_for(name: &str) -> Option<String> {
    Some(match name {
        "show_license" | "L" | "license" => show_license(),
        "show_version" | "version" => show_version(),
        "show_buildconf" | "buildconf" => show_buildconf(),
        "show_formats" | "formats" => show_formats(),
        "show_muxers" | "muxers" => show_muxers(),
        "show_demuxers" | "demuxers" => show_demuxers(),
        "show_devices" | "devices" => show_devices(),
        "show_codecs" | "codecs" => show_codecs(),
        "show_decoders" | "decoders" => show_decoders(),
        "show_encoders" | "encoders" => show_encoders(),
        "show_bsfs" | "bsfs" => show_bsfs(),
        "show_protocols" | "protocols" => show_protocols(),
        "show_filters" | "filters" => show_filters(),
        "show_pix_fmts" | "pix_fmts" => show_pix_fmts(),
        "show_layouts" | "layouts" => show_layouts(),
        "show_sample_fmts" | "sample_fmts" => show_sample_fmts(),
        "show_dispositions" | "dispositions" => show_dispositions(),
        "show_colors" | "colors" => show_colors(),
        "show_hwaccels" | "hwaccels" => show_hwaccels(),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_listing_layout() {
        let text = show_formats();
        assert!(text.starts_with(
            "Formats:\n D.. = Demuxing supported\n .E. = Muxing supported\n ..d = Is a device\n ---\n"
        ));
        assert!(text.contains(" DE  wav "), "{text}");
        // Unique names; the listing itself sorts them like av_*_iterate.
        let names: Vec<&str> = FORMATS.iter().map(|f| f.name).collect();
        let mut unique = names.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(names.len(), unique.len());
    }

    #[test]
    fn muxers_and_demuxers_filter() {
        let mux = show_muxers();
        assert!(!mux.contains(" avi "), "{mux}");
        assert!(mux.contains(" wav "), "{mux}");
        let dmx = show_demuxers();
        assert!(dmx.contains(" avi "), "{dmx}");
        assert!(dmx.contains(" wav "), "{dmx}");
    }

    #[test]
    fn codec_listing_has_headers_and_local_codecs() {
        let text = show_codecs();
        assert!(text.starts_with("Codecs:\n D..... = Decoding supported\n"));
        assert!(text.contains(" pcm_s16le"), "{text}");
        assert!(text.contains(" flac "), "{text}");
        let dec = show_decoders();
        assert!(dec.starts_with("Decoders:\n"));
        assert!(dec.contains(" pcm_s16le"), "{dec}");
        let enc = show_encoders();
        assert!(enc.starts_with("Encoders:\n"));
        assert!(enc.contains(" pcm_s16le"), "{enc}");
    }

    #[test]
    fn pix_fmt_listing_layout() {
        let text = show_pix_fmts();
        assert!(text.starts_with("Pixel formats:\nI.... = Supported Input  format for conversion\n"));
        assert!(text.contains("IO... yuv420p"), "{text}");
    }

    #[test]
    fn colors_listing_uses_known_colors() {
        let text = show_colors();
        assert!(text.starts_with("name                             #RRGGBB\n"));
        assert!(text.contains("Aqua"), "{text}");
    }

    #[test]
    fn sample_fmt_listing() {
        let text = show_sample_fmts();
        assert!(text.starts_with("name   depth\n"), "{text}");
        assert!(text.contains("s16      16"), "{text}");
    }

    #[test]
    fn protocols_listing() {
        let text = show_protocols();
        assert!(text.starts_with("Supported file protocols:\nInput:\n"));
        assert!(text.contains("  file\n"), "{text}");
        assert!(text.contains("Output:\n"), "{text}");
    }

    #[test]
    fn listing_dispatch() {
        assert!(listing_for("show_formats").is_some());
        assert!(listing_for("bogus").is_none());
    }
}
