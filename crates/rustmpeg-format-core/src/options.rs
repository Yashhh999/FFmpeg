//! `libavformat/options.c` + `libavformat/options_table.h` -- the
//! `AVFormatContext` / `AVStream` AVOption tables and the disposition helpers
//! (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`avformat_options`] (`avformat_options[]` of `options_table.h`, all 67
//!   entries including their named constants)
//! - [`stream_options`] (the `DISPOSITION_OPT` macro expansion and the
//!   `discard` option with its `avdiscard` unit)
//! - [`avformat_get_class`], [`av_stream_get_class`]
//! - [`avformat_alloc_context`] (class + `av_opt_set_defaults`)
//! - [`av_disposition_from_string`], [`av_disposition_to_string`] (with
//!   `ff_ctz`)
//! - [`format_to_name`], [`get_category`] as pure helpers
//!
//! The tables are `AVOption` values of `rustmpeg-util`'s AVOption system, so
//! `av_opt_show2()` renders the exact `ffmpeg -h full` text (the oracle test
//! compares the `AVFormatContext AVOptions:` section byte for byte).
//!
//! # Rust model
//!
//! * C `offsetof(AVFormatContext, field)` is
//!   `std::mem::offset_of!(AVFormatContextOptFields, field)`: a Rust struct
//!   declares every field the table references (with the C field names), so
//!   options sharing an offset in C (`f_err_detect`/`err_detect`,
//!   `f_strict`/`strict`) share it here too. The absolute offsets differ from
//!   the C struct layout; only aliasing is observable through AVOptions.
//! * `AVOption.default_val` is rustmpeg-util's tagged [`OptDefaultValue`].
//! * `avformat_alloc_context()` returns the [`OptObject`] (class + default
//!   values); the C `io_open`/`io_close2` defaults live in `url.rs` with a
//!   different signature and the packet allocations are covered by
//!   `AVPacket` ownership.
//!
//! # Documented skips
//!
//! * `avformat_new_stream()`: allocates `AVStream` + `FFStream`, codec
//!   context, parser packet and sets demuxer defaults; `context.rs` /
//!   `demux.rs` already own those models (see `SeekStream::new()` in
//!   `seek.rs` for the FFStream defaults).
//! * `avformat_stream_group_create()`, `avformat_stream_group_add_stream()`,
//!   `avformat_stream_group_add_stream_group()` and the stream-group option
//!   tables (`tile_grid`, `tref`, `layered_video`): they need the
//!   `AVStreamGroup` object model plus `libavutil/iamf.c` classes, outside
//!   this crate's domain.
//! * `format_child_next()` / `format_child_class_iterate()`: they enumerate
//!   the AVIOContext child class and every muxer/demuxer private class from
//!   the registry; the port has no `priv_data`/`pb` child objects.
//! * `io_open_default()` / `io_close2_default()`: `url.rs` opens protocols
//!   with an explicit registry and returns a `Result`.
//! * `format_to_name()`'s AVClass wiring: `OptObject` carries no
//!   `AVFormatContext` pointer, so it is a free function taking the three
//!   candidate names; the class keeps the default item name.
//! * `get_category()` is a free function (`AVClass.category` is static).
//! * `av_log()` output is not modelled.
//!
//! # Trap kept from C
//!
//! `crate::context::disposition` predates this port and has
//! `TIMED_THUMBNAILS = 0x1000` and `MULTIPLE = 0x200000`; upstream 9.1 has
//! `AV_DISPOSITION_TIMED_THUMBNAILS = 1 << 11 = 0x800` and
//! `AV_DISPOSITION_MULTILAYER = 1 << 21 = 0x200000`. This module uses the
//! upstream values (the option table is the oracle), and leaves the older
//! module untouched because other crates already compile against it.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::doc_markdown,
    clippy::too_many_arguments
)]

use std::sync::Arc;

use rustmpeg_codec_core::avcodec::{
    AV_EF_AGGRESSIVE, AV_EF_BITSTREAM, AV_EF_BUFFER, AV_EF_CAREFUL, AV_EF_COMPLIANT,
    AV_EF_CRCCHECK, AV_EF_EXPLODE, AV_EF_IGNORE_ERR, AVDISCARD_ALL, AVDISCARD_BIDIR,
    AVDISCARD_DEFAULT, AVDISCARD_NONE, AVDISCARD_NONINTRA, AVDISCARD_NONKEY, AVDISCARD_NONREF,
    FF_COMPLIANCE_EXPERIMENTAL, FF_COMPLIANCE_NORMAL, FF_COMPLIANCE_STRICT,
    FF_COMPLIANCE_UNOFFICIAL, FF_COMPLIANCE_VERY_STRICT,
};
use rustmpeg_util::char::ff_ctz;
use rustmpeg_util::opt::{
    AV_OPT_FLAG_DECODING_PARAM, AV_OPT_FLAG_DEPRECATED, AV_OPT_FLAG_ENCODING_PARAM, AVClass,
    AVOption, AVOptionType, OptDefaultValue, OptObject, av_opt_set_defaults,
};

use crate::avio::AVIO_FLAG_DIRECT;
use crate::context::flags as avfmt_flags;
use crate::demux::AV_FDEBUG_TS;
use crate::mux::{
    AVFMT_AVOID_NEG_TS_AUTO, AVFMT_AVOID_NEG_TS_DISABLED, AVFMT_AVOID_NEG_TS_MAKE_NON_NEGATIVE,
    AVFMT_AVOID_NEG_TS_MAKE_ZERO,
};

/// `AV_FDEBUG_ID3V2`.
pub const AV_FDEBUG_ID3V2: i32 = 0x0002;

/// `AVFMT_FLAG_LEGACY_ID3V2_COMM_KEYS` (avformat.h; not in
/// `context::flags`).
pub const AVFMT_FLAG_LEGACY_ID3V2_COMM_KEYS: i32 = 0x0040_0000;

/// `AV_DISPOSITION_*` from avformat.h release/9.1 (see the module doc for
/// the divergence from `crate::context::disposition`).
pub mod disposition {
    pub const DEFAULT: i32 = 1 << 0;
    pub const DUB: i32 = 1 << 1;
    pub const ORIGINAL: i32 = 1 << 2;
    pub const COMMENT: i32 = 1 << 3;
    pub const LYRICS: i32 = 1 << 4;
    pub const KARAOKE: i32 = 1 << 5;
    pub const FORCED: i32 = 1 << 6;
    pub const HEARING_IMPAIRED: i32 = 1 << 7;
    pub const VISUAL_IMPAIRED: i32 = 1 << 8;
    pub const CLEAN_EFFECTS: i32 = 1 << 9;
    pub const ATTACHED_PIC: i32 = 1 << 10;
    pub const TIMED_THUMBNAILS: i32 = 1 << 11;
    pub const NON_DIEGETIC: i32 = 1 << 12;
    pub const CAPTIONS: i32 = 1 << 16;
    pub const DESCRIPTIONS: i32 = 1 << 17;
    pub const METADATA: i32 = 1 << 18;
    pub const DEPENDENT: i32 = 1 << 19;
    pub const STILL_IMAGE: i32 = 1 << 20;
    pub const MULTILAYER: i32 = 1 << 21;
}

/// `AVFormatContext` fields referenced by `avformat_options[]`, used only for
/// `offset_of!` (C `offsetof(AVFormatContext, x)`).
#[derive(Debug, Default)]
pub struct AVFormatContextOptFields {
    pub avio_flags: i32,
    pub probesize: i64,
    pub format_probesize: i32,
    pub packet_size: i32,
    pub flags: i32,
    pub seek2any: i32,
    pub max_analyze_duration: i64,
    pub key: Option<Vec<u8>>,
    pub max_index_size: i32,
    pub max_picture_buffer: i32,
    pub debug: i32,
    pub max_delay: i32,
    pub start_time_realtime: i64,
    pub fps_probe_size: i32,
    pub audio_preload: i32,
    pub max_chunk_duration: i32,
    pub max_chunk_size: i32,
    pub error_recognition: i32,
    pub use_wallclock_as_timestamps: i32,
    pub skip_initial_bytes: i64,
    pub correct_ts_overflow: i32,
    pub flush_packets: i32,
    pub metadata_header_padding: i32,
    pub output_ts_offset: i64,
    pub max_interleave_delta: i64,
    pub strict_std_compliance: i32,
    pub max_ts_probe: i32,
    pub avoid_negative_ts: i32,
    pub dump_separator: Option<String>,
    pub codec_whitelist: Option<String>,
    pub format_whitelist: Option<String>,
    pub protocol_whitelist: Option<String>,
    pub protocol_blacklist: Option<String>,
    pub max_streams: i32,
    pub skip_estimate_duration_from_pts: i32,
    pub max_probe_packets: i32,
    pub duration_probesize: i64,
    pub recursion_limit: i32,
}

/// `AVStream` fields referenced by `stream_options[]`.
#[derive(Debug, Default)]
pub struct AVStreamOptFields {
    pub disposition: i32,
    pub discard: i32,
}

/// One table entry with the C initializer fields.
fn opt(
    name: &str,
    help: &str,
    offset: usize,
    type_: AVOptionType,
    default: OptDefaultValue,
    min: f64,
    max: f64,
    flags: i32,
) -> AVOption {
    AVOption::new(name, help, offset, type_, default)
        .range(min, max)
        .flags_bits(flags)
}

const IMIN: f64 = i32::MIN as f64;
const IMAX: f64 = i32::MAX as f64;
const I64MAX: f64 = i64::MAX as f64;
const I64MIN: f64 = i64::MIN as f64;

const E: i32 = AV_OPT_FLAG_ENCODING_PARAM;
const D: i32 = AV_OPT_FLAG_DECODING_PARAM;

/// `avformat_options[]` (`options_table.h`), in table order.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn avformat_options() -> Vec<AVOption> {
    use AVFormatContextOptFields as F;
    use AVOptionType as T;
    use OptDefaultValue as V;

    let mut o = Vec::new();

    o.push(
        opt(
            "avioflags",
            "",
            std::mem::offset_of!(F, avio_flags),
            T::FLAGS,
            V::Int(0),
            IMIN,
            IMAX,
            D | E,
        )
        .unit("avioflags"),
    );
    o.push(
        opt(
            "direct",
            "reduce buffering",
            0,
            T::CONST,
            V::Int(i64::from(AVIO_FLAG_DIRECT)),
            IMIN,
            IMAX,
            D | E,
        )
        .unit("avioflags"),
    );
    o.push(opt(
        "probesize",
        "set probing size",
        std::mem::offset_of!(F, probesize),
        T::INT64,
        V::Int(5_000_000),
        32.0,
        I64MAX,
        D,
    ));
    o.push(opt(
        "formatprobesize",
        "number of bytes to probe file format",
        std::mem::offset_of!(F, format_probesize),
        T::INT,
        V::Int(1 << 20),
        0.0,
        (i32::MAX - 1) as f64,
        D,
    ));
    o.push(opt(
        "packetsize",
        "set packet size",
        std::mem::offset_of!(F, packet_size),
        T::INT,
        V::Int(0),
        0.0,
        IMAX,
        E,
    ));
    o.push(
        opt(
            "fflags",
            "",
            std::mem::offset_of!(F, flags),
            T::FLAGS,
            V::Int(i64::from(avfmt_flags::AUTO_BSF)),
            IMIN,
            IMAX,
            D | E,
        )
        .unit("fflags"),
    );
    o.push(
        opt(
            "flush_packets",
            "reduce the latency by flushing out packets immediately",
            0,
            T::CONST,
            V::Int(i64::from(avfmt_flags::FLUSH_PACKETS)),
            IMIN,
            IMAX,
            E,
        )
        .unit("fflags"),
    );
    o.push(
        opt(
            "ignidx",
            "ignore index",
            0,
            T::CONST,
            V::Int(i64::from(avfmt_flags::IGNIDX)),
            IMIN,
            IMAX,
            D,
        )
        .unit("fflags"),
    );
    o.push(
        opt(
            "genpts",
            "generate pts",
            0,
            T::CONST,
            V::Int(i64::from(avfmt_flags::GENPTS)),
            IMIN,
            IMAX,
            D,
        )
        .unit("fflags"),
    );
    o.push(
        opt(
            "nofillin",
            "do not fill in missing values that can be exactly calculated",
            0,
            T::CONST,
            V::Int(i64::from(avfmt_flags::NOFILLIN)),
            IMIN,
            IMAX,
            D,
        )
        .unit("fflags"),
    );
    o.push(
        opt(
            "noparse",
            "disable AVParsers, this needs nofillin too",
            0,
            T::CONST,
            V::Int(i64::from(avfmt_flags::NOPARSE)),
            IMIN,
            IMAX,
            D,
        )
        .unit("fflags"),
    );
    o.push(
        opt(
            "igndts",
            "ignore dts",
            0,
            T::CONST,
            V::Int(i64::from(avfmt_flags::IGNDTS)),
            IMIN,
            IMAX,
            D,
        )
        .unit("fflags"),
    );
    o.push(
        opt(
            "discardcorrupt",
            "discard corrupted frames",
            0,
            T::CONST,
            V::Int(i64::from(avfmt_flags::DISCARD_CORRUPT)),
            IMIN,
            IMAX,
            D,
        )
        .unit("fflags"),
    );
    o.push(
        opt(
            "sortdts",
            "try to interleave outputted packets by dts",
            0,
            T::CONST,
            V::Int(i64::from(avfmt_flags::SORT_DTS)),
            IMIN,
            IMAX,
            D,
        )
        .unit("fflags"),
    );
    o.push(
        opt(
            "fastseek",
            "fast but inaccurate seeks",
            0,
            T::CONST,
            V::Int(i64::from(avfmt_flags::FAST_SEEK)),
            IMIN,
            IMAX,
            D,
        )
        .unit("fflags"),
    );
    o.push(
        opt(
            "nobuffer",
            "reduce the latency introduced by optional buffering",
            0,
            T::CONST,
            V::Int(i64::from(avfmt_flags::NOBUFFER)),
            0.0,
            IMAX,
            D,
        )
        .unit("fflags"),
    );
    o.push(
        opt(
            "bitexact",
            "do not write random/volatile data",
            0,
            T::CONST,
            V::Int(i64::from(avfmt_flags::BITEXACT)),
            0.0,
            0.0,
            E,
        )
        .unit("fflags"),
    );
    o.push(
        opt(
            "autobsf",
            "add needed bsfs automatically",
            0,
            T::CONST,
            V::Int(i64::from(avfmt_flags::AUTO_BSF)),
            0.0,
            0.0,
            E,
        )
        .unit("fflags"),
    );
    o.push(
        opt(
            "legacy_id3v2_comm_keys",
            "also export id3v2 COMM descriptors as bare metadata keys",
            0,
            T::CONST,
            V::Int(i64::from(AVFMT_FLAG_LEGACY_ID3V2_COMM_KEYS)),
            0.0,
            0.0,
            D | AV_OPT_FLAG_DEPRECATED,
        )
        .unit("fflags"),
    );
    o.push(opt(
        "seek2any",
        "allow seeking to non-keyframes on demuxer level when supported",
        std::mem::offset_of!(F, seek2any),
        T::BOOL,
        V::Int(0),
        0.0,
        1.0,
        D,
    ));
    o.push(opt(
        "analyzeduration",
        "specify how many microseconds are analyzed to probe the input",
        std::mem::offset_of!(F, max_analyze_duration),
        T::INT64,
        V::Int(0),
        0.0,
        I64MAX,
        D,
    ));
    o.push(opt(
        "cryptokey",
        "decryption key",
        std::mem::offset_of!(F, key),
        T::BINARY,
        V::Str(None),
        0.0,
        0.0,
        D,
    ));
    o.push(opt(
        "indexmem",
        "max memory used for timestamp index (per stream)",
        std::mem::offset_of!(F, max_index_size),
        T::INT,
        V::Int(1 << 20),
        0.0,
        IMAX,
        D,
    ));
    o.push(opt(
        "rtbufsize",
        "max memory used for buffering real-time frames",
        std::mem::offset_of!(F, max_picture_buffer),
        T::INT,
        V::Int(3_041_280),
        0.0,
        IMAX,
        D,
    ));
    o.push(
        opt(
            "fdebug",
            "print specific debug info",
            std::mem::offset_of!(F, debug),
            T::FLAGS,
            V::Int(0),
            0.0,
            IMAX,
            E | D,
        )
        .unit("fdebug"),
    );
    o.push(
        opt(
            "ts",
            "",
            0,
            T::CONST,
            V::Int(i64::from(AV_FDEBUG_TS)),
            IMIN,
            IMAX,
            E | D,
        )
        .unit("fdebug"),
    );
    o.push(
        opt(
            "id3v2",
            "",
            0,
            T::CONST,
            V::Int(i64::from(AV_FDEBUG_ID3V2)),
            IMIN,
            IMAX,
            E | D,
        )
        .unit("fdebug"),
    );
    o.push(opt(
        "max_delay",
        "maximum muxing or demuxing delay in microseconds",
        std::mem::offset_of!(F, max_delay),
        T::INT,
        V::Int(-1),
        -1.0,
        IMAX,
        E | D,
    ));
    o.push(opt(
        "start_time_realtime",
        "wall-clock time when stream begins (PTS==0)",
        std::mem::offset_of!(F, start_time_realtime),
        T::INT64,
        V::Int(rustmpeg_util::AV_NOPTS_VALUE),
        I64MIN,
        I64MAX,
        E,
    ));
    o.push(opt(
        "fpsprobesize",
        "number of frames used to probe fps",
        std::mem::offset_of!(F, fps_probe_size),
        T::INT,
        V::Int(-1),
        -1.0,
        (i32::MAX - 1) as f64,
        D,
    ));
    o.push(opt(
        "audio_preload",
        "microseconds by which audio packets should be interleaved earlier",
        std::mem::offset_of!(F, audio_preload),
        T::INT,
        V::Int(0),
        0.0,
        (i32::MAX - 1) as f64,
        E,
    ));
    o.push(opt(
        "chunk_duration",
        "microseconds for each chunk",
        std::mem::offset_of!(F, max_chunk_duration),
        T::INT,
        V::Int(0),
        0.0,
        (i32::MAX - 1) as f64,
        E,
    ));
    o.push(opt(
        "chunk_size",
        "size in bytes for each chunk",
        std::mem::offset_of!(F, max_chunk_size),
        T::INT,
        V::Int(0),
        0.0,
        (i32::MAX - 1) as f64,
        E,
    ));
    o.push(
        opt(
            "f_err_detect",
            "set error detection flags (deprecated; use err_detect, save via avconv)",
            std::mem::offset_of!(F, error_recognition),
            T::FLAGS,
            V::Int(AV_EF_CRCCHECK),
            IMIN,
            IMAX,
            D,
        )
        .unit("err_detect"),
    );
    o.push(
        opt(
            "err_detect",
            "set error detection flags",
            std::mem::offset_of!(F, error_recognition),
            T::FLAGS,
            V::Int(AV_EF_CRCCHECK),
            IMIN,
            IMAX,
            D,
        )
        .unit("err_detect"),
    );
    o.push(
        opt(
            "crccheck",
            "verify embedded CRCs",
            0,
            T::CONST,
            V::Int(AV_EF_CRCCHECK),
            IMIN,
            IMAX,
            D,
        )
        .unit("err_detect"),
    );
    o.push(
        opt(
            "bitstream",
            "detect bitstream specification deviations",
            0,
            T::CONST,
            V::Int(AV_EF_BITSTREAM),
            IMIN,
            IMAX,
            D,
        )
        .unit("err_detect"),
    );
    o.push(
        opt(
            "buffer",
            "detect improper bitstream length",
            0,
            T::CONST,
            V::Int(AV_EF_BUFFER),
            IMIN,
            IMAX,
            D,
        )
        .unit("err_detect"),
    );
    o.push(
        opt(
            "explode",
            "abort decoding on minor error detection",
            0,
            T::CONST,
            V::Int(AV_EF_EXPLODE),
            IMIN,
            IMAX,
            D,
        )
        .unit("err_detect"),
    );
    o.push(
        opt(
            "ignore_err",
            "ignore errors",
            0,
            T::CONST,
            V::Int(AV_EF_IGNORE_ERR),
            IMIN,
            IMAX,
            D,
        )
        .unit("err_detect"),
    );
    o.push(opt("careful", "consider things that violate the spec, are fast to check and have not been seen in the wild as errors", 0, T::CONST, V::Int(AV_EF_CAREFUL), IMIN, IMAX, D).unit("err_detect"));
    o.push(
        opt(
            "compliant",
            "consider all spec non compliancies as errors",
            0,
            T::CONST,
            V::Int(AV_EF_COMPLIANT | AV_EF_CAREFUL),
            IMIN,
            IMAX,
            D,
        )
        .unit("err_detect"),
    );
    o.push(
        opt(
            "aggressive",
            "consider things that a sane encoder shouldn't do as an error",
            0,
            T::CONST,
            V::Int(AV_EF_AGGRESSIVE | AV_EF_COMPLIANT | AV_EF_CAREFUL),
            IMIN,
            IMAX,
            D,
        )
        .unit("err_detect"),
    );
    o.push(opt(
        "use_wallclock_as_timestamps",
        "use wallclock as timestamps",
        std::mem::offset_of!(F, use_wallclock_as_timestamps),
        T::BOOL,
        V::Int(0),
        0.0,
        1.0,
        D,
    ));
    o.push(opt(
        "skip_initial_bytes",
        "set number of bytes to skip before reading header and frames",
        std::mem::offset_of!(F, skip_initial_bytes),
        T::INT64,
        V::Int(0),
        0.0,
        (i64::MAX - 1) as f64,
        D,
    ));
    o.push(opt(
        "correct_ts_overflow",
        "correct single timestamp overflows",
        std::mem::offset_of!(F, correct_ts_overflow),
        T::BOOL,
        V::Int(1),
        0.0,
        1.0,
        D,
    ));
    o.push(opt(
        "flush_packets",
        "enable flushing of the I/O context after each packet",
        std::mem::offset_of!(F, flush_packets),
        T::INT,
        V::Int(-1),
        -1.0,
        1.0,
        E,
    ));
    o.push(opt(
        "metadata_header_padding",
        "set number of bytes to be written as padding in a metadata header",
        std::mem::offset_of!(F, metadata_header_padding),
        T::INT,
        V::Int(-1),
        -1.0,
        IMAX,
        E,
    ));
    o.push(opt(
        "output_ts_offset",
        "set output timestamp offset",
        std::mem::offset_of!(F, output_ts_offset),
        T::DURATION,
        V::Int(0),
        I64MIN,
        I64MAX,
        E,
    ));
    o.push(opt(
        "max_interleave_delta",
        "maximum buffering duration for interleaving",
        std::mem::offset_of!(F, max_interleave_delta),
        T::INT64,
        V::Int(10_000_000),
        0.0,
        I64MAX,
        E,
    ));
    o.push(
        opt(
            "f_strict",
            "how strictly to follow the standards (deprecated; use strict, save via avconv)",
            std::mem::offset_of!(F, strict_std_compliance),
            T::INT,
            V::Int(0),
            IMIN,
            IMAX,
            D | E,
        )
        .unit("strict"),
    );
    o.push(
        opt(
            "strict",
            "how strictly to follow the standards",
            std::mem::offset_of!(F, strict_std_compliance),
            T::INT,
            V::Int(0),
            IMIN,
            IMAX,
            D | E,
        )
        .unit("strict"),
    );
    o.push(
        opt(
            "very",
            "strictly conform to a older more strict version of the spec or reference software",
            0,
            T::CONST,
            V::Int(FF_COMPLIANCE_VERY_STRICT),
            IMIN,
            IMAX,
            D | E,
        )
        .unit("strict"),
    );
    o.push(
        opt(
            "strict",
            "strictly conform to all the things in the spec no matter what the consequences",
            0,
            T::CONST,
            V::Int(FF_COMPLIANCE_STRICT),
            IMIN,
            IMAX,
            D | E,
        )
        .unit("strict"),
    );
    o.push(
        opt(
            "normal",
            "",
            0,
            T::CONST,
            V::Int(FF_COMPLIANCE_NORMAL),
            IMIN,
            IMAX,
            D | E,
        )
        .unit("strict"),
    );
    o.push(
        opt(
            "unofficial",
            "allow unofficial extensions",
            0,
            T::CONST,
            V::Int(FF_COMPLIANCE_UNOFFICIAL),
            IMIN,
            IMAX,
            D | E,
        )
        .unit("strict"),
    );
    o.push(
        opt(
            "experimental",
            "allow non-standardized experimental variants",
            0,
            T::CONST,
            V::Int(FF_COMPLIANCE_EXPERIMENTAL),
            IMIN,
            IMAX,
            D | E,
        )
        .unit("strict"),
    );
    o.push(opt(
        "max_ts_probe",
        "maximum number of packets to read while waiting for the first timestamp",
        std::mem::offset_of!(F, max_ts_probe),
        T::INT,
        V::Int(50),
        0.0,
        IMAX,
        D,
    ));
    o.push(
        opt(
            "avoid_negative_ts",
            "shift timestamps so they start at 0",
            std::mem::offset_of!(F, avoid_negative_ts),
            T::INT,
            V::Int(-1),
            -1.0,
            2.0,
            E,
        )
        .unit("avoid_negative_ts"),
    );
    o.push(
        opt(
            "auto",
            "enabled when required by target format",
            0,
            T::CONST,
            V::Int(i64::from(AVFMT_AVOID_NEG_TS_AUTO)),
            IMIN,
            IMAX,
            E,
        )
        .unit("avoid_negative_ts"),
    );
    o.push(
        opt(
            "disabled",
            "do not change timestamps",
            0,
            T::CONST,
            V::Int(i64::from(AVFMT_AVOID_NEG_TS_DISABLED)),
            IMIN,
            IMAX,
            E,
        )
        .unit("avoid_negative_ts"),
    );
    o.push(
        opt(
            "make_non_negative",
            "shift timestamps so they are non negative",
            0,
            T::CONST,
            V::Int(i64::from(AVFMT_AVOID_NEG_TS_MAKE_NON_NEGATIVE)),
            IMIN,
            IMAX,
            E,
        )
        .unit("avoid_negative_ts"),
    );
    o.push(
        opt(
            "make_zero",
            "shift timestamps so they start at 0",
            0,
            T::CONST,
            V::Int(i64::from(AVFMT_AVOID_NEG_TS_MAKE_ZERO)),
            IMIN,
            IMAX,
            E,
        )
        .unit("avoid_negative_ts"),
    );
    o.push(opt(
        "dump_separator",
        "set information dump field separator",
        std::mem::offset_of!(F, dump_separator),
        T::STRING,
        V::Str(Some(", ".to_string())),
        0.0,
        0.0,
        D | E,
    ));
    o.push(opt(
        "codec_whitelist",
        "List of decoders that are allowed to be used",
        std::mem::offset_of!(F, codec_whitelist),
        T::STRING,
        V::Str(None),
        0.0,
        0.0,
        D,
    ));
    o.push(opt(
        "format_whitelist",
        "List of demuxers that are allowed to be used",
        std::mem::offset_of!(F, format_whitelist),
        T::STRING,
        V::Str(None),
        0.0,
        0.0,
        D,
    ));
    o.push(opt(
        "protocol_whitelist",
        "List of protocols that are allowed to be used",
        std::mem::offset_of!(F, protocol_whitelist),
        T::STRING,
        V::Str(None),
        0.0,
        0.0,
        D,
    ));
    o.push(opt(
        "protocol_blacklist",
        "List of protocols that are not allowed to be used",
        std::mem::offset_of!(F, protocol_blacklist),
        T::STRING,
        V::Str(None),
        0.0,
        0.0,
        D,
    ));
    o.push(opt(
        "max_streams",
        "maximum number of streams",
        std::mem::offset_of!(F, max_streams),
        T::INT,
        V::Int(1000),
        0.0,
        IMAX,
        D,
    ));
    o.push(opt(
        "skip_estimate_duration_from_pts",
        "skip duration calculation in estimate_timings_from_pts",
        std::mem::offset_of!(F, skip_estimate_duration_from_pts),
        T::BOOL,
        V::Int(0),
        0.0,
        1.0,
        D,
    ));
    o.push(opt(
        "max_probe_packets",
        "Maximum number of packets to probe a codec",
        std::mem::offset_of!(F, max_probe_packets),
        T::INT,
        V::Int(2500),
        0.0,
        IMAX,
        D,
    ));
    o.push(opt("duration_probesize", "Maximum number of bytes to probe the durations of the streams in estimate_timings_from_pts", std::mem::offset_of!(F, duration_probesize), T::INT64, V::Int(0), 0.0, I64MAX, D));
    o.push(opt(
        "recursion_limit",
        "Maximum number of times a demuxer can recursively be opened",
        std::mem::offset_of!(F, recursion_limit),
        T::INT,
        V::Int(10),
        0.0,
        IMAX,
        D,
    ));

    o
}

/// `stream_options[]`: the `DISPOSITION_OPT(AVStream)` expansion followed by
/// the `discard` option and its `avdiscard` constants.
#[must_use]
pub fn stream_options() -> Vec<AVOption> {
    use AVOptionType as T;
    use OptDefaultValue as V;
    use disposition as P;

    let disp_off = std::mem::offset_of!(AVStreamOptFields, disposition);
    let discard_off = std::mem::offset_of!(AVStreamOptFields, discard);

    let mut o = Vec::new();
    // C: { "disposition", NULL, offsetof(ctx, disposition), AV_OPT_TYPE_FLAGS,
    //      { .i64 = 0 }, .flags = AV_OPT_FLAG_ENCODING_PARAM, .unit = "disposition" }
    // -- min/max are omitted, hence 0.
    o.push(
        opt(
            "disposition",
            "",
            disp_off,
            T::FLAGS,
            V::Int(0),
            0.0,
            0.0,
            E,
        )
        .unit("disposition"),
    );
    for (name, value) in [
        ("default", P::DEFAULT),
        ("dub", P::DUB),
        ("original", P::ORIGINAL),
        ("comment", P::COMMENT),
        ("lyrics", P::LYRICS),
        ("karaoke", P::KARAOKE),
        ("forced", P::FORCED),
        ("hearing_impaired", P::HEARING_IMPAIRED),
        ("visual_impaired", P::VISUAL_IMPAIRED),
        ("clean_effects", P::CLEAN_EFFECTS),
        ("attached_pic", P::ATTACHED_PIC),
        ("timed_thumbnails", P::TIMED_THUMBNAILS),
        ("non_diegetic", P::NON_DIEGETIC),
        ("captions", P::CAPTIONS),
        ("descriptions", P::DESCRIPTIONS),
        ("metadata", P::METADATA),
        ("dependent", P::DEPENDENT),
        ("still_image", P::STILL_IMAGE),
        ("multilayer", P::MULTILAYER),
    ] {
        o.push(
            opt(name, "", 0, T::CONST, V::Int(i64::from(value)), 0.0, 0.0, E).unit("disposition"),
        );
    }

    o.push(
        opt(
            "discard",
            "",
            discard_off,
            T::INT,
            V::Int(AVDISCARD_DEFAULT),
            IMIN,
            IMAX,
            D,
        )
        .unit("avdiscard"),
    );
    for (name, value) in [
        ("none", AVDISCARD_NONE),
        ("default", AVDISCARD_DEFAULT),
        ("noref", AVDISCARD_NONREF),
        ("bidir", AVDISCARD_BIDIR),
        ("nointra", AVDISCARD_NONINTRA),
        ("nokey", AVDISCARD_NONKEY),
        ("all", AVDISCARD_ALL),
    ] {
        o.push(opt(name, "", 0, T::CONST, V::Int(value), 0.0, 0.0, D).unit("avdiscard"));
    }

    o
}

/// `avformat_get_class()`: the `AVFormatContext` class. `item_name` and
/// `get_category` are skipped (see module docs); the category is the C
/// default `AV_CLASS_CATEGORY_MUXER`.
#[must_use]
pub fn avformat_get_class() -> AVClass {
    let mut class = AVClass::with_options("AVFormatContext", avformat_options());
    class.category = rustmpeg_util::opt::class_category::MUXER;
    class
}

/// `av_stream_get_class()`: the `AVStream` class.
#[must_use]
pub fn av_stream_get_class() -> AVClass {
    AVClass::with_options("AVStream", stream_options())
}

/// `avformat_alloc_context()`: allocate the AVFormatContext and apply the
/// option defaults (`av_opt_set_defaults`). Returns the AVOptions object.
#[must_use]
pub fn avformat_alloc_context() -> OptObject {
    let class = Arc::new(avformat_get_class());
    let mut obj = OptObject::with_size(class, std::mem::size_of::<AVFormatContextOptFields>());
    av_opt_set_defaults(&mut obj);
    obj
}

/// The AVStream analogue of [`avformat_alloc_context`] (`avformat_new_stream`
/// sets the stream defaults).
#[must_use]
pub fn avformat_alloc_stream() -> OptObject {
    let class = Arc::new(av_stream_get_class());
    let mut obj = OptObject::with_size(class, std::mem::size_of::<AVStreamOptFields>());
    av_opt_set_defaults(&mut obj);
    obj
}

/// `format_to_name()`: `name`, else the input format name, else the output
/// format name, else the class name.
#[must_use]
pub fn format_to_name(
    name: Option<&str>,
    iformat: Option<&str>,
    oformat: Option<&str>,
    class_name: &str,
) -> String {
    if let Some(name) = name {
        name.to_string()
    } else if let Some(iformat) = iformat {
        iformat.to_string()
    } else if let Some(oformat) = oformat {
        oformat.to_string()
    } else {
        class_name.to_string()
    }
}

/// `get_category()`: demuxer when an input format is set, muxer otherwise.
#[must_use]
pub fn get_category(iformat: Option<&str>) -> i32 {
    if iformat.is_some() {
        rustmpeg_util::opt::class_category::DEMUXER
    } else {
        rustmpeg_util::opt::class_category::MUXER
    }
}

/// `option_is_disposition()`.
fn option_is_disposition(opt: &AVOption) -> bool {
    opt.type_ == AVOptionType::CONST && opt.unit.as_deref() == Some("disposition")
}

/// `av_disposition_from_string()`: value of the named disposition, or
/// `AVERROR(EINVAL)`.
#[must_use]
pub fn av_disposition_from_string(disp: &str) -> i32 {
    for opt in stream_options() {
        if option_is_disposition(&opt) && disp == opt.name {
            return opt.default_val.as_i64() as i32;
        }
    }
    rustmpeg_util::error::averror(22)
}

/// `av_disposition_to_string()`: name of the lowest set bit, `None` (C NULL)
/// when `disposition <= 0` or the bit is unknown.
///
/// C returns `const char *` pointing at the static option name; the port
/// returns an owned `String` because `AVOption::name` is a `String`.
#[must_use]
pub fn av_disposition_to_string(disposition: i32) -> Option<String> {
    if disposition <= 0 {
        return None;
    }
    let val = 1i32 << ff_ctz(disposition as u32);
    for opt in stream_options() {
        if option_is_disposition(&opt) && opt.default_val.as_i64() as i32 == val {
            return Some(opt.name);
        }
    }
    None
}
