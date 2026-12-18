//! `libavutil/opt.c` + `opt.h`: the AVOption / AVClass system.
//!
//! Literal port of FFmpeg 9.1 `libavutil/opt.c` (2897 lines). The C model of an
//! "AVOptions-enabled struct" is preserved: an [`OptObject`] owns a byte
//! buffer (`void *obj` in C) sized from its [`AVClass`] option offsets plus a
//! side map for the pointer-typed fields (`char *`, binary pointer + length,
//! `AVDictionary *`, `AVChannelLayout`), so two options that share an offset
//! alias exactly like in C and every `offset` quirk is reproduced.
//!
//! # Coverage
//!
//! Every public function of opt.c is ported: `av_opt_next`, `av_opt_set` and
//! the `av_opt_set_*` family, `av_opt_get` and the `av_opt_get_*` family,
//! `av_opt_eval_*`, `av_opt_find`/`av_opt_find2`, `av_opt_child_next`,
//! `av_opt_child_class_iterate`, `av_opt_set_defaults`/`av_opt_set_defaults2`,
//! `av_set_options_string`, `av_opt_get_key_value`, `av_opt_set_from_string`,
//! `av_opt_free`, `av_opt_set_dict`/`av_opt_set_dict2`, `av_opt_copy`,
//! `av_opt_query_ranges`/`av_opt_query_ranges_default`/`av_opt_freep_ranges`,
//! `av_opt_is_set_to_default`/`av_opt_is_set_to_default_by_name`,
//! `av_opt_serialize`/`av_opt_show2`, array options (`AV_OPT_TYPE_FLAG_ARRAY`,
//! `av_opt_get_array_size`, `av_opt_get_array`, `av_opt_set_array`) and
//! `av_opt_flag_is_set`.
//!
//! `AVDictionary` (dict.c) is implemented here as [`AVDictionary`] because
//! opt.c and frame.c's metadata field need it; `av_dict_get_string` uses the
//! `bprint.c` port in [`crate::bprint`].
//!
//! # Rust model
//!
//! * `AVOption.default_val` is a tagged [`OptDefaultValue`] instead of a C
//!   union. The C accessors `DEFAULT_NUMVAL` are reproduced by
//!   [`AVOption::default_numval`] (integer types read the integer member,
//!   floating types the double member).
//! * `AVClass.option` is a `Vec<AVOption>` (the C NULL terminator is
//!   implicit) and objects hold `Arc<AVClass>`.
//! * `AVClass.child_next` is modeled by the [`OptObject::children`] list:
//!   children are attached explicitly, which is exactly what a C
//!   `child_next()` callback enumerates.
//! * Functions taking `void *obj` take `&OptObject`/`&mut OptObject`;
//!   functions returning `int` return `i32` with the exact AVERROR codes.
//! * Raw-pointer out parameters of array get/set are modeled by
//!   [`ArrayOut`]/[`ArrayIn`].
//!
//! # Verification
//!
//! `tests/oracle_opt.rs` reconstructs 258 option groups (option line plus its
//! named-constant lines) from the verbatim `ffmpeg -h full` text captured in
//! `tests/fixtures/opt_help.txt` (ffmpeg 9.1 gyan build), applies the parsed
//! defaults and compares `av_opt_show2()` output byte for byte - covering
//! every type name, flags column, help string, numeric range and default
//! rendering. Parse results confirmed against real ffmpeg demuxer logs
//! (`-video_size`, `-ch_layout`) are asserted in the unit tests below.
//!
//! # Documented limits
//!
//! * `av_log()` side effects are not reproduced (no log context in this
//!   crate); [`av_opt_show2`] writes the help text to a `fmt::Write` sink
//!   instead, byte-identical to the C log output.
//! * `av_parse_color()` supports the full FFmpeg color table and
//!   `#RRGGBB[AA]`/`0x...`/`@alpha` syntax, except the nondeterministic
//!   `random`/`bikeshed` names, which return `AVERROR(EINVAL)` (they depend
//!   on `av_get_random_seed()`).
//! * `av_parse_time(..., duration=1)` is ported for the duration grammar used
//!   by `AV_OPT_TYPE_DURATION` (`[-]HH:MM:SS[.frac]`, `[-]MM:SS[.frac]`,
//!   `[-]S+[.frac][ms|us|s]`); the wall-clock date grammar is not used by
//!   opt.c and is omitted.
//! * `AV_OPT_TYPE_CHLAYOUT` parsing/describing supports the upstream channel
//!   names, the standard layout name table, masks, "Nc"/"NC"/"N channels" and
//!   custom `FL+FR` lists (see [`crate::frame::AVChannelLayout`]); ambisonic
//!   parsing is limited to the `ambisonic N` form.
//! * C undefined behavior (out-of-range double→int casts, `llrint` of
//!   NaN/inf, reading past a field) is replaced by defined Rust behavior
//!   (saturating casts, zero padding); in-range values are identical.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use crate::error::{averror, AVERROR_OPTION_NOT_FOUND, AVERROR_PATCHWELCOME};
use crate::eval::av_expr_parse_and_eval;
use crate::frame::AVChannelLayout;
use crate::pixfmt::{av_pix_fmt_from_name, av_pix_fmt_name, AV_PIX_FMT_NB};
use crate::rational::{av_cmp_q, av_d2q, av_reduce, AVRational};
use crate::samplefmt::{av_get_sample_fmt, av_get_sample_fmt_name, AV_SAMPLE_FMT_NB};

// ------------------------------------------------------------------ errors

/// `AVERROR(EINVAL)`.
const EINVAL: i32 = averror(22);
/// `AVERROR(ERANGE)`.
const ERANGE: i32 = averror(34);
/// `AVERROR(ENOMEM)`.
const ENOMEM: i32 = averror(12);
/// `AVERROR(ENOSYS)`.
const ENOSYS: i32 = averror(38);

/// `AV_CLASS_STATE_INITIALIZED` (libavutil/log.h).
pub const AV_CLASS_STATE_INITIALIZED: u32 = 1 << 0;

// ---------------------------------------------------------------- AVClass

/// `enum AVClassCategory` (libavutil/log.h, release/9.1).
pub mod class_category {
    pub const NA: i32 = 0;
    pub const INPUT: i32 = 1;
    pub const OUTPUT: i32 = 2;
    pub const MUXER: i32 = 3;
    pub const DEMUXER: i32 = 4;
    pub const ENCODER: i32 = 5;
    pub const DECODER: i32 = 6;
    pub const FILTER: i32 = 7;
    pub const BITSTREAM_FILTER: i32 = 8;
    pub const SWSCALER: i32 = 9;
    pub const SWRESAMPLER: i32 = 10;
    pub const HWDEVICE: i32 = 11;
    pub const DEVICE_VIDEO_OUTPUT: i32 = 40;
    pub const DEVICE_VIDEO_INPUT: i32 = 41;
    pub const DEVICE_AUDIO_OUTPUT: i32 = 42;
    pub const DEVICE_AUDIO_INPUT: i32 = 43;
    pub const DEVICE_OUTPUT: i32 = 44;
    pub const DEVICE_INPUT: i32 = 45;
    pub const NB: i32 = 46;
}

/// `AVClass`: metadata for an AVOptions-enabled struct.
#[derive(Clone)]
pub struct AVClass {
    /// Usually the same name as the context structure type.
    pub class_name: &'static str,
    /// Returns a human-readable name for a context instance.
    pub item_name: Option<fn(&OptObject) -> String>,
    /// The option table (C: NULL-terminated array).
    pub option: Vec<AVOption>,
    /// `LIBAVUTIL_VERSION` with which this structure was created.
    pub version: i32,
    /// Offset of the log level offset field, 0 = none.
    pub log_level_offset_offset: usize,
    /// Offset of the parent log context pointer, 0 = none.
    pub parent_log_context_offset: usize,
    /// `AVClassCategory`.
    pub category: i32,
    /// Custom range callback (`AV_OPT_SEARCH_FAKE_OBJ` object provided).
    pub query_ranges: Option<fn(&OptObject, &str, i32) -> Result<AVOptionRanges, i32>>,
    /// Iterate over the classes of potential children (fake-object search).
    pub child_class_iterate: Option<fn(&mut usize) -> Option<Arc<AVClass>>>,
    /// Offset of the `unsigned` state flags field, 0 = none.
    pub state_flags_offset: usize,
}

impl AVClass {
    /// A class with an empty option table.
    #[must_use]
    pub fn new(class_name: &'static str) -> Self {
        Self {
            class_name,
            item_name: None,
            option: Vec::new(),
            version: 0,
            log_level_offset_offset: 0,
            parent_log_context_offset: 0,
            category: class_category::NA,
            query_ranges: None,
            child_class_iterate: None,
            state_flags_offset: 0,
        }
    }

    /// A class with the given option table.
    #[must_use]
    pub fn with_options(class_name: &'static str, option: Vec<AVOption>) -> Self {
        Self {
            option,
            ..Self::new(class_name)
        }
    }

    /// Smallest byte size that covers every option offset of this class plus
    /// the optional state-flags field (the C containing struct would be at
    /// least this large for the fields the options reference).
    #[must_use]
    pub fn required_size(&self) -> usize {
        let mut size = 8usize;
        for o in &self.option {
            size = size.max(o.offset + o.type_.elem_size());
        }
        if self.state_flags_offset != 0 {
            size = size.max(self.state_flags_offset + 4);
        }
        size
    }

    /// `av_default_item_name`: the class name.
    #[must_use]
    pub fn default_item_name(&self) -> &'static str {
        self.class_name
    }

}

impl fmt::Debug for AVClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AVClass")
            .field("class_name", &self.class_name)
            .field("option", &self.option)
            .field("category", &self.category)
            .finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------- AVOption

/// `enum AVOptionType` as a bit-composed integer (so `AV_OPT_TYPE_FLAG_ARRAY`
/// can be OR-ed onto a base type exactly like in C).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct AVOptionType(pub i32);

impl AVOptionType {
    pub const FLAGS: Self = Self(1);
    pub const INT: Self = Self(2);
    pub const INT64: Self = Self(3);
    pub const DOUBLE: Self = Self(4);
    pub const FLOAT: Self = Self(5);
    pub const STRING: Self = Self(6);
    pub const RATIONAL: Self = Self(7);
    pub const BINARY: Self = Self(8);
    pub const DICT: Self = Self(9);
    pub const UINT64: Self = Self(10);
    pub const CONST: Self = Self(11);
    pub const IMAGE_SIZE: Self = Self(12);
    pub const PIXEL_FMT: Self = Self(13);
    pub const SAMPLE_FMT: Self = Self(14);
    pub const VIDEO_RATE: Self = Self(15);
    pub const DURATION: Self = Self(16);
    pub const COLOR: Self = Self(17);
    pub const BOOL: Self = Self(18);
    pub const CHLAYOUT: Self = Self(19);
    pub const UINT: Self = Self(20);
    /// May be OR-ed onto another type to declare an array option.
    pub const FLAG_ARRAY: Self = Self(1 << 16);

    /// `TYPE_BASE(type)`: strip the array flag.
    #[must_use]
    pub const fn base(self) -> Self {
        Self(self.0 & !Self::FLAG_ARRAY.0)
    }

    /// True when the array flag is set.
    #[must_use]
    pub const fn is_array(self) -> bool {
        self.0 & Self::FLAG_ARRAY.0 != 0
    }

    /// Size in bytes of the C field this type refers to (opt.c
    /// `opt_type_desc[].size`, pointers are 8 bytes like 64-bit C).
    #[must_use]
    pub fn elem_size(self) -> usize {
        match self.base() {
            Self::FLAGS | Self::INT | Self::UINT | Self::PIXEL_FMT | Self::SAMPLE_FMT
            | Self::BOOL | Self::COLOR => 4,
            Self::INT64 | Self::UINT64 | Self::DOUBLE | Self::DURATION | Self::RATIONAL
            | Self::VIDEO_RATE | Self::IMAGE_SIZE => 8,
            Self::FLOAT => 4,
            // Pointer-typed (and AVChannelLayout, opaque-sized) fields.
            Self::STRING | Self::BINARY | Self::DICT | Self::CHLAYOUT => 8,
            Self::CONST => 0,
            _ => 8,
        }
    }

    /// `opt_type_desc[type].name` (None for unlisted types).
    #[must_use]
    pub fn type_name(self) -> Option<&'static str> {
        match self.base() {
            Self::FLAGS => Some("<flags>"),
            Self::INT => Some("<int>"),
            Self::INT64 => Some("<int64>"),
            Self::UINT => Some("<unsigned>"),
            Self::UINT64 => Some("<uint64>"),
            Self::DOUBLE => Some("<double>"),
            Self::FLOAT => Some("<float>"),
            Self::STRING => Some("<string>"),
            Self::RATIONAL => Some("<rational>"),
            Self::BINARY => Some("<binary>"),
            Self::DICT => Some("<dictionary>"),
            Self::IMAGE_SIZE => Some("<image_size>"),
            Self::VIDEO_RATE => Some("<video_rate>"),
            Self::PIXEL_FMT => Some("<pix_fmt>"),
            Self::SAMPLE_FMT => Some("<sample_fmt>"),
            Self::DURATION => Some("<duration>"),
            Self::COLOR => Some("<color>"),
            Self::CHLAYOUT => Some("<channel_layout>"),
            Self::BOOL => Some("<boolean>"),
            _ => None,
        }
    }
}

/// `opt_is_pod()`: true for types stored as plain old data.
fn opt_is_pod(type_: AVOptionType) -> bool {
    matches!(
        type_.base(),
        AVOptionType::FLAGS
            | AVOptionType::INT
            | AVOptionType::INT64
            | AVOptionType::DOUBLE
            | AVOptionType::FLOAT
            | AVOptionType::RATIONAL
            | AVOptionType::UINT64
            | AVOptionType::IMAGE_SIZE
            | AVOptionType::PIXEL_FMT
            | AVOptionType::SAMPLE_FMT
            | AVOptionType::VIDEO_RATE
            | AVOptionType::DURATION
            | AVOptionType::COLOR
            | AVOptionType::BOOL
            | AVOptionType::UINT
    )
}

/// `AVOptionArrayDef` (opt.h).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AVOptionArrayDef {
    /// Default value as serialized by `av_opt_get`.
    pub def: Option<String>,
    /// Minimum number of elements (0 = none).
    pub size_min: u32,
    /// Maximum number of elements (0 = unlimited).
    pub size_max: u32,
    /// Separator, 0 means `,`.
    pub sep: u8,
}

/// The C `AVOption.default_val` union, tagged.
#[derive(Clone, Debug, PartialEq)]
pub enum OptDefaultValue {
    /// `default_val.i64`
    Int(i64),
    /// `default_val.dbl`
    Double(f64),
    /// `default_val.str`
    Str(Option<String>),
    /// `default_val.q`
    Rational(AVRational),
    /// `default_val.arr`
    Array(AVOptionArrayDef),
}

impl Default for OptDefaultValue {
    fn default() -> Self {
        Self::Int(0)
    }
}

impl OptDefaultValue {
    /// `default_val.str` read.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => s.as_deref(),
            _ => None,
        }
    }

    /// `default_val.i64` read.
    #[must_use]
    pub fn as_i64(&self) -> i64 {
        match self {
            Self::Int(v) => *v,
            Self::Double(d) => *d as i64,
            Self::Rational(q) => q.num as i64,
            Self::Str(_) | Self::Array(_) => 0,
        }
    }

    /// `default_val.dbl` read.
    #[must_use]
    pub fn as_dbl(&self) -> f64 {
        match self {
            Self::Double(d) => *d,
            Self::Int(v) => *v as f64,
            Self::Rational(q) => q.num as f64 / q.den as f64,
            Self::Str(_) | Self::Array(_) => 0.0,
        }
    }

    /// `default_val.arr` read.
    #[must_use]
    pub fn as_array(&self) -> Option<&AVOptionArrayDef> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// `AVOption`: one option of a class.
#[derive(Clone, Debug)]
pub struct AVOption {
    /// Option name.
    pub name: String,
    /// Short English help text.
    pub help: String,
    /// Offset in the object where the value is stored (0 for named constants).
    pub offset: usize,
    /// Option type (may carry `FLAG_ARRAY`).
    pub type_: AVOptionType,
    /// Default value (C union member depends on `type_`).
    pub default_val: OptDefaultValue,
    /// Minimum valid value.
    pub min: f64,
    /// Maximum valid value.
    pub max: f64,
    /// Combination of `AV_OPT_FLAG_*`.
    pub flags: i32,
    /// Logical unit for this option and its named constants.
    pub unit: Option<String>,
}

impl AVOption {
    /// An option with the given fields and an unbounded range.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        help: impl Into<String>,
        offset: usize,
        type_: AVOptionType,
        default_val: OptDefaultValue,
    ) -> Self {
        Self {
            name: name.into(),
            help: help.into(),
            offset,
            type_: type_,
            default_val,
            min: f64::MIN,
            max: f64::MAX,
            flags: 0,
            unit: None,
        }
    }

    /// `AV_OPT_TYPE_INT` option with the given default and range.
    #[must_use]
    pub fn int(name: &str, help: &str, offset: usize, default: i64) -> Self {
        Self::new(name, help, offset, AVOptionType::INT, OptDefaultValue::Int(default))
            .range(i32::MIN as f64, i32::MAX as f64)
    }

    /// `AV_OPT_TYPE_INT64` option.
    #[must_use]
    pub fn int64(name: &str, help: &str, offset: usize, default: i64) -> Self {
        Self::new(name, help, offset, AVOptionType::INT64, OptDefaultValue::Int(default))
            .range(i64::MIN as f64, i64::MAX as f64)
    }

    /// `AV_OPT_TYPE_STRING` option.
    #[must_use]
    pub fn string(name: &str, help: &str, offset: usize, default: Option<&str>) -> Self {
        Self::new(
            name,
            help,
            offset,
            AVOptionType::STRING,
            OptDefaultValue::Str(default.map(str::to_string)),
        )
    }

    /// `AV_OPT_TYPE_BOOL` option (range 0..1 like the upstream tables).
    #[must_use]
    pub fn boolean(name: &str, help: &str, offset: usize, default: i64) -> Self {
        Self::new(name, help, offset, AVOptionType::BOOL, OptDefaultValue::Int(default)).range(0.0, 1.0)
    }

    /// `AV_OPT_TYPE_FLAGS` option belonging to `unit`.
    #[must_use]
    pub fn flags(name: &str, help: &str, offset: usize, default: i64, unit: &str) -> Self {
        Self::new(name, help, offset, AVOptionType::FLAGS, OptDefaultValue::Int(default))
            .range(0.0, 0xFFFF_FFFFu32 as f64)
            .unit(unit)
    }

    /// `AV_OPT_TYPE_CONST` named constant (offset 0).
    #[must_use]
    pub fn constant(name: &str, help: &str, unit: &str, value: i64) -> Self {
        Self::new(name, help, 0, AVOptionType::CONST, OptDefaultValue::Int(value)).unit(unit)
    }

    /// `AV_OPT_TYPE_RATIONAL` option with a default given as a double.
    #[must_use]
    pub fn rational(name: &str, help: &str, offset: usize, default: f64) -> Self {
        Self::new(
            name,
            help,
            offset,
            AVOptionType::RATIONAL,
            OptDefaultValue::Double(default),
        )
        .range(i32::MIN as f64, i32::MAX as f64)
    }

    /// Set the value range.
    #[must_use]
    pub fn range(mut self, min: f64, max: f64) -> Self {
        self.min = min;
        self.max = max;
        self
    }

    /// Set the option flags.
    #[must_use]
    pub fn flags_bits(mut self, flags: i32) -> Self {
        self.flags = flags;
        self
    }

    /// Set the unit.
    #[must_use]
    pub fn unit(mut self, unit: &str) -> Self {
        self.unit = Some(unit.to_string());
        self
    }

    /// Set the help text.
    #[must_use]
    pub fn help(mut self, help: &str) -> Self {
        self.help = help.to_string();
        self
    }

    /// Turn this option into an array option with the given definition.
    #[must_use]
    pub fn array(mut self, def: AVOptionArrayDef) -> Self {
        self.type_ = AVOptionType(self.type_.0 | AVOptionType::FLAG_ARRAY.0);
        self.default_val = OptDefaultValue::Array(def);
        self
    }

    /// `DEFAULT_NUMVAL(opt)`: integer member for integer-ish types, double
    /// member otherwise.
    #[must_use]
    pub fn default_numval(&self) -> f64 {
        match self.type_ {
            AVOptionType::INT64
            | AVOptionType::UINT64
            | AVOptionType::CONST
            | AVOptionType::FLAGS
            | AVOptionType::UINT
            | AVOptionType::INT => self.default_val.as_i64() as f64,
            _ => self.default_val.as_dbl(),
        }
    }

    /// `default_val.arr`.
    #[must_use]
    pub fn array_def(&self) -> Option<&AVOptionArrayDef> {
        self.default_val.as_array()
    }
}

// ------------------------------------------------------- option flag values

/// `AV_OPT_FLAG_ENCODING_PARAM`.
pub const AV_OPT_FLAG_ENCODING_PARAM: i32 = 1 << 0;
/// `AV_OPT_FLAG_DECODING_PARAM`.
pub const AV_OPT_FLAG_DECODING_PARAM: i32 = 1 << 1;
/// `AV_OPT_FLAG_AUDIO_PARAM`.
pub const AV_OPT_FLAG_AUDIO_PARAM: i32 = 1 << 3;
/// `AV_OPT_FLAG_VIDEO_PARAM`.
pub const AV_OPT_FLAG_VIDEO_PARAM: i32 = 1 << 4;
/// `AV_OPT_FLAG_SUBTITLE_PARAM`.
pub const AV_OPT_FLAG_SUBTITLE_PARAM: i32 = 1 << 5;
/// `AV_OPT_FLAG_EXPORT`.
pub const AV_OPT_FLAG_EXPORT: i32 = 1 << 6;
/// `AV_OPT_FLAG_READONLY`.
pub const AV_OPT_FLAG_READONLY: i32 = 1 << 7;
/// `AV_OPT_FLAG_BSF_PARAM`.
pub const AV_OPT_FLAG_BSF_PARAM: i32 = 1 << 8;
/// `AV_OPT_FLAG_RUNTIME_PARAM`.
pub const AV_OPT_FLAG_RUNTIME_PARAM: i32 = 1 << 15;
/// `AV_OPT_FLAG_FILTERING_PARAM`.
pub const AV_OPT_FLAG_FILTERING_PARAM: i32 = 1 << 16;
/// `AV_OPT_FLAG_DEPRECATED`.
pub const AV_OPT_FLAG_DEPRECATED: i32 = 1 << 17;
/// `AV_OPT_FLAG_CHILD_CONSTS`.
pub const AV_OPT_FLAG_CHILD_CONSTS: i32 = 1 << 18;

/// `AV_OPT_SEARCH_CHILDREN`.
pub const AV_OPT_SEARCH_CHILDREN: i32 = 1 << 0;
/// `AV_OPT_SEARCH_FAKE_OBJ`.
pub const AV_OPT_SEARCH_FAKE_OBJ: i32 = 1 << 1;
/// `AV_OPT_ALLOW_NULL`.
pub const AV_OPT_ALLOW_NULL: i32 = 1 << 2;
/// `AV_OPT_ARRAY_REPLACE`.
pub const AV_OPT_ARRAY_REPLACE: i32 = 1 << 3;
/// `AV_OPT_MULTI_COMPONENT_RANGE`.
pub const AV_OPT_MULTI_COMPONENT_RANGE: i32 = 1 << 12;

/// `AV_OPT_SERIALIZE_SKIP_DEFAULTS`.
pub const AV_OPT_SERIALIZE_SKIP_DEFAULTS: i32 = 0x0000_0001;
/// `AV_OPT_SERIALIZE_OPT_FLAGS_EXACT`.
pub const AV_OPT_SERIALIZE_OPT_FLAGS_EXACT: i32 = 0x0000_0002;
/// `AV_OPT_SERIALIZE_SEARCH_CHILDREN`.
pub const AV_OPT_SERIALIZE_SEARCH_CHILDREN: i32 = 0x0000_0004;
/// `AV_OPT_SERIALIZE_OPT_FLAGS_EXCLUDE`.
pub const AV_OPT_SERIALIZE_OPT_FLAGS_EXCLUDE: i32 = 0x0000_0008;

/// `AV_OPT_FLAG_IMPLICIT_KEY` (opt.h `enum`).
pub const AV_OPT_FLAG_IMPLICIT_KEY: u32 = 1;

// ------------------------------------------------------------ AVDictionary
//
// Port of the `libavutil/dict.c` subset that opt.c uses (and that frame.c's
// metadata field needs): an ordered entry list that allows duplicate keys.

/// `AV_DICT_MATCH_CASE`.
pub const AV_DICT_MATCH_CASE: i32 = 1;
/// `AV_DICT_IGNORE_SUFFIX`.
pub const AV_DICT_IGNORE_SUFFIX: i32 = 2;
/// `AV_DICT_DONT_STRDUP_KEY` (no-op in Rust: keys are owned values).
pub const AV_DICT_DONT_STRDUP_KEY: i32 = 4;
/// `AV_DICT_DONT_STRDUP_VAL` (no-op in Rust: values are owned).
pub const AV_DICT_DONT_STRDUP_VAL: i32 = 8;
/// `AV_DICT_DONT_OVERWRITE`.
pub const AV_DICT_DONT_OVERWRITE: i32 = 16;
/// `AV_DICT_APPEND`.
pub const AV_DICT_APPEND: i32 = 32;
/// `AV_DICT_MULTIKEY`.
pub const AV_DICT_MULTIKEY: i32 = 64;
/// `AV_DICT_DEDUP`.
pub const AV_DICT_DEDUP: i32 = 128;

/// `AVDictionaryEntry`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AVDictionaryEntry {
    /// Entry key.
    pub key: String,
    /// Entry value (`NULL` in C when the key was set without a value).
    pub value: Option<String>,
}

/// `AVDictionary`: an ordered list of key/value entries.
#[derive(Clone, Debug, Default)]
pub struct AVDictionary {
    entries: Vec<AVDictionaryEntry>,
    /// `duplicate_keys` in dict.c: set when a key was inserted with
    /// MATCH_CASE/IGNORE_SUFFIX/MULTIKEY, which disables the copy fast path.
    duplicate_keys: bool,
}

impl PartialEq for AVDictionary {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}
impl Eq for AVDictionary {}

impl AVDictionary {
    /// The entries in insertion order.
    #[must_use]
    pub fn entries(&self) -> &[AVDictionaryEntry] {
        &self.entries
    }

    /// Number of entries (`av_dict_count`).
    #[must_use]
    pub fn count(&self) -> i32 {
        i32::try_from(self.entries.len()).unwrap_or(i32::MAX)
    }

    /// `av_dict_get` on this dictionary.
    #[must_use]
    pub fn get(
        &self,
        key: &str,
        prev: Option<&AVDictionaryEntry>,
        flags: i32,
    ) -> Option<&AVDictionaryEntry> {
        av_dict_get(Some(self), key, prev, flags)
    }

    /// `av_dict_get_string` with `'='`/`':'` separators.
    #[must_use]
    pub fn to_string_eq_colon(&self) -> String {
        av_dict_get_string(Some(self), '=', ':').unwrap_or_default()
    }
}

/// C `av_toupper` (ASCII only, libavutil/avstring.h).
#[inline]
fn av_toupper(c: u8) -> u8 {
    if c.is_ascii_lowercase() { c ^ 0x20 } else { c }
}

/// C `av_tolower` (ASCII only).
#[inline]
fn av_tolower(c: u8) -> u8 {
    if c.is_ascii_uppercase() { c ^ 0x20 } else { c }
}

/// `av_strcasecmp` (ASCII case folding only).
#[must_use]
pub fn av_strcasecmp(a: &str, b: &str) -> i32 {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let mut i = 0;
    loop {
        let c1 = av_tolower(ab.get(i).copied().unwrap_or(0));
        let c2 = av_tolower(bb.get(i).copied().unwrap_or(0));
        i += 1;
        if c1 == 0 || c1 != c2 {
            return i32::from(c1) - i32::from(c2);
        }
    }
}

/// `av_strncasecmp`.
#[must_use]
pub fn av_strncasecmp(a: &str, b: &str, n: usize) -> i32 {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let mut i = 0usize;
    loop {
        let c1 = av_tolower(ab.get(i).copied().unwrap_or(0));
        let c2 = av_tolower(bb.get(i).copied().unwrap_or(0));
        i += 1;
        if !(i < n && c1 != 0 && c1 == c2) {
            return i32::from(c1) - i32::from(c2);
        }
    }
}

/// C `strncmp` over byte slices.
fn c_strncmp(a: &[u8], b: &[u8], n: usize) -> i32 {
    for i in 0..n {
        let ca = a.get(i).copied().unwrap_or(0);
        let cb = b.get(i).copied().unwrap_or(0);
        if ca != cb || ca == 0 {
            return i32::from(ca) - i32::from(cb);
        }
    }
    0
}

/// C whitespace set used by avstring: `WHITESPACES = " \n\t\r"`.
const WHITESPACES: &[u8] = b" \n\t\r";

fn is_whitespace(c: u8) -> bool {
    WHITESPACES.contains(&c)
}

/// `av_match_name`: case-insensitive match against a comma-separated list
/// (entries prefixed with `-` negate).
#[must_use]
pub fn av_match_name(name: &str, names: &str) -> bool {
    let namelen = name.len();
    let mut rest = names;
    while !rest.is_empty() {
        let negate = rest.starts_with('-');
        let end = rest.find(',').unwrap_or(rest.len());
        let start = usize::from(negate);
        let entry = &rest[start..end];
        let len = (end - start).max(namelen);
        if av_strncasecmp(name, entry, len) == 0
            || c_strncmp(b"ALL", entry.as_bytes(), 3.max(end - start)) == 0
        {
            return !negate;
        }
        rest = &rest[end..];
        if rest.starts_with(',') {
            rest = &rest[1..];
        }
    }
    false
}

/// `av_get_token`: extract one token from `buf` starting at `*pos`,
/// terminated by any character of `term`; backslash escapes and single
/// quotes are processed.
#[must_use]
pub fn av_get_token(buf: &str, pos: &mut usize, term: &str) -> String {
    let bytes = buf.as_bytes();
    let mut p = *pos;
    while p < bytes.len() && is_whitespace(bytes[p]) {
        p += 1;
    }
    let mut out: Vec<u8> = Vec::new();
    let mut end = 0usize;
    while p < bytes.len() && !term.as_bytes().contains(&bytes[p]) {
        let c = bytes[p];
        p += 1;
        if c == b'\\' && p < bytes.len() {
            out.push(bytes[p]);
            p += 1;
            end = out.len();
        } else if c == b'\'' {
            while p < bytes.len() && bytes[p] != b'\'' {
                out.push(bytes[p]);
                p += 1;
            }
            if p < bytes.len() {
                p += 1;
                end = out.len();
            }
        } else {
            out.push(c);
        }
    }
    while out.len() > end && out.last().is_some_and(|c| is_whitespace(*c)) {
        out.pop();
    }
    *pos = p;
    String::from_utf8_lossy(&out).into_owned()
}

// -------------------------------------------------------------- C numbers

/// C `strtol`-style prefix parse with the host `long` width
/// (`core::ffi::c_long`): skips leading whitespace, accepts a sign and a
/// base prefix, saturates on overflow exactly like strtol. Returns
/// `(value, end_index)`.
#[must_use]
pub fn c_strtol(s: &str, base: u32) -> (core::ffi::c_long, usize) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let mut negative = false;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        negative = bytes[i] == b'-';
        i += 1;
    }
    let mut base = base;
    if base == 0 || base == 16 {
        // "0x" prefix only counts when followed by a hex digit.
        if i + 1 < bytes.len()
            && bytes[i] == b'0'
            && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
            && bytes.get(i + 2).is_some_and(|c| c.is_ascii_hexdigit())
        {
            i += 2;
            base = 16;
        } else if base == 0 {
            base = if bytes.get(i) == Some(&b'0') { 8 } else { 10 };
        }
    }
    let start_digits = i;
    let mut acc: u128 = 0;
    let mut overflow = false;
    while i < bytes.len() {
        let d = match bytes[i] {
            c @ b'0'..=b'9' => u32::from(c - b'0'),
            c @ (b'a'..=b'z' | b'A'..=b'Z') => u32::from(av_toupper(c) - b'A') + 10,
            _ => break,
        };
        if d >= base {
            break;
        }
        acc = acc.saturating_mul(u128::from(base)).saturating_add(u128::from(d));
        if acc > u128::from(u64::MAX) {
            overflow = true;
        }
        i += 1;
    }
    if i == start_digits {
        return (0, 0);
    }
    let max_pos = core::ffi::c_long::MAX as i128;
    let max_neg = -(core::ffi::c_long::MIN as i128);
    let (limit, neg_limit) = (max_pos as u128, max_neg as u128);
    let mut v: i128 = if negative {
        if acc > neg_limit || overflow {
            core::ffi::c_long::MIN as i128
        } else {
            -(acc as i128)
        }
    } else if acc > limit || overflow {
        core::ffi::c_long::MAX as i128
    } else {
        acc as i128
    };
    if !negative && v == core::ffi::c_long::MIN as i128 {
        v = core::ffi::c_long::MAX as i128;
    }
    (v as core::ffi::c_long, i)
}

/// C `strtoull`-style prefix parse (64-bit unsigned): `(value, end_index,
/// overflow)`. Overflow saturates to `u64::MAX` and reports `true` (the C
/// `errno = ERANGE` case); a leading `-` negates the result like strtoull.
#[must_use]
pub fn c_strtoull_checked(s: &str, base: u32) -> (u64, usize, bool) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let mut negative = false;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        negative = bytes[i] == b'-';
        i += 1;
    }
    let mut base = base;
    if base == 0 || base == 16 {
        if i + 1 < bytes.len()
            && bytes[i] == b'0'
            && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
            && bytes.get(i + 2).is_some_and(|c| c.is_ascii_hexdigit())
        {
            i += 2;
            base = 16;
        } else if base == 0 {
            base = if bytes.get(i) == Some(&b'0') { 8 } else { 10 };
        }
    }
    let start_digits = i;
    let mut acc = 0u64;
    let mut overflow = false;
    while i < bytes.len() {
        let d = match bytes[i] {
            c @ b'0'..=b'9' => u32::from(c - b'0'),
            c @ (b'a'..=b'z' | b'A'..=b'Z') => u32::from(av_toupper(c) - b'A') + 10,
            _ => break,
        };
        if d >= base {
            break;
        }
        let (mul, o1) = acc.overflowing_mul(u64::from(base));
        let (add, o2) = mul.overflowing_add(u64::from(d));
        overflow |= o1 || o2;
        acc = add;
        i += 1;
    }
    if i == start_digits {
        return (0, 0, false);
    }
    if overflow {
        acc = u64::MAX;
    }
    if negative {
        acc = acc.wrapping_neg();
    }
    (acc, i, overflow)
}

/// C `strtoull`-style prefix parse (64-bit unsigned), returns
/// `(value, end_index)`.
#[must_use]
pub fn c_strtoull(s: &str, base: u32) -> (u64, usize) {
    let (v, end, _) = c_strtoull_checked(s, base);
    (v, end)
}

// -------------------------------------------------- av_parse_video_size/rate

/// `VideoSizeAbbr` table from parseutils.c.
const VIDEO_SIZE_ABBRS: &[(&str, i32, i32)] = &[
    ("ntsc", 720, 480),
    ("pal", 720, 576),
    ("qntsc", 352, 240),
    ("qpal", 352, 288),
    ("sntsc", 640, 480),
    ("spal", 768, 576),
    ("film", 352, 240),
    ("ntsc-film", 352, 240),
    ("sqcif", 128, 96),
    ("qcif", 176, 144),
    ("cif", 352, 288),
    ("4cif", 704, 576),
    ("16cif", 1408, 1152),
    ("qqvga", 160, 120),
    ("qvga", 320, 240),
    ("vga", 640, 480),
    ("svga", 800, 600),
    ("xga", 1024, 768),
    ("uxga", 1600, 1200),
    ("qxga", 2048, 1536),
    ("sxga", 1280, 1024),
    ("qsxga", 2560, 2048),
    ("hsxga", 5120, 4096),
    ("wvga", 852, 480),
    ("wxga", 1366, 768),
    ("wsxga", 1600, 1024),
    ("wuxga", 1920, 1200),
    ("woxga", 2560, 1600),
    ("wqhd", 2560, 1440),
    ("wqsxga", 3200, 2048),
    ("wquxga", 3840, 2400),
    ("whsxga", 6400, 4096),
    ("whuxga", 7680, 4800),
    ("cga", 320, 200),
    ("ega", 640, 350),
    ("hd480", 852, 480),
    ("hd720", 1280, 720),
    ("hd1080", 1920, 1080),
    ("quadhd", 2560, 1440),
    ("2k", 2048, 1080),
    ("2kdci", 2048, 1080),
    ("2kflat", 1998, 1080),
    ("2kscope", 2048, 858),
    ("4k", 4096, 2160),
    ("4kdci", 4096, 2160),
    ("4kflat", 3996, 2160),
    ("4kscope", 4096, 1716),
    ("nhd", 640, 360),
    ("hqvga", 240, 160),
    ("wqvga", 400, 240),
    ("fwqvga", 432, 240),
    ("hvga", 480, 320),
    ("qhd", 960, 540),
    ("uhd2160", 3840, 2160),
    ("uhd4320", 7680, 4320),
];

/// `av_parse_video_size`: parse `WxH` or a named abbreviation.
pub fn av_parse_video_size(s: &str) -> Result<(i32, i32), i32> {
    for &(abbr, w, h) in VIDEO_SIZE_ABBRS {
        if abbr == s {
            return Ok((w, h));
        }
    }
    let (w, p) = c_strtol(s, 10);
    let mut pos = p;
    if pos < s.len() {
        pos += 1;
    }
    // C: width = strtol(str, &p, 10); if (*p) p++; height = strtol(p, &p, 10);
    let (h, end) = c_strtol(&s[pos.min(s.len())..], 10);
    let end = pos + end;
    if end < s.len() {
        return Err(EINVAL);
    }
    let (w, h) = (w as i32, h as i32);
    if w <= 0 || h <= 0 {
        return Err(EINVAL);
    }
    Ok((w, h))
}

/// `VideoRateAbbr` table from parseutils.c.
const VIDEO_RATE_ABBRS: &[(&str, i32, i32)] = &[
    ("ntsc", 30000, 1001),
    ("pal", 25, 1),
    ("qntsc", 30000, 1001),
    ("qpal", 25, 1),
    ("sntsc", 30000, 1001),
    ("spal", 25, 1),
    ("film", 24, 1),
    ("ntsc-film", 24000, 1001),
];

/// `av_parse_ratio(q, str, max, ...)` with quiet logging.
pub fn av_parse_ratio(s: &str, max: i32) -> Result<AVRational, i32> {
    // sscanf(str, "%d:%d%c", ...) == 2
    let scan = scan_colon_ratio(s);
    if let Some((num, den)) = scan {
        let (n, d, _) = av_reduce(num as i64, den as i64, max as i64);
        return Ok(AVRational::new(n, d));
    }
    let mut opaque = ();
    let d = av_expr_parse_and_eval(s, &[], &[], &[], &[], &[], &[], &mut opaque)?;
    Ok(av_d2q(d, max))
}

/// C `sscanf(s, "%d:%d%c", &num, &den, &c) == 2`.
fn scan_colon_ratio(s: &str) -> Option<(i32, i32)> {
    scan_ratio_sep(s, b":")
}

/// C `sscanf(s, "%d%*1[<seps>]%d%c", ...) == 2`: an integer, exactly one
/// separator character from `seps`, an integer, and no trailing character.
fn scan_ratio_sep(s: &str, seps: &[u8]) -> Option<(i32, i32)> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let (num, n) = scan_c_int(&s[i..])?;
    i += n;
    if !bytes.get(i).is_some_and(|c| seps.contains(c)) {
        return None;
    }
    i += 1;
    let (den, n) = scan_c_int(&s[i..])?;
    i += n;
    if i < bytes.len() {
        return None; // %c consumed a trailing character -> sscanf returns 3
    }
    Some((num, den))
}

/// C `%d` conversion: optional whitespace, sign, decimal digits.
fn scan_c_int(s: &str) -> Option<(i32, usize)> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let start = i;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    let digits = i;
    let mut v: i64 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        v = v.saturating_mul(10).saturating_add(i64::from(bytes[i] - b'0'));
        i += 1;
    }
    if i == digits {
        return None;
    }
    let v = if bytes[start] == b'-' { -v } else { v };
    Some((v.clamp(i32::MIN as i64, i32::MAX as i64) as i32, i))
}

/// `av_parse_video_rate`: named abbreviation or ratio/expression.
pub fn av_parse_video_rate(s: &str) -> Result<AVRational, i32> {
    for &(abbr, num, den) in VIDEO_RATE_ABBRS {
        if abbr == s {
            return Ok(AVRational::new(num, den));
        }
    }
    let mut rate = av_parse_ratio(s, 1001000)?;
    if rate.num == 0 || rate.den == 0 {
        rate = av_parse_ratio(s, i32::MAX)?;
    }
    if rate.num <= 0 || rate.den <= 0 {
        return Err(EINVAL);
    }
    Ok(rate)
}

/// `av_parse_time(timeval, timestr, duration = 1)`: duration grammar only
/// (the date grammar is not reachable from opt.c). Returns microseconds.
pub fn av_parse_time_duration(s: &str) -> Result<i64, i32> {
    let bytes = s.as_bytes();
    let mut p = 0usize;
    let mut negative = false;
    let mut microseconds: i64 = 0;
    let mut suffix: i64 = 1_000_000;
    if bytes.first() == Some(&b'-') {
        negative = true;
        p += 1;
    }
    // HH:MM:SS (hours %J up to 4 digits, any value)
    let q: usize;
    let mut t: i64;
    if let Some((h, m, sec, np)) = scan_hms(&s[p..]) {
        q = p + np;
        t = i64::from(h) * 3600 + i64::from(m) * 60 + i64::from(sec);
    } else if let Some((m, sec, np)) = scan_ms(&s[p..]) {
        q = p + np;
        t = i64::from(m) * 60 + i64::from(sec);
    } else {
        // strtoll base 10
        let (v, end, range_err) = scan_i64(&s[p..]);
        if end == 0 {
            return Err(EINVAL);
        }
        if range_err {
            return Err(ERANGE);
        }
        q = p + end;
        t = v;
    }
    let mut q = q;
    // .m... part
    if bytes.get(q) == Some(&b'.') {
        q += 1;
        let mut n: i64 = 100_000;
        while n >= 1 {
            match bytes.get(q) {
                Some(c) if c.is_ascii_digit() => {
                    microseconds += n * i64::from(c - b'0');
                    q += 1;
                }
                _ => break,
            }
            n /= 10;
        }
        while bytes.get(q).is_some_and(u8::is_ascii_digit) {
            q += 1;
        }
    }
    if bytes.get(q) == Some(&b'm') && bytes.get(q + 1) == Some(&b's') {
        suffix = 1000;
        microseconds /= 1000;
        q += 2;
    } else if bytes.get(q) == Some(&b'u') && bytes.get(q + 1) == Some(&b's') {
        suffix = 1;
        microseconds = 0;
        q += 2;
    } else if bytes.get(q) == Some(&b's') {
        q += 1;
    }
    if q < bytes.len() {
        return Err(EINVAL);
    }
    if i64::MAX / suffix < t || t < i64::MIN / suffix {
        return Err(ERANGE);
    }
    t = t.wrapping_mul(suffix);
    if i64::MAX - microseconds < t {
        return Err(ERANGE);
    }
    t = t.wrapping_add(microseconds);
    if t == i64::MIN && negative {
        return Err(ERANGE);
    }
    Ok(if negative { -t } else { t })
}

/// `%J:%M:%S`: hours up to 4 digits, minutes/seconds 2 digits 0..59.
fn scan_hms(s: &str) -> Option<(u32, u32, u32, usize)> {
    let bytes = s.as_bytes();
    let (h, mut i) = scan_digits(bytes, 4)?;
    if bytes.get(i) != Some(&b':') {
        return None;
    }
    i += 1;
    let (m, n) = scan_digits(&bytes[i..], 2)?;
    if m > 59 {
        return None;
    }
    i += n;
    if bytes.get(i) != Some(&b':') {
        return None;
    }
    i += 1;
    let (sec, n) = scan_digits(&bytes[i..], 2)?;
    if sec > 59 {
        return None;
    }
    i += n;
    Some((h, m, sec, i))
}

/// `%M:%S`.
fn scan_ms(s: &str) -> Option<(u32, u32, usize)> {
    let bytes = s.as_bytes();
    let (m, mut i) = scan_digits(bytes, 2)?;
    if m > 59 {
        return None;
    }
    if bytes.get(i) != Some(&b':') {
        return None;
    }
    i += 1;
    let (sec, n) = scan_digits(&bytes[i..], 2)?;
    if sec > 59 {
        return None;
    }
    i += n;
    Some((m, sec, i))
}

fn scan_digits(bytes: &[u8], max_len: usize) -> Option<(u32, usize)> {
    let mut v: u32 = 0;
    let mut i = 0;
    while i < max_len && i < bytes.len() && bytes[i].is_ascii_digit() {
        v = v * 10 + u32::from(bytes[i] - b'0');
        i += 1;
    }
    if i == 0 { None } else { Some((v, i)) }
}

/// C `strtoll` prefix parse: returns `(value, end, range_error)`.
fn scan_i64(s: &str) -> (i64, usize, bool) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let mut negative = false;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        negative = bytes[i] == b'-';
        i += 1;
    }
    let start = i;
    let mut acc: u128 = 0;
    let mut overflow = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        acc = acc.saturating_mul(10).saturating_add(u128::from(bytes[i] - b'0'));
        if acc > u128::from(u64::MAX) {
            overflow = true;
        }
        i += 1;
    }
    if i == start {
        return (0, 0, false);
    }
    let limit: u128 = if negative { 1u128 << 63 } else { (1u128 << 63) - 1 };
    if overflow || acc > limit {
        return (
            if negative { i64::MIN } else { i64::MAX },
            i,
            true,
        );
    }
    let v = if negative {
        -(acc as i128) as i64
    } else {
        acc as i64
    };
    (v, i, false)
}

// ------------------------------------------------------------ av_parse_color

/// `ColorEntry color_table[]` from parseutils.c (140 CSS/X11 names).
pub(crate) const COLOR_TABLE: &[(&str, [u8; 3])] = &[
    ("AliceBlue", [0xF0, 0xF8, 0xFF]),
    ("AntiqueWhite", [0xFA, 0xEB, 0xD7]),
    ("Aqua", [0x00, 0xFF, 0xFF]),
    ("Aquamarine", [0x7F, 0xFF, 0xD4]),
    ("Azure", [0xF0, 0xFF, 0xFF]),
    ("Beige", [0xF5, 0xF5, 0xDC]),
    ("Bisque", [0xFF, 0xE4, 0xC4]),
    ("Black", [0x00, 0x00, 0x00]),
    ("BlanchedAlmond", [0xFF, 0xEB, 0xCD]),
    ("Blue", [0x00, 0x00, 0xFF]),
    ("BlueViolet", [0x8A, 0x2B, 0xE2]),
    ("Brown", [0xA5, 0x2A, 0x2A]),
    ("BurlyWood", [0xDE, 0xB8, 0x87]),
    ("CadetBlue", [0x5F, 0x9E, 0xA0]),
    ("Chartreuse", [0x7F, 0xFF, 0x00]),
    ("Chocolate", [0xD2, 0x69, 0x1E]),
    ("Coral", [0xFF, 0x7F, 0x50]),
    ("CornflowerBlue", [0x64, 0x95, 0xED]),
    ("Cornsilk", [0xFF, 0xF8, 0xDC]),
    ("Crimson", [0xDC, 0x14, 0x3C]),
    ("Cyan", [0x00, 0xFF, 0xFF]),
    ("DarkBlue", [0x00, 0x00, 0x8B]),
    ("DarkCyan", [0x00, 0x8B, 0x8B]),
    ("DarkGoldenRod", [0xB8, 0x86, 0x0B]),
    ("DarkGray", [0xA9, 0xA9, 0xA9]),
    ("DarkGreen", [0x00, 0x64, 0x00]),
    ("DarkKhaki", [0xBD, 0xB7, 0x6B]),
    ("DarkMagenta", [0x8B, 0x00, 0x8B]),
    ("DarkOliveGreen", [0x55, 0x6B, 0x2F]),
    ("Darkorange", [0xFF, 0x8C, 0x00]),
    ("DarkOrchid", [0x99, 0x32, 0xCC]),
    ("DarkRed", [0x8B, 0x00, 0x00]),
    ("DarkSalmon", [0xE9, 0x96, 0x7A]),
    ("DarkSeaGreen", [0x8F, 0xBC, 0x8F]),
    ("DarkSlateBlue", [0x48, 0x3D, 0x8B]),
    ("DarkSlateGray", [0x2F, 0x4F, 0x4F]),
    ("DarkTurquoise", [0x00, 0xCE, 0xD1]),
    ("DarkViolet", [0x94, 0x00, 0xD3]),
    ("DeepPink", [0xFF, 0x14, 0x93]),
    ("DeepSkyBlue", [0x00, 0xBF, 0xFF]),
    ("DimGray", [0x69, 0x69, 0x69]),
    ("DodgerBlue", [0x1E, 0x90, 0xFF]),
    ("FireBrick", [0xB2, 0x22, 0x22]),
    ("FloralWhite", [0xFF, 0xFA, 0xF0]),
    ("ForestGreen", [0x22, 0x8B, 0x22]),
    ("Fuchsia", [0xFF, 0x00, 0xFF]),
    ("Gainsboro", [0xDC, 0xDC, 0xDC]),
    ("GhostWhite", [0xF8, 0xF8, 0xFF]),
    ("Gold", [0xFF, 0xD7, 0x00]),
    ("GoldenRod", [0xDA, 0xA5, 0x20]),
    ("Gray", [0x80, 0x80, 0x80]),
    ("Green", [0x00, 0x80, 0x00]),
    ("GreenYellow", [0xAD, 0xFF, 0x2F]),
    ("HoneyDew", [0xF0, 0xFF, 0xF0]),
    ("HotPink", [0xFF, 0x69, 0xB4]),
    ("IndianRed", [0xCD, 0x5C, 0x5C]),
    ("Indigo", [0x4B, 0x00, 0x82]),
    ("Ivory", [0xFF, 0xFF, 0xF0]),
    ("Khaki", [0xF0, 0xE6, 0x8C]),
    ("Lavender", [0xE6, 0xE6, 0xFA]),
    ("LavenderBlush", [0xFF, 0xF0, 0xF5]),
    ("LawnGreen", [0x7C, 0xFC, 0x00]),
    ("LemonChiffon", [0xFF, 0xFA, 0xCD]),
    ("LightBlue", [0xAD, 0xD8, 0xE6]),
    ("LightCoral", [0xF0, 0x80, 0x80]),
    ("LightCyan", [0xE0, 0xFF, 0xFF]),
    ("LightGoldenRodYellow", [0xFA, 0xFA, 0xD2]),
    ("LightGreen", [0x90, 0xEE, 0x90]),
    ("LightGrey", [0xD3, 0xD3, 0xD3]),
    ("LightPink", [0xFF, 0xB6, 0xC1]),
    ("LightSalmon", [0xFF, 0xA0, 0x7A]),
    ("LightSeaGreen", [0x20, 0xB2, 0xAA]),
    ("LightSkyBlue", [0x87, 0xCE, 0xFA]),
    ("LightSlateGray", [0x77, 0x88, 0x99]),
    ("LightSteelBlue", [0xB0, 0xC4, 0xDE]),
    ("LightYellow", [0xFF, 0xFF, 0xE0]),
    ("Lime", [0x00, 0xFF, 0x00]),
    ("LimeGreen", [0x32, 0xCD, 0x32]),
    ("Linen", [0xFA, 0xF0, 0xE6]),
    ("Magenta", [0xFF, 0x00, 0xFF]),
    ("Maroon", [0x80, 0x00, 0x00]),
    ("MediumAquaMarine", [0x66, 0xCD, 0xAA]),
    ("MediumBlue", [0x00, 0x00, 0xCD]),
    ("MediumOrchid", [0xBA, 0x55, 0xD3]),
    ("MediumPurple", [0x93, 0x70, 0xD8]),
    ("MediumSeaGreen", [0x3C, 0xB3, 0x71]),
    ("MediumSlateBlue", [0x7B, 0x68, 0xEE]),
    ("MediumSpringGreen", [0x00, 0xFA, 0x9A]),
    ("MediumTurquoise", [0x48, 0xD1, 0xCC]),
    ("MediumVioletRed", [0xC7, 0x15, 0x85]),
    ("MidnightBlue", [0x19, 0x19, 0x70]),
    ("MintCream", [0xF5, 0xFF, 0xFA]),
    ("MistyRose", [0xFF, 0xE4, 0xE1]),
    ("Moccasin", [0xFF, 0xE4, 0xB5]),
    ("NavajoWhite", [0xFF, 0xDE, 0xAD]),
    ("Navy", [0x00, 0x00, 0x80]),
    ("OldLace", [0xFD, 0xF5, 0xE6]),
    ("Olive", [0x80, 0x80, 0x00]),
    ("OliveDrab", [0x6B, 0x8E, 0x23]),
    ("Orange", [0xFF, 0xA5, 0x00]),
    ("OrangeRed", [0xFF, 0x45, 0x00]),
    ("Orchid", [0xDA, 0x70, 0xD6]),
    ("PaleGoldenRod", [0xEE, 0xE8, 0xAA]),
    ("PaleGreen", [0x98, 0xFB, 0x98]),
    ("PaleTurquoise", [0xAF, 0xEE, 0xEE]),
    ("PaleVioletRed", [0xD8, 0x70, 0x93]),
    ("PapayaWhip", [0xFF, 0xEF, 0xD5]),
    ("PeachPuff", [0xFF, 0xDA, 0xB9]),
    ("Peru", [0xCD, 0x85, 0x3F]),
    ("Pink", [0xFF, 0xC0, 0xCB]),
    ("Plum", [0xDD, 0xA0, 0xDD]),
    ("PowderBlue", [0xB0, 0xE0, 0xE6]),
    ("Purple", [0x80, 0x00, 0x80]),
    ("Red", [0xFF, 0x00, 0x00]),
    ("RosyBrown", [0xBC, 0x8F, 0x8F]),
    ("RoyalBlue", [0x41, 0x69, 0xE1]),
    ("SaddleBrown", [0x8B, 0x45, 0x13]),
    ("Salmon", [0xFA, 0x80, 0x72]),
    ("SandyBrown", [0xF4, 0xA4, 0x60]),
    ("SeaGreen", [0x2E, 0x8B, 0x57]),
    ("SeaShell", [0xFF, 0xF5, 0xEE]),
    ("Sienna", [0xA0, 0x52, 0x2D]),
    ("Silver", [0xC0, 0xC0, 0xC0]),
    ("SkyBlue", [0x87, 0xCE, 0xEB]),
    ("SlateBlue", [0x6A, 0x5A, 0xCD]),
    ("SlateGray", [0x70, 0x80, 0x90]),
    ("Snow", [0xFF, 0xFA, 0xFA]),
    ("SpringGreen", [0x00, 0xFF, 0x7F]),
    ("SteelBlue", [0x46, 0x82, 0xB4]),
    ("Tan", [0xD2, 0xB4, 0x8C]),
    ("Teal", [0x00, 0x80, 0x80]),
    ("Thistle", [0xD8, 0xBF, 0xD8]),
    ("Tomato", [0xFF, 0x63, 0x47]),
    ("Turquoise", [0x40, 0xE0, 0xD0]),
    ("Violet", [0xEE, 0x82, 0xEE]),
    ("Wheat", [0xF5, 0xDE, 0xB3]),
    ("White", [0xFF, 0xFF, 0xFF]),
    ("WhiteSmoke", [0xF5, 0xF5, 0xF5]),
    ("Yellow", [0xFF, 0xFF, 0x00]),
    ("YellowGreen", [0x9A, 0xCD, 0x32]),
];

/// `av_parse_color`: parse `#RRGGBB[AA]`, `0xRRGGBB[AA]`, a named color, or
/// any of those with an `@alpha` / `@0xalpha` suffix. Returns RGBA.
///
/// `random`/`bikeshed` are rejected (they use `av_get_random_seed()` in C).
pub fn av_parse_color(color_string: &str) -> Result<[u8; 4], i32> {
    let hex_offset = if color_string.starts_with('#') {
        1
    } else if color_string.starts_with("0x") {
        2
    } else {
        0
    };
    // av_strlcpy(color_string2, color_string + hex_offset, min(slen-hex_offset+1, 128))
    let mut name: String = color_string.chars().skip(hex_offset).take(127).collect();
    let mut tail: Option<String> = None;
    if let Some(idx) = name.find('@') {
        tail = Some(name[idx + 1..].to_string());
        name.truncate(idx);
    }
    let len = name.len();
    let mut rgba = [0u8; 4];
    rgba[3] = 255;
    if av_strcasecmp(&name, "random") == 0 || av_strcasecmp(&name, "bikeshed") == 0 {
        // Nondeterministic upstream (av_get_random_seed); defined replacement.
        return Err(EINVAL);
    } else if hex_offset != 0
        || (!name.is_empty() && name.bytes().all(|c| c.is_ascii_hexdigit()))
    {
        let (v, end) = c_strtoull(&name, 16);
        if end != name.len() || (len != 6 && len != 8) {
            return Err(EINVAL);
        }
        let mut v = v as u32;
        if len == 8 {
            rgba[3] = v as u8;
            v >>= 8;
        }
        rgba[0] = (v >> 16) as u8;
        rgba[1] = (v >> 8) as u8;
        rgba[2] = v as u8;
    } else {
        let entry = COLOR_TABLE
            .iter()
            .find(|(n, _)| av_strcasecmp(n, &name) == 0);
        let Some((_, rgb)) = entry else {
            return Err(EINVAL);
        };
        rgba[..3].copy_from_slice(rgb);
    }
    if let Some(alpha_string) = tail {
        let alpha: f64;
        let rest: usize;
        if let Some(hex) = alpha_string.strip_prefix("0x") {
            let (v, end) = c_strtoull(hex, 16);
            alpha = v as f64;
            rest = 2 + end;
        } else {
            let (v, end) = scan_f64(&alpha_string);
            if end == 0 {
                return Err(EINVAL);
            }
            let norm_alpha = v;
            if !(0.0..=1.0).contains(&norm_alpha) {
                alpha = 256.0;
            } else {
                alpha = 255.0 * norm_alpha;
            }
            rest = end;
        }
        if rest == 0 || rest != alpha_string.len() || alpha > 255.0 || alpha < 0.0 {
            return Err(EINVAL);
        }
        rgba[3] = alpha as u8;
    }
    Ok(rgba)
}

/// C `strtod` prefix parse (decimal part only; enough for alpha specifiers).
fn scan_f64(s: &str) -> (f64, usize) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let start = i;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    let mut saw_digit = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
        saw_digit = true;
    }
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            saw_digit = true;
        }
    }
    if !saw_digit {
        return (0.0, 0);
    }
    // exponent
    if bytes.get(i).is_some_and(|c| *c == b'e' || *c == b'E') {
        let mut j = i + 1;
        if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
            j += 1;
        }
        let exp_start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > exp_start {
            i = j;
        }
    }
    (s[start..i].parse().unwrap_or(0.0), i)
}

// ---------------------------------------------------------- C printf helpers

/// C `%f` (six fraction digits) for the value formatting of opt.c.
#[must_use]
pub fn format_f(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf" } else { "inf" }.to_string();
    }
    format!("{x:.6}")
}

/// C `%g` (default precision 6) as used by opt.c `log_value`.
#[must_use]
pub fn format_g(x: f64) -> String {
    format_g_prec(x, 6)
}

/// C `printf("%.*g", prec, x)`.
#[must_use]
pub fn format_g_prec(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf" } else { "inf" }.to_string();
    }
    let p = prec.max(1);
    let e_str = format!("{:.*e}", p - 1, x);
    let (mantissa, exp_str) = e_str.split_once('e').unwrap_or((&e_str, "0"));
    let exp: i32 = exp_str.parse().unwrap_or(0);
    if exp >= -4 && exp < p as i32 {
        let fixed = format!("{:.*}", (p as i32 - 1 - exp).max(0) as usize, x);
        strip_g_zeros(&fixed)
    } else {
        let m = strip_g_zeros(mantissa);
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{m}e{sign}{:02}", exp.abs())
    }
}

fn strip_g_zeros(s: &str) -> String {
    if !s.contains('.') {
        return s.to_string();
    }
    let t = s.trim_end_matches('0');
    t.strip_suffix('.').unwrap_or(t).to_string()
}

/// `format_duration()` from opt.c: `[-]H:MM:SS.ffffff` / `M:SS.ffffff` /
/// `S.ffffff`, with trailing zeros (and a trailing dot) removed.
#[must_use]
pub fn format_duration(d: i64) -> String {
    let mut buf = String::new();
    let mut d = d;
    if d < 0 && d != i64::MIN {
        buf.push('-');
        d = -d;
    }
    let body = if d == i64::MAX {
        "INT64_MAX".to_string()
    } else if d == i64::MIN {
        "INT64_MIN".to_string()
    } else if d > 3600 * 1_000_000 {
        format!(
            "{}:{:02}:{:02}.{:06}",
            d / 3_600_000_000,
            (d / 60_000_000) % 60,
            (d / 1_000_000) % 60,
            d % 1_000_000
        )
    } else if d > 60 * 1_000_000 {
        format!(
            "{}:{:02}.{:06}",
            d / 60_000_000,
            (d / 1_000_000) % 60,
            d % 1_000_000
        )
    } else {
        format!("{}.{:06}", d / 1_000_000, d % 1_000_000)
    };
    let trimmed = body.trim_end_matches('0');
    let trimmed = trimmed.strip_suffix('.').unwrap_or(trimmed);
    buf.push_str(trimmed);
    buf
}

// ------------------------------------------------------- object value model

/// One element of an array option.
#[derive(Clone, Debug, PartialEq)]
pub enum OptElem {
    /// Plain old data element (raw bytes of `opt_type_desc[].size`).
    Pod(Vec<u8>),
    /// `char *` element.
    Str(Option<String>),
    /// binary pointer + length element.
    Bin(Vec<u8>),
    /// `AVDictionary *` element.
    Dict(Option<AVDictionary>),
    /// `AVChannelLayout` element.
    Layout(AVChannelLayout),
}

impl OptElem {
    /// A zero-initialized element for the given base option type.
    #[must_use]
    pub fn default_for(type_: AVOptionType) -> Self {
        match type_.base() {
            AVOptionType::STRING => Self::Str(None),
            AVOptionType::BINARY => Self::Bin(Vec::new()),
            AVOptionType::DICT => Self::Dict(None),
            AVOptionType::CHLAYOUT => Self::Layout(AVChannelLayout::default()),
            t => Self::Pod(vec![0u8; t.elem_size()]),
        }
    }
}

/// The value of a `AV_OPT_TYPE_FLAG_ARRAY` option: pointer + element count.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OptArray {
    /// The elements (C: `elems` pointer + `count`).
    pub elems: Vec<OptElem>,
}

impl OptArray {
    /// Number of elements (C: the `unsigned` stored after the pointer).
    #[must_use]
    pub fn count(&self) -> u32 {
        u32::try_from(self.elems.len()).unwrap_or(u32::MAX)
    }
}

/// Storage for pointer-typed option fields, keyed by the C offset.
#[derive(Clone, Debug, PartialEq)]
enum OwnedField {
    Str(Option<String>),
    Bin(Vec<u8>),
    Dict(Option<AVDictionary>),
    Layout(AVChannelLayout),
    Array(OptArray),
}

/// Mutable view of one option field.
enum FieldMut<'a> {
    Pod(&'a mut [u8]),
    Str(&'a mut Option<String>),
    Bin(&'a mut Vec<u8>),
    Dict(&'a mut Option<AVDictionary>),
    Layout(&'a mut AVChannelLayout),
}

/// Immutable view of one option field.
enum FieldRef<'a> {
    Pod(&'a [u8]),
    Str(Option<&'a str>),
    Bin(&'a [u8]),
    Dict(Option<&'a AVDictionary>),
    Layout(&'a AVChannelLayout),
}

/// An AVOptions-enabled object: class + storage for every option field.
///
/// Storage is split in two, mirroring the C memory layout:
/// * `data`: raw bytes for POD fields, addressed by `AVOption.offset`, so
///   options sharing an offset alias exactly as in C;
/// * `owned`: side map for pointer-typed fields (string/binary/dictionary/
///   channel layout/array), keyed by the same offset.
#[derive(Clone, Debug)]
pub struct OptObject {
    class: Arc<AVClass>,
    data: Vec<u8>,
    owned: BTreeMap<usize, OwnedField>,
    children: Vec<OptObject>,
}

impl OptObject {
    /// Create an object of `class` with enough storage for every option.
    #[must_use]
    pub fn new(class: Arc<AVClass>) -> Self {
        let size = class.required_size();
        Self {
            class,
            data: vec![0u8; size],
            owned: BTreeMap::new(),
            children: Vec::new(),
        }
    }

    /// Create an object of `class` with an explicit storage size (the C
    /// containing struct size).
    #[must_use]
    pub fn with_size(class: Arc<AVClass>, size: usize) -> Self {
        Self {
            class,
            data: vec![0u8; size],
            owned: BTreeMap::new(),
            children: Vec::new(),
        }
    }

    /// A "fake object" for `AV_OPT_SEARCH_FAKE_OBJ`: only the class, no
    /// storage.
    #[must_use]
    pub fn fake(class: Arc<AVClass>) -> Self {
        Self {
            class,
            data: Vec::new(),
            owned: BTreeMap::new(),
            children: Vec::new(),
        }
    }

    /// The object's class.
    #[must_use]
    pub fn class(&self) -> &AVClass {
        &self.class
    }

    /// The class handle (clone-able).
    #[must_use]
    pub fn class_arc(&self) -> &Arc<AVClass> {
        &self.class
    }

    /// The `int` log level offset field (`AVClass.log_level_offset_offset`),
    /// or 0 when the class has none.
    #[must_use]
    pub fn log_level_offset(&self) -> i32 {
        if self.class.log_level_offset_offset != 0 {
            self.get_i32(self.class.log_level_offset_offset)
        } else {
            0
        }
    }

    /// Set the log level offset field (no-op when the class has none).
    pub fn set_log_level_offset(&mut self, value: i32) {
        if self.class.log_level_offset_offset != 0 {
            self.set_i32(self.class.log_level_offset_offset, value);
        }
    }

    /// Raw POD storage.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Attach a child object (C `child_next`).
    pub fn add_child(&mut self, child: OptObject) -> usize {
        self.children.push(child);
        self.children.len() - 1
    }

    /// Children in iteration order.
    #[must_use]
    pub fn children(&self) -> &[OptObject] {
        &self.children
    }

    /// Mutable children.
    pub fn children_mut(&mut self) -> &mut Vec<OptObject> {
        &mut self.children
    }

    // ---- path access ----

    fn path_get(&self, path: &[usize]) -> &OptObject {
        let mut cur = self;
        for &i in path {
            cur = &cur.children[i];
        }
        cur
    }

    fn path_get_mut(&mut self, path: &[usize]) -> &mut OptObject {
        let mut cur = self;
        for &i in path {
            cur = &mut cur.children[i];
        }
        cur
    }

    // ---- POD storage ----

    fn ensure_len(&mut self, n: usize) {
        if self.data.len() < n {
            self.data.resize(n, 0);
        }
    }

    fn read_array<const N: usize>(&self, off: usize) -> [u8; N] {
        let mut b = [0u8; N];
        if let Some(s) = self.data.get(off..off + N) {
            b.copy_from_slice(s);
        }
        b
    }

    fn write_array<const N: usize>(&mut self, off: usize, b: [u8; N]) {
        self.ensure_len(off + N);
        self.data[off..off + N].copy_from_slice(&b);
    }

    fn get_i32(&self, off: usize) -> i32 {
        i32::from_le_bytes(self.read_array(off))
    }
    fn set_i32(&mut self, off: usize, v: i32) {
        self.write_array(off, v.to_le_bytes());
    }
    fn get_u32(&self, off: usize) -> u32 {
        u32::from_le_bytes(self.read_array(off))
    }
    fn get_f32(&self, off: usize) -> f32 {
        f32::from_le_bytes(self.read_array(off))
    }
    fn get_f64(&self, off: usize) -> f64 {
        f64::from_le_bytes(self.read_array(off))
    }
    fn get_rational(&self, off: usize) -> AVRational {
        AVRational::new(self.get_i32(off), self.get_i32(off + 4))
    }

    // ---- owned storage ----

    fn owned_field(&self, off: usize) -> Option<&OwnedField> {
        self.owned.get(&off)
    }

    fn ensure_owned(&mut self, off: usize, want: fn(&OwnedField) -> bool, make: fn() -> OwnedField) -> &mut OwnedField {
        let replace = match self.owned.get(&off) {
            Some(f) => !want(f),
            None => true,
        };
        if replace {
            self.owned.insert(off, make());
        }
        self.owned.get_mut(&off).expect("entry just inserted")
    }

    fn str_mut(&mut self, off: usize) -> &mut Option<String> {
        match self.ensure_owned(off, |f| matches!(f, OwnedField::Str(_)), || OwnedField::Str(None)) {
            OwnedField::Str(s) => s,
            _ => unreachable!(),
        }
    }
    fn str_ref(&self, off: usize) -> Option<&str> {
        match self.owned_field(off) {
            Some(OwnedField::Str(Some(s))) => Some(s),
            _ => None,
        }
    }
    fn bin_mut(&mut self, off: usize) -> &mut Vec<u8> {
        match self.ensure_owned(off, |f| matches!(f, OwnedField::Bin(_)), || OwnedField::Bin(Vec::new())) {
            OwnedField::Bin(b) => b,
            _ => unreachable!(),
        }
    }
    fn bin_ref(&self, off: usize) -> &[u8] {
        match self.owned_field(off) {
            Some(OwnedField::Bin(b)) => b,
            _ => &[],
        }
    }
    fn dict_mut(&mut self, off: usize) -> &mut Option<AVDictionary> {
        match self.ensure_owned(off, |f| matches!(f, OwnedField::Dict(_)), || OwnedField::Dict(None)) {
            OwnedField::Dict(d) => d,
            _ => unreachable!(),
        }
    }
    fn dict_ref(&self, off: usize) -> Option<&AVDictionary> {
        match self.owned_field(off) {
            Some(OwnedField::Dict(d)) => d.as_ref(),
            _ => None,
        }
    }
    fn layout_mut(&mut self, off: usize) -> &mut AVChannelLayout {
        match self.ensure_owned(
            off,
            |f| matches!(f, OwnedField::Layout(_)),
            || OwnedField::Layout(AVChannelLayout::default()),
        ) {
            OwnedField::Layout(l) => l,
            _ => unreachable!(),
        }
    }
    fn layout_ref(&self, off: usize) -> Option<&AVChannelLayout> {
        match self.owned_field(off) {
            Some(OwnedField::Layout(l)) => Some(l),
            _ => None,
        }
    }
    fn array_mut(&mut self, off: usize) -> &mut OptArray {
        match self.ensure_owned(off, |f| matches!(f, OwnedField::Array(_)), || OwnedField::Array(OptArray::default())) {
            OwnedField::Array(a) => a,
            _ => unreachable!(),
        }
    }
    fn array_ref(&self, off: usize) -> Option<&OptArray> {
        match self.owned_field(off) {
            Some(OwnedField::Array(a)) => Some(a),
            _ => None,
        }
    }

    /// Mutable view of the field described by `o` (None for `CONST` and
    /// unknown types).
    fn field_mut(&mut self, o: &AVOption) -> Option<FieldMut<'_>> {
        match o.type_.base() {
            AVOptionType::STRING => Some(FieldMut::Str(self.str_mut(o.offset))),
            AVOptionType::BINARY => Some(FieldMut::Bin(self.bin_mut(o.offset))),
            AVOptionType::DICT => Some(FieldMut::Dict(self.dict_mut(o.offset))),
            AVOptionType::CHLAYOUT => Some(FieldMut::Layout(self.layout_mut(o.offset))),
            t if opt_is_pod(t) => {
                let n = t.elem_size();
                self.ensure_len(o.offset + n);
                Some(FieldMut::Pod(&mut self.data[o.offset..o.offset + n]))
            }
            _ => None,
        }
    }

    /// Immutable view of the field described by `o`.
    fn field_ref(&self, o: &AVOption) -> Option<FieldRef<'_>> {
        match o.type_.base() {
            AVOptionType::STRING => Some(FieldRef::Str(self.str_ref(o.offset))),
            AVOptionType::BINARY => Some(FieldRef::Bin(self.bin_ref(o.offset))),
            AVOptionType::DICT => Some(FieldRef::Dict(self.dict_ref(o.offset))),
            AVOptionType::CHLAYOUT => Some(FieldRef::Layout(self.layout_ref(o.offset)?)),
            t if opt_is_pod(t) => {
                let n = t.elem_size();
                Some(FieldRef::Pod(self.data.get(o.offset..o.offset + n).unwrap_or(&[])))
            }
            _ => None,
        }
    }
}

/// Mutable view of one array element as an option field.
fn elem_field_mut<'a>(elem: &'a mut OptElem, o: &AVOption) -> Option<FieldMut<'a>> {
    match elem {
        OptElem::Pod(v) => {
            let n = o.type_.base().elem_size();
            if v.len() < n {
                v.resize(n, 0);
            }
            Some(FieldMut::Pod(&mut v[..n]))
        }
        OptElem::Str(s) => Some(FieldMut::Str(s)),
        OptElem::Bin(b) => Some(FieldMut::Bin(b)),
        OptElem::Dict(d) => Some(FieldMut::Dict(d)),
        OptElem::Layout(l) => Some(FieldMut::Layout(l)),
    }
}

/// Immutable view of one array element as an option field.
fn elem_field_ref<'a>(elem: &'a OptElem, _o: &AVOption) -> FieldRef<'a> {
    match elem {
        OptElem::Pod(v) => FieldRef::Pod(v),
        OptElem::Str(s) => FieldRef::Str(s.as_deref()),
        OptElem::Bin(b) => FieldRef::Bin(b),
        OptElem::Dict(d) => FieldRef::Dict(d.as_ref()),
        OptElem::Layout(l) => FieldRef::Layout(l),
    }
}

/// Write target for `opt_set_elem` / `set_string_number`.
trait OptTarget {
    fn field_mut(&mut self, o: &AVOption) -> Option<FieldMut<'_>>;
    fn read_u32(&mut self, o: &AVOption) -> u32 {
        match self.field_mut(o) {
            Some(FieldMut::Pod(b)) => {
                let mut v = [0u8; 4];
                for (d, s) in v.iter_mut().zip(b.iter()) {
                    *d = *s;
                }
                u32::from_le_bytes(v)
            }
            _ => 0,
        }
    }
    fn is_null(&self) -> bool;
}

/// Target for a real option field of an object.
struct ObjTarget<'a> {
    obj: &'a mut OptObject,
    o: &'a AVOption,
}

impl OptTarget for ObjTarget<'_> {
    fn field_mut(&mut self, _o: &AVOption) -> Option<FieldMut<'_>> {
        self.obj.field_mut(self.o)
    }
    fn is_null(&self) -> bool {
        false
    }
}

/// Target for one array element (C: `void *tmp` inside the staged array).
struct ElemTarget<'a> {
    elem: &'a mut OptElem,
}

impl OptTarget for ElemTarget<'_> {
    fn field_mut(&mut self, o: &AVOption) -> Option<FieldMut<'_>> {
        elem_field_mut(self.elem, o)
    }
    fn is_null(&self) -> bool {
        false
    }
}

/// Target for a local POD buffer (av_opt_eval_*).
struct PodTarget<'a> {
    bytes: &'a mut [u8],
}

impl OptTarget for PodTarget<'_> {
    fn field_mut(&mut self, _o: &AVOption) -> Option<FieldMut<'_>> {
        Some(FieldMut::Pod(&mut *self.bytes))
    }
    fn is_null(&self) -> bool {
        false
    }
}

/// Target for a fake object: validates but writes nowhere (C `dst == NULL`).
struct NullTarget;

impl OptTarget for NullTarget {
    fn field_mut(&mut self, _o: &AVOption) -> Option<FieldMut<'_>> {
        None
    }
    fn is_null(&self) -> bool {
        true
    }
}

// -------------------------------------------------------- number helpers

/// `llrint()` under the default rounding mode (round to nearest, ties even).
#[inline]
fn llrint(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// `double_to_rational()` from opt.c.
fn double_to_rational(d: f64) -> AVRational {
    let mut r = av_d2q(d, 1 << 24);
    if (r.num == 0 || r.den == 0) && d != 0.0 {
        r = av_d2q(d, i32::MAX);
    }
    r
}

fn pod_read<const N: usize>(b: &[u8]) -> [u8; N] {
    let mut out = [0u8; N];
    for (d, s) in out.iter_mut().zip(b.iter()) {
        *d = *s;
    }
    out
}

fn pod_read_i32(b: &[u8]) -> i32 {
    i32::from_le_bytes(pod_read(b))
}
fn pod_read_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes(pod_read(b))
}
fn pod_read_i64(b: &[u8]) -> i64 {
    i64::from_le_bytes(pod_read(b))
}
fn pod_read_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes(pod_read(b))
}
fn pod_read_f32(b: &[u8]) -> f32 {
    f32::from_le_bytes(pod_read(b))
}
fn pod_read_f64(b: &[u8]) -> f64 {
    f64::from_le_bytes(pod_read(b))
}
fn pod_read_rational(b: &[u8]) -> AVRational {
    AVRational::new(pod_read_i32(b), pod_read_i32(&b.get(4..).unwrap_or(&[])))
}

fn pod_write_i32(b: &mut [u8], v: i32) {
    for (d, s) in b.iter_mut().zip(v.to_le_bytes()) {
        *d = s;
    }
}
fn pod_write_i64(b: &mut [u8], v: i64) {
    for (d, s) in b.iter_mut().zip(v.to_le_bytes()) {
        *d = s;
    }
}
fn pod_write_u64(b: &mut [u8], v: u64) {
    for (d, s) in b.iter_mut().zip(v.to_le_bytes()) {
        *d = s;
    }
}
fn pod_write_f32(b: &mut [u8], v: f32) {
    for (d, s) in b.iter_mut().zip(v.to_le_bytes()) {
        *d = s;
    }
}
fn pod_write_f64(b: &mut [u8], v: f64) {
    for (d, s) in b.iter_mut().zip(v.to_le_bytes()) {
        *d = s;
    }
}
fn pod_write_rational(b: &mut [u8], q: AVRational) {
    pod_write_i32(b, q.num);
    if b.len() > 4 {
        pod_write_i32(&mut b[4..], q.den);
    }
}

/// Map a field view to raw POD bytes when it is a POD field.
fn field_pod_mut(f: Option<FieldMut<'_>>) -> Option<&mut [u8]> {
    match f {
        Some(FieldMut::Pod(b)) => Some(b),
        _ => None,
    }
}

fn field_pod_ref<'a>(f: Option<&FieldRef<'a>>) -> Option<&'a [u8]> {
    match f {
        Some(FieldRef::Pod(b)) => Some(b),
        _ => None,
    }
}

// -------------------------------------------------------- read/write number

/// `read_number()` from opt.c: extract a numeric view of an option field.
fn read_number(
    o: &AVOption,
    field: Option<FieldRef<'_>>,
    num: &mut f64,
    den: &mut i32,
    intnum: &mut i64,
) -> i32 {
    let pod = field_pod_ref(field.as_ref());
    let b = pod.unwrap_or(&[]);
    match o.type_.base() {
        AVOptionType::FLAGS => {
            *intnum = i64::from(pod_read_u32(b));
            0
        }
        AVOptionType::PIXEL_FMT | AVOptionType::SAMPLE_FMT => {
            *intnum = i64::from(pod_read_i32(b));
            0
        }
        AVOptionType::BOOL | AVOptionType::INT => {
            *intnum = i64::from(pod_read_i32(b));
            0
        }
        AVOptionType::UINT => {
            *intnum = i64::from(pod_read_u32(b));
            0
        }
        AVOptionType::DURATION | AVOptionType::INT64 | AVOptionType::UINT64 => {
            *intnum = pod_read_i64(b);
            0
        }
        AVOptionType::FLOAT => {
            *num = f64::from(pod_read_f32(b));
            0
        }
        AVOptionType::DOUBLE => {
            *num = pod_read_f64(b);
            0
        }
        AVOptionType::RATIONAL => {
            let q = pod_read_rational(b);
            *intnum = i64::from(q.num);
            *den = q.den;
            0
        }
        AVOptionType::CONST => {
            *intnum = o.default_val.as_i64();
            0
        }
        _ => EINVAL,
    }
}

/// `write_number()` from opt.c.
fn write_number(
    o: &AVOption,
    dst: Option<FieldMut<'_>>,
    num: f64,
    den: i32,
    intnum: i64,
    ignore_range: bool,
) -> i32 {
    let type_ = o.type_.base();
    if !ignore_range
        && type_ != AVOptionType::FLAGS
        && (den == 0
            || o.max * f64::from(den) < num * intnum as f64
            || o.min * f64::from(den) > num * intnum as f64)
    {
        return ERANGE;
    }
    if !ignore_range && type_ == AVOptionType::FLAGS {
        let d = num * intnum as f64 / f64::from(den);
        if d < -1.5 || d > 0xFFFF_FFFFu32 as f64 + 0.5 || (llrint(d * 256.0) & 255) != 0 {
            return ERANGE;
        }
    }
    let Some(dst) = dst else {
        return 0;
    };
    let FieldMut::Pod(b) = dst else {
        return EINVAL;
    };
    let d = num / f64::from(den);
    match type_ {
        AVOptionType::PIXEL_FMT
        | AVOptionType::SAMPLE_FMT
        | AVOptionType::BOOL
        | AVOptionType::FLAGS
        | AVOptionType::INT
        | AVOptionType::UINT => {
            let v = (llrint(d).wrapping_mul(intnum)) as i32;
            pod_write_i32(b, v);
        }
        AVOptionType::DURATION | AVOptionType::INT64 => {
            let v = if intnum == 1 && d == i64::MAX as f64 {
                i64::MAX
            } else {
                llrint(d).wrapping_mul(intnum)
            };
            pod_write_i64(b, v);
        }
        AVOptionType::UINT64 => {
            let v: u64 = if intnum == 1 && d == u64::MAX as f64 {
                u64::MAX
            } else if d > (i64::MAX as f64 + 1.0) {
                (llrint(d - (i64::MAX as f64 + 1.0)) as u64)
                    .wrapping_add(i64::MAX as u64 + 1)
                    .wrapping_mul(intnum as u64)
            } else {
                (llrint(d) as u64).wrapping_mul(intnum as u64)
            };
            pod_write_u64(b, v);
        }
        AVOptionType::FLOAT => pod_write_f32(b, (num * intnum as f64 / f64::from(den)) as f32),
        AVOptionType::DOUBLE => pod_write_f64(b, num * intnum as f64 / f64::from(den)),
        AVOptionType::RATIONAL | AVOptionType::VIDEO_RATE => {
            if num as i32 as f64 == num {
                pod_write_rational(
                    b,
                    AVRational::new((num * intnum as f64) as i32, den),
                );
            } else {
                pod_write_rational(b, double_to_rational(num * intnum as f64 / f64::from(den)));
            }
        }
        _ => return EINVAL,
    }
    0
}

// ------------------------------------------------------------ string setters

fn hexchar2int(c: u8) -> i32 {
    match c {
        b'0'..=b'9' => i32::from(c - b'0'),
        b'a'..=b'f' => i32::from(c - b'a') + 10,
        b'A'..=b'F' => i32::from(c - b'A') + 10,
        _ => -1,
    }
}

/// `set_string_binary()`.
fn set_string_binary(val: Option<&str>, mut dst: Option<&mut Vec<u8>>) -> i32 {
    if let Some(d) = dst.as_deref_mut() {
        d.clear();
    }
    let Some(val) = val else { return 0 };
    if val.is_empty() {
        return 0;
    }
    if val.len() & 1 != 0 {
        return EINVAL;
    }
    let bytes = val.as_bytes();
    let mut bin = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let (a, b) = (hexchar2int(pair[0]), hexchar2int(pair[1]));
        if a < 0 || b < 0 {
            return EINVAL;
        }
        bin.push(((a << 4) | b) as u8);
    }
    if let Some(d) = dst.as_deref_mut() {
        *d = bin;
    }
    0
}

/// `set_string()`.
fn set_string(val: Option<&str>, dst: Option<&mut Option<String>>) -> i32 {
    if let Some(dst) = dst {
        *dst = val.map(str::to_string);
    }
    0
}

/// `get_bool_name()`.
fn get_bool_name(val: i32) -> &'static str {
    if val < 0 {
        "auto"
    } else if val != 0 {
        "true"
    } else {
        "false"
    }
}

/// `set_string_bool()`.
fn set_string_bool(o: &AVOption, val: Option<&str>, dst: Option<&mut [u8]>) -> i32 {
    let Some(val) = val else { return 0 };
    let n: i32 = if val == "auto" {
        -1
    } else if av_match_name(val, "true,y,yes,enable,enabled,on") {
        1
    } else if av_match_name(val, "false,n,no,disable,disabled,off") {
        0
    } else {
        let (v, end) = c_strtol(val, 10);
        if end != val.len() {
            return EINVAL;
        }
        v as i32
    };
    if f64::from(n) < o.min || f64::from(n) > o.max {
        return EINVAL;
    }
    if let Some(dst) = dst {
        pod_write_i32(dst, n);
    }
    0
}

/// `set_string_fmt()`: common pixel/sample format setter.
fn set_string_fmt(
    o: &AVOption,
    val: Option<&str>,
    dst: Option<&mut [u8]>,
    fmt_nb: i32,
    get_fmt: fn(&str) -> i32,
    type_: AVOptionType,
) -> i32 {
    let fmt: i32 = match val {
        None => -1,
        Some("none") => -1,
        Some(v) => {
            let f = get_fmt(v);
            if f == -1 {
                let (n, end) = c_strtol(v, 0);
                if end != v.len() || (n as u32) >= fmt_nb as u32 {
                    return EINVAL;
                }
                n as i32
            } else {
                f
            }
        }
    };
    let min = o.min.max(-1.0);
    let max = o.max.min(f64::from(fmt_nb - 1));
    let (min, max) = if min == 0.0 && max == 0.0 {
        (-1.0, f64::from(fmt_nb - 1))
    } else {
        (min, max)
    };
    if f64::from(fmt) < min || f64::from(fmt) > max {
        return ERANGE;
    }
    if let Some(dst) = dst {
        match type_ {
            AVOptionType::PIXEL_FMT | AVOptionType::SAMPLE_FMT => pod_write_i32(dst, fmt),
            _ => {}
        }
    }
    0
}

fn get_pix_fmt(name: &str) -> i32 {
    av_pix_fmt_from_name(name).unwrap_or(-1)
}

fn get_sample_fmt(name: &str) -> i32 {
    av_get_sample_fmt(name)
}

/// `set_string_image_size()`.
fn set_string_image_size(o: &AVOption, val: Option<&str>, dst: Option<&mut [u8]>) -> i32 {
    let _ = o;
    match val {
        None => {
            if let Some(dst) = dst {
                pod_write_i32(dst, 0);
                pod_write_i32(&mut dst[4..], 0);
            }
            0
        }
        Some("none") => {
            if let Some(dst) = dst {
                pod_write_i32(dst, 0);
                pod_write_i32(&mut dst[4..], 0);
            }
            0
        }
        Some(v) => match av_parse_video_size(v) {
            Ok((w, h)) => {
                if let Some(dst) = dst {
                    pod_write_i32(dst, w);
                    pod_write_i32(&mut dst[4..], h);
                }
                0
            }
            Err(e) => e,
        },
    }
}

/// `set_string_video_rate()`.
fn set_string_video_rate(val: &str, dst: Option<&mut AVRational>) -> i32 {
    match av_parse_video_rate(val) {
        Ok(q) => {
            if let Some(dst) = dst {
                *dst = q;
            }
            0
        }
        Err(e) => e,
    }
}

/// `set_string_color()`.
fn set_string_color(val: Option<&str>, dst: Option<&mut [u8]>) -> i32 {
    let Some(val) = val else { return 0 };
    match av_parse_color(val) {
        Ok(rgba) => {
            if let Some(dst) = dst {
                for (d, s) in dst.iter_mut().zip(rgba.iter()) {
                    *d = *s;
                }
            }
            0
        }
        Err(e) => e,
    }
}

/// `set_string_dict()`.
fn set_string_dict(val: Option<&str>, dst: Option<&mut Option<AVDictionary>>) -> i32 {
    let mut options: Option<AVDictionary> = None;
    if let Some(val) = val {
        let ret = av_dict_parse_string(&mut options, Some(val), "=", ":", 0);
        if ret < 0 {
            return ret;
        }
    }
    if let Some(dst) = dst {
        *dst = options;
    }
    0
}

/// `set_string_channel_layout()`.
fn set_string_channel_layout(val: Option<&str>, dst: Option<&mut AVChannelLayout>) -> i32 {
    match dst {
        Some(dst) => {
            dst.uninit();
            let Some(val) = val else { return 0 };
            match AVChannelLayout::from_string(val) {
                Ok(l) => {
                    *dst = l;
                    0
                }
                Err(e) => e,
            }
        }
        None => {
            let Some(val) = val else { return 0 };
            match AVChannelLayout::from_string(val) {
                Ok(_) => 0,
                Err(e) => e,
            }
        }
    }
}

// ------------------------------------------------------------- const table

/// Precomputed constant environment for one `set_string_number()` call.
struct ConstTable {
    /// Named constants matching the option's unit (first match wins).
    named: Vec<(String, f64)>,
    /// Expression constant names, in C table order.
    names: Vec<String>,
    /// Expression constant values.
    values: Vec<f64>,
}

impl ConstTable {
    fn lookup(&self, name: &str) -> Option<f64> {
        self.named
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| *v)
    }
}

/// Collect CONST options of `unit` from `obj` (and, if `children`, from its
/// child chain first, mirroring `av_opt_find(..., AV_OPT_SEARCH_CHILDREN)`).
fn collect_consts(obj: &OptObject, unit: &str, children: bool, out: &mut Vec<(String, f64)>) {
    if children {
        for child in obj.children() {
            collect_consts(child, unit, true, out);
        }
    }
    for o in &obj.class().option {
        if o.type_ == AVOptionType::CONST && o.unit.as_deref() == Some(unit) {
            out.push((o.name.clone(), o.default_numval()));
        }
    }
}

/// Build the constant table exactly as `set_string_number()` does on the fly.
fn build_const_table(
    target: Option<&OptObject>,
    o: &AVOption,
) -> Result<ConstTable, i32> {
    let mut named = Vec::new();
    let mut names = Vec::new();
    let mut values = Vec::new();
    if let Some(target) = target {
        if let Some(unit) = &o.unit {
            collect_consts(
                target,
                unit,
                o.flags & AV_OPT_FLAG_CHILD_CONSTS != 0,
                &mut named,
            );
            // The expression table only iterates the target's own options.
            for o_named in &target.class().option {
                if o_named.type_ == AVOptionType::CONST
                    && o_named.unit.as_deref() == Some(unit)
                {
                    if names.len() + 6 >= 64 {
                        return Err(AVERROR_PATCHWELCOME);
                    }
                    names.push(o_named.name.clone());
                    values.push(o_named.default_numval());
                }
            }
        }
    }
    names.extend(["default", "max", "min", "none", "all"].map(str::to_string));
    values.extend([o.default_numval(), o.max, o.min, 0.0, -1.0]);
    Ok(ConstTable {
        named,
        names,
        values,
    })
}

// --------------------------------------------------------- set_string_number

/// `set_string_number()`: parse an expression with the const environment
/// (`default`, `max`, `min`, `none`, `all` plus unit constants) and write it
/// through `tgt`.
fn set_string_number(
    o: &AVOption,
    val: Option<&str>,
    consts: &ConstTable,
    tgt: &mut dyn OptTarget,
) -> i32 {
    let Some(val) = val else { return EINVAL };
    let type_ = o.type_.base();

    if type_ == AVOptionType::RATIONAL || type_ == AVOptionType::VIDEO_RATE {
        if let Some((num, den)) = scan_ratio_sep(val, b":/") {
            let ret = write_number(o, tgt.field_mut(o), 1.0, den, i64::from(num), false);
            if ret >= 0 {
                return ret;
            }
        }
    }

    let names: Vec<&str> = consts.names.iter().map(String::as_str).collect();
    let mut rest = val;
    loop {
        let mut i = 0usize;
        let mut cmd = 0u8;
        let mut consumed = 0usize;
        let segment: &str;
        if type_ == AVOptionType::FLAGS {
            let b = rest.as_bytes();
            if b.first().is_some_and(|c| *c == b'+' || *c == b'-') {
                cmd = b[0];
                consumed = 1;
            }
            while i < 255
                && consumed + i < b.len()
                && b[consumed + i] != b'+'
                && b[consumed + i] != b'-'
            {
                i += 1;
            }
            segment = rest.get(consumed..consumed + i).unwrap_or("");
        } else {
            segment = rest;
        }

        let mut d: f64 = if let Some(v) = consts.lookup(segment) {
            v
        } else {
            let mut opaque = ();
            match av_expr_parse_and_eval(
                segment, &names, &consts.values, &[], &[], &[], &[], &mut opaque,
            ) {
                Ok(v) => v,
                Err(e) => return e,
            }
        };

        if type_ == AVOptionType::FLAGS && !tgt.is_null() {
            let intnum = i64::from(tgt.read_u32(o));
            if cmd != 0 {
                let mut operand = [0u8; 4];
                let ret = write_number(
                    o,
                    Some(FieldMut::Pod(&mut operand)),
                    d,
                    1,
                    1,
                    false,
                );
                if ret < 0 {
                    return ret;
                }
                let operand = u32::from_le_bytes(operand);
                if cmd == b'+' {
                    d = (intnum | i64::from(operand)) as f64;
                } else if cmd == b'-' {
                    d = (intnum & i64::from(!operand)) as f64;
                }
            }
        }

        let ret = write_number(o, tgt.field_mut(o), d, 1, 1, false);
        if ret < 0 {
            return ret;
        }
        rest = rest.get((consumed + i).min(rest.len())..).unwrap_or("");
        if i == 0 || rest.is_empty() {
            return 0;
        }
    }
}

// ------------------------------------------------------------- opt_set_elem

/// `opt_set_elem()`: dispatch on the option type for string setting.
fn opt_set_elem(
    o: &AVOption,
    val: Option<&str>,
    consts: &ConstTable,
    tgt: &mut dyn OptTarget,
) -> i32 {
    let type_ = o.type_.base();
    if val.is_none()
        && !matches!(
            type_,
            AVOptionType::STRING
                | AVOptionType::PIXEL_FMT
                | AVOptionType::SAMPLE_FMT
                | AVOptionType::IMAGE_SIZE
                | AVOptionType::DURATION
                | AVOptionType::COLOR
                | AVOptionType::BOOL
        )
    {
        return EINVAL;
    }

    match type_ {
        AVOptionType::BOOL => set_string_bool(o, val, field_pod_mut(tgt.field_mut(o))),
        AVOptionType::STRING => {
            let f = tgt.field_mut(o);
            match f {
                Some(FieldMut::Str(s)) => set_string(val, Some(s)),
                _ => set_string(val, None),
            }
        }
        AVOptionType::BINARY => {
            let f = tgt.field_mut(o);
            match f {
                Some(FieldMut::Bin(b)) => set_string_binary(val, Some(b)),
                _ => set_string_binary(val, None),
            }
        }
        AVOptionType::FLAGS
        | AVOptionType::INT
        | AVOptionType::UINT
        | AVOptionType::INT64
        | AVOptionType::UINT64
        | AVOptionType::FLOAT
        | AVOptionType::DOUBLE
        | AVOptionType::RATIONAL => set_string_number(o, val, consts, tgt),
        AVOptionType::IMAGE_SIZE => {
            set_string_image_size(o, val, field_pod_mut(tgt.field_mut(o)))
        }
        AVOptionType::VIDEO_RATE => {
            let mut tmp = AVRational::new(0, 1);
            let ret = set_string_video_rate(val.unwrap_or_default(), Some(&mut tmp));
            if ret < 0 {
                return ret;
            }
            write_number(o, tgt.field_mut(o), 1.0, tmp.den, i64::from(tmp.num), false)
        }
        AVOptionType::PIXEL_FMT => set_string_fmt(
            o,
            val,
            field_pod_mut(tgt.field_mut(o)),
            AV_PIX_FMT_NB,
            get_pix_fmt,
            AVOptionType::PIXEL_FMT,
        ),
        AVOptionType::SAMPLE_FMT => set_string_fmt(
            o,
            val,
            field_pod_mut(tgt.field_mut(o)),
            AV_SAMPLE_FMT_NB,
            get_sample_fmt,
            AVOptionType::SAMPLE_FMT,
        ),
        AVOptionType::DURATION => {
            let mut usecs: i64 = 0;
            if let Some(val) = val {
                match av_parse_time_duration(val) {
                    Ok(v) => usecs = v,
                    Err(e) => return e,
                }
            }
            if (usecs as f64) < o.min || (usecs as f64) > o.max {
                return ERANGE;
            }
            if let Some(dst) = field_pod_mut(tgt.field_mut(o)) {
                pod_write_i64(dst, usecs);
            }
            0
        }
        AVOptionType::COLOR => set_string_color(val, field_pod_mut(tgt.field_mut(o))),
        AVOptionType::CHLAYOUT => {
            let f = tgt.field_mut(o);
            let ret = match f {
                Some(FieldMut::Layout(l)) => set_string_channel_layout(val, Some(l)),
                _ => set_string_channel_layout(val, None),
            };
            if ret < 0 { EINVAL } else { ret }
        }
        AVOptionType::DICT => {
            let f = tgt.field_mut(o);
            match f {
                Some(FieldMut::Dict(d)) => set_string_dict(val, Some(d)),
                _ => set_string_dict(val, None),
            }
        }
        _ => EINVAL,
    }
}

// ------------------------------------------------------------ opt_set_array

/// `opt_array_sep()`: the array separator (comma when 0).
fn opt_array_sep(o: &AVOption) -> u8 {
    match o.array_def() {
        Some(d) if d.sep != 0 => d.sep,
        _ => b',',
    }
}

/// `opt_set_array()`: split, unescape and set each element.
fn opt_set_array(
    obj: &mut OptObject,
    path: Option<&[usize]>,
    o: &AVOption,
    val: Option<&str>,
) -> i32 {
    let sep = opt_array_sep(o);
    let consts = match build_const_table(path.map(|_| &*obj), o) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let mut elems: Vec<OptElem> = Vec::new();

    if let Some(val) = val.filter(|v| !v.is_empty()) {
        let bytes = val.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() {
            if let Some(arr) = o.array_def() {
                if arr.size_max != 0 && elems.len() >= arr.size_max as usize {
                    return EINVAL;
                }
            }
            let mut seg: Vec<u8> = Vec::new();
            while pos < bytes.len() {
                if bytes[pos] == b'\\' && pos + 1 < bytes.len() {
                    pos += 1;
                    seg.push(bytes[pos]);
                    pos += 1;
                } else if bytes[pos] == sep {
                    pos += 1;
                    break;
                } else {
                    seg.push(bytes[pos]);
                    pos += 1;
                }
            }
            let seg = String::from_utf8_lossy(&seg).into_owned();
            let mut elem = OptElem::default_for(o.type_.base());
            let ret = {
                let mut tgt = ElemTarget { elem: &mut elem };
                opt_set_elem(o, Some(&seg), &consts, &mut tgt)
            };
            if ret < 0 {
                return ret;
            }
            elems.push(elem);
        }
    }

    if let Some(path) = path {
        let leaf = obj.path_get_mut(path);
        // C frees the old array before the size_min check.
        if let Some(OwnedField::Array(a)) = leaf.owned.get_mut(&o.offset) {
            a.elems.clear();
        }
        if let Some(arr) = o.array_def() {
            if elems.len() < arr.size_min as usize {
                return EINVAL;
            }
        }
        leaf.owned
            .insert(o.offset, OwnedField::Array(OptArray { elems }));
    } else if let Some(arr) = o.array_def() {
        if elems.len() < arr.size_min as usize {
            return EINVAL;
        }
    }
    0
}

// -------------------------------------------------------------- opt_set_init

/// Result of `opt_set_init()`.
struct SetInit {
    o: AVOption,
    /// Target path; `None` for a fake object.
    path: Option<Vec<usize>>,
}

/// `opt_set_init()`: find the option, check flags/state, resolve the target.
fn opt_set_init(
    obj: &OptObject,
    name: &str,
    search_flags: i32,
    require_type: Option<AVOptionType>,
) -> Result<SetInit, i32> {
    let (o, path) = match av_opt_find2(obj, name, None, 0, search_flags) {
        Some(v) => v,
        None => return Err(AVERROR_OPTION_NOT_FOUND),
    };
    if path.is_none() && search_flags & AV_OPT_SEARCH_FAKE_OBJ == 0 {
        return Err(AVERROR_OPTION_NOT_FOUND);
    }
    if o.flags & AV_OPT_FLAG_READONLY != 0 {
        return Err(EINVAL);
    }
    if let Some(rt) = require_type {
        if o.type_ != rt {
            return Err(EINVAL);
        }
    }
    if o.flags & AV_OPT_FLAG_RUNTIME_PARAM == 0 {
        let mut state_flags: Option<u32> = None;
        if let Some(path) = &path {
            let tgt = obj.path_get(path);
            let off = tgt.class().state_flags_offset;
            if off != 0 {
                state_flags = Some(tgt.get_u32(off));
            }
            if state_flags.is_none() && !path.is_empty() {
                let off = obj.class().state_flags_offset;
                if off != 0 {
                    state_flags = Some(obj.get_u32(off));
                }
            }
        }
        if let Some(f) = state_flags {
            if f & AV_CLASS_STATE_INITIALIZED != 0 {
                return Err(EINVAL);
            }
        }
    }
    // AV_OPT_FLAG_DEPRECATED only logs a warning upstream.
    Ok(SetInit {
        o: o.clone(),
        path,
    })
}

// ------------------------------------------------------------------ av_opt_set

/// `av_opt_set()`.
pub fn av_opt_set(obj: &mut OptObject, name: &str, val: Option<&str>, search_flags: i32) -> i32 {
    let init = match opt_set_init(obj, name, search_flags, None) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if init.o.type_.is_array() {
        opt_set_array(obj, init.path.as_deref(), &init.o, val)
    } else {
        opt_set_elem_path(obj, init.path.as_deref(), &init.o, val)
    }
}

/// Build the const table and target for one scalar option set.
fn opt_set_elem_path(
    obj: &mut OptObject,
    path: Option<&[usize]>,
    o: &AVOption,
    val: Option<&str>,
) -> i32 {
    let consts = match build_const_table(if path.is_some() { Some(&*obj) } else { None }, o) {
        Ok(c) => c,
        Err(e) => return e,
    };
    match path {
        Some(path) => {
            let leaf = obj.path_get_mut(path);
            let mut tgt = ObjTarget { obj: leaf, o };
            opt_set_elem(o, val, &consts, &mut tgt)
        }
        None => {
            let mut tgt = NullTarget;
            opt_set_elem(o, val, &consts, &mut tgt)
        }
    }
}

// --------------------------------------------------------------- av_opt_eval

fn opt_eval_number(
    obj: &OptObject,
    o: Option<&AVOption>,
    expected: AVOptionType,
    val: &str,
    out: &mut [u8],
) -> i32 {
    let Some(o) = o else { return EINVAL };
    if o.type_ != expected || o.flags & AV_OPT_FLAG_READONLY != 0 {
        return EINVAL;
    }
    let consts = match build_const_table(Some(obj), o) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let mut tgt = PodTarget { bytes: out };
    set_string_number(o, Some(val), &consts, &mut tgt)
}

macro_rules! opt_eval {
    ($name:ident, $opttype:expr, $store:ident) => {
        /// Port of the corresponding `av_opt_eval_*()` function.
        pub fn $name(obj: &OptObject, o: Option<&AVOption>, val: &str, out: &mut $store) -> i32
        {
            // C passes `out` directly: the previous value is read for the
            // FLAGS '+'/'-' update, so seed the local buffer from it.
            let mut bytes = out.to_le_bytes();
            let ret = opt_eval_number(obj, o, $opttype, val, &mut bytes);
            if ret >= 0 {
                *out = <$store>::from_le_bytes(bytes);
            }
            ret
        }
    };
}

opt_eval!(av_opt_eval_flags, AVOptionType::FLAGS, i32);
opt_eval!(av_opt_eval_int, AVOptionType::INT, i32);
opt_eval!(av_opt_eval_uint, AVOptionType::UINT, u32);
opt_eval!(av_opt_eval_int64, AVOptionType::INT64, i64);
opt_eval!(av_opt_eval_float, AVOptionType::FLOAT, f32);
opt_eval!(av_opt_eval_double, AVOptionType::DOUBLE, f64);

/// `av_opt_eval_q()`.
pub fn av_opt_eval_q(
    obj: &OptObject,
    o: Option<&AVOption>,
    val: &str,
    out: &mut AVRational,
) -> i32 {
    let mut bytes = [0u8; 8];
    let ret = opt_eval_number(obj, o, AVOptionType::RATIONAL, val, &mut bytes);
    if ret >= 0 {
        *out = pod_read_rational(&bytes);
    }
    ret
}

// ------------------------------------------------------------ typed setters

fn set_number(
    obj: &mut OptObject,
    name: &str,
    num: f64,
    den: i32,
    intnum: i64,
    search_flags: i32,
    require_type: Option<AVOptionType>,
) -> i32 {
    let init = match opt_set_init(obj, name, search_flags, require_type) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let field = init
        .path
        .as_deref()
        .and_then(|path| obj.path_get_mut(path).field_mut(&init.o));
    write_number(&init.o, field, num, den, intnum, false)
}

/// `av_opt_set_int()`.
pub fn av_opt_set_int(obj: &mut OptObject, name: &str, val: i64, search_flags: i32) -> i32 {
    set_number(obj, name, 1.0, 1, val, search_flags, None)
}

/// `av_opt_set_double()`.
pub fn av_opt_set_double(obj: &mut OptObject, name: &str, val: f64, search_flags: i32) -> i32 {
    set_number(obj, name, val, 1, 1, search_flags, None)
}

/// `av_opt_set_q()`.
pub fn av_opt_set_q(
    obj: &mut OptObject,
    name: &str,
    val: AVRational,
    search_flags: i32,
) -> i32 {
    set_number(obj, name, f64::from(val.num), val.den, 1, search_flags, None)
}

/// `av_opt_set_bin()`.
pub fn av_opt_set_bin(
    obj: &mut OptObject,
    name: &str,
    val: &[u8],
    search_flags: i32,
) -> i32 {
    let init = match opt_set_init(obj, name, search_flags, Some(AVOptionType::BINARY)) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if let Some(path) = init.path.as_deref() {
        let leaf = obj.path_get_mut(path);
        *leaf.bin_mut(init.o.offset) = val.to_vec();
    }
    let _ = val.len();
    0
}

/// `av_opt_set_image_size()`.
pub fn av_opt_set_image_size(
    obj: &mut OptObject,
    name: &str,
    w: i32,
    h: i32,
    search_flags: i32,
) -> i32 {
    let init = match opt_set_init(obj, name, search_flags, Some(AVOptionType::IMAGE_SIZE)) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if w < 0 || h < 0 {
        return EINVAL;
    }
    if let Some(path) = init.path.as_deref() {
        let leaf = obj.path_get_mut(path);
        leaf.ensure_len(init.o.offset + 8);
        leaf.set_i32(init.o.offset, w);
        leaf.set_i32(init.o.offset + 4, h);
    }
    0
}

/// `av_opt_set_video_rate()`.
pub fn av_opt_set_video_rate(
    obj: &mut OptObject,
    name: &str,
    val: AVRational,
    search_flags: i32,
) -> i32 {
    set_number(
        obj,
        name,
        f64::from(val.num),
        val.den,
        1,
        search_flags,
        Some(AVOptionType::VIDEO_RATE),
    )
}

fn set_format(
    obj: &mut OptObject,
    name: &str,
    fmt: i32,
    search_flags: i32,
    type_: AVOptionType,
    nb_fmts: i32,
) -> i32 {
    let init = match opt_set_init(obj, name, search_flags, Some(type_)) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let min = init.o.min.max(-1.0);
    let max = init.o.max.min(f64::from(nb_fmts - 1));
    if f64::from(fmt) < min || f64::from(fmt) > max {
        return ERANGE;
    }
    if let Some(path) = init.path.as_deref() {
        let leaf = obj.path_get_mut(path);
        leaf.ensure_len(init.o.offset + 4);
        leaf.set_i32(init.o.offset, fmt);
    }
    0
}

/// `av_opt_set_pixel_fmt()`.
pub fn av_opt_set_pixel_fmt(
    obj: &mut OptObject,
    name: &str,
    fmt: i32,
    search_flags: i32,
) -> i32 {
    set_format(obj, name, fmt, search_flags, AVOptionType::PIXEL_FMT, AV_PIX_FMT_NB)
}

/// `av_opt_set_sample_fmt()`.
pub fn av_opt_set_sample_fmt(
    obj: &mut OptObject,
    name: &str,
    fmt: i32,
    search_flags: i32,
) -> i32 {
    set_format(obj, name, fmt, search_flags, AVOptionType::SAMPLE_FMT, AV_SAMPLE_FMT_NB)
}

/// `av_opt_set_dict_val()`.
pub fn av_opt_set_dict_val(
    obj: &mut OptObject,
    name: &str,
    val: Option<&AVDictionary>,
    search_flags: i32,
) -> i32 {
    let init = match opt_set_init(obj, name, search_flags, Some(AVOptionType::DICT)) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if let Some(path) = init.path.as_deref() {
        let leaf = obj.path_get_mut(path);
        *leaf.dict_mut(init.o.offset) = val.cloned();
    }
    0
}

/// `av_opt_set_chlayout()`.
pub fn av_opt_set_chlayout(
    obj: &mut OptObject,
    name: &str,
    channel_layout: &AVChannelLayout,
    search_flags: i32,
) -> i32 {
    let init = match opt_set_init(obj, name, search_flags, Some(AVOptionType::CHLAYOUT)) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if let Some(path) = init.path.as_deref() {
        let leaf = obj.path_get_mut(path);
        *leaf.layout_mut(init.o.offset) = channel_layout.clone();
    }
    0
}

// ------------------------------------------------------------------ av_opt_get

/// Format one option field as text (`opt_get_elem()`).
///
/// Returns `Ok(None)` for a C NULL (only possible with
/// [`AV_OPT_ALLOW_NULL`] on pointer types).
fn opt_get_elem(
    o: &AVOption,
    field: Option<FieldRef<'_>>,
    search_flags: i32,
) -> Result<Option<String>, i32> {
    let allow_null = search_flags & AV_OPT_ALLOW_NULL != 0;
    let pod = field_pod_ref(field.as_ref());
    let b = pod.unwrap_or(&[]);
    // Buffer-backed conversions go through snprintf(buf, 128); a would-be
    // length >= 128 is AVERROR(EINVAL). String/binary/dict return heap text.
    let buf = |s: String| -> Result<Option<String>, i32> {
        if s.len() >= 128 { Err(EINVAL) } else { Ok(Some(s)) }
    };
    match o.type_.base() {
        AVOptionType::BOOL => buf(get_bool_name(pod_read_i32(b)).to_string()),
        AVOptionType::FLAGS => buf(format!("0x{:08X}", pod_read_i32(b) as u32)),
        AVOptionType::INT => buf(format!("{}", pod_read_i32(b))),
        AVOptionType::UINT => buf(format!("{}", pod_read_u32(b))),
        AVOptionType::INT64 => buf(format!("{}", pod_read_i64(b))),
        AVOptionType::UINT64 => buf(format!("{}", pod_read_u64(b))),
        AVOptionType::FLOAT => buf(format_f(f64::from(pod_read_f32(b)))),
        AVOptionType::DOUBLE => buf(format_f(pod_read_f64(b))),
        AVOptionType::VIDEO_RATE | AVOptionType::RATIONAL => {
            let q = pod_read_rational(b);
            buf(format!("{}/{}", q.num, q.den))
        }
        AVOptionType::CONST => buf(format!("{}", o.default_val.as_i64())),
        AVOptionType::STRING => match field {
            Some(FieldRef::Str(Some(s))) => Ok(Some(s.to_string())),
            _ if allow_null => Ok(None),
            _ => Ok(Some(String::new())),
        },
        AVOptionType::BINARY => {
            let bytes = match field {
                Some(FieldRef::Bin(x)) => x,
                _ => &[],
            };
            if allow_null && bytes.is_empty() {
                // C: !*(uint8_t **)dst && ALLOW_NULL -> NULL. The pointer is
                // NULL whenever the binary is empty (set_string_binary).
                return Ok(None);
            }
            if (bytes.len() as u64) * 2 + 1 > i32::MAX as u64 {
                return Err(EINVAL);
            }
            let mut s = String::with_capacity(bytes.len() * 2);
            for byte in bytes {
                let _ = fmt::Write::write_fmt(&mut s, format_args!("{byte:02X}"));
            }
            Ok(Some(s))
        }
        AVOptionType::IMAGE_SIZE => buf(format!("{}x{}", pod_read_i32(b), pod_read_i32(&b.get(4..).unwrap_or(&[])))),
        AVOptionType::PIXEL_FMT => buf(
            av_pix_fmt_name(pod_read_i32(b))
                .unwrap_or("none")
                .to_string(),
        ),
        AVOptionType::SAMPLE_FMT => buf(
            av_get_sample_fmt_name(pod_read_i32(b))
                .unwrap_or("none")
                .to_string(),
        ),
        AVOptionType::DURATION => buf(format_duration(pod_read_i64(b))),
        AVOptionType::COLOR => buf(format!(
            "0x{:02x}{:02x}{:02x}{:02x}",
            b.first().copied().unwrap_or(0),
            b.get(1).copied().unwrap_or(0),
            b.get(2).copied().unwrap_or(0),
            b.get(3).copied().unwrap_or(0)
        )),
        AVOptionType::CHLAYOUT => {
            let layout = match field {
                Some(FieldRef::Layout(l)) => l.describe(),
                _ => AVChannelLayout::default().describe(),
            };
            // av_channel_layout_describe returns bp.len + 1 with a fixed
            // 128-byte AVBPrint, i.e. >= 128 exactly when the full text is
            // at least 127 bytes.
            if layout.len() >= 127 { Err(EINVAL) } else { Ok(Some(layout)) }
        }
        AVOptionType::DICT => {
            let d = match field {
                Some(FieldRef::Dict(d)) => d,
                _ => None,
            };
            if d.is_none() && allow_null {
                Ok(None)
            } else {
                av_dict_get_string(d, '=', ':').map(Some)
            }
        }
        _ => Err(EINVAL),
    }
}

/// `opt_get_array()`: serialize every array element, escaping separator and
/// backslash. Returns None when the array is empty (C sets `*out_val = NULL`).
fn opt_get_array(o: &AVOption, array: &OptArray) -> Result<Option<String>, i32> {
    let sep = opt_array_sep(o);
    let mut out = String::new();
    for (i, elem) in array.elems.iter().enumerate() {
        let field = elem_field_ref(elem, o);
        let text = opt_get_elem(o, Some(field), 0)?.unwrap_or_default();
        if i != 0 {
            out.push(sep as char);
        }
        // C escapes byte-wise; for UTF-8 text only ASCII bytes can equal the
        // separator or a backslash, so char-wise escaping is equivalent.
        for ch in text.chars() {
            let mut tmp = [0u8; 4];
            let enc = ch.encode_utf8(&mut tmp).as_bytes();
            if enc.len() == 1 && (enc[0] == sep || enc[0] == b'\\') {
                out.push('\\');
            }
            out.push(ch);
        }
    }
    if array.elems.is_empty() { Ok(None) } else { Ok(Some(out)) }
}

/// `av_opt_get()`.
pub fn av_opt_get(
    obj: &OptObject,
    name: &str,
    search_flags: i32,
    out_val: &mut Option<String>,
) -> i32 {
    let Some((o, Some(path))) = av_opt_find2(obj, name, None, 0, search_flags) else {
        return AVERROR_OPTION_NOT_FOUND;
    };
    if o.offset == 0 && o.type_ != AVOptionType::CONST {
        return AVERROR_OPTION_NOT_FOUND;
    }
    let leaf = obj.path_get(&path);
    if o.type_.is_array() {
        let array = leaf.array_ref(o.offset).cloned().unwrap_or_default();
        return match opt_get_array(&o, &array) {
            Err(e) => e,
            Ok(Some(s)) => {
                *out_val = Some(s);
                0
            }
            Ok(None) => {
                if search_flags & AV_OPT_ALLOW_NULL != 0 {
                    *out_val = None;
                } else {
                    *out_val = Some(String::new());
                }
                0
            }
        };
    }
    let field = leaf.field_ref(&o);
    match opt_get_elem(&o, field, search_flags) {
        Err(e) => e,
        Ok(v) => {
            *out_val = v;
            0
        }
    }
}

fn get_number(
    obj: &OptObject,
    name: &str,
    search_flags: i32,
) -> Result<(f64, i32, i64), i32> {
    let Some((o, Some(path))) = av_opt_find2(obj, name, None, 0, search_flags) else {
        return Err(AVERROR_OPTION_NOT_FOUND);
    };
    if o.type_.is_array() {
        return Err(EINVAL);
    }
    let leaf = obj.path_get(&path);
    let field = leaf.field_ref(&o);
    let (mut num, mut den, mut intnum) = (1.0f64, 1i32, 1i64);
    let ret = read_number(&o, field, &mut num, &mut den, &mut intnum);
    if ret < 0 { Err(ret) } else { Ok((num, den, intnum)) }
}

/// `av_opt_get_int()`.
pub fn av_opt_get_int(obj: &OptObject, name: &str, search_flags: i32) -> Result<i64, i32> {
    let (num, den, intnum) = get_number(obj, name, search_flags)?;
    if num == f64::from(den) {
        Ok(intnum)
    } else {
        Ok((num * intnum as f64 / f64::from(den)) as i64)
    }
}

/// `av_opt_get_double()`.
pub fn av_opt_get_double(obj: &OptObject, name: &str, search_flags: i32) -> Result<f64, i32> {
    let (num, den, intnum) = get_number(obj, name, search_flags)?;
    Ok(num * intnum as f64 / f64::from(den))
}

/// `av_opt_get_q()`.
pub fn av_opt_get_q(
    obj: &OptObject,
    name: &str,
    search_flags: i32,
) -> Result<AVRational, i32> {
    let (num, den, intnum) = get_number(obj, name, search_flags)?;
    if num == 1.0 && intnum as i32 as i64 == intnum {
        Ok(AVRational::new(intnum as i32, den))
    } else {
        Ok(double_to_rational(num * intnum as f64 / f64::from(den)))
    }
}

/// `av_opt_get_image_size()`.
pub fn av_opt_get_image_size(
    obj: &OptObject,
    name: &str,
    search_flags: i32,
) -> Result<(i32, i32), i32> {
    let Some((o, Some(path))) = av_opt_find2(obj, name, None, 0, search_flags) else {
        return Err(AVERROR_OPTION_NOT_FOUND);
    };
    if o.type_ != AVOptionType::IMAGE_SIZE {
        return Err(EINVAL);
    }
    let leaf = obj.path_get(&path);
    if let Some(FieldRef::Pod(b)) = leaf.field_ref(&o) {
        Ok((pod_read_i32(b), pod_read_i32(b.get(4..).unwrap_or(&[]))))
    } else {
        Ok((0, 0))
    }
}

/// `av_opt_get_video_rate()`.
pub fn av_opt_get_video_rate(
    obj: &OptObject,
    name: &str,
    search_flags: i32,
) -> Result<AVRational, i32> {
    av_opt_get_q(obj, name, search_flags)
}

fn get_format(
    obj: &OptObject,
    name: &str,
    search_flags: i32,
    type_: AVOptionType,
) -> Result<i32, i32> {
    let Some((o, Some(path))) = av_opt_find2(obj, name, None, 0, search_flags) else {
        return Err(AVERROR_OPTION_NOT_FOUND);
    };
    if o.type_ != type_ {
        return Err(EINVAL);
    }
    let leaf = obj.path_get(&path);
    match leaf.field_ref(&o) {
        Some(FieldRef::Pod(b)) => Ok(pod_read_i32(b)),
        _ => Ok(0),
    }
}

/// `av_opt_get_pixel_fmt()`.
pub fn av_opt_get_pixel_fmt(
    obj: &OptObject,
    name: &str,
    search_flags: i32,
) -> Result<i32, i32> {
    get_format(obj, name, search_flags, AVOptionType::PIXEL_FMT)
}

/// `av_opt_get_sample_fmt()`.
pub fn av_opt_get_sample_fmt(
    obj: &OptObject,
    name: &str,
    search_flags: i32,
) -> Result<i32, i32> {
    get_format(obj, name, search_flags, AVOptionType::SAMPLE_FMT)
}

/// `av_opt_get_chlayout()`.
pub fn av_opt_get_chlayout(
    obj: &OptObject,
    name: &str,
    search_flags: i32,
) -> Result<AVChannelLayout, i32> {
    let Some((o, Some(path))) = av_opt_find2(obj, name, None, 0, search_flags) else {
        return Err(AVERROR_OPTION_NOT_FOUND);
    };
    if o.type_ != AVOptionType::CHLAYOUT {
        return Err(EINVAL);
    }
    let leaf = obj.path_get(&path);
    Ok(leaf.layout_ref(o.offset).cloned().unwrap_or_default())
}

/// `av_opt_get_dict_val()`.
pub fn av_opt_get_dict_val(
    obj: &OptObject,
    name: &str,
    search_flags: i32,
) -> Result<Option<AVDictionary>, i32> {
    let Some((o, Some(path))) = av_opt_find2(obj, name, None, 0, search_flags) else {
        return Err(AVERROR_OPTION_NOT_FOUND);
    };
    if o.type_ != AVOptionType::DICT {
        return Err(EINVAL);
    }
    let leaf = obj.path_get(&path);
    Ok(leaf.dict_ref(o.offset).cloned())
}

/// `av_opt_flag_is_set()`: non-zero when `flag_name`'s bit is set in
/// `field_name`.
pub fn av_opt_flag_is_set(obj: &OptObject, field_name: &str, flag_name: &str) -> i32 {
    let field = av_opt_find(obj, field_name, None, 0, 0);
    let unit = field.as_ref().and_then(|f| f.unit.clone());
    let flag = av_opt_find(obj, flag_name, unit.as_deref(), 0, 0);
    let (Some(_field), Some(flag)) = (field, flag) else {
        return 0;
    };
    if flag.type_ != AVOptionType::CONST {
        return 0;
    }
    let Ok(res) = av_opt_get_int(obj, field_name, 0) else {
        return 0;
    };
    (res & flag.default_val.as_i64()) as i32
}

// ------------------------------------------------------------ find and next

/// `av_opt_next()`: iterate the option table of `obj`'s class.
#[must_use]
pub fn av_opt_next<'a>(obj: &'a OptObject, last: Option<&AVOption>) -> Option<&'a AVOption> {
    let opts = &obj.class().option;
    match last {
        None => opts.first(),
        Some(last) => {
            let idx = opts.iter().position(|o| std::ptr::eq(o, last))?;
            opts.get(idx + 1)
        }
    }
}

/// `av_opt_find2()`: look for an option, optionally in children.
///
/// The C function returns a pointer and writes the target object through
/// `target_obj`; here the option descriptor is cloned and the target is a
/// child path (`None` for a fake object, `Some(vec![])` for the object
/// itself).
#[must_use]
pub fn av_opt_find2(
    obj: &OptObject,
    name: &str,
    unit: Option<&str>,
    opt_flags: i32,
    search_flags: i32,
) -> Option<(AVOption, Option<Vec<usize>>)> {
    if search_flags & AV_OPT_SEARCH_CHILDREN != 0 {
        if search_flags & AV_OPT_SEARCH_FAKE_OBJ != 0 {
            let mut iter = 0usize;
            while let Some(child_class) = av_opt_child_class_iterate(obj.class(), &mut iter) {
                let fake = OptObject::fake(child_class);
                if let Some((o, _)) = av_opt_find2(&fake, name, unit, opt_flags, search_flags) {
                    return Some((o, None));
                }
            }
        } else {
            for (idx, child) in obj.children.iter().enumerate() {
                if let Some((o, sub)) = av_opt_find2(child, name, unit, opt_flags, search_flags) {
                    let mut path = vec![idx];
                    if let Some(sub) = sub {
                        path.extend(sub);
                    }
                    return Some((o, Some(path)));
                }
            }
        }
    }

    let mut last: Option<&AVOption> = None;
    while let Some(o) = av_opt_next(obj, last) {
        let name_ok = o.name == name;
        let flags_ok = o.flags & opt_flags == opt_flags;
        let unit_ok = match unit {
            None => o.type_ != AVOptionType::CONST,
            Some(u) => {
                o.type_ == AVOptionType::CONST && o.unit.as_deref() == Some(u)
            }
        };
        if name_ok && flags_ok && unit_ok {
            let target = if search_flags & AV_OPT_SEARCH_FAKE_OBJ != 0 {
                None
            } else {
                Some(Vec::new())
            };
            return Some((o.clone(), target));
        }
        last = Some(o);
    }
    None
}

/// `av_opt_find()`.
#[must_use]
pub fn av_opt_find(
    obj: &OptObject,
    name: &str,
    unit: Option<&str>,
    opt_flags: i32,
    search_flags: i32,
) -> Option<AVOption> {
    av_opt_find2(obj, name, unit, opt_flags, search_flags).map(|(o, _)| o)
}

/// `av_opt_child_next()`: index of the next child object.
#[must_use]
pub fn av_opt_child_next(obj: &OptObject, prev: Option<usize>) -> Option<usize> {
    let next = prev.map_or(0, |p| p + 1);
    if next < obj.children.len() { Some(next) } else { None }
}

/// `av_opt_child_class_iterate()`.
#[must_use]
pub fn av_opt_child_class_iterate(parent: &AVClass, iter: &mut usize) -> Option<Arc<AVClass>> {
    parent.child_class_iterate.and_then(|f| f(iter))
}

// ---------------------------------------------------------------- defaults

/// `av_opt_set_defaults()`.
pub fn av_opt_set_defaults(s: &mut OptObject) {
    av_opt_set_defaults2(s, 0, 0);
}

/// `av_opt_set_defaults2()`.
pub fn av_opt_set_defaults2(s: &mut OptObject, mask: i32, flags: i32) {
    let opts = s.class().option.clone();
    for opt in &opts {
        if (opt.flags & mask) != flags {
            continue;
        }
        if opt.flags & AV_OPT_FLAG_READONLY != 0 {
            continue;
        }
        if opt.type_.is_array() {
            let sep = opt_array_sep(opt);
            debug_assert!(
                sep != 0 && sep != b'\\' && !sep.is_ascii_alphanumeric(),
                "invalid array separator"
            );
            if let Some(arr) = opt.array_def() {
                if let Some(def) = &arr.def {
                    opt_set_array(s, Some(&[]), opt, Some(def));
                }
            }
            continue;
        }
        match opt.type_.base() {
            AVOptionType::CONST => {}
            AVOptionType::BOOL
            | AVOptionType::FLAGS
            | AVOptionType::INT
            | AVOptionType::UINT
            | AVOptionType::INT64
            | AVOptionType::UINT64
            | AVOptionType::DURATION
            | AVOptionType::PIXEL_FMT
            | AVOptionType::SAMPLE_FMT => {
                let dst = s.field_mut(opt);
                write_number(opt, dst, 1.0, 1, opt.default_val.as_i64(), true);
            }
            AVOptionType::DOUBLE | AVOptionType::FLOAT => {
                let dst = s.field_mut(opt);
                write_number(opt, dst, opt.default_val.as_dbl(), 1, 1, true);
            }
            AVOptionType::RATIONAL => {
                let val = av_d2q(opt.default_val.as_dbl(), i32::MAX);
                let dst = s.field_mut(opt);
                write_number(opt, dst, 1.0, val.den, i64::from(val.num), true);
            }
            AVOptionType::COLOR => {
                let dst = field_pod_mut(s.field_mut(opt));
                set_string_color(opt.default_val.as_str(), dst);
            }
            AVOptionType::STRING => {
                let f = s.field_mut(opt);
                match f {
                    Some(FieldMut::Str(st)) => {
                        set_string(opt.default_val.as_str(), Some(st));
                    }
                    _ => {
                        set_string(opt.default_val.as_str(), None);
                    }
                }
            }
            AVOptionType::IMAGE_SIZE => {
                let dst = field_pod_mut(s.field_mut(opt));
                set_string_image_size(opt, opt.default_val.as_str(), dst);
            }
            AVOptionType::VIDEO_RATE => {
                let mut q = AVRational::new(0, 1);
                let ret = set_string_video_rate(
                    opt.default_val.as_str().unwrap_or(""),
                    Some(&mut q),
                );
                if ret >= 0 {
                    if let Some(FieldMut::Pod(b)) = s.field_mut(opt) {
                        pod_write_rational(b, q);
                    }
                }
            }
            AVOptionType::BINARY => {
                let f = s.field_mut(opt);
                match f {
                    Some(FieldMut::Bin(b)) => {
                        set_string_binary(opt.default_val.as_str(), Some(b));
                    }
                    _ => {
                        set_string_binary(opt.default_val.as_str(), None);
                    }
                }
            }
            AVOptionType::CHLAYOUT => {
                let f = s.field_mut(opt);
                match f {
                    Some(FieldMut::Layout(l)) => {
                        set_string_channel_layout(opt.default_val.as_str(), Some(l));
                    }
                    _ => {
                        set_string_channel_layout(opt.default_val.as_str(), None);
                    }
                }
            }
            AVOptionType::DICT => {
                let f = s.field_mut(opt);
                match f {
                    Some(FieldMut::Dict(d)) => {
                        set_string_dict(opt.default_val.as_str(), Some(d));
                    }
                    _ => {
                        set_string_dict(opt.default_val.as_str(), None);
                    }
                }
            }
            _ => { /* C logs a debug message */ }
        }
    }
}

// ------------------------------------------------- string option lists

/// `parse_key_value_pair()` of av_set_options_string().
fn parse_key_value_pair(
    ctx: &mut OptObject,
    buf: &str,
    pos: &mut usize,
    key_val_sep: &str,
    pairs_sep: &str,
) -> i32 {
    let key = av_get_token(buf, pos, key_val_sep);
    if key.is_empty() {
        return EINVAL;
    }
    let next_is_sep = buf
        .as_bytes()
        .get(*pos)
        .is_some_and(|c| key_val_sep.as_bytes().contains(c));
    if !next_is_sep {
        return EINVAL;
    }
    *pos += 1;
    let val = av_get_token(buf, pos, pairs_sep);
    av_opt_set(ctx, &key, Some(&val), AV_OPT_SEARCH_CHILDREN)
}

/// `av_set_options_string()`: parse `key=value` pairs into the object.
/// Returns the number of pairs set or a negative AVERROR.
pub fn av_set_options_string(
    ctx: &mut OptObject,
    opts: Option<&str>,
    key_val_sep: &str,
    pairs_sep: &str,
) -> i32 {
    let Some(opts) = opts else { return 0 };
    let mut pos = 0usize;
    let mut count = 0;
    while pos < opts.len() {
        let ret = parse_key_value_pair(ctx, opts, &mut pos, key_val_sep, pairs_sep);
        if ret < 0 {
            return ret;
        }
        count += 1;
        if pos < opts.len() {
            pos += 1;
        }
    }
    count
}

/// `is_key_char()`.
fn is_key_char(c: u8) -> bool {
    (c | 32).wrapping_sub(b'a') < 26 || c.wrapping_sub(b'0') < 10 || matches!(c, b'-' | b'_' | b'/' | b'.')
}

/// `get_key()`: read a key terminated by `delim`.
fn get_key(opts: &str, pos: usize, delim: &str) -> Result<(String, usize), i32> {
    let bytes = opts.as_bytes();
    let mut p = pos;
    while p < bytes.len() && is_whitespace(bytes[p]) {
        p += 1;
    }
    let key_start = p;
    while p < bytes.len() && is_key_char(bytes[p]) {
        p += 1;
    }
    let key_end = p;
    while p < bytes.len() && is_whitespace(bytes[p]) {
        p += 1;
    }
    if p >= bytes.len() || !delim.as_bytes().contains(&bytes[p]) {
        return Err(EINVAL);
    }
    p += 1;
    Ok((opts[key_start..key_end].to_string(), p))
}

/// `av_opt_get_key_value()`.
pub fn av_opt_get_key_value(
    opts: &str,
    pos: &mut usize,
    key_val_sep: &str,
    pairs_sep: &str,
    flags: u32,
    rkey: &mut Option<String>,
    rval: &mut String,
) -> i32 {
    let mut p = *pos;
    let key = match get_key(opts, p, key_val_sep) {
        Ok((k, np)) => {
            p = np;
            Some(k)
        }
        Err(e) => {
            if flags & AV_OPT_FLAG_IMPLICIT_KEY == 0 {
                return e;
            }
            None
        }
    };
    let val = av_get_token(opts, &mut p, pairs_sep);
    *pos = p;
    *rkey = key;
    *rval = val;
    0
}

/// `av_opt_set_from_string()`: set options from positional shorthand.
pub fn av_opt_set_from_string(
    ctx: &mut OptObject,
    opts: Option<&str>,
    shorthand: Option<&[&str]>,
    key_val_sep: &str,
    pairs_sep: &str,
) -> i32 {
    let Some(opts) = opts else { return 0 };
    let default_sh = [""];
    let shorthand = shorthand.unwrap_or(&default_sh);
    let mut sh_idx = 0usize;
    let mut pos = 0usize;
    let mut count = 0;
    while pos < opts.len() {
        let mut parsed_key: Option<String> = None;
        let mut value = String::new();
        let implicit = shorthand
            .get(sh_idx)
            .is_some_and(|s| !s.is_empty());
        let ret = av_opt_get_key_value(
            opts,
            &mut pos,
            key_val_sep,
            pairs_sep,
            if implicit { AV_OPT_FLAG_IMPLICIT_KEY } else { 0 },
            &mut parsed_key,
            &mut value,
        );
        if ret < 0 {
            return ret;
        }
        if pos < opts.len() {
            pos += 1;
        }
        let key: &str = if let Some(k) = &parsed_key {
            // discard all remaining shorthand
            sh_idx = shorthand.len();
            k
        } else {
            let k = shorthand.get(sh_idx).copied().unwrap_or("");
            sh_idx += 1;
            k
        };
        let ret = av_opt_set(ctx, key, Some(&value), 0);
        if ret < 0 {
            return ret;
        }
        count += 1;
    }
    count
}

// ------------------------------------------------------------------ free

fn free_elem(elem: &mut OptElem) {
    match elem {
        OptElem::Str(s) => *s = None,
        OptElem::Bin(b) => b.clear(),
        OptElem::Dict(d) => *d = None,
        OptElem::Layout(l) => l.uninit(),
        OptElem::Pod(_) => {}
    }
}

fn free_array(a: &mut OptArray) {
    for e in &mut a.elems {
        free_elem(e);
    }
    a.elems.clear();
}

/// `av_opt_free()`: free all allocated option values of the object.
pub fn av_opt_free(obj: &mut OptObject) {
    let opts = obj.class().option.clone();
    for o in &opts {
        if o.type_.is_array() {
            if let Some(OwnedField::Array(a)) = obj.owned.get_mut(&o.offset) {
                free_array(a);
            }
        } else {
            match o.type_.base() {
                AVOptionType::STRING | AVOptionType::BINARY | AVOptionType::DICT => {
                    obj.owned.remove(&o.offset);
                }
                AVOptionType::CHLAYOUT => {
                    if let Some(OwnedField::Layout(l)) = obj.owned.get_mut(&o.offset) {
                        l.uninit();
                    }
                }
                _ => {}
            }
        }
    }
}

// --------------------------------------------------------------- set_dict

/// `av_opt_set_dict2()`: apply every dictionary entry; entries whose key is
/// not an option are moved to `options`.
pub fn av_opt_set_dict2(
    obj: &mut OptObject,
    options: &mut Option<AVDictionary>,
    search_flags: i32,
) -> i32 {
    let Some(dict) = options.as_ref() else { return 0 };
    let entries = dict.entries().to_vec();
    let mut tmp: Option<AVDictionary> = None;
    for t in entries {
        let mut ret = av_opt_set(obj, &t.key, t.value.as_deref(), search_flags);
        if ret == AVERROR_OPTION_NOT_FOUND {
            ret = av_dict_set(&mut tmp, Some(&t.key), t.value.as_deref(), AV_DICT_MULTIKEY);
        }
        if ret < 0 {
            return ret;
        }
    }
    *options = tmp;
    0
}

/// `av_opt_set_dict()`.
pub fn av_opt_set_dict(obj: &mut OptObject, options: &mut Option<AVDictionary>) -> i32 {
    av_opt_set_dict2(obj, options, 0)
}

// ------------------------------------------------------------------ copy

/// Deep-copy one scalar option field from `src` to `dst`.
fn opt_copy_elem(dst: &mut OptObject, src: &OptObject, o: &AVOption) -> i32 {
    match o.type_.base() {
        AVOptionType::STRING => {
            *dst.str_mut(o.offset) = src.str_ref(o.offset).map(str::to_string);
            0
        }
        AVOptionType::BINARY => {
            *dst.bin_mut(o.offset) = src.bin_ref(o.offset).to_vec();
            0
        }
        AVOptionType::CONST => 0,
        AVOptionType::DICT => {
            *dst.dict_mut(o.offset) = src.dict_ref(o.offset).cloned();
            0
        }
        AVOptionType::CHLAYOUT => {
            *dst.layout_mut(o.offset) = src.layout_ref(o.offset).cloned().unwrap_or_default();
            0
        }
        t if opt_is_pod(t) => {
            let size = t.elem_size();
            let bytes = src.data.get(o.offset..o.offset + size).unwrap_or(&[]).to_vec();
            dst.ensure_len(o.offset + size);
            if let Some(field) = dst.data.get_mut(o.offset..o.offset + size) {
                for (d, s) in field.iter_mut().zip(bytes.iter()) {
                    *d = *s;
                }
            }
            0
        }
        _ => EINVAL,
    }
}

/// Deep-copy one array element value.
fn copy_elem_value(dst: &mut OptElem, src: &OptElem, o: &AVOption) -> i32 {
    match (dst, src) {
        (OptElem::Str(d), OptElem::Str(s)) => {
            *d = s.clone();
            0
        }
        (OptElem::Bin(d), OptElem::Bin(s)) => {
            *d = s.clone();
            0
        }
        (OptElem::Dict(d), OptElem::Dict(s)) => {
            *d = s.clone();
            0
        }
        (OptElem::Layout(d), OptElem::Layout(s)) => {
            *d = s.clone();
            0
        }
        (OptElem::Pod(d), OptElem::Pod(s)) => {
            let n = o.type_.base().elem_size();
            d.resize(n, 0);
            for (dd, ss) in d.iter_mut().zip(s.iter()) {
                *dd = *ss;
            }
            0
        }
        _ => EINVAL,
    }
}

/// `opt_copy_array()`.
fn opt_copy_array(dst: &mut OptObject, src: &OptObject, o: &AVOption) -> i32 {
    let src_arr = src.array_ref(o.offset).cloned().unwrap_or_default();
    // C frees the destination array first.
    if let Some(OwnedField::Array(a)) = dst.owned.get_mut(&o.offset) {
        free_array(a);
    }
    let mut out = OptArray::default();
    for e in &src_arr.elems {
        let mut ne = OptElem::default_for(o.type_.base());
        let err = copy_elem_value(&mut ne, e, o);
        if err < 0 {
            return err;
        }
        out.elems.push(ne);
    }
    dst.owned.insert(o.offset, OwnedField::Array(out));
    0
}

/// `av_opt_copy()`: copy all option values between two objects of the same
/// class.
pub fn av_opt_copy(dst: &mut OptObject, src: &OptObject) -> i32 {
    if !Arc::ptr_eq(dst.class_arc(), src.class_arc()) {
        return EINVAL;
    }
    let opts = src.class().option.clone();
    let mut ret = 0;
    for o in &opts {
        let err = if o.type_.is_array() {
            opt_copy_array(dst, src, o)
        } else {
            opt_copy_elem(dst, src, o)
        };
        if err < 0 {
            ret = err;
        }
    }
    ret
}

// ------------------------------------------------------------- array get/set

/// Output of [`av_opt_get_array`] (C writes raw memory via `out_val`).
#[derive(Clone, Debug, PartialEq)]
pub enum ArrayOut {
    /// `out_type == TYPE_BASE(o->type)`: deep-copied elements.
    Elems(Vec<OptElem>),
    /// `out_type == AV_OPT_TYPE_STRING`.
    Strings(Vec<Option<String>>),
    /// `out_type == AV_OPT_TYPE_INT64`.
    Int64(Vec<i64>),
    /// `out_type == AV_OPT_TYPE_DOUBLE`.
    Double(Vec<f64>),
    /// `out_type == AV_OPT_TYPE_RATIONAL`.
    Rational(Vec<AVRational>),
}

/// Input of [`av_opt_set_array`] (C reads raw memory via `val`).
#[derive(Clone, Copy, Debug)]
pub enum ArrayIn<'a> {
    /// `val == NULL`: delete `nb_elems` elements starting at `start_elem`.
    Null,
    /// Elements copied as the option's base type.
    Elems(&'a [OptElem]),
    /// `val_type == AV_OPT_TYPE_STRING`.
    Strings(&'a [&'a str]),
    /// `val_type == AV_OPT_TYPE_INT`.
    Int(&'a [i32]),
    /// `val_type == AV_OPT_TYPE_INT64`.
    Int64(&'a [i64]),
    /// `val_type == AV_OPT_TYPE_FLOAT`.
    Float(&'a [f32]),
    /// `val_type == AV_OPT_TYPE_DOUBLE`.
    Double(&'a [f64]),
    /// `val_type == AV_OPT_TYPE_RATIONAL`.
    Rational(&'a [AVRational]),
}

impl ArrayIn<'_> {
    fn val_type(&self) -> Option<AVOptionType> {
        match self {
            Self::Null => None,
            Self::Elems(_) => None, // must equal the option base type
            Self::Strings(_) => Some(AVOptionType::STRING),
            Self::Int(_) => Some(AVOptionType::INT),
            Self::Int64(_) => Some(AVOptionType::INT64),
            Self::Float(_) => Some(AVOptionType::FLOAT),
            Self::Double(_) => Some(AVOptionType::DOUBLE),
            Self::Rational(_) => Some(AVOptionType::RATIONAL),
        }
    }
}

/// `av_opt_get_array_size()`.
pub fn av_opt_get_array_size(
    obj: &OptObject,
    name: &str,
    search_flags: i32,
) -> Result<u32, i32> {
    let Some((o, Some(path))) = av_opt_find2(obj, name, None, 0, search_flags) else {
        return Err(AVERROR_OPTION_NOT_FOUND);
    };
    if !o.type_.is_array() {
        return Err(EINVAL);
    }
    Ok(obj
        .path_get(&path)
        .array_ref(o.offset)
        .map_or(0, OptArray::count))
}

/// `av_opt_get_array()`.
pub fn av_opt_get_array(
    obj: &OptObject,
    name: &str,
    search_flags: i32,
    start_elem: u32,
    nb_elems: u32,
    out_type: AVOptionType,
) -> Result<ArrayOut, i32> {
    let Some((o, Some(path))) = av_opt_find2(obj, name, None, 0, search_flags) else {
        return Err(AVERROR_OPTION_NOT_FOUND);
    };
    if !o.type_.is_array() || out_type.is_array() {
        return Err(EINVAL);
    }
    let leaf = obj.path_get(&path);
    let array = leaf.array_ref(o.offset).cloned().unwrap_or_default();
    let array_size = array.count();
    if start_elem >= array_size || array_size - start_elem < nb_elems {
        return Err(EINVAL);
    }
    let base = o.type_.base();
    let mut out = match out_type {
        t if t == base => ArrayOut::Elems(Vec::new()),
        AVOptionType::STRING => ArrayOut::Strings(Vec::new()),
        AVOptionType::INT64 => ArrayOut::Int64(Vec::new()),
        AVOptionType::DOUBLE => ArrayOut::Double(Vec::new()),
        AVOptionType::RATIONAL => ArrayOut::Rational(Vec::new()),
        _ => return Err(ENOSYS),
    };
    for i in 0..nb_elems as usize {
        let src = &array.elems[start_elem as usize + i];
        match &mut out {
            ArrayOut::Elems(v) => {
                let mut ne = OptElem::default_for(base);
                let ret = copy_elem_value(&mut ne, src, &o);
                if ret < 0 {
                    return Err(ret);
                }
                v.push(ne);
            }
            ArrayOut::Strings(v) => {
                let field = elem_field_ref(src, &o);
                let text = opt_get_elem(&o, Some(field), search_flags)?;
                v.push(text);
            }
            ArrayOut::Int64(v) => {
                let field = elem_field_ref(src, &o);
                let (mut num, mut den, mut intnum) = (1.0, 1, 1);
                let ret = read_number(&o, Some(field), &mut num, &mut den, &mut intnum);
                if ret < 0 {
                    return Err(ret);
                }
                v.push(if num == f64::from(den) {
                    intnum
                } else {
                    (num * intnum as f64 / f64::from(den)) as i64
                });
            }
            ArrayOut::Double(v) => {
                let field = elem_field_ref(src, &o);
                let (mut num, mut den, mut intnum) = (1.0, 1, 1);
                let ret = read_number(&o, Some(field), &mut num, &mut den, &mut intnum);
                if ret < 0 {
                    return Err(ret);
                }
                v.push(num * intnum as f64 / f64::from(den));
            }
            ArrayOut::Rational(v) => {
                let field = elem_field_ref(src, &o);
                let (mut num, mut den, mut intnum) = (1.0, 1, 1);
                let ret = read_number(&o, Some(field), &mut num, &mut den, &mut intnum);
                if ret < 0 {
                    return Err(ret);
                }
                v.push(if num == 1.0 && intnum as i32 as i64 == intnum {
                    AVRational::new(intnum as i32, den)
                } else {
                    double_to_rational(num * intnum as f64 / f64::from(den))
                });
            }
        }
    }
    Ok(out)
}

/// `av_opt_set_array()`.
pub fn av_opt_set_array(
    obj: &mut OptObject,
    name: &str,
    search_flags: i32,
    start_elem: u32,
    nb_elems: u32,
    val: ArrayIn<'_>,
) -> i32 {
    let init = match opt_set_init(obj, name, search_flags, None) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let o = init.o.clone();
    let Some(path) = init.path.clone() else {
        // C would dereference the NULL target pointer here.
        return EINVAL;
    };
    if !o.type_.is_array() {
        return EINVAL;
    }
    let base = o.type_.base();
    let val_type = val.val_type();
    if let Some(vt) = val_type {
        if vt.is_array() {
            return EINVAL;
        }
    }
    let arr = o.array_def().cloned();
    let old_size = obj
        .path_get(&path)
        .array_ref(o.offset)
        .map_or(0, OptArray::count);
    if start_elem > old_size {
        return EINVAL;
    }
    let new_size: u32 = match &val {
        ArrayIn::Null => {
            if old_size - start_elem < nb_elems {
                return EINVAL;
            }
            old_size - nb_elems
        }
        _ if search_flags & AV_OPT_ARRAY_REPLACE != 0 => {
            if start_elem >= u32::MAX - nb_elems {
                return EINVAL;
            }
            old_size.max(start_elem + nb_elems)
        }
        _ => {
            if nb_elems >= u32::MAX - old_size {
                return EINVAL;
            }
            old_size + nb_elems
        }
    };
    if let Some(arr) = &arr {
        if (arr.size_max != 0 && new_size > arr.size_max)
            || (arr.size_min != 0 && new_size < arr.size_min)
        {
            return EINVAL;
        }
    }

    if matches!(val, ArrayIn::Null) {
        let a = obj.path_get_mut(&path).array_mut(o.offset);
        for e in a
            .elems
            .drain(start_elem as usize..(start_elem + nb_elems) as usize)
        {
            let mut e = e;
            free_elem(&mut e);
        }
        return 0;
    }

    // Stage the new elements first (rollback on failure).
    let mut staged: Vec<OptElem> = Vec::with_capacity(nb_elems as usize);
    let consts = match build_const_table(Some(obj), &o) {
        Ok(c) => c,
        Err(e) => return e,
    };
    for i in 0..nb_elems as usize {
        let mut elem = OptElem::default_for(base);
        match &val {
            ArrayIn::Elems(src) => {
                let Some(s) = src.get(i) else { return EINVAL };
                let ret = copy_elem_value(&mut elem, s, &o);
                if ret < 0 {
                    return ret;
                }
                // validate the range for numeric options
                let (mut num, mut den, mut intnum) = (1.0, 1, 1);
                let field = elem_field_ref(&elem, &o);
                let err = read_number(&o, Some(field), &mut num, &mut den, &mut intnum);
                if err >= 0
                    && base != AVOptionType::FLAGS
                    && (den == 0
                        || o.max * f64::from(den) < num * intnum as f64
                        || o.min * f64::from(den) > num * intnum as f64)
                {
                    return ERANGE;
                }
            }
            ArrayIn::Strings(src) => {
                let Some(s) = src.get(i) else { return EINVAL };
                let mut tgt = ElemTarget { elem: &mut elem };
                let ret = opt_set_elem(&o, Some(s), &consts, &mut tgt);
                if ret < 0 {
                    return ret;
                }
            }
            ArrayIn::Int(src) => {
                let ret = stage_number(&mut elem, &o, 1.0, 1, i64::from(src.get(i).copied().unwrap_or(0)));
                if ret < 0 {
                    return ret;
                }
            }
            ArrayIn::Int64(src) => {
                let ret = stage_number(&mut elem, &o, 1.0, 1, src.get(i).copied().unwrap_or(0));
                if ret < 0 {
                    return ret;
                }
            }
            ArrayIn::Float(src) => {
                let ret = stage_number(&mut elem, &o, f64::from(src.get(i).copied().unwrap_or(0.0)), 1, 1);
                if ret < 0 {
                    return ret;
                }
            }
            ArrayIn::Double(src) => {
                let ret = stage_number(&mut elem, &o, src.get(i).copied().unwrap_or(0.0), 1, 1);
                if ret < 0 {
                    return ret;
                }
            }
            ArrayIn::Rational(src) => {
                let q = src.get(i).copied().unwrap_or(AVRational::new(0, 1));
                let ret = stage_number(&mut elem, &o, 1.0, q.den, i64::from(q.num));
                if ret < 0 {
                    return ret;
                }
            }
            ArrayIn::Null => unreachable!(),
        }
        staged.push(elem);
    }

    // Commit.
    let a = obj.path_get_mut(&path).array_mut(o.offset);
    if start_elem == 0 && nb_elems as usize == new_size as usize {
        free_array(a);
        a.elems = staged;
        return 0;
    }
    let old_len = a.elems.len();
    a.elems
        .resize(new_size as usize, OptElem::default_for(base));
    if search_flags & AV_OPT_ARRAY_REPLACE != 0 {
        for i in start_elem as usize..(start_elem as usize + nb_elems as usize).min(old_len) {
            free_elem(&mut a.elems[i]);
        }
    } else {
        for k in (start_elem as usize..old_len).rev() {
            a.elems.swap(k, k + nb_elems as usize);
        }
    }
    for (i, e) in staged.into_iter().enumerate() {
        a.elems[start_elem as usize + i] = e;
    }
    0
}

fn stage_number(elem: &mut OptElem, o: &AVOption, num: f64, den: i32, intnum: i64) -> i32 {
    let field = elem_field_mut(elem, o);
    write_number(o, field, num, den, intnum, false)
}

// ---------------------------------------------------------------- ranges

/// `AVOptionRange`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AVOptionRange {
    /// Human-readable description of the range.
    pub str_: Option<String>,
    /// Value range.
    pub value_min: f64,
    /// Value range.
    pub value_max: f64,
    /// Component range.
    pub component_min: f64,
    /// Component range.
    pub component_max: f64,
    /// 1 for a range, 0 for a single value.
    pub is_range: i32,
}

/// `AVOptionRanges`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AVOptionRanges {
    /// `nb_ranges * nb_components` entries.
    pub range: Vec<Option<AVOptionRange>>,
    /// Number of ranges per component.
    pub nb_ranges: i32,
    /// Number of components.
    pub nb_components: i32,
}

/// `av_opt_query_ranges()`.
pub fn av_opt_query_ranges(
    obj: &OptObject,
    key: &str,
    flags: i32,
) -> Result<AVOptionRanges, i32> {
    let mut ranges = match obj.class().query_ranges {
        Some(cb) => cb(obj, key, flags)?,
        None => av_opt_query_ranges_default(obj, key, flags)?,
    };
    let ret = if flags & AV_OPT_MULTI_COMPONENT_RANGE != 0 {
        ranges.nb_components
    } else {
        1
    };
    ranges.nb_components = ret;
    Ok(ranges)
}

/// `av_opt_query_ranges_default()`.
pub fn av_opt_query_ranges_default(
    obj: &OptObject,
    key: &str,
    flags: i32,
) -> Result<AVOptionRanges, i32> {
    // Note: av_opt_find2 returns None for a fake object's target but the
    // option itself is still found, exactly like C.
    let field = av_opt_find(obj, key, None, 0, flags).ok_or(ENOMEM)?;
    let mut range = AVOptionRange {
        is_range: 1,
        value_min: field.min,
        value_max: field.max,
        ..AVOptionRange::default()
    };
    match field.type_ {
        AVOptionType::BOOL
        | AVOptionType::INT
        | AVOptionType::UINT
        | AVOptionType::INT64
        | AVOptionType::UINT64
        | AVOptionType::PIXEL_FMT
        | AVOptionType::SAMPLE_FMT
        | AVOptionType::FLOAT
        | AVOptionType::DOUBLE
        | AVOptionType::DURATION
        | AVOptionType::COLOR => {}
        AVOptionType::STRING => {
            range.component_min = 0.0;
            range.component_max = 0x10FFFF as f64; // max unicode value
            range.value_min = -1.0;
            range.value_max = i32::MAX as f64;
        }
        AVOptionType::RATIONAL => {
            range.component_min = i32::MIN as f64;
            range.component_max = i32::MAX as f64;
        }
        AVOptionType::IMAGE_SIZE => {
            range.component_min = 0.0;
            range.component_max = (i32::MAX / 128 / 8) as f64;
            range.value_min = 0.0;
            range.value_max = (i32::MAX / 8) as f64;
        }
        AVOptionType::VIDEO_RATE => {
            range.component_min = 1.0;
            range.component_max = i32::MAX as f64;
            range.value_min = 1.0;
            range.value_max = i32::MAX as f64;
        }
        _ => return Err(ENOSYS),
    }
    Ok(AVOptionRanges {
        range: vec![Some(range)],
        nb_ranges: 1,
        nb_components: 1,
    })
}

/// `av_opt_freep_ranges()`: frees the ranges (Rust drops them).
pub fn av_opt_freep_ranges(ranges: &mut Option<AVOptionRanges>) {
    *ranges = None;
}

// ------------------------------------------------------ is_set_to_default

/// `av_opt_is_set_to_default()`.
pub fn av_opt_is_set_to_default(obj: &OptObject, o: &AVOption) -> i32 {
    if o.type_.is_array() {
        let def = o.array_def().and_then(|a| a.def.as_deref());
        let array = obj.array_ref(o.offset).cloned().unwrap_or_default();
        let val = match opt_get_array(&o, &array) {
            Ok(v) => v,
            Err(e) => return e,
        };
        return match (val, def) {
            (None, None) => 1,
            (Some(v), Some(d)) => i32::from(v == d),
            _ => 0,
        };
    }
    match o.type_ {
        AVOptionType::CONST => 1,
        AVOptionType::BOOL
        | AVOptionType::FLAGS
        | AVOptionType::PIXEL_FMT
        | AVOptionType::SAMPLE_FMT
        | AVOptionType::INT
        | AVOptionType::UINT
        | AVOptionType::DURATION
        | AVOptionType::INT64
        | AVOptionType::UINT64 => {
            let field = obj.field_ref(o);
            let (mut num, mut den, mut i64v) = (1.0, 1, 1);
            read_number(o, field, &mut num, &mut den, &mut i64v);
            i32::from(o.default_val.as_i64() == i64v)
        }
        AVOptionType::CHLAYOUT => {
            let mut ch_layout = AVChannelLayout::default();
            if let Some(def) = o.default_val.as_str() {
                match AVChannelLayout::from_string(def) {
                    Ok(l) => ch_layout = l,
                    Err(e) => return e,
                }
            }
            let dst = obj.layout_ref(o.offset).cloned().unwrap_or_default();
            i32::from(dst.compare(&ch_layout) == 0)
        }
        AVOptionType::STRING => {
            let cur = obj.str_ref(o.offset);
            let def = o.default_val.as_str();
            match (cur, def) {
                (None, None) => 1,
                (Some(c), Some(d)) => i32::from(c == d),
                _ => 0,
            }
        }
        AVOptionType::DOUBLE => {
            let d = obj.get_f64(o.offset);
            i32::from(o.default_val.as_dbl() == d || d.is_nan() && o.default_val.as_dbl().is_nan())
        }
        AVOptionType::FLOAT => {
            let d = f64::from(obj.get_f32(o.offset));
            let def = o.default_val.as_dbl();
            i32::from((def as f32) as f64 == d || d.is_nan() && def.is_nan())
        }
        AVOptionType::RATIONAL => {
            let v = obj.get_rational(o.offset);
            let q = av_d2q(o.default_val.as_dbl(), i32::MAX);
            i32::from(av_cmp_q(v, q) == 0 || (q.den == 0 && v.den == 0))
        }
        AVOptionType::BINARY => {
            let opt = obj.bin_ref(o.offset);
            let def = o.default_val.as_str();
            if opt.is_empty() && def.map_or(true, str::is_empty) {
                return 1;
            }
            let Some(def) = def.filter(|d| !d.is_empty()) else { return 0 };
            if opt.len() != def.len() / 2 {
                return 0;
            }
            let mut tmp: Vec<u8> = Vec::new();
            let ret = set_string_binary(Some(def), Some(&mut tmp));
            if ret == 0 {
                i32::from(opt == tmp.as_slice())
            } else {
                ret
            }
        }
        AVOptionType::DICT => {
            let mut dict1: Option<AVDictionary> = None;
            let def = o.default_val.as_str();
            let ret = av_dict_parse_string(&mut dict1, def, "=", ":", 0);
            if ret < 0 {
                return ret;
            }
            let dict1_entries = dict1.as_ref().map(|d| d.entries().to_vec()).unwrap_or_default();
            let dict2_entries = obj.dict_ref(o.offset).map(|d| d.entries().to_vec()).unwrap_or_default();
            let mut i = 0;
            loop {
                let en1 = dict1_entries.get(i);
                let en2 = dict2_entries.get(i);
                match (en1, en2) {
                    (Some(a), Some(b)) if a.key == b.key && a.value == b.value => i += 1,
                    (None, None) => return 1,
                    _ => return 0,
                }
            }
        }
        AVOptionType::IMAGE_SIZE => {
            let (mut w, mut h) = (0, 0);
            match o.default_val.as_str() {
                None => {}
                Some("none") => {}
                Some(s) => match av_parse_video_size(s) {
                    Ok((pw, ph)) => {
                        w = pw;
                        h = ph;
                    }
                    Err(e) => return e,
                },
            }
            i32::from(w == obj.get_i32(o.offset) && h == obj.get_i32(o.offset + 4))
        }
        AVOptionType::VIDEO_RATE => {
            let mut q = AVRational::new(0, 0);
            if let Some(def) = o.default_val.as_str() {
                match av_parse_video_rate(def) {
                    Ok(v) => q = v,
                    Err(e) => return e,
                }
            }
            i32::from(av_cmp_q(obj.get_rational(o.offset), q) == 0)
        }
        AVOptionType::COLOR => {
            let mut color = [0u8, 0, 0, 0];
            if let Some(def) = o.default_val.as_str() {
                match av_parse_color(def) {
                    Ok(c) => color = c,
                    Err(e) => return e,
                }
            }
            let cur = obj.read_array::<4>(o.offset);
            i32::from(color == cur)
        }
        _ => AVERROR_PATCHWELCOME,
    }
}

/// `av_opt_is_set_to_default_by_name()`.
pub fn av_opt_is_set_to_default_by_name(
    obj: &OptObject,
    name: &str,
    search_flags: i32,
) -> i32 {
    let Some((o, Some(path))) = av_opt_find2(obj, name, None, 0, search_flags) else {
        return AVERROR_OPTION_NOT_FOUND;
    };
    av_opt_is_set_to_default(obj.path_get(&path), &o)
}

// ------------------------------------------------------------------ show2

fn log_int_value(i: i64) -> String {
    if i == i64::from(i32::MAX) {
        "INT_MAX".to_string()
    } else if i == i64::from(i32::MIN) {
        "INT_MIN".to_string()
    } else if i == i64::from(u32::MAX) {
        "UINT32_MAX".to_string()
    } else if i == i64::MAX {
        "I64_MAX".to_string()
    } else if i == i64::MIN {
        "I64_MIN".to_string()
    } else {
        format!("{i}")
    }
}

fn log_value(d: f64) -> String {
    if d == f64::from(i32::MAX) {
        "INT_MAX".to_string()
    } else if d == f64::from(i32::MIN) {
        "INT_MIN".to_string()
    } else if d == f64::from(u32::MAX) {
        "UINT32_MAX".to_string()
    } else if d == i64::MAX as f64 {
        "I64_MAX".to_string()
    } else if d == i64::MIN as f64 {
        "I64_MIN".to_string()
    } else if d == f64::from(f32::MAX) {
        "FLT_MAX".to_string()
    } else if d == f64::from(f32::MIN_POSITIVE) {
        "FLT_MIN".to_string()
    } else if d == -f64::from(f32::MAX) {
        "-FLT_MAX".to_string()
    } else if d == -f64::from(f32::MIN_POSITIVE) {
        "-FLT_MIN".to_string()
    } else if d == f64::MAX {
        "DBL_MAX".to_string()
    } else if d == f64::MIN_POSITIVE {
        "DBL_MIN".to_string()
    } else if d == -f64::MAX {
        "-DBL_MAX".to_string()
    } else if d == -f64::MIN_POSITIVE {
        "-DBL_MIN".to_string()
    } else {
        format_g(d)
    }
}

fn get_opt_const_name(obj: &OptObject, unit: Option<&str>, value: i64) -> Option<String> {
    let unit = unit?;
    let mut last: Option<&AVOption> = None;
    while let Some(opt) = av_opt_next(obj, last) {
        last = Some(opt);
        if opt.type_ == AVOptionType::CONST
            && opt.unit.as_deref() == Some(unit)
            && opt.default_val.as_i64() == value
        {
            return Some(opt.name.clone());
        }
    }
    None
}

fn get_opt_flags_string(obj: &OptObject, unit: Option<&str>, value: i64) -> Option<String> {
    let unit = unit?;
    let mut flags = String::new();
    let mut last: Option<&AVOption> = None;
    while let Some(opt) = av_opt_next(obj, last) {
        last = Some(opt);
        if opt.type_ == AVOptionType::CONST
            && opt.unit.as_deref() == Some(unit)
            && opt.default_val.as_i64() & value != 0
        {
            if !flags.is_empty() {
                flags.push('+');
            }
            flags.push_str(&opt.name);
        }
    }
    if flags.is_empty() { None } else { Some(flags) }
}

fn log_type(o: &AVOption, parent_type: AVOptionType) -> String {
    let type_ = o.type_.base();
    if o.type_ == AVOptionType::CONST
        && (parent_type.base() == AVOptionType::INT || parent_type.base() == AVOptionType::INT64)
    {
        format!("{:<12} ", o.default_val.as_i64())
    } else if let Some(name) = type_.type_name() {
        if o.type_.is_array() {
            format!("[{name:<10}]")
        } else {
            format!("{name:<12} ")
        }
    } else {
        format!("{:<12} ", "")
    }
}

fn log_default(obj: &OptObject, opt: &AVOption) -> String {
    if opt.type_ == AVOptionType::CONST || opt.type_ == AVOptionType::BINARY {
        return String::new();
    }
    if matches!(
        opt.type_,
        AVOptionType::COLOR
            | AVOptionType::IMAGE_SIZE
            | AVOptionType::STRING
            | AVOptionType::DICT
            | AVOptionType::CHLAYOUT
            | AVOptionType::VIDEO_RATE
    ) && opt.default_val.as_str().is_none()
    {
        return String::new();
    }
    if opt.type_.is_array() {
        return match opt.array_def().and_then(|a| a.def.as_deref()) {
            Some(def) => format!(" (default {def})"),
            None => String::new(),
        };
    }
    let body = match opt.type_ {
        AVOptionType::BOOL => get_bool_name(opt.default_val.as_i64() as i32).to_string(),
        AVOptionType::FLAGS => match get_opt_flags_string(obj, opt.unit.as_deref(), opt.default_val.as_i64()) {
            Some(s) => s,
            None => format!("{:X}", opt.default_val.as_i64() as u64),
        },
        AVOptionType::DURATION => format_duration(opt.default_val.as_i64()),
        AVOptionType::UINT
        | AVOptionType::INT
        | AVOptionType::UINT64
        | AVOptionType::INT64 => match get_opt_const_name(obj, opt.unit.as_deref(), opt.default_val.as_i64()) {
            Some(s) => s,
            None => log_int_value(opt.default_val.as_i64()),
        },
        AVOptionType::DOUBLE | AVOptionType::FLOAT => log_value(opt.default_val.as_dbl()),
        AVOptionType::RATIONAL => {
            let q = av_d2q(opt.default_val.as_dbl(), i32::MAX);
            format!("{}/{}", q.num, q.den)
        }
        AVOptionType::PIXEL_FMT => av_pix_fmt_name(opt.default_val.as_i64() as i32)
            .unwrap_or("none")
            .to_string(),
        AVOptionType::SAMPLE_FMT => av_get_sample_fmt_name(opt.default_val.as_i64() as i32)
            .unwrap_or("none")
            .to_string(),
        AVOptionType::COLOR
        | AVOptionType::IMAGE_SIZE
        | AVOptionType::STRING
        | AVOptionType::DICT
        | AVOptionType::VIDEO_RATE
        | AVOptionType::CHLAYOUT => format!("\"{}\"", opt.default_val.as_str().unwrap_or("")),
        _ => String::new(),
    };
    format!(" (default {body})")
}

fn opt_list(
    obj: &OptObject,
    out: &mut String,
    unit: Option<&str>,
    req_flags: i32,
    rej_flags: i32,
    parent_type: AVOptionType,
) {
    let mut last: Option<&AVOption> = None;
    while let Some(opt) = av_opt_next(obj, last) {
        last = Some(opt);
        if opt.flags & req_flags == 0 || opt.flags & rej_flags != 0 {
            continue;
        }
        match unit {
            None if opt.type_ == AVOptionType::CONST => continue,
            Some(_) if opt.type_ != AVOptionType::CONST => continue,
            Some(u) if opt.unit.as_deref() != Some(u) => continue,
            Some(_) => {
                let _ = fmt::Write::write_fmt(out, format_args!("     {:<15} ", opt.name));
            }
            None => {
                let _ = fmt::Write::write_fmt(
                    out,
                    format_args!(
                        "  {}{:<17} ",
                        if opt.flags & AV_OPT_FLAG_FILTERING_PARAM != 0 {
                            " "
                        } else {
                            "-"
                        },
                        opt.name
                    ),
                );
            }
        }
        out.push_str(&log_type(opt, parent_type));
        let mut flag_chars = String::new();
        let flag = |mask: i32, c: char| if opt.flags & mask != 0 { c } else { '.' };
        flag_chars.push(flag(AV_OPT_FLAG_ENCODING_PARAM, 'E'));
        flag_chars.push(flag(AV_OPT_FLAG_DECODING_PARAM, 'D'));
        flag_chars.push(flag(AV_OPT_FLAG_FILTERING_PARAM, 'F'));
        flag_chars.push(flag(AV_OPT_FLAG_VIDEO_PARAM, 'V'));
        flag_chars.push(flag(AV_OPT_FLAG_AUDIO_PARAM, 'A'));
        flag_chars.push(flag(AV_OPT_FLAG_SUBTITLE_PARAM, 'S'));
        flag_chars.push(flag(AV_OPT_FLAG_EXPORT, 'X'));
        flag_chars.push(flag(AV_OPT_FLAG_READONLY, 'R'));
        flag_chars.push(flag(AV_OPT_FLAG_BSF_PARAM, 'B'));
        flag_chars.push(flag(AV_OPT_FLAG_RUNTIME_PARAM, 'T'));
        flag_chars.push(flag(AV_OPT_FLAG_DEPRECATED, 'P'));
        out.push_str(&flag_chars);
        if !opt.help.is_empty() {
            out.push(' ');
            out.push_str(&opt.help);
        }
        if let Ok(ranges) = av_opt_query_ranges(obj, &opt.name, AV_OPT_SEARCH_FAKE_OBJ) {
            if matches!(
                opt.type_,
                AVOptionType::INT
                    | AVOptionType::UINT
                    | AVOptionType::INT64
                    | AVOptionType::UINT64
                    | AVOptionType::DOUBLE
                    | AVOptionType::FLOAT
                    | AVOptionType::RATIONAL
            ) {
                for i in 0..ranges.nb_ranges.max(0) as usize {
                    if let Some(Some(r)) = ranges.range.get(i) {
                        out.push_str(" (from ");
                        out.push_str(&log_value(r.value_min));
                        out.push_str(" to ");
                        out.push_str(&log_value(r.value_max));
                        out.push(')');
                    }
                }
            }
        }
        out.push_str(&log_default(obj, opt));
        out.push('\n');
        if let Some(u) = &opt.unit {
            if opt.type_ != AVOptionType::CONST {
                opt_list(obj, out, Some(u), req_flags, rej_flags, opt.type_);
            }
        }
    }
}

/// `av_opt_show2()`: write the option help text (the C `av_log` output) to
/// `out`. Returns 0.
pub fn av_opt_show2(obj: &OptObject, out: &mut String, req_flags: i32, rej_flags: i32) -> i32 {
    let _ = fmt::Write::write_fmt(
        out,
        format_args!("{} AVOptions:\n", obj.class().class_name),
    );
    opt_list(obj, out, None, req_flags, rej_flags, AVOptionType(-1));
    0
}

// ---------------------------------------------------------------- serialize

#[allow(clippy::too_many_arguments)]
/// `av_bprint_escape(..., AV_ESCAPE_MODE_BACKSLASH, flags = 0)` into a string.
fn escape_bprint(src: &str, special_chars: &[u8]) -> String {
    let special = String::from_utf8_lossy(
        special_chars.strip_suffix(&[0]).unwrap_or(special_chars),
    )
    .into_owned();
    let mut bp = crate::bprint::AVBPrint::default();
    bp.av_bprint_init(0, crate::bprint::AV_BPRINT_SIZE_UNLIMITED);
    bp.av_bprint_escape(
        src,
        Some(&special),
        crate::avstring::AVEscapeMode::Backslash,
        0,
    );
    bp.to_string_lossy()
}

fn opt_serialize(
    obj: &OptObject,
    opt_flags: i32,
    flags: i32,
    cnt: &mut i32,
    out: &mut String,
    key_val_sep: char,
    pairs_sep: char,
) -> i32 {
    let special_chars = [pairs_sep as u8, key_val_sep as u8, 0u8];
    if flags & AV_OPT_SERIALIZE_SEARCH_CHILDREN != 0 {
        for child in obj.children() {
            let ret = opt_serialize(child, opt_flags, flags, cnt, out, key_val_sep, pairs_sep);
            if ret < 0 {
                return ret;
            }
        }
    }
    let mut last: Option<&AVOption> = None;
    while let Some(o) = av_opt_next(obj, last) {
        last = Some(o);
        if o.type_ == AVOptionType::CONST {
            continue;
        }
        if flags & AV_OPT_SERIALIZE_OPT_FLAGS_EXCLUDE != 0 {
            if flags & AV_OPT_SERIALIZE_OPT_FLAGS_EXACT != 0 {
                if o.flags == opt_flags {
                    continue;
                }
            } else if o.flags & opt_flags == opt_flags {
                continue;
            }
        } else if flags & AV_OPT_SERIALIZE_OPT_FLAGS_EXACT != 0 {
            if o.flags != opt_flags {
                continue;
            }
        } else if o.flags & opt_flags != opt_flags {
            continue;
        }
        if flags & AV_OPT_SERIALIZE_SKIP_DEFAULTS != 0 && av_opt_is_set_to_default(obj, o) > 0 {
            continue;
        }
        let mut buf: Option<String> = None;
        let ret = av_opt_get(obj, &o.name, 0, &mut buf);
        if ret < 0 {
            return ret;
        }
        if let Some(buf) = buf {
            if *cnt != 0 {
                out.push(pairs_sep);
            }
            *cnt += 1;
            out.push_str(&escape_bprint(&o.name, &special_chars));
            out.push(key_val_sep);
            out.push_str(&escape_bprint(&buf, &special_chars));
        }
    }
    0
}

/// `av_opt_serialize()`: serialize all set options into `buffer`.
pub fn av_opt_serialize(
    obj: &OptObject,
    opt_flags: i32,
    flags: i32,
    buffer: &mut Option<String>,
    key_val_sep: char,
    pairs_sep: char,
) -> i32 {
    if pairs_sep == '\0'
        || key_val_sep == '\0'
        || pairs_sep == key_val_sep
        || pairs_sep == '\\'
        || key_val_sep == '\\'
    {
        return EINVAL;
    }
    *buffer = None;
    let mut out = String::new();
    let mut cnt = 0i32;
    let ret = opt_serialize(obj, opt_flags, flags, &mut cnt, &mut out, key_val_sep, pairs_sep);
    if ret < 0 {
        return ret;
    }
    *buffer = Some(out);
    0
}

// --------------------------------------------------------------- dictionary

/// `av_dict_count()`.
#[must_use]
pub fn av_dict_count(m: Option<&AVDictionary>) -> i32 {
    m.map_or(0, AVDictionary::count)
}

/// `av_dict_iterate()`.
#[must_use]
pub fn av_dict_iterate<'a>(
    m: Option<&'a AVDictionary>,
    prev: Option<&AVDictionaryEntry>,
) -> Option<&'a AVDictionaryEntry> {
    let m = m?;
    let i = match prev {
        None => 0,
        Some(prev) => {
            let idx = m.entries().iter().position(|e| std::ptr::eq(e, prev))?;
            idx + 1
        }
    };
    m.entries().get(i)
}

/// `av_dict_get()`.
#[must_use]
pub fn av_dict_get<'a>(
    m: Option<&'a AVDictionary>,
    key: &str,
    prev: Option<&AVDictionaryEntry>,
    flags: i32,
) -> Option<&'a AVDictionaryEntry> {
    let key_bytes = key.as_bytes();
    let mut entry = prev;
    while let Some(e) = av_dict_iterate(m, entry) {
        let s = e.key.as_bytes();
        let mut j = 0usize;
        if flags & AV_DICT_MATCH_CASE != 0 {
            while j < s.len() && j < key_bytes.len() && s[j] == key_bytes[j] {
                j += 1;
            }
        } else {
            while j < s.len()
                && j < key_bytes.len()
                && av_toupper(s[j]) == av_toupper(key_bytes[j])
            {
                j += 1;
            }
        }
        if key_bytes.get(j).is_some_and(|c| *c != 0) {
            entry = Some(e);
            continue;
        }
        if s.get(j).is_some_and(|c| *c != 0) && flags & AV_DICT_IGNORE_SUFFIX == 0 {
            entry = Some(e);
            continue;
        }
        return Some(e);
    }
    None
}

/// `av_dict_set()`: set (or overwrite, append, dedup, ...) one entry.
pub fn av_dict_set(
    pm: &mut Option<AVDictionary>,
    key: Option<&str>,
    value: Option<&str>,
    flags: i32,
) -> i32 {
    let Some(key) = key else { return EINVAL };
    let copy_value: Option<String> = value.map(str::to_string);
    let mut tag: Option<usize> = None;
    if flags & AV_DICT_MULTIKEY == 0 {
        if let Some(m) = pm.as_ref() {
            if let Some(entry) = av_dict_get(Some(m), key, None, flags) {
                tag = Some(
                    m.entries()
                        .iter()
                        .position(|e| std::ptr::eq(e, entry))
                        .expect("entry belongs to dictionary"),
                );
            }
        }
    } else if flags & AV_DICT_DEDUP != 0 {
        let mut prev: Option<&AVDictionaryEntry> = None;
        loop {
            let Some(m) = pm.as_ref() else { break };
            let Some(entry) = av_dict_get(Some(m), key, prev, flags) else {
                break;
            };
            let same = match (&copy_value, &entry.value) {
                (None, None) => true,
                (Some(a), Some(b)) => a == b,
                _ => false,
            };
            if same {
                return 0;
            }
            prev = Some(entry);
        }
    }
    if pm.is_none() {
        *pm = Some(AVDictionary::default());
    }
    let m = pm.as_mut().expect("dictionary exists");
    // Track the "duplicate keys" flag exactly like dict.c.
    let mark_dups = flags & (AV_DICT_MATCH_CASE | AV_DICT_IGNORE_SUFFIX | AV_DICT_MULTIKEY) != 0;
    if let Some(tag) = tag {
        if flags & AV_DICT_DONT_OVERWRITE != 0 {
            return 0;
        }
        let new_value: Option<String>;
        if let Some(cv) = copy_value {
            if flags & AV_DICT_APPEND != 0 {
                // tag->value = realloc(tag->value) + appended copy_value;
                // copy_value = tag->value
                let old = m.entries[tag].value.clone().unwrap_or_default();
                let appended = format!("{old}{cv}");
                m.entries[tag].value = Some(appended.clone());
                new_value = Some(appended);
            } else {
                new_value = Some(cv);
            }
        } else {
            new_value = None;
        }
        // *tag = m->elems[--m->count];
        let last = m.entries.pop().expect("tag exists");
        if tag < m.entries.len() {
            m.entries[tag] = last;
        }
        // When tag was the last element, C self-assigns the popped slot and
        // the entry is logically gone; a new value is appended below.
        if let Some(v) = new_value {
            m.entries.push(AVDictionaryEntry {
                key: key.to_string(),
                value: Some(v),
            });
            if mark_dups {
                m.duplicate_keys = true;
            }
        } else if m.entries.is_empty() {
            *pm = None;
        }
        return 0;
    }
    if let Some(v) = copy_value {
        m.entries.push(AVDictionaryEntry {
            key: key.to_string(),
            value: Some(v),
        });
        if mark_dups {
            m.duplicate_keys = true;
        }
    } else if m.entries.is_empty() {
        *pm = None;
    }
    0
}

/// `av_dict_set_int()`.
pub fn av_dict_set_int(
    pm: &mut Option<AVDictionary>,
    key: Option<&str>,
    value: i64,
    flags: i32,
) -> i32 {
    av_dict_set(pm, key, Some(&value.to_string()), flags & !AV_DICT_DONT_STRDUP_VAL)
}

/// `av_dict_parse_string()`.
pub fn av_dict_parse_string(
    pm: &mut Option<AVDictionary>,
    s: Option<&str>,
    key_val_sep: &str,
    pairs_sep: &str,
    flags: i32,
) -> i32 {
    let Some(s) = s else { return 0 };
    let flags = flags & !(AV_DICT_DONT_STRDUP_KEY | AV_DICT_DONT_STRDUP_VAL);
    let mut pos = 0usize;
    while pos < s.len() {
        let mut key = av_get_token(s, &mut pos, key_val_sep);
        let mut val: Option<String> = None;
        if !key.is_empty()
            && s.as_bytes()
                .get(pos)
                .is_some_and(|c| key_val_sep.as_bytes().contains(c))
        {
            pos += 1;
            val = Some(av_get_token(s, &mut pos, pairs_sep));
        }
        let ret = if !key.is_empty() && val.as_ref().is_some_and(|v| !v.is_empty()) {
            av_dict_set(pm, Some(&key), val.as_deref(), flags)
        } else {
            EINVAL
        };
        key.clear();
        if ret < 0 {
            return ret;
        }
        if pos < s.len() {
            pos += 1;
        }
    }
    0
}

/// `av_dict_free()`.
pub fn av_dict_free(pm: &mut Option<AVDictionary>) {
    *pm = None;
}

/// `av_dict_copy()`.
pub fn av_dict_copy(
    dst: &mut Option<AVDictionary>,
    src: Option<&AVDictionary>,
    flags: i32,
) -> i32 {
    let Some(src) = src else { return 0 };
    if dst.is_none()
        && src.count() != 0
        && !src.duplicate_keys
        && flags & AV_DICT_IGNORE_SUFFIX == 0
    {
        *dst = Some(src.clone());
        return 0;
    }
    for entry in src.entries() {
        let ret = av_dict_set(dst, Some(&entry.key), entry.value.as_deref(), flags);
        if ret < 0 {
            return ret;
        }
    }
    0
}

/// `av_dict_get_string()`: serialize with `key_val_sep`/`pairs_sep` through
/// `AVBPrint` + `av_bprint_escape()`, exactly like dict.c.
pub fn av_dict_get_string(
    m: Option<&AVDictionary>,
    key_val_sep: char,
    pairs_sep: char,
) -> Result<String, i32> {
    if pairs_sep == '\0'
        || key_val_sep == '\0'
        || pairs_sep == key_val_sep
        || pairs_sep == '\\'
        || key_val_sep == '\\'
    {
        return Err(EINVAL);
    }
    if av_dict_count(m) == 0 {
        return Ok(String::new());
    }
    // char special_chars[] = { pairs_sep, key_val_sep, '\0' };
    let special_chars = [pairs_sep as u8, key_val_sep as u8];
    let special = String::from_utf8_lossy(&special_chars).into_owned();
    let mut bprint = crate::bprint::AVBPrint::default();
    bprint.av_bprint_init(64, crate::bprint::AV_BPRINT_SIZE_UNLIMITED);
    let mut cnt = 0;
    let mut prev: Option<&AVDictionaryEntry> = None;
    while let Some(t) = av_dict_iterate(m, prev) {
        prev = Some(t);
        if cnt != 0 {
            bprint.av_bprint_chars(pairs_sep as u8, 1);
        }
        cnt += 1;
        bprint.av_bprint_escape(
            &t.key,
            Some(&special),
            crate::avstring::AVEscapeMode::Backslash,
            0,
        );
        bprint.av_bprint_chars(key_val_sep as u8, 1);
        bprint.av_bprint_escape(
            t.value.as_deref().unwrap_or(""),
            Some(&special),
            crate::avstring::AVEscapeMode::Backslash,
            0,
        );
    }
    let mut out = None;
    let ret = bprint.av_bprint_finalize_string(Some(&mut out));
    if ret < 0 {
        return Err(ret);
    }
    Ok(out.unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixfmt::{AV_PIX_FMT_NB, AV_PIX_FMT_YUV420P};
    use crate::samplefmt::{AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_NB};
    use std::sync::OnceLock;

    // A class exercising every option type at distinct offsets.
    fn test_class() -> Arc<AVClass> {
        Arc::new(AVClass::with_options(
            "TestCtx",
            vec![
                AVOption::flags("flags", "test flags", 8, 0, "flag_unit"),
                AVOption::constant("a", "flag a", "flag_unit", 1),
                AVOption::constant("b", "flag b", "flag_unit", 2),
                AVOption::constant("c", "flag c", "flag_unit", 4),
                AVOption::int("int", "int option", 16, 42).unit("int_unit").range(-10.0, 100.0),
                AVOption::constant("auto", "auto value", "int_unit", 0),
                AVOption::constant("fast", "fast value", "int_unit", 1),
                AVOption::int64("int64", "int64 option", 24, 1_234_567_890_123),
                AVOption::rational("q", "rational option", 32, 0.5).range(-100.0, 100.0),
                AVOption::new("dbl", "double option", 40, AVOptionType::DOUBLE, OptDefaultValue::Double(0.25)),
                AVOption::new("flt", "float option", 48, AVOptionType::FLOAT, OptDefaultValue::Double(0.5)),
                AVOption::string("str", "string option", 56, Some("hello")),
                AVOption::new("bin", "binary option", 64, AVOptionType::BINARY, OptDefaultValue::Str(None)),
                AVOption::new("dict", "dict option", 72, AVOptionType::DICT, OptDefaultValue::Str(None)),
                AVOption::new("img", "image size", 80, AVOptionType::IMAGE_SIZE, OptDefaultValue::Str(Some("320x240".into()))).range(0.0, (i32::MAX / 8) as f64),
                AVOption::new("rate", "video rate", 88, AVOptionType::VIDEO_RATE, OptDefaultValue::Str(Some("25/1".into()))),
                AVOption::new("color", "color option", 96, AVOptionType::COLOR, OptDefaultValue::Str(Some("red".into()))),
                AVOption::boolean("bool", "bool option", 104, 1).range(-1.0, 1.0),
                AVOption::new("pix", "pixel format", 108, AVOptionType::PIXEL_FMT, OptDefaultValue::Int(i64::from(AV_PIX_FMT_YUV420P))).range(-1.0, f64::from(AV_PIX_FMT_NB - 1)),
                AVOption::new("smp", "sample format", 112, AVOptionType::SAMPLE_FMT, OptDefaultValue::Int(i64::from(AV_SAMPLE_FMT_S16))).range(-1.0, f64::from(AV_SAMPLE_FMT_NB - 1)),
                AVOption::new("dur", "duration option", 120, AVOptionType::DURATION, OptDefaultValue::Int(1_500_000)).range(0.0, i64::MAX as f64),
                AVOption::new("ch", "channel layout", 128, AVOptionType::CHLAYOUT, OptDefaultValue::Str(Some("stereo".into()))),
                AVOption::new("u", "unsigned option", 136, AVOptionType::UINT, OptDefaultValue::Int(7)).range(0.0, u32::MAX as f64),
                AVOption::new("u64", "uint64 option", 144, AVOptionType::UINT64, OptDefaultValue::Int(9)).range(0.0, u64::MAX as f64),
                AVOption::new("arr", "array option", 152, AVOptionType::INT, OptDefaultValue::Int(0))
                    .array(AVOptionArrayDef { def: Some("1,2".into()), size_min: 1, size_max: 3, sep: b',' })
                    .range(0.0, 100.0),
            AVOption::new("sarr", "string array", 160, AVOptionType::STRING, OptDefaultValue::Int(0))
                    .array(AVOptionArrayDef { def: None, size_min: 0, size_max: 4, sep: b'|' }),
            AVOption::new("mdict", "dict default", 168, AVOptionType::DICT, OptDefaultValue::Str(Some("a=b:c=d".into()))),
            ],
        ))
    }

    fn obj() -> OptObject {
        OptObject::new(test_class())
    }

    fn get(o: &OptObject, name: &str) -> Result<String, i32> {
        let mut out = None;
        let ret = av_opt_get(o, name, 0, &mut out);
        if ret < 0 { Err(ret) } else { Ok(out.unwrap_or_default()) }
    }

    fn get_null(o: &OptObject, name: &str) -> Result<Option<String>, i32> {
        let mut out = None;
        let ret = av_opt_get(o, name, AV_OPT_ALLOW_NULL, &mut out);
        if ret < 0 { Err(ret) } else { Ok(out) }
    }

    #[test]
    fn defaults_round_trip() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(get(&o, "int"), Ok("42".into()));
        assert_eq!(get(&o, "int64"), Ok("1234567890123".into()));
        assert_eq!(get(&o, "q"), Ok("1/2".into()));
        assert_eq!(get(&o, "dbl"), Ok("0.250000".into()));
        assert_eq!(get(&o, "flt"), Ok("0.500000".into()));
        assert_eq!(get(&o, "str"), Ok("hello".into()));
        assert_eq!(get(&o, "bin"), Ok(String::new()));
        assert_eq!(get(&o, "dict"), Ok(String::new()));
        assert_eq!(get(&o, "img"), Ok("320x240".into()));
        assert_eq!(get(&o, "rate"), Ok("25/1".into()));
        assert_eq!(get(&o, "color"), Ok("0xff0000ff".into()));
        assert_eq!(get(&o, "bool"), Ok("true".into()));
        assert_eq!(get(&o, "pix"), Ok("yuv420p".into()));
        assert_eq!(get(&o, "smp"), Ok("s16".into()));
        assert_eq!(get(&o, "dur"), Ok("1.5".into()));
        assert_eq!(get(&o, "ch"), Ok("stereo".into()));
        assert_eq!(get(&o, "u"), Ok("7".into()));
        assert_eq!(get(&o, "u64"), Ok("9".into()));
        assert_eq!(get(&o, "arr"), Ok("1,2".into()));
        // dictionary default is parsed at set_defaults time
        assert_eq!(get(&o, "mdict"), Ok("a=b:c=d".into()));
        assert_eq!(
            av_opt_get_dict_val(&o, "mdict", 0).unwrap().unwrap().count(),
            2
        );
        // offset 0 quirk: av_opt_get refuses offset <= 0 ...
        let zero_class = Arc::new(AVClass::with_options(
            "ZeroCtx",
            vec![AVOption::int("zero_opt", "option at offset 0", 0, 3)],
        ));
        let mut z = OptObject::new(zero_class);
        av_opt_set_defaults(&mut z);
        assert_eq!(get(&z, "zero_opt"), Err(AVERROR_OPTION_NOT_FOUND));
        // ...while av_opt_get_int() has no such check
        assert_eq!(av_opt_get_int(&z, "zero_opt", 0), Ok(3));
        // ...and av_opt_set writes it
        assert_eq!(av_opt_set(&mut z, "zero_opt", Some("5"), 0), 0);
        assert_eq!(z.get_i32(0), 5);
    }

    #[test]
    fn typed_setters_and_getters() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(av_opt_set_int(&mut o, "int", 55, 0), 0);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(55));
        assert_eq!(av_opt_set_double(&mut o, "dbl", 0.125, 0), 0);
        assert_eq!(av_opt_get_double(&o, "dbl", 0), Ok(0.125));
        assert_eq!(av_opt_set_q(&mut o, "q", AVRational::new(3, 4), 0), 0);
        assert_eq!(av_opt_get_q(&o, "q", 0), Ok(AVRational::new(3, 4)));
        assert_eq!(av_opt_set_bin(&mut o, "bin", &[0xDE, 0xAD], 0), 0);
        assert_eq!(get(&o, "bin"), Ok("DEAD".into()));
        assert_eq!(av_opt_set_image_size(&mut o, "img", 1280, 720, 0), 0);
        assert_eq!(av_opt_get_image_size(&o, "img", 0), Ok((1280, 720)));
        assert_eq!(av_opt_set_video_rate(&mut o, "rate", AVRational::new(30000, 1001), 0), 0);
        // C quirk: read_number() has no AV_OPT_TYPE_VIDEO_RATE case, so the
        // numeric getters fail on video-rate options; the string getter works.
        assert_eq!(av_opt_get_video_rate(&o, "rate", 0), Err(EINVAL));
        assert_eq!(get(&o, "rate"), Ok("30000/1001".into()));
        assert_eq!(av_opt_set_pixel_fmt(&mut o, "pix", AV_PIX_FMT_YUV420P, 0), 0);
        assert_eq!(av_opt_get_pixel_fmt(&o, "pix", 0), Ok(AV_PIX_FMT_YUV420P));
        assert_eq!(av_opt_set_sample_fmt(&mut o, "smp", AV_SAMPLE_FMT_S16, 0), 0);
        assert_eq!(av_opt_get_sample_fmt(&o, "smp", 0), Ok(AV_SAMPLE_FMT_S16));
        let layout = AVChannelLayout::from_string("5.1").unwrap();
        assert_eq!(av_opt_set_chlayout(&mut o, "ch", &layout, 0), 0);
        assert_eq!(av_opt_get_chlayout(&o, "ch", 0), Ok(layout.clone()));
        let mut d = None;
        av_dict_set(&mut d, Some("k"), Some("v"), 0);
        assert_eq!(av_opt_set_dict_val(&mut o, "dict", d.as_ref(), 0), 0);
        assert_eq!(av_opt_get_dict_val(&o, "dict", 0).unwrap().unwrap().to_string_eq_colon(), "k=v");
        // type mismatches
        assert_eq!(av_opt_set_int(&mut o, "str", 1, 0), EINVAL);
        assert_eq!(av_opt_set_bin(&mut o, "int", &[1], 0), EINVAL);
        assert_eq!(av_opt_set_image_size(&mut o, "int", 1, 1, 0), EINVAL);
        assert_eq!(av_opt_set_pixel_fmt(&mut o, "smp", 0, 0), EINVAL);
        assert_eq!(av_opt_set_chlayout(&mut o, "int", &layout, 0), EINVAL);
    }

    #[test]
    fn int_parsing_quirks() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        // named constants through the option unit
        assert_eq!(av_opt_set(&mut o, "int", Some("auto"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(0));
        assert_eq!(av_opt_set(&mut o, "int", Some("fast"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(1));
        // expression evaluation
        assert_eq!(av_opt_set(&mut o, "int", Some("1+2"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(3));
        assert_eq!(av_opt_set(&mut o, "int", Some("(1+2)*3"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(9));
        // magic names
        assert_eq!(av_opt_set(&mut o, "int", Some("max"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(100));
        assert_eq!(av_opt_set(&mut o, "int", Some("min"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(-10));
        assert_eq!(av_opt_set(&mut o, "int", Some("default"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(42));
        assert_eq!(av_opt_set(&mut o, "int", Some("none"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(0));
        assert_eq!(av_opt_set(&mut o, "int", Some("all"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(-1));
        // llrint rounds half to even
        assert_eq!(av_opt_set(&mut o, "int", Some("1.5"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(2));
        assert_eq!(av_opt_set(&mut o, "int", Some("2.5"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(2));
        assert_eq!(av_opt_set(&mut o, "int", Some("0.5"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(0));
        // range + parse errors
        assert_eq!(av_opt_set(&mut o, "int", Some("1000"), 0), ERANGE);
        assert_eq!(av_opt_set(&mut o, "int", Some("banana"), 0), EINVAL);
        assert_eq!(av_opt_set(&mut o, "int", None, 0), EINVAL);
    }

    #[test]
    fn flags_parsing() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(av_opt_set(&mut o, "flags", Some("a+b"), 0), 0);
        assert_eq!(get(&o, "flags"), Ok("0x00000003".into()));
        assert_eq!(av_opt_set(&mut o, "flags", Some("+c"), 0), 0);
        assert_eq!(get(&o, "flags"), Ok("0x00000007".into()));
        assert_eq!(av_opt_set(&mut o, "flags", Some("-a"), 0), 0);
        assert_eq!(get(&o, "flags"), Ok("0x00000006".into()));
        assert_eq!(av_opt_set(&mut o, "flags", Some("0x10"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "flags", 0), Ok(16));
        assert_eq!(av_opt_set(&mut o, "flags", Some("all"), 0), 0);
        assert_eq!(get(&o, "flags"), Ok("0xFFFFFFFF".into()));
        // fractional bits are rejected for flags
        assert_eq!(av_opt_set(&mut o, "flags", Some("1.5"), 0), ERANGE);
        assert_eq!(av_opt_set(&mut o, "flags", Some("-2"), 0), 0);
    }

    #[test]
    fn rational_parsing() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(av_opt_set(&mut o, "q", Some("1/2"), 0), 0);
        assert_eq!(av_opt_get_q(&o, "q", 0), Ok(AVRational::new(1, 2)));
        assert_eq!(av_opt_set(&mut o, "q", Some("3:4"), 0), 0);
        assert_eq!(av_opt_get_q(&o, "q", 0), Ok(AVRational::new(3, 4)));
        assert_eq!(av_opt_set(&mut o, "q", Some("0.25"), 0), 0);
        assert_eq!(av_opt_get_q(&o, "q", 0), Ok(AVRational::new(1, 4)));
        assert_eq!(av_opt_set(&mut o, "q", Some("200"), 0), ERANGE);
    }

    #[test]
    fn bool_parsing() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        for (s, v) in [("auto", -1), ("true", 1), ("yes", 1), ("on", 1), ("false", 0), ("no", 0), ("off", 0), ("0", 0), ("1", 1)] {
            assert_eq!(av_opt_set(&mut o, "bool", Some(s), 0), 0, "setting {s}");
            assert_eq!(av_opt_get_int(&o, "bool", 0), Ok(v), "value of {s}");
        }
        assert_eq!(av_opt_set(&mut o, "bool", Some("banana"), 0), EINVAL);
        assert_eq!(av_opt_set(&mut o, "bool", Some("2"), 0), EINVAL); // out of range
        assert_eq!(get(&o, "bool"), Ok("true".into()));
    }

    #[test]
    fn string_and_null() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(av_opt_set(&mut o, "str", Some("world"), 0), 0);
        assert_eq!(get(&o, "str"), Ok("world".into()));
        assert_eq!(av_opt_set(&mut o, "str", None, 0), 0);
        assert_eq!(get(&o, "str"), Ok(String::new()));
        assert_eq!(get_null(&o, "str"), Ok(None));
        assert_eq!(av_opt_set(&mut o, "str", Some(""), 0), 0);
        assert_eq!(get_null(&o, "str"), Ok(Some(String::new())));
    }

    #[test]
    fn binary_parsing() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(av_opt_set(&mut o, "bin", Some("0102ff"), 0), 0);
        assert_eq!(get(&o, "bin"), Ok("0102FF".into()));
        assert_eq!(get_null(&o, "bin"), Ok(Some("0102FF".into())));
        assert_eq!(av_opt_set(&mut o, "bin", Some("abc"), 0), EINVAL);
        assert_eq!(av_opt_set(&mut o, "bin", Some("zz"), 0), EINVAL);
        assert_eq!(av_opt_set(&mut o, "bin", Some(""), 0), 0);
        assert_eq!(get_null(&o, "bin"), Ok(None)); // empty binary is NULL
    }

    #[test]
    fn image_size_and_rate_parsing() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(av_opt_set(&mut o, "img", Some("1920x1080"), 0), 0);
        assert_eq!(get(&o, "img"), Ok("1920x1080".into()));
        assert_eq!(av_opt_set(&mut o, "img", Some("ntsc"), 0), 0);
        assert_eq!(get(&o, "img"), Ok("720x480".into()));
        assert_eq!(av_opt_set(&mut o, "img", Some("none"), 0), 0);
        assert_eq!(get(&o, "img"), Ok("0x0".into()));
        assert_eq!(av_opt_set(&mut o, "img", Some("bogus"), 0), EINVAL);
        assert_eq!(av_opt_set(&mut o, "img", Some("123x345foobar"), 0), EINVAL);
        // Values confirmed against ffmpeg 9.1 rawvideo demuxer logs:
        for (v, w, h) in [
            ("ntsc", 720, 480),
            ("pal", 720, 576),
            ("hd1080", 1920, 1080),
            ("1280X720", 1280, 720),
        ] {
            assert_eq!(av_opt_set(&mut o, "img", Some(v), 0), 0, "{v}");
            assert_eq!(av_opt_get_image_size(&o, "img", 0), Ok((w, h)), "{v}");
        }

        assert_eq!(av_opt_set(&mut o, "rate", Some("ntsc"), 0), 0);
        // numeric getter fails for VIDEO_RATE (C read_number quirk); use string
        assert_eq!(av_opt_get_q(&o, "rate", 0), Err(EINVAL));
        assert_eq!(get(&o, "rate"), Ok("30000/1001".into()));
        assert_eq!(av_opt_set(&mut o, "rate", Some("30000/1001"), 0), 0);
        assert_eq!(get(&o, "rate"), Ok("30000/1001".into()));
    }

    #[test]
    fn color_parsing() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(av_opt_set(&mut o, "color", Some("0x11223344"), 0), 0);
        assert_eq!(get(&o, "color"), Ok("0x11223344".into()));
        assert_eq!(av_opt_set(&mut o, "color", Some("AliceBlue"), 0), 0);
        assert_eq!(get(&o, "color"), Ok("0xf0f8ffff".into()));
        assert_eq!(av_opt_set(&mut o, "color", Some("red@0.5"), 0), 0);
        assert_eq!(get(&o, "color"), Ok("0xff00007f".into()));
        assert_eq!(av_opt_set(&mut o, "color", Some("red@0x40"), 0), 0);
        assert_eq!(get(&o, "color"), Ok("0xff000040".into()));
        assert_eq!(av_opt_set(&mut o, "color", Some("notacolor"), 0), EINVAL);
        assert_eq!(av_opt_set(&mut o, "color", Some("red@2"), 0), EINVAL);
    }

    #[test]
    fn pix_and_sample_fmt_parsing() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(av_opt_set(&mut o, "pix", Some("yuv420p"), 0), 0);
        assert_eq!(get(&o, "pix"), Ok("yuv420p".into()));
        assert_eq!(av_opt_set(&mut o, "pix", Some("none"), 0), 0);
        assert_eq!(get(&o, "pix"), Ok("none".into()));
        assert_eq!(av_opt_set(&mut o, "pix", Some("bogus"), 0), EINVAL);
        assert_eq!(av_opt_set(&mut o, "pix", Some("999"), 0), EINVAL);
        assert_eq!(av_opt_set(&mut o, "smp", Some("fltp"), 0), 0);
        assert_eq!(get(&o, "smp"), Ok("fltp".into()));
    }

    #[test]
    fn duration_parsing() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(av_opt_set(&mut o, "dur", Some("1:23.456"), 0), 0);
        assert_eq!(get(&o, "dur"), Ok("1:23.456".into()));
        assert_eq!(av_opt_set(&mut o, "dur", Some("10ms"), 0), 0);
        assert_eq!(get(&o, "dur"), Ok("0.01".into()));
        assert_eq!(av_opt_set(&mut o, "dur", Some("2s"), 0), 0);
        assert_eq!(get(&o, "dur"), Ok("2".into()));
        assert_eq!(av_opt_set(&mut o, "dur", Some("-1s"), 0), ERANGE);
        assert_eq!(av_opt_set(&mut o, "dur", Some("bogus"), 0), EINVAL);
    }

    #[test]
    fn chlayout_parsing() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(av_opt_set(&mut o, "ch", Some("5.1"), 0), 0);
        assert_eq!(get(&o, "ch"), Ok("5.1".into()));
        assert_eq!(av_opt_set(&mut o, "ch", Some("FL+FR"), 0), 0);
        assert_eq!(get(&o, "ch"), Ok("stereo".into()));
        assert_eq!(av_opt_set(&mut o, "ch", Some("bogus"), 0), EINVAL);
        // Values confirmed against ffmpeg 9.1 raw PCM demuxer logs:
        for (v, expected) in [
            ("FL+FR", "stereo"),
            ("3c", "2.1"),
            ("10 channels", "10 channels"),
            ("ambisonic 1", "ambisonic 1"),
        ] {
            assert_eq!(av_opt_set(&mut o, "ch", Some(v), 0), 0, "{v}");
            assert_eq!(get(&o, "ch"), Ok(expected.into()), "{v}");
        }
    }

    #[test]
    fn uint_and_uint64_quirks() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        // UINT stores through int: 4294967295 truncates to -1 but reads unsigned
        assert_eq!(av_opt_set(&mut o, "u", Some("4294967295"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "u", 0), Ok(4_294_967_295));
        assert_eq!(av_opt_set(&mut o, "u64", Some("18446744073709551615"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "u64", 0), Ok(-1)); // read as int64 bit pattern
        assert_eq!(get(&o, "u64"), Ok("18446744073709551615".into()));
    }

    #[test]
    fn eval_functions() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        let int_opt = av_opt_find(&o, "int", None, 0, 0).unwrap();
        let flags_opt = av_opt_find(&o, "flags", None, 0, 0).unwrap();
        let q_opt = av_opt_find(&o, "q", None, 0, 0).unwrap();
        let mut out = 0i32;
        assert_eq!(av_opt_eval_int(&o, Some(&int_opt), "fast", &mut out), 0);
        assert_eq!(out, 1);
        assert_eq!(av_opt_eval_int(&o, Some(&int_opt), "7+1", &mut out), 0);
        assert_eq!(out, 8);
        let mut fout = 0i32;
        assert_eq!(av_opt_eval_flags(&o, Some(&flags_opt), "a+b", &mut fout), 0);
        assert_eq!(fout, 3);
        // '+' updates the existing value of the output variable
        fout = 4;
        assert_eq!(av_opt_eval_flags(&o, Some(&flags_opt), "+a", &mut fout), 0);
        assert_eq!(fout, 5);
        let mut qout = AVRational::new(0, 1);
        assert_eq!(av_opt_eval_q(&o, Some(&q_opt), "1/3", &mut qout), 0);
        assert_eq!(qout, AVRational::new(1, 3));
        // wrong option type
        assert_eq!(av_opt_eval_int(&o, Some(&flags_opt), "1", &mut out), EINVAL);
        assert_eq!(av_opt_eval_int(&o, None, "1", &mut out), EINVAL);
    }

    #[test]
    fn flag_is_set() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(av_opt_flag_is_set(&o, "flags", "a"), 0);
        assert_eq!(av_opt_set(&mut o, "flags", Some("a+b"), 0), 0);
        assert_eq!(av_opt_flag_is_set(&o, "flags", "a"), 1);
        assert_eq!(av_opt_flag_is_set(&o, "flags", "b"), 2);
        assert_eq!(av_opt_flag_is_set(&o, "flags", "c"), 0);
        assert_eq!(av_opt_flag_is_set(&o, "missing", "a"), 0);
    }

    #[test]
    fn readonly_and_state_flags() {
        let class = Arc::new(AVClass::with_options(
            "RoCtx",
            vec![
                AVOption::int("ro", "read only", 8, 0).flags_bits(AV_OPT_FLAG_READONLY),
                AVOption::int("rw", "read write", 16, 0),
                AVOption::int("rt", "runtime", 24, 0).flags_bits(AV_OPT_FLAG_RUNTIME_PARAM),
            ],
        ));
        let mut o = OptObject::new(class);
        assert_eq!(av_opt_set(&mut o, "ro", Some("1"), 0), EINVAL);
        assert_eq!(av_opt_set(&mut o, "rw", Some("1"), 0), 0);

        let class = Arc::new(AVClass {
            state_flags_offset: 64,
            ..AVClass::with_options(
                "StateCtx",
                vec![
                    AVOption::int("plain", "plain", 8, 0),
                    AVOption::int("rt", "runtime", 16, 0).flags_bits(AV_OPT_FLAG_RUNTIME_PARAM),
                ],
            )
        });
        let mut o = OptObject::new(class);
        assert_eq!(av_opt_set(&mut o, "plain", Some("1"), 0), 0);
        o.write_array(64, AV_CLASS_STATE_INITIALIZED.to_le_bytes());
        assert_eq!(av_opt_set(&mut o, "plain", Some("2"), 0), EINVAL);
        assert_eq!(av_opt_set(&mut o, "rt", Some("2"), 0), 0);
    }

    // ---- children / fake objects

    fn child_class() -> Arc<AVClass> {
        static CHILD: OnceLock<Arc<AVClass>> = OnceLock::new();
        CHILD
            .get_or_init(|| {
                Arc::new(AVClass::with_options(
                    "ChildCtx",
                    vec![
                        AVOption::int("child_opt", "child int", 8, 7).range(0.0, 10.0),
                        AVOption::constant("child_flag", "child flag", "flag_unit", 8),
                    ],
                ))
            })
            .clone()
    }

    fn iterate_child(iter: &mut usize) -> Option<Arc<AVClass>> {
        if *iter == 0 {
            *iter = 1;
            Some(child_class())
        } else {
            None
        }
    }

    fn parent_class() -> Arc<AVClass> {
        Arc::new(AVClass {
            child_class_iterate: Some(iterate_child),
            ..AVClass::with_options(
                "ParentCtx",
                vec![
                    AVOption::int("parent_opt", "parent int", 8, 1),
                    AVOption::flags("flags", "flags", 16, 0, "flag_unit")
                        .flags_bits(AV_OPT_FLAG_CHILD_CONSTS),
                    AVOption::constant("a", "flag a", "flag_unit", 1),
                ],
            )
        })
    }

    #[test]
    fn find_and_next() {
        let mut o = OptObject::new(parent_class());
        let child = OptObject::new(child_class());
        o.add_child(child);
        // av_opt_next walks the parent's own table
        let mut count = 0;
        let mut last: Option<&AVOption> = None;
        while let Some(opt) = av_opt_next(&o, last) {
            last = Some(opt);
            count += 1;
        }
        assert_eq!(count, o.class().option.len());
        // child search
        assert!(av_opt_find(&o, "child_opt", None, 0, 0).is_none());
        let found = av_opt_find(&o, "child_opt", None, 0, AV_OPT_SEARCH_CHILDREN).unwrap();
        assert_eq!(found.name, "child_opt");
        let mut son = OptObject::new(child_class());
        assert_eq!(av_opt_set(&mut son, "child_opt", Some("9"), 0), 0);
        // fake object search via child_class_iterate
        let fake = av_opt_find2(
            &o,
            "child_opt",
            None,
            0,
            AV_OPT_SEARCH_CHILDREN | AV_OPT_SEARCH_FAKE_OBJ,
        );
        assert!(fake.is_some());
        assert!(fake.unwrap().1.is_none());
        // real child set through SEARCH_CHILDREN
        assert_eq!(av_opt_set(&mut o, "child_opt", Some("5"), AV_OPT_SEARCH_CHILDREN), 0);
        assert_eq!(av_opt_get_int(&o, "child_opt", AV_OPT_SEARCH_CHILDREN), Ok(5));
        // child_next iteration
        assert_eq!(av_opt_child_next(&o, None), Some(0));
        assert_eq!(av_opt_child_next(&o, Some(0)), None);
        // CHILD_CONSTS: named lookup for the parent flags option finds the
        // child's const (SEARCH_CHILDREN in set_string_number)
        assert_eq!(av_opt_set(&mut o, "flags", Some("child_flag"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "flags", 0), Ok(8));
        assert_eq!(av_opt_set(&mut o, "flags", Some("a"), 0), 0);
        assert_eq!(av_opt_get_int(&o, "flags", 0), Ok(1));
    }

    #[test]
    fn copy_between_objects() {
        let class = test_class();
        let mut src = OptObject::new(class.clone());
        let mut dst = OptObject::new(class);
        av_opt_set_defaults(&mut src);
        av_opt_set_defaults(&mut dst);
        assert_eq!(av_opt_set(&mut src, "str", Some("copied"), 0), 0);
        assert_eq!(av_opt_set(&mut src, "bin", Some("00ff"), 0), 0);
        assert_eq!(av_opt_set(&mut src, "int", Some("77"), 0), 0);
        assert_eq!(av_opt_set(&mut src, "arr", Some("5,6"), 0), 0);
        assert_eq!(av_opt_copy(&mut dst, &src), 0);
        assert_eq!(get(&dst, "str"), Ok("copied".into()));
        assert_eq!(get(&dst, "bin"), Ok("00FF".into()));
        assert_eq!(av_opt_get_int(&dst, "int", 0), Ok(77));
        assert_eq!(get(&dst, "arr"), Ok("5,6".into()));
        // arrays are deep copies
        assert_eq!(av_opt_set(&mut src, "arr", Some("9"), 0), 0);
        assert_eq!(get(&dst, "arr"), Ok("5,6".into()));
        let other = OptObject::new(Arc::new(AVClass::new("Other")));
        assert_eq!(av_opt_copy(&mut dst, &other), EINVAL);
    }

    #[test]
    fn is_set_to_default() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        let int_opt = av_opt_find(&o, "int", None, 0, 0).unwrap();
        assert_eq!(av_opt_is_set_to_default(&o, &int_opt), 1);
        assert_eq!(av_opt_set(&mut o, "int", Some("43"), 0), 0);
        assert_eq!(av_opt_is_set_to_default(&o, &int_opt), 0);
        let str_opt = av_opt_find(&o, "str", None, 0, 0).unwrap();
        assert_eq!(av_opt_is_set_to_default(&o, &str_opt), 1);
        assert_eq!(av_opt_set(&mut o, "str", Some("x"), 0), 0);
        assert_eq!(av_opt_is_set_to_default(&o, &str_opt), 0);
        assert_eq!(av_opt_is_set_to_default_by_name(&o, "int", 0), 0);
        assert_eq!(av_opt_is_set_to_default_by_name(&o, "dbl", 0), 1);
        assert_eq!(av_opt_is_set_to_default_by_name(&o, "missing", 0), AVERROR_OPTION_NOT_FOUND);
        let arr_opt = av_opt_find(&o, "arr", None, 0, 0).unwrap();
        assert_eq!(av_opt_is_set_to_default(&o, &arr_opt), 1);
        assert_eq!(av_opt_set(&mut o, "arr", Some("1,2,3"), 0), 0);
        assert_eq!(av_opt_is_set_to_default(&o, &arr_opt), 0);
    }

    #[test]
    fn serialize_options() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(av_opt_set(&mut o, "str", Some("a:b=c"), 0), 0);
        assert_eq!(av_opt_set(&mut o, "flags", Some("a+b"), 0), 0);
        let mut buf = None;
        assert_eq!(av_opt_serialize(&o, 0, 0, &mut buf, '=', ':'), 0);
        let buf = buf.unwrap();
        assert!(buf.contains("str=a\\:b\\=c"), "{buf}");
        assert!(buf.contains("flags=0x00000003"), "{buf}");
        assert!(buf.contains("int=42"), "{buf}");
        // SKIP_DEFAULTS only serializes changed options
        let mut buf2 = None;
        assert_eq!(
            av_opt_serialize(&o, 0, AV_OPT_SERIALIZE_SKIP_DEFAULTS, &mut buf2, '=', ':'),
            0
        );
        let buf2 = buf2.unwrap();
        assert_eq!(buf2, "flags=0x00000003:str=a\\:b\\=c");
        // invalid separators
        let mut buf3 = None;
        assert_eq!(av_opt_serialize(&o, 0, 0, &mut buf3, '\\', ':'), EINVAL);
    }

    #[test]
    fn options_string_and_shorthand() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(av_set_options_string(&mut o, Some("int=5:str=hi"), "=", ":"), 2);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(5));
        assert_eq!(get(&o, "str"), Ok("hi".into()));
        assert_eq!(av_set_options_string(&mut o, Some("int=5,str=hi"), "=", ","), 2);
        assert_eq!(av_set_options_string(&mut o, Some("bogus=1"), "=", ":"), AVERROR_OPTION_NOT_FOUND);
        assert_eq!(av_set_options_string(&mut o, Some(""), "=", ":"), 0);
        assert_eq!(av_set_options_string(&mut o, None, "=", ":"), 0);

        let mut o = obj();
        av_opt_set_defaults(&mut o);
        let shorthand = ["int", "str"];
        assert_eq!(
            av_opt_set_from_string(&mut o, Some("7:xyz"), Some(&shorthand), "=", ":"),
            2
        );
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(7));
        assert_eq!(get(&o, "str"), Ok("xyz".into()));
        assert_eq!(
            av_opt_set_from_string(&mut o, Some("str=explicit:implicit"), Some(&shorthand), "=", ":"),
            EINVAL /* explicit key discards the shorthand; the next pair has none */
        );
    }

    #[test]
    fn key_value_parsing() {
        let opts = "key1=value1:key2=value2";
        let mut pos = 0usize;
        let mut key = None;
        let mut val = String::new();
        assert_eq!(av_opt_get_key_value(opts, &mut pos, "=", ":", 0, &mut key, &mut val), 0);
        assert_eq!(key.as_deref(), Some("key1"));
        assert_eq!(val, "value1");
        assert_eq!(pos, 11);
        // callers advance past the separator (like av_opt_set_from_string)
        pos += 1;
        assert_eq!(av_opt_get_key_value(opts, &mut pos, "=", ":", 0, &mut key, &mut val), 0);
        assert_eq!(key.as_deref(), Some("key2"));
        assert_eq!(val, "value2");
        // implicit key
        let opts = "justvalue";
        let mut pos = 0usize;
        assert_eq!(av_opt_get_key_value(opts, &mut pos, "=", ":", 0, &mut key, &mut val), EINVAL);
        pos = 0;
        assert_eq!(
            av_opt_get_key_value(opts, &mut pos, "=", ":", AV_OPT_FLAG_IMPLICIT_KEY, &mut key, &mut val),
            0
        );
        assert_eq!(key, None);
        assert_eq!(val, "justvalue");
    }

    #[test]
    fn set_dict_and_leftovers() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        let mut d = None;
        av_dict_set(&mut d, Some("int"), Some("11"), 0);
        av_dict_set(&mut d, Some("str"), Some("s"), 0);
        av_dict_set(&mut d, Some("unknown_key"), Some("left"), 0);
        assert_eq!(av_opt_set_dict(&mut o, &mut d), 0);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(11));
        assert_eq!(get(&o, "str"), Ok("s".into()));
        let leftover = d.expect("leftover dictionary");
        assert_eq!(leftover.count(), 1);
        assert_eq!(leftover.entries()[0].key, "unknown_key");
        assert_eq!(leftover.entries()[0].value.as_deref(), Some("left"));
    }

    #[test]
    fn query_ranges() {
        let o = obj();
        let r = av_opt_query_ranges(&o, "int", 0).unwrap();
        assert_eq!(r.nb_ranges, 1);
        assert_eq!(r.nb_components, 1);
        let range = r.range[0].as_ref().unwrap();
        assert_eq!(range.value_min, -10.0);
        assert_eq!(range.value_max, 100.0);
        assert_eq!(range.is_range, 1);
        let r = av_opt_query_ranges(&o, "str", 0).unwrap();
        let range = r.range[0].as_ref().unwrap();
        assert_eq!(range.value_min, -1.0);
        assert_eq!(range.value_max, i32::MAX as f64);
        assert_eq!(range.component_max, 0x10FFFF as f64);
        assert!(av_opt_query_ranges(&o, "missing", 0).is_err());
        let mut r = Some(r);
        av_opt_freep_ranges(&mut r);
        assert!(r.is_none());
    }

    #[test]
    fn array_options() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(av_opt_get_array_size(&o, "arr", 0), Ok(2));
        assert_eq!(av_opt_set(&mut o, "arr", Some("1,2,3"), 0), 0);
        assert_eq!(av_opt_get_array_size(&o, "arr", 0), Ok(3));
        assert_eq!(get(&o, "arr"), Ok("1,2,3".into()));
        // size_max = 3
        assert_eq!(av_opt_set(&mut o, "arr", Some("1,2,3,4"), 0), EINVAL);
        // size_min = 1: empty assignment still clears the old array first
        assert_eq!(av_opt_set(&mut o, "arr", Some(""), 0), EINVAL);
        assert_eq!(av_opt_get_array_size(&o, "arr", 0), Ok(0));
        // element access
        assert_eq!(av_opt_set(&mut o, "arr", Some("4,6"), 0), 0);
        let out = av_opt_get_array(&o, "arr", 0, 0, 2, AVOptionType::INT).unwrap();
        assert_eq!(
            out,
            ArrayOut::Elems(vec![
                OptElem::Pod(vec![4, 0, 0, 0]),
                OptElem::Pod(vec![6, 0, 0, 0])
            ])
        );
        let out = av_opt_get_array(&o, "arr", 0, 0, 2, AVOptionType::INT64).unwrap();
        assert_eq!(out, ArrayOut::Int64(vec![4, 6]));
        let out = av_opt_get_array(&o, "arr", 0, 0, 2, AVOptionType::STRING).unwrap();
        assert_eq!(
            out,
            ArrayOut::Strings(vec![Some("4".into()), Some("6".into())])
        );
        assert_eq!(
            av_opt_get_array(&o, "arr", 0, 1, 2, AVOptionType::INT),
            Err(EINVAL)
        );
        // set array elements (replace)
        assert_eq!(
            av_opt_set_array(&mut o, "arr", AV_OPT_ARRAY_REPLACE, 0, 2, ArrayIn::Int(&[7, 8])),
            0
        );
        assert_eq!(get(&o, "arr"), Ok("7,8".into()));
        // insert one element in the middle: shifts the rest
        assert_eq!(av_opt_set_array(&mut o, "arr", 0, 1, 1, ArrayIn::Int(&[9])), 0);
        assert_eq!(get(&o, "arr"), Ok("7,9,8".into()));
        assert_eq!(
            av_opt_set_array(&mut o, "arr", AV_OPT_ARRAY_REPLACE, 1, 2, ArrayIn::Int(&[10, 11])),
            0
        );
        assert_eq!(get(&o, "arr"), Ok("7,10,11".into()));
        assert_eq!(av_opt_set_array(&mut o, "arr", 0, 1, 1, ArrayIn::Null), 0);
        assert_eq!(get(&o, "arr"), Ok("7,11".into()));
        // growing past size_max fails
        assert_eq!(av_opt_set_array(&mut o, "arr", 0, 1, 2, ArrayIn::Int(&[1, 2])), EINVAL);
        assert_eq!(av_opt_get_array_size(&o, "int", 0), Err(EINVAL));

        // string array with a custom '|' separator and escaping
        assert_eq!(av_opt_set(&mut o, "sarr", Some("a,b|c"), 0), 0);
        assert_eq!(av_opt_get_array_size(&o, "sarr", 0), Ok(2));
        assert_eq!(get(&o, "sarr"), Ok("a,b|c".into()));
        assert_eq!(av_opt_set(&mut o, "sarr", Some("x\\|y|z"), 0), 0);
        assert_eq!(av_opt_get_array_size(&o, "sarr", 0), Ok(2));
        assert_eq!(get(&o, "sarr"), Ok("x\\|y|z".into()));
        // size_max = 4
        assert_eq!(av_opt_set(&mut o, "sarr", Some("1|2|3|4|5"), 0), EINVAL);
        // typed array set/get for the string array
        assert_eq!(
            av_opt_set_array(
                &mut o,
                "sarr",
                AV_OPT_ARRAY_REPLACE,
                0,
                2,
                ArrayIn::Strings(&["x|y", "z"])
            ),
            0
        );
        assert_eq!(get(&o, "sarr"), Ok("x\\|y|z".into()));
        assert_eq!(
            av_opt_get_array(&o, "sarr", 0, 0, 2, AVOptionType::STRING).unwrap(),
            // out_type == TYPE_BASE(o->type) takes the first branch (like C),
            // so the elements come back as OptElem values.
            ArrayOut::Elems(vec![OptElem::Str(Some("x|y".into())), OptElem::Str(Some("z".into()))])
        );
    }

    #[test]
    fn show2_output() {
        let class = Arc::new(AVClass::with_options(
            "ShowCtx",
            vec![
                AVOption::int("x", "an int", 8, 5)
                    .range(0.0, 10.0)
                    .unit("u")
                    .flags_bits(AV_OPT_FLAG_ENCODING_PARAM),
                AVOption::constant("one", "first", "u", 1).flags_bits(AV_OPT_FLAG_ENCODING_PARAM),
                AVOption::constant("two", "second", "u", 2).flags_bits(AV_OPT_FLAG_ENCODING_PARAM),
                AVOption::string("s", "a string", 16, Some("hi"))
                    .flags_bits(AV_OPT_FLAG_ENCODING_PARAM),
            ],
        ));
        let mut o = OptObject::new(class);
        av_opt_set_defaults(&mut o);
        let mut out = String::new();
        // opt_list keeps options with ANY requested bit (C: `!(flags & req)`).
        assert_eq!(av_opt_show2(&o, &mut out, AV_OPT_FLAG_ENCODING_PARAM, 0), 0);
        let expected = concat!(
            "ShowCtx AVOptions:\n",
            "  -x                 <int>        E.......... an int (from 0 to 10) (default 5)\n",
            "     one             1            E.......... first\n",
            "     two             2            E.......... second\n",
            "  -s                 <string>     E.......... a string (default \"hi\")\n",
        );
        assert_eq!(out, expected);
        // rej_flags drops matching options
        let mut out = String::new();
        av_opt_show2(&o, &mut out, AV_OPT_FLAG_ENCODING_PARAM, AV_OPT_FLAG_ENCODING_PARAM);
        assert_eq!(out, "ShowCtx AVOptions:\n");
    }

    #[test]
    fn dictionary_api() {
        let mut d = None;
        assert_eq!(av_dict_count(d.as_ref()), 0);
        assert_eq!(av_dict_set(&mut d, Some("a"), Some("1"), 0), 0);
        assert_eq!(av_dict_set(&mut d, Some("b"), Some("2"), 0), 0);
        assert_eq!(av_dict_set(&mut d, Some("A"), Some("3"), 0), 0); // overwrites "a" case-insensitively
        assert_eq!(av_dict_count(d.as_ref()), 2);
        let dict = d.as_ref().unwrap();
        assert_eq!(dict.get("a", None, 0).unwrap().value.as_deref(), Some("3"));
        assert!(dict.get("a", None, AV_DICT_MATCH_CASE).is_none());
        // multi-key
        assert_eq!(av_dict_set(&mut d, Some("k"), Some("v1"), AV_DICT_MULTIKEY), 0);
        assert_eq!(av_dict_set(&mut d, Some("k"), Some("v2"), AV_DICT_MULTIKEY), 0);
        assert_eq!(av_dict_count(d.as_ref()), 4);
        // parse string
        let mut p = None;
        assert_eq!(av_dict_parse_string(&mut p, Some("x=1:y=2"), "=", ":", 0), 0);
        assert_eq!(av_dict_get_string(p.as_ref(), '=', ':').unwrap(), "x=1:y=2");
        assert_eq!(av_dict_parse_string(&mut p, Some("bad"), "=", ":", 0), EINVAL);
        // append + dont-overwrite
        let mut a = None;
        av_dict_set(&mut a, Some("k"), Some("a"), 0);
        av_dict_set(&mut a, Some("k"), Some("b"), AV_DICT_APPEND);
        assert_eq!(a.as_ref().unwrap().get("k", None, 0).unwrap().value.as_deref(), Some("ab"));
        av_dict_set(&mut a, Some("k"), Some("c"), AV_DICT_DONT_OVERWRITE);
        assert_eq!(a.as_ref().unwrap().get("k", None, 0).unwrap().value.as_deref(), Some("ab"));
        // set_int
        av_dict_set_int(&mut a, Some("n"), 42, 0);
        assert_eq!(a.as_ref().unwrap().get("n", None, 0).unwrap().value.as_deref(), Some("42"));
        // copy
        let mut c = None;
        assert_eq!(av_dict_copy(&mut c, a.as_ref(), 0), 0);
        assert_eq!(c.as_ref().unwrap().count(), a.as_ref().unwrap().count());
        av_dict_free(&mut c);
        assert!(c.is_none());
        // get_string escaping
        let mut e = None;
        av_dict_set(&mut e, Some("a=b"), Some("c:d"), 0);
        assert_eq!(av_dict_get_string(e.as_ref(), '=', ':').unwrap(), "a\\=b=c\\:d");
        assert_eq!(av_dict_get_string(None, '=', ':').unwrap(), "");
    }

    #[test]
    fn defaults2_mask() {
        let class = Arc::new(AVClass::with_options(
            "MaskCtx",
            vec![
                AVOption::int("enc", "encoding", 8, 1).flags_bits(AV_OPT_FLAG_ENCODING_PARAM),
                AVOption::int("dec", "decoding", 16, 2).flags_bits(AV_OPT_FLAG_DECODING_PARAM),
                AVOption::int("both", "both", 24, 3)
                    .flags_bits(AV_OPT_FLAG_ENCODING_PARAM | AV_OPT_FLAG_DECODING_PARAM),
            ],
        ));
        let mut o = OptObject::new(class);
        // only options with (flags & mask) == flags
        av_opt_set_defaults2(&mut o, AV_OPT_FLAG_ENCODING_PARAM, AV_OPT_FLAG_ENCODING_PARAM);
        assert_eq!(av_opt_get_int(&o, "enc", 0), Ok(1));
        assert_eq!(av_opt_get_int(&o, "dec", 0), Ok(0));
        assert_eq!(av_opt_get_int(&o, "both", 0), Ok(3)); // flags E|D still intersect mask E
        let mut o = OptObject::new(test_class());
        av_opt_set_defaults2(&mut o, 0, 0);
        assert_eq!(av_opt_get_int(&o, "int", 0), Ok(42));

        // readonly options are skipped by set_defaults
        let class = Arc::new(AVClass::with_options(
            "RoCtx",
            vec![AVOption::int("ro", "read only", 8, 5).flags_bits(AV_OPT_FLAG_READONLY)],
        ));
        let mut o = OptObject::new(class);
        av_opt_set_defaults(&mut o);
        assert_eq!(av_opt_get_int(&o, "ro", 0), Ok(0));
    }

    fn custom_ranges(obj: &OptObject, key: &str, _flags: i32) -> Result<AVOptionRanges, i32> {
        if av_opt_find(obj, key, None, 0, 0).is_none() {
            return Err(EINVAL);
        }
        let mk = |min: f64, max: f64| {
            Some(AVOptionRange {
                value_min: min,
                value_max: max,
                component_min: min,
                component_max: max,
                is_range: 1,
                str_: None,
            })
        };
        Ok(AVOptionRanges {
            range: vec![mk(1.0, 2.0), mk(3.0, 4.0)],
            nb_ranges: 1,
            nb_components: 2,
        })
    }

    #[test]
    fn custom_query_ranges() {
        let class = Arc::new(AVClass {
            query_ranges: Some(custom_ranges),
            ..AVClass::with_options(
                "RangeCtx",
                vec![AVOption::int("x", "x", 8, 0)],
            )
        });
        let o = OptObject::new(class);
        let r = av_opt_query_ranges(&o, "x", 0).unwrap();
        assert_eq!(r.nb_components, 1);
        assert_eq!(r.nb_ranges, 1);
        let r = av_opt_query_ranges(&o, "x", AV_OPT_MULTI_COMPONENT_RANGE).unwrap();
        assert_eq!(r.nb_components, 2);
        assert_eq!(r.range.len(), 2);
        assert_eq!(av_opt_query_ranges(&o, "missing", 0), Err(EINVAL));
    }

    #[test]
    fn child_string_and_state() {
        let child_class = Arc::new(AVClass {
            state_flags_offset: 32,
            ..AVClass::with_options(
                "Child",
                vec![
                    AVOption::string("cstr", "child string", 8, None),
                    AVOption::int("cint", "child int", 16, 0),
                ],
            )
        });
        let root = Arc::new(AVClass::with_options("Root", vec![]));
        let mut o = OptObject::new(root);
        let child = OptObject::new(child_class);
        o.add_child(child);
        // direct child access
        let child = &mut o.children[0];
        assert_eq!(av_opt_set(child, "cstr", Some("hi"), 0), 0);
        let mut out = None;
        assert_eq!(av_opt_get(child, "cstr", 0, &mut out), 0);
        assert_eq!(out, Some("hi".to_string()));
        // initialize the child: non-runtime options can no longer be set
        // through the child search
        child.write_array(32, 1u32.to_le_bytes());
        assert_eq!(av_opt_set(&mut o, "cstr", Some("x"), AV_OPT_SEARCH_CHILDREN), EINVAL);
        // FAKE_OBJ search iterates child *classes*; the root class declares
        // none, so the option is not found (exactly like C).
        assert_eq!(
            av_opt_set(&mut o, "cstr", Some("x"), AV_OPT_SEARCH_CHILDREN | AV_OPT_SEARCH_FAKE_OBJ),
            AVERROR_OPTION_NOT_FOUND
        );
    }

    #[test]
    fn duration_format_edges() {
        assert_eq!(format_duration(0), "0");
        assert_eq!(format_duration(1_000_000), "1");
        assert_eq!(format_duration(-1_500_000), "-1.5");
        assert_eq!(format_duration(60_000_000), "60"); // strict > in C
        assert_eq!(format_duration(3_600_000_000), "60:00");
        assert_eq!(format_duration(3_600_000_001), "1:00:00.000001");
        assert_eq!(format_duration(3_723_456_789), "1:02:03.456789");
        assert_eq!(format_duration(i64::MAX), "INT64_MAX");
        assert_eq!(format_duration(i64::MIN), "INT64_MIN");
        // round-trip through the duration option parser
        for v in [0i64, 1, 999_999, 1_000_000, 61_500_000, 3_723_456_789] {
            let text = format_duration(v);
            assert_eq!(av_parse_time_duration(&text), Ok(v), "{text}");
        }
    }

    #[test]
    fn g_format_matches_c() {
        // Values from C printf("%g") on the same doubles.
        assert_eq!(format_g(0.0), "0");
        assert_eq!(format_g(-0.0), "-0");
        assert_eq!(format_g(1.0), "1");
        assert_eq!(format_g(0.5), "0.5");
        assert_eq!(format_g(0.3333333333333333), "0.333333");
        assert_eq!(format_g(1e6), "1e+06");
        assert_eq!(format_g(1e5), "100000");
        assert_eq!(format_g(0.0001), "0.0001");
        assert_eq!(format_g(0.00001), "1e-05");
        assert_eq!(format_g(1234567.0), "1.23457e+06");
        assert_eq!(format_g(9.9999999), "10");
        assert_eq!(format_g(1.25), "1.25");
    }

    #[test]
    fn token_and_strtol_helpers() {
        let mut pos = 0;
        assert_eq!(av_get_token("  hello world", &mut pos, " "), "hello");
        assert_eq!(pos, 7);
        let mut pos = 0;
        assert_eq!(av_get_token("a\\ b'c d'  ", &mut pos, ","), "a bc d");
        let mut pos = 0;
        assert_eq!(av_get_token("'quoted' rest", &mut pos, " "), "quoted");
        assert_eq!(c_strtol("  -42abc", 10), (-42, 5));
        assert_eq!(c_strtol("0x1f", 0), (31, 4));
        assert_eq!(c_strtol("010", 0), (8, 3));
        assert_eq!(c_strtol("zzz", 10), (0, 0));
        assert!(av_match_name("yes", "true,y,yes,on"));
        assert!(!av_match_name("ye", "true,y,yes,on"));
        assert!(av_match_name("anything", "ALL"));
        assert!(!av_match_name("x", "-x,y"));
    }

    #[test]
    fn rational_fast_path_vs_expression() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        // The "%d%*1[:/]%d%c" fast path stores the unreduced pair exactly;
        // the expression fallback would reduce 0/5 to 0/1 and 10/5 to 2/1.
        assert_eq!(av_opt_set(&mut o, "q", Some("0/5"), 0), 0);
        assert_eq!(av_opt_get_q(&o, "q", 0), Ok(AVRational::new(0, 5)));
        assert_eq!(get(&o, "q"), Ok("0/5".into()));
        assert_eq!(av_opt_set(&mut o, "q", Some("10/5"), 0), 0);
        assert_eq!(av_opt_get_q(&o, "q", 0), Ok(AVRational::new(10, 5)));
        assert_eq!(av_opt_set(&mut o, "q", Some("10:5"), 0), 0);
        assert_eq!(av_opt_get_q(&o, "q", 0), Ok(AVRational::new(10, 5)));
        // A trailing character disables the fast path: the expression "2/4x"
        // does not parse.
        assert_eq!(av_opt_set(&mut o, "q", Some("2/4x"), 0), EINVAL);
    }

    #[test]
    fn pix_fmt_zero_range_hack() {
        let class = Arc::new(AVClass::with_options(
            "PixHack",
            vec![
                AVOption::new("p", "pixel", 8, AVOptionType::PIXEL_FMT, OptDefaultValue::Int(-1))
                    .range(0.0, 0.0),
            ],
        ));
        let mut o = OptObject::new(class);
        av_opt_set_defaults(&mut o);
        // min == max == 0 triggers the old-ffmpeg compatibility hack
        // (min = -1, max = fmt_nb - 1), so "none" (-1) is accepted.
        assert_eq!(av_opt_set(&mut o, "p", Some("none"), 0), 0);
        assert_eq!(av_opt_set(&mut o, "p", Some("yuv420p"), 0), 0);
        assert_eq!(av_opt_set(&mut o, "p", Some("999"), 0), EINVAL);
    }

    #[test]
    fn get_string_truncation_quirk() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        assert_eq!(av_opt_set_double(&mut o, "dbl", 1e308, 0), 0);
        // "%f" of 1e308 needs ~316 chars: snprintf would-be length >= 128
        assert_eq!(get(&o, "dbl"), Err(EINVAL));
        // a normal value round-trips
        assert_eq!(av_opt_set_double(&mut o, "dbl", 1.5, 0), 0);
        assert_eq!(get(&o, "dbl"), Ok("1.500000".into()));
    }

    #[test]
    fn serialize_with_children() {
        let child_class = Arc::new(AVClass::with_options(
            "ChildSer",
            vec![AVOption::int("child_opt", "child", 8, 3)],
        ));
        let root_class = Arc::new(AVClass::with_options(
            "RootSer",
            vec![AVOption::int("root_opt", "root", 8, 5)],
        ));
        let mut o = OptObject::new(root_class);
        av_opt_set_defaults(&mut o);
        let mut child = OptObject::new(child_class);
        av_opt_set_defaults(&mut child);
        o.add_child(child);
        let mut buf = None;
        assert_eq!(av_opt_serialize(&o, 0, 0, &mut buf, '=', ':'), 0);
        assert_eq!(buf.unwrap(), "root_opt=5");
        let mut buf = None;
        assert_eq!(
            av_opt_serialize(&o, 0, AV_OPT_SERIALIZE_SEARCH_CHILDREN, &mut buf, '=', ':'),
            0
        );
        assert_eq!(buf.unwrap(), "child_opt=3:root_opt=5");
    }

    #[test]
    fn set_dict_error_propagation() {
        let mut o = obj();
        av_opt_set_defaults(&mut o);
        let mut d = None;
        av_dict_set(&mut d, Some("int"), Some("banana"), 0);
        assert_eq!(av_opt_set_dict(&mut o, &mut d), EINVAL);
        let mut d = None;
        av_dict_set(&mut d, Some("int"), Some("1000"), 0);
        assert_eq!(av_opt_set_dict(&mut o, &mut d), ERANGE);
        // NULL dictionary is a no-op
        let mut d = None;
        assert_eq!(av_opt_set_dict(&mut o, &mut d), 0);
    }
}
