//! `AVBuffer`, `AVFrame`, `AVPacket` and the `libavutil/frame.c` port.
//!
//! * `AVBuffer` is an `Arc`-shared byte pool with atomic refcounting;
//!   clone = refcount bump, never a data copy.
//! * Mutation (`make_mut`) copies on write when shared (`Arc::make_mut`),
//!   exactly the contract filter stages rely on.
//! * Geometry (linesize/stride math) follows libavutil `imgutils.c` /
//!   pixfmt descriptors; the stride computation here is the canonical
//!   `av_image_get_linesize` semantics for the formats modeled.
//!
//! # frame.c coverage
//!
//! Literal port of FFmpeg 9.1 `libavutil/frame.c` (830 lines):
//! `av_frame_alloc`/`av_frame_free`, `av_frame_get_buffer` (video path via
//! `ff_frame_get_video_buffer`, audio path via `get_audio_buffer`),
//! `av_frame_ref`, `av_frame_replace`, `av_frame_clone`, `av_frame_unref`,
//! `av_frame_move_ref`, `av_frame_is_writable`, `av_frame_make_writable`,
//! `av_frame_copy_props`, `av_frame_get_plane_buffer`,
//! `av_frame_new_side_data(_from_buf)`, `av_frame_get_side_data`,
//! `av_frame_copy` (video/audio), `av_frame_remove_side_data` and
//! `av_frame_apply_cropping`. The `AVChannelLayout` helpers used by opt.c
//! and frame.c (`from_string`, `describe`, `check`, `compare`, `copy`,
//! `uninit`) are included.
//!
//! # Rust model
//!
//! * `data[8]`/`extended_data` C pointers become offsets: video planes are
//!   views into `buf[0]` (`data_offset[i]`), audio planes index `buf[i]`
//!   and `extended_buf[i - 8]` (`extended_data_offset`). Frames assembled
//!   plane-by-plane by other crates (`buf[i]` set for each plane) keep their
//!   classic meaning: a plane uses `buf[i]` when present and only falls back
//!   to the `buf[0]` view when it is not.
//! * Buffer base addresses are modeled as 64-byte aligned
//!   ([`AVBUFFER_BASE_ALIGN`]), which is what `av_malloc` guarantees on the
//!   x86-64 oracle; `FFALIGN(ptr, n)` is computed relative to that base, so
//!   alignment padding is deterministic and testable instead of depending
//!   on the malloc address.
//! * `opaque` (a `void *` in C) is an `Arc<dyn Any + Send + Sync>` so the
//!   frame stays `Clone`; `private_ref`/`opaque_ref`/`hw_frames_ctx` are
//!   `AVBuffer` references.
//! * Side data stores its shared buffer ([`AVFrameSideData::buf`]).
//!
//! # Documented limits
//!
//! * Hardware frames (`av_hwframe_get_buffer`, `av_hwframe_transfer_data`)
//!   are not modeled: the hwaccel branches return `AVERROR(ENOSYS)`.
//! * Negative linesizes are honored by signed offset arithmetic with bounds
//!   checks; a C frame whose `data` points at the end of the plane is not
//!   representable, so out-of-range rows are skipped.
//! * `av_frame_apply_cropping()` alignment uses the modeled 64-byte base.
//! * `AVChannelLayout` is a full port of `channel_layout.c`: parsing,
//!   describing, index/subset lookups and retyping. The C `opaque` field is
//!   not modeled and custom channel names are truncated to the C 16-byte
//!   field at a UTF-8 boundary.

use crate::bprint::AVBPrint;
use crate::error::{AVERROR_BUG, AV_NOPTS_VALUE};
use crate::imgutils::{av_image_fill_linesizes, av_image_fill_plane_sizes, av_image_get_linesize};
use crate::opt::AVDictionary;
use crate::pixdesc_data::av_pix_fmt_desc_get;
use crate::rational::AVRational;
use crate::samplefmt::{
    av_get_bytes_per_sample, av_sample_fmt_is_planar, av_samples_get_buffer_size,
};
use std::any::Any;
use std::fmt;
use std::sync::Arc;

// ---------------------------------------------------------------- errors

const EINVAL: i32 = -22;
const ENOMEM: i32 = -12;
const ENOSYS: i32 = -38;
const ERANGE: i32 = -34;

/// Alignment guaranteed by the modeled allocator (`av_malloc` on x86-64).
pub const AVBUFFER_BASE_ALIGN: usize = 64;

/// `ALIGN` in frame.c: `HAVE_SIMD_ALIGN_64 ? 64 : 32` (64 on the x86-64
/// oracle).
pub const FRAME_ALIGN: i32 = 64;

/// `FFALIGN(x, a)`.
fn ffalign(x: i64, a: i64) -> i64 {
    if a <= 0 {
        return x;
    }
    (x + a - 1) / a * a
}

/// Offset of `off` once aligned to `align`, relative to a buffer whose base
/// is [`AVBUFFER_BASE_ALIGN`]-aligned: `FFALIGN(base + off, align) - base`.
fn align_offset(off: usize, align: i32) -> usize {
    if align <= 0 {
        return off;
    }
    let align = align as usize;
    let base = AVBUFFER_BASE_ALIGN;
    let abs = off.saturating_add(base);
    let aligned = abs.div_ceil(align).saturating_mul(align);
    aligned.saturating_sub(base)
}

/// `AV_CEIL_RSHIFT(x, s)`.
fn ceil_rshift(x: i32, s: i32) -> i32 {
    if s == 0 { x } else { (x + (1 << s) - 1) >> s }
}

// --------------------------------------------------------- channel layout
//
// Port of the parts of libavutil/channel_layout.c/h needed by opt.c and
// frame.c.

/// `AV_CHANNEL_ORDER_UNSPEC`.
pub const AV_CHANNEL_ORDER_UNSPEC: i32 = 0;
/// `AV_CHANNEL_ORDER_NATIVE`.
pub const AV_CHANNEL_ORDER_NATIVE: i32 = 1;
/// `AV_CHANNEL_ORDER_CUSTOM`.
pub const AV_CHANNEL_ORDER_CUSTOM: i32 = 2;
/// `AV_CHANNEL_ORDER_AMBISONIC`.
pub const AV_CHANNEL_ORDER_AMBISONIC: i32 = 3;

/// `AV_CHAN_NONE`.
pub const AV_CHAN_NONE: i32 = -1;
/// `AV_CHAN_UNUSED`.
pub const AV_CHAN_UNUSED: i32 = 0x200;
/// `AV_CHAN_UNKNOWN`.
pub const AV_CHAN_UNKNOWN: i32 = 0x300;
/// `AV_CHAN_AMBISONIC_BASE`.
pub const AV_CHAN_AMBISONIC_BASE: i32 = 0x400;
/// `AV_CHAN_AMBISONIC_END`.
pub const AV_CHAN_AMBISONIC_END: i32 = 0x7ff;

/// One entry of `channel_names[]`: (id, name, description).
const CHANNEL_NAMES: &[(i32, &str, &str)] = &[
    (0, "FL", "front left"),
    (1, "FR", "front right"),
    (2, "FC", "front center"),
    (3, "LFE", "low frequency"),
    (4, "BL", "back left"),
    (5, "BR", "back right"),
    (6, "FLC", "front left-of-center"),
    (7, "FRC", "front right-of-center"),
    (8, "BC", "back center"),
    (9, "SL", "side left"),
    (10, "SR", "side right"),
    (11, "TC", "top center"),
    (12, "TFL", "top front left"),
    (13, "TFC", "top front center"),
    (14, "TFR", "top front right"),
    (15, "TBL", "top back left"),
    (16, "TBC", "top back center"),
    (17, "TBR", "top back right"),
    (29, "DL", "downmix left"),
    (30, "DR", "downmix right"),
    (31, "WL", "wide left"),
    (32, "WR", "wide right"),
    (33, "SDL", "surround direct left"),
    (34, "SDR", "surround direct right"),
    (35, "LFE2", "low frequency 2"),
    (36, "TSL", "top side left"),
    (37, "TSR", "top side right"),
    (38, "BFC", "bottom front center"),
    (39, "BFL", "bottom front left"),
    (40, "BFR", "bottom front right"),
    (41, "SSL", "side surround left"),
    (42, "SSR", "side surround right"),
    (43, "TTL", "top surround left"),
    (44, "TTR", "top surround right"),
    (61, "BIL", "binaural left"),
    (62, "BIR", "binaural right"),
];

/// `channel_layout_map[]` from channel_layout.c, in table order
/// (first match wins when describing).
const CHANNEL_LAYOUT_NAMES: &[(&str, u64)] = &[
    ("mono", 0x4),
    ("stereo", 0x3),
    ("2.1", 0xB),
    ("3.0", 0x7),
    ("3.0(back)", 0x103),
    ("4.0", 0x107),
    ("quad", 0x33),
    ("quad(side)", 0x603),
    ("3.1", 0xF),
    ("5.0", 0x37),
    ("5.0(side)", 0x607),
    ("4.1", 0x10F),
    ("5.1", 0x3F),
    ("5.1(side)", 0x60F),
    ("6.0", 0x707),
    ("6.0(front)", 0x6C3),
    ("3.1.2", 0x500F),
    ("hexagonal", 0x137),
    ("6.1", 0x70F),
    ("6.1(back)", 0x13F),
    ("6.1(front)", 0x6CB),
    ("7.0", 0x637),
    ("7.0(front)", 0x6C7),
    ("7.1", 0x63F),
    ("7.1(wide)", 0xFF),
    ("7.1(wide-side)", 0x6CF),
    ("5.1.2", 0x560F),
    ("5.1.2(back)", 0x503F),
    ("octagonal", 0x737),
    ("cube", 0x2D033),
    ("5.1.4", 0x2D60F),
    ("5.1.6", 0x2FE0F),
    ("7.1.2", 0x563F),
    ("7.1.4", 0x2D63F),
    ("7.1.6", 0x2FE3F),
    ("7.2.3", 0x80001563F),
    ("9.1.4", 0x2D6FF),
    ("9.1.6", 0x300002D6FF),
    ("hexadecagonal", 0x18003F737),
    ("binaural", 0x6000000000000000),
    ("downmix", 0x60000000),
    ("22.2", 0x1F80003FFFF),
];

/// `AVChannelCustom`: one channel of a custom layout.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AVChannelCustom {
    /// `AVChannel` id.
    pub id: i32,
    /// Optional user name.
    pub name: String,
}

/// `AVChannelLayout`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AVChannelLayout {
    /// `AVChannelOrder`.
    pub order: i32,
    /// Number of channels.
    pub nb_channels: i32,
    /// Bit mask for NATIVE/AMBISONIC orders (non-diegetic channels).
    pub mask: u64,
    /// Channel map for the CUSTOM order.
    pub map: Vec<AVChannelCustom>,
}

/// `AV_CHANNEL_LAYOUT_RETYPE_FLAG_LOSSLESS`.
pub const AV_CHANNEL_LAYOUT_RETYPE_FLAG_LOSSLESS: i32 = 1 << 0;
/// `AV_CHANNEL_LAYOUT_RETYPE_FLAG_CANONICAL`.
pub const AV_CHANNEL_LAYOUT_RETYPE_FLAG_CANONICAL: i32 = 1 << 1;

/// `CHAN_IS_AMBI(x)`.
fn chan_is_ambi(x: i32) -> bool {
    (AV_CHAN_AMBISONIC_BASE..=AV_CHAN_AMBISONIC_END).contains(&x)
}

/// C `(int)strtol(...)` conversion: truncating on LP64, identity on Windows.
#[allow(clippy::unnecessary_cast)]
fn clong_to_int(v: core::ffi::c_long) -> i32 {
    v as i32
}

/// One `channel_names[]` entry (the C table is sparse, indexed by channel id).
fn channel_name_entry(channel_id: i32) -> Option<(&'static str, &'static str)> {
    CHANNEL_NAMES
        .iter()
        .find(|(id, _, _)| *id == channel_id)
        .map(|(_, name, descr)| (*name, *descr))
}

/// Copy an [`AVBPrint`] result into an optional C-style buffer
/// (`min(len, size - 1)` bytes plus NUL).
fn bprint_finish_into(bp: &AVBPrint, buf: Option<&mut [u8]>) {
    let Some(buf) = buf else { return };
    if buf.is_empty() {
        return;
    }
    let src = bp.as_bytes();
    let n = src.len().min(buf.len() - 1);
    buf[..n].copy_from_slice(&src[..n]);
    buf[n] = 0;
}

/// Emulates `sscanf(str, "%d channels (%[^)]", &nb_channels, chlist)`.
///
/// Returns `(matches, chlist)`: `chlist` is the untouched input unless the
/// `%[^)]` conversion succeeded, exactly like the C code relying on the
/// `chlist = av_strdup(str)` initial value.
fn sscanf_channel_list(s: &str) -> (i32, String) {
    let (_count, pos) = crate::opt::c_strtol(s, 10);
    if pos == 0 {
        return (0, s.to_string());
    }
    let bytes = s.as_bytes();
    let mut p = pos;
    while p < bytes.len() && matches!(bytes[p], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        p += 1;
    }
    if !s[p..].starts_with("channels") {
        return (1, s.to_string());
    }
    p += "channels".len();
    while p < bytes.len() && matches!(bytes[p], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        p += 1;
    }
    if bytes.get(p) != Some(&b'(') {
        return (1, s.to_string());
    }
    p += 1;
    let start = p;
    while p < bytes.len() && bytes[p] != b')' {
        p += 1;
    }
    if p == start {
        return (1, s.to_string());
    }
    (2, s[start..p].to_string())
}

/// `av_channel_name_bprint()`.
pub fn av_channel_name_bprint(bp: &mut AVBPrint, channel_id: i32) {
    if chan_is_ambi(channel_id) {
        bp.av_bprintf(format_args!("AMBI{}", channel_id - AV_CHAN_AMBISONIC_BASE));
    } else if let Some((name, _)) = channel_name_entry(channel_id) {
        bp.av_bprint_append_data(name.as_bytes());
    } else if channel_id == AV_CHAN_NONE {
        bp.av_bprint_append_data(b"NONE");
    } else if channel_id == AV_CHAN_UNKNOWN {
        bp.av_bprint_append_data(b"UNK");
    } else if channel_id == AV_CHAN_UNUSED {
        bp.av_bprint_append_data(b"UNSD");
    } else {
        bp.av_bprintf(format_args!("USR{channel_id}"));
    }
}

/// `av_channel_name()`: writes the short name into `buf` (truncating) and
/// returns the needed size (`len + 1`), or `AVERROR(ERANGE)`.
pub fn av_channel_name(buf: Option<&mut [u8]>, channel_id: i32) -> i32 {
    let size = buf.as_ref().map_or(0, |b| b.len());
    let mut bp = AVBPrint::default();
    bp.av_bprint_init_for_buffer(u32::try_from(size).unwrap_or(u32::MAX));
    av_channel_name_bprint(&mut bp, channel_id);
    if bp.len() >= i32::MAX as u32 {
        return ERANGE;
    }
    let needed = bp.len() + 1;
    bprint_finish_into(&bp, buf);
    needed as i32
}

/// `av_channel_description_bprint()`.
pub fn av_channel_description_bprint(bp: &mut AVBPrint, channel_id: i32) {
    if chan_is_ambi(channel_id) {
        bp.av_bprintf(format_args!(
            "ambisonic ACN {}",
            channel_id - AV_CHAN_AMBISONIC_BASE
        ));
    } else if let Some((_, descr)) = channel_name_entry(channel_id) {
        bp.av_bprint_append_data(descr.as_bytes());
    } else if channel_id == AV_CHAN_NONE {
        bp.av_bprint_append_data(b"none");
    } else if channel_id == AV_CHAN_UNKNOWN {
        bp.av_bprint_append_data(b"unknown");
    } else if channel_id == AV_CHAN_UNUSED {
        bp.av_bprint_append_data(b"unused");
    } else {
        bp.av_bprintf(format_args!("user {channel_id}"));
    }
}

/// `av_channel_description()`.
pub fn av_channel_description(buf: Option<&mut [u8]>, channel_id: i32) -> i32 {
    let size = buf.as_ref().map_or(0, |b| b.len());
    let mut bp = AVBPrint::default();
    bp.av_bprint_init_for_buffer(u32::try_from(size).unwrap_or(u32::MAX));
    av_channel_description_bprint(&mut bp, channel_id);
    if bp.len() >= i32::MAX as u32 {
        return ERANGE;
    }
    let needed = bp.len() + 1;
    bprint_finish_into(&bp, buf);
    needed as i32
}

/// `av_channel_from_string()`: parse a channel name/id.
#[must_use]
pub fn av_channel_from_string(s: &str) -> i32 {
    if let Some(rest) = s.strip_prefix("AMBI") {
        let (i, _) = crate::opt::c_strtol(rest, 0);
        if i < 0 || i > core::ffi::c_long::from(AV_CHAN_AMBISONIC_END - AV_CHAN_AMBISONIC_BASE) {
            return AV_CHAN_NONE;
        }
        return AV_CHAN_AMBISONIC_BASE + clong_to_int(i);
    }
    if let Some((id, _, _)) = CHANNEL_NAMES.iter().find(|(_, name, _)| *name == s) {
        return *id;
    }
    if s == "UNK" {
        return AV_CHAN_UNKNOWN;
    }
    if s == "UNSD" {
        return AV_CHAN_UNUSED;
    }
    let mut id = AV_CHAN_NONE;
    let mut endptr = 0usize;
    if let Some(p) = s.strip_prefix("USR") {
        let (v, e) = crate::opt::c_strtol(p, 0);
        id = clong_to_int(v);
        endptr = e;
    }
    if id >= 0 && endptr == s.len().saturating_sub(3) {
        return id;
    }
    AV_CHAN_NONE
}

/// `av_channel_layout_ambisonic_order()` returning the C error code.
pub fn av_channel_layout_ambisonic_order(channel_layout: &AVChannelLayout) -> i32 {
    channel_layout.ambisonic_order().unwrap_or(EINVAL)
}

impl AVChannelLayout {
    /// A zero-initialized layout (`order = UNSPEC`, no channels).
    pub const EMPTY: Self = Self {
        order: 0,
        nb_channels: 0,
        mask: 0,
        map: Vec::new(),
    };

    /// `av_channel_layout_uninit()`: reset to zero.
    pub fn uninit(&mut self) {
        *self = Self::default();
    }

    /// `av_channel_layout_copy()` (clone).
    #[must_use]
    pub fn copy(&self) -> Self {
        self.clone()
    }

    /// `av_channel_layout_from_mask()`.
    pub fn from_mask(mask: u64) -> Result<Self, i32> {
        if mask == 0 {
            return Err(EINVAL);
        }
        Ok(Self {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels: mask.count_ones() as i32,
            mask,
            map: Vec::new(),
        })
    }

    /// `av_channel_name()` as an owned string (the C function writes to a
    /// caller buffer; see [`av_channel_name`]).
    #[must_use]
    pub fn channel_name(channel_id: i32) -> String {
        let mut bp = AVBPrint::default();
        bp.av_bprint_init(0, crate::bprint::AV_BPRINT_SIZE_UNLIMITED);
        av_channel_name_bprint(&mut bp, channel_id);
        bp.to_string_lossy()
    }

    /// `av_channel_layout_channel_from_index()`.
    #[must_use]
    pub fn channel_from_index(&self, idx: u32) -> i32 {
        if i32::try_from(idx).map_or(true, |i| i >= self.nb_channels) {
            return AV_CHAN_NONE;
        }
        match self.order {
            AV_CHANNEL_ORDER_CUSTOM => self
                .map
                .get(idx as usize)
                .map_or(AV_CHAN_NONE, |c| c.id),
            AV_CHANNEL_ORDER_AMBISONIC => {
                let ambi_channels =
                    self.nb_channels - self.mask.count_ones() as i32;
                if (idx as i32) < ambi_channels {
                    return AV_CHAN_AMBISONIC_BASE + idx as i32;
                }
                let idx = idx - ambi_channels as u32;
                let mut n = idx;
                for i in 0..64 {
                    if (1u64 << i) & self.mask != 0 {
                        if n == 0 {
                            return i;
                        }
                        n -= 1;
                    }
                }
                AV_CHAN_NONE
            }
            AV_CHANNEL_ORDER_NATIVE => {
                let mut n = idx;
                for i in 0..64 {
                    if (1u64 << i) & self.mask != 0 {
                        if n == 0 {
                            return i;
                        }
                        n -= 1;
                    }
                }
                AV_CHAN_NONE
            }
            _ => AV_CHAN_NONE,
        }
    }

    /// `av_channel_layout_check()`.
    #[must_use]
    pub fn check(&self) -> bool {
        if self.nb_channels <= 0 {
            return false;
        }
        match self.order {
            AV_CHANNEL_ORDER_NATIVE => self.mask.count_ones() as i32 == self.nb_channels,
            AV_CHANNEL_ORDER_CUSTOM => {
                if self.map.is_empty() {
                    return false;
                }
                !self.map.iter().any(|c| c.id == AV_CHAN_NONE)
            }
            AV_CHANNEL_ORDER_AMBISONIC => (self.mask.count_ones() as i32) < self.nb_channels,
            AV_CHANNEL_ORDER_UNSPEC => true,
            _ => false,
        }
    }

    /// `av_channel_layout_compare()`: 0 when equal, 1 otherwise.
    #[must_use]
    pub fn compare(&self, other: &Self) -> i32 {
        if self.nb_channels != other.nb_channels {
            return 1;
        }
        let self_unspec = self.order == AV_CHANNEL_ORDER_UNSPEC;
        let other_unspec = other.order == AV_CHANNEL_ORDER_UNSPEC;
        if self_unspec != other_unspec {
            return 1;
        } else if self_unspec {
            return 0;
        }
        if (self.order == AV_CHANNEL_ORDER_NATIVE || self.order == AV_CHANNEL_ORDER_AMBISONIC)
            && self.order == other.order
        {
            return i32::from(self.mask != other.mask);
        }
        for i in 0..self.nb_channels.max(0) as u32 {
            if self.channel_from_index(i) != other.channel_from_index(i) {
                return 1;
            }
        }
        0
    }

    /// `av_channel_layout_default()`: the first standard layout with
    /// `nb_channels` channels, else UNSPEC.
    #[must_use]
    pub fn default_for(nb_channels: i32) -> Self {
        for (_, mask) in CHANNEL_LAYOUT_NAMES {
            if mask.count_ones() as i32 == nb_channels {
                return Self {
                    order: AV_CHANNEL_ORDER_NATIVE,
                    nb_channels,
                    mask: *mask,
                    map: Vec::new(),
                };
            }
        }
        Self {
            order: AV_CHANNEL_ORDER_UNSPEC,
            nb_channels,
            mask: 0,
            map: Vec::new(),
        }
    }

    /// `av_channel_layout_from_string()`.
    ///
    /// Supports layout names, `ambisonic N[+extra]`, `N channels (FL+FR@name)`,
    /// numeric masks (`0x...`, decimal, octal) and `Nc`/`NC`/`N channels`.
    pub fn from_string(s: &str) -> Result<Self, i32> {
        for (name, mask) in CHANNEL_LAYOUT_NAMES {
            if *name == s {
                return Self::from_mask(*mask);
            }
        }
        if let Some(rest) = s.strip_prefix("ambisonic ") {
            let (order, end) = crate::opt::c_strtol(rest, 0);
            if order < 0 || (order as i64 + 1) > i64::from(i32::MAX) / (order as i64 + 1) {
                return Err(EINVAL);
            }
            let order = clong_to_int(order);
            let tail = &rest[end..];
            if !tail.is_empty() && !tail.starts_with('+') {
                return Err(EINVAL);
            }
            let mut layout = Self {
                order: AV_CHANNEL_ORDER_AMBISONIC,
                nb_channels: (order + 1) * (order + 1),
                mask: 0,
                map: Vec::new(),
            };
            if let Some(extra_str) = tail.strip_prefix('+') {
                let extra = Self::from_string(extra_str)?;
                if extra.nb_channels >= i32::MAX - layout.nb_channels {
                    return Err(EINVAL);
                }
                if extra.order == AV_CHANNEL_ORDER_NATIVE {
                    layout.mask = extra.mask;
                } else {
                    layout.order = AV_CHANNEL_ORDER_CUSTOM;
                    layout.map = (0..layout.nb_channels)
                        .map(|i| AVChannelCustom {
                            id: AV_CHAN_AMBISONIC_BASE + i,
                            name: String::new(),
                        })
                        .collect();
                    for i in 0..extra.nb_channels.max(0) as u32 {
                        let ch = extra.channel_from_index(i);
                        if (AV_CHAN_AMBISONIC_BASE..=AV_CHAN_AMBISONIC_END).contains(&ch) {
                            return Err(EINVAL);
                        }
                        let name = if extra.order == AV_CHANNEL_ORDER_CUSTOM {
                            extra
                                .map
                                .get(i as usize)
                                .map(|c| c.name.clone())
                                .unwrap_or_default()
                        } else {
                            String::new()
                        };
                        layout.map.push(AVChannelCustom { id: ch, name });
                    }
                }
                layout.nb_channels += extra.nb_channels;
            }
            return Ok(layout);
        }

        // "N channels (FL+FR)" -- sscanf(str, "%d channels (%[^)]", ...)
        // channel names: parse_channel_list() is tried on the parenthesized
        // list when the prefix matches, and on the whole string otherwise
        // (exactly like the C sscanf leaving `chlist` untouched on mismatch).
        let (matches, chlist) = sscanf_channel_list(s);
        match Self::parse_channel_list(&chlist) {
            Ok(layout) => {
                let end_par = s.find(')');
                if matches == 2
                    && (end_par.is_none()
                        || end_par.is_some_and(|i| i + 1 < s.len())
                        || {
                            let (count, _) = crate::opt::c_strtol(s, 10);
                            count != core::ffi::c_long::from(layout.nb_channels)
                        })
                {
                    return Err(EINVAL);
                }
                return Ok(layout);
            }
            Err(e) if e == EINVAL => {}
            Err(e) => return Err(e),
        }

        let (mask, end, overflow) = crate::opt::c_strtoull_checked(s, 0);
        if !overflow && end == s.len() && !s.contains('-') && mask != 0 {
            return Self::from_mask(mask);
        }
        let (channels, end) = crate::opt::c_strtol(s, 10);
        if channels > 0 && &s[end..] == "c" {
            let layout = Self::default_for(channels as i32);
            if layout.order == AV_CHANNEL_ORDER_NATIVE {
                return Ok(layout);
            }
        }
        if channels > 0 && (&s[end..] == "C" || &s[end..] == " channels") {
            return Ok(Self {
                order: AV_CHANNEL_ORDER_UNSPEC,
                nb_channels: channels as i32,
                mask: 0,
                map: Vec::new(),
            });
        }
        Err(EINVAL)
    }

    /// `parse_channel_list()`: `FL+FR@name` lists, canonicalized exactly like
    /// the C function (`av_channel_layout_retype(..., CANONICAL)`).
    fn parse_channel_list(s: &str) -> Result<Self, i32> {
        let mut layout = Self::default();
        let mut pos = 0usize;
        let mut nb_channels = 0i32;
        let mut map: Vec<AVChannelCustom> = Vec::new();

        while pos < s.len() {
            let mut channel: Option<String> = None;
            let mut chname = String::new();
            let ret = crate::opt::av_opt_get_key_value(
                s,
                &mut pos,
                "@",
                "+",
                crate::opt::AV_OPT_FLAG_IMPLICIT_KEY,
                &mut channel,
                &mut chname,
            );
            if ret < 0 {
                return Err(ret);
            }
            if pos < s.len() {
                pos += 1; // skip separator
            }
            let (channel, chname) = match channel {
                Some(c) => (c, Some(chname)),
                None => (chname, None),
            };
            let mut custom = AVChannelCustom {
                id: AV_CHAN_UNKNOWN,
                name: String::new(),
            };
            if let Some(n) = chname {
                // av_strlcpy(custom.name, n, sizeof(custom.name) == 16)
                for c in n.chars() {
                    if custom.name.len() + c.len_utf8() < 16 {
                        custom.name.push(c);
                    } else {
                        break;
                    }
                }
            }
            custom.id = av_channel_from_string(&channel);
            if custom.id == AV_CHAN_NONE {
                return Err(EINVAL);
            }
            map.push(custom);
            nb_channels += 1;
        }

        if nb_channels == 0 {
            return Err(EINVAL);
        }

        layout.order = AV_CHANNEL_ORDER_CUSTOM;
        layout.map = map;
        layout.nb_channels = nb_channels;

        let ret = layout.retype(0, AV_CHANNEL_LAYOUT_RETYPE_FLAG_CANONICAL);
        if ret < 0 {
            return Err(ret);
        }
        Ok(layout)
    }

    /// `av_channel_layout_ambisonic_order()` (None = error).
    #[must_use]
    pub fn ambisonic_order(&self) -> Option<i32> {
        let highest = match self.order {
            AV_CHANNEL_ORDER_AMBISONIC => {
                self.nb_channels - self.mask.count_ones() as i32 - 1
            }
            AV_CHANNEL_ORDER_CUSTOM => {
                let mut highest = -1;
                for (i, c) in self.map.iter().enumerate() {
                    let is_ambi = (AV_CHAN_AMBISONIC_BASE..=AV_CHAN_AMBISONIC_END).contains(&c.id);
                    if !is_ambi {
                        continue;
                    }
                    if i > 0 {
                        let prev = self.map[i - 1].id;
                        if !(AV_CHAN_AMBISONIC_BASE..=AV_CHAN_AMBISONIC_END).contains(&prev) {
                            return None;
                        }
                    }
                    if c.id - AV_CHAN_AMBISONIC_BASE != i as i32 {
                        return None;
                    }
                    highest = i as i32;
                }
                highest
            }
            _ => return None,
        };
        if highest < 0 {
            return None;
        }
        let order = (highest as f64).sqrt().floor() as i32;
        if (order + 1) * (order + 1) != highest + 1 {
            return None;
        }
        Some(order)
    }

    /// `av_channel_layout_describe()` (text form, no buffer size limit).
    #[must_use]
    pub fn describe(&self) -> String {
        let mut bp = AVBPrint::default();
        bp.av_bprint_init(0, crate::bprint::AV_BPRINT_SIZE_UNLIMITED);
        let _ = self.describe_bprint(&mut bp);
        bp.to_string_lossy()
    }

    /// `av_channel_layout_describe()` writing into a caller buffer
    /// (`buf` is the C `(char *buf, size_t buf_size)` pair). Returns the needed
    /// size (`len + 1`) or a negative error code.
    pub fn describe_into(&self, buf: Option<&mut [u8]>) -> i32 {
        let size = buf.as_ref().map_or(0, |b| b.len());
        let mut bp = AVBPrint::default();
        bp.av_bprint_init_for_buffer(u32::try_from(size).unwrap_or(u32::MAX));
        let ret = self.describe_bprint(&mut bp);
        if ret < 0 {
            return ret;
        }
        if bp.len() >= i32::MAX as u32 {
            return ERANGE;
        }
        let needed = bp.len() + 1;
        bprint_finish_into(&bp, buf);
        needed as i32
    }

    /// `av_channel_layout_describe_bprint()`.
    pub fn describe_bprint(&self, bp: &mut AVBPrint) -> i32 {
        match self.order {
            AV_CHANNEL_ORDER_NATIVE => {
                for (name, mask) in CHANNEL_LAYOUT_NAMES {
                    if self.mask == *mask {
                        bp.av_bprint_append_data(name.as_bytes());
                        return 0;
                    }
                }
                // av_fallthrough: the C code continues in the CUSTOM case, where
                // the `order == CUSTOM` block is skipped for a native layout.
                if self.nb_channels != 0 {
                    bp.av_bprintf(format_args!("{} channels (", self.nb_channels));
                }
                for i in 0..self.nb_channels.max(0) as u32 {
                    if i != 0 {
                        bp.av_bprint_append_data(b"+");
                    }
                    av_channel_name_bprint(bp, self.channel_from_index(i));
                }
                if self.nb_channels != 0 {
                    bp.av_bprint_append_data(b")");
                    return 0;
                }
                // av_fallthrough to AV_CHANNEL_ORDER_UNSPEC
                bp.av_bprintf(format_args!("{} channels", self.nb_channels));
                0
            }
            AV_CHANNEL_ORDER_CUSTOM => {
                if self.try_describe_ambisonic(bp) >= 0 {
                    return 0;
                }
                if !self.has_channel_names() {
                    let mask = self.masked_description(0);
                    if mask > 0 {
                        let native = Self {
                            order: AV_CHANNEL_ORDER_NATIVE,
                            nb_channels: (mask as u64).count_ones() as i32,
                            mask: mask as u64,
                            map: Vec::new(),
                        };
                        return native.describe_bprint(bp);
                    }
                }
                if self.nb_channels != 0 {
                    bp.av_bprintf(format_args!("{} channels (", self.nb_channels));
                }
                for i in 0..self.nb_channels.max(0) as u32 {
                    if i != 0 {
                        bp.av_bprint_append_data(b"+");
                    }
                    av_channel_name_bprint(bp, self.channel_from_index(i));
                    if let Some(entry) = self.map.get(i as usize) {
                        if !entry.name.is_empty() {
                            bp.av_bprintf(format_args!("@{}", entry.name));
                        }
                    }
                }
                if self.nb_channels != 0 {
                    bp.av_bprint_append_data(b")");
                    return 0;
                }
                // av_fallthrough to AV_CHANNEL_ORDER_UNSPEC
                bp.av_bprintf(format_args!("{} channels", self.nb_channels));
                0
            }
            AV_CHANNEL_ORDER_UNSPEC => {
                bp.av_bprintf(format_args!("{} channels", self.nb_channels));
                0
            }
            AV_CHANNEL_ORDER_AMBISONIC => self.try_describe_ambisonic(bp),
            _ => EINVAL,
        }
    }

    /// `try_describe_ambisonic()`.
    fn try_describe_ambisonic(&self, bp: &mut AVBPrint) -> i32 {
        let Some(order) = self.ambisonic_order() else {
            return EINVAL;
        };
        bp.av_bprintf(format_args!("ambisonic {order}"));

        // extra channels present
        let nb_ambi_channels = (order + 1) * (order + 1);
        if nb_ambi_channels < self.nb_channels {
            let extra = if self.order == AV_CHANNEL_ORDER_AMBISONIC {
                Self {
                    order: AV_CHANNEL_ORDER_NATIVE,
                    nb_channels: self.mask.count_ones() as i32,
                    mask: self.mask,
                    map: Vec::new(),
                }
            } else if !self.has_channel_names() && self.masked_description(nb_ambi_channels) > 0 {
                let mask = self.masked_description(nb_ambi_channels) as u64;
                Self {
                    order: AV_CHANNEL_ORDER_NATIVE,
                    nb_channels: mask.count_ones() as i32,
                    mask,
                    map: Vec::new(),
                }
            } else {
                Self {
                    order: AV_CHANNEL_ORDER_CUSTOM,
                    nb_channels: self.nb_channels - nb_ambi_channels,
                    mask: 0,
                    map: self
                        .map
                        .get(nb_ambi_channels as usize..)
                        .unwrap_or(&[])
                        .to_vec(),
                }
            };
            bp.av_bprint_chars(b'+', 1);
            extra.describe_bprint(bp);
        }
        0
    }

    /// `masked_description()`: a native mask for `map[start..]`, or -1.
    fn masked_description(&self, start_channel: i32) -> i64 {
        let mut mask = 0u64;
        for i in start_channel..self.nb_channels {
            let Some(entry) = self.map.get(i as usize) else {
                return -1;
            };
            let ch = entry.id;
            if ch >= 0 && ch < 63 && mask < (1u64 << ch) {
                mask |= 1u64 << ch;
            } else {
                return -1;
            }
        }
        mask as i64
    }

    /// `has_channel_names()`.
    fn has_channel_names(&self) -> bool {
        if self.order != AV_CHANNEL_ORDER_CUSTOM {
            return false;
        }
        self.map.iter().any(|c| !c.name.is_empty())
    }

    /// `canonical_order()`: the most specific order that can hold the layout.
    fn canonical_order(&self) -> i32 {
        if self.order != AV_CHANNEL_ORDER_CUSTOM {
            return self.order;
        }
        if self.has_channel_names() {
            return AV_CHANNEL_ORDER_CUSTOM;
        }
        if !self.map.iter().any(|c| c.id != AV_CHAN_UNKNOWN) {
            return AV_CHANNEL_ORDER_UNSPEC;
        }
        if self.masked_description(0) > 0 {
            return AV_CHANNEL_ORDER_NATIVE;
        }
        if let Some(order) = self.ambisonic_order() {
            if self.masked_description((order + 1) * (order + 1)) >= 0 {
                return AV_CHANNEL_ORDER_AMBISONIC;
            }
        }
        AV_CHANNEL_ORDER_CUSTOM
    }

    /// `av_channel_layout_custom_init()`.
    pub fn custom_init(&mut self, nb_channels: i32) -> i32 {
        if nb_channels <= 0 {
            return EINVAL;
        }
        self.order = AV_CHANNEL_ORDER_CUSTOM;
        self.nb_channels = nb_channels;
        self.mask = 0;
        self.map = (0..nb_channels)
            .map(|_| AVChannelCustom {
                id: AV_CHAN_UNKNOWN,
                name: String::new(),
            })
            .collect();
        0
    }

    /// `av_channel_layout_index_from_channel()`.
    pub fn index_from_channel(&self, channel: i32) -> i32 {
        if channel == AV_CHAN_NONE {
            return EINVAL;
        }
        match self.order {
            AV_CHANNEL_ORDER_CUSTOM => {
                for (i, c) in self.map.iter().enumerate() {
                    if c.id == channel {
                        return i as i32;
                    }
                }
                EINVAL
            }
            AV_CHANNEL_ORDER_AMBISONIC | AV_CHANNEL_ORDER_NATIVE => {
                let mask = self.mask;
                let ambi_channels = self.nb_channels - mask.count_ones() as i32;
                if self.order == AV_CHANNEL_ORDER_AMBISONIC && channel >= AV_CHAN_AMBISONIC_BASE {
                    if channel - AV_CHAN_AMBISONIC_BASE >= ambi_channels {
                        return EINVAL;
                    }
                    return channel - AV_CHAN_AMBISONIC_BASE;
                }
                if u32::try_from(channel).map_or(true, |c| c > 63)
                    || mask & (1u64 << channel) == 0
                {
                    return EINVAL;
                }
                let lower = mask & ((1u64 << channel) - 1);
                lower.count_ones() as i32 + ambi_channels
            }
            _ => EINVAL,
        }
    }

    /// `av_channel_layout_index_from_string()`.
    pub fn index_from_string(&self, s: &str) -> i32 {
        match self.order {
            AV_CHANNEL_ORDER_CUSTOM => {
                let mut chname: Option<&str> = None;
                let mut ch = AV_CHAN_NONE;
                if let Some(pos) = s.find('@') {
                    let before = &s[..pos];
                    let after = &s[pos + 1..];
                    // char buf[16]; av_strlcpy(buf, str, FFMIN(16, chname - str))
                    let mut buf = String::new();
                    for c in before.chars() {
                        if buf.len() + c.len_utf8() < 16 {
                            buf.push(c);
                        } else {
                            break;
                        }
                    }
                    if !after.is_empty() {
                        chname = Some(after);
                    }
                    ch = av_channel_from_string(&buf);
                    if ch == AV_CHAN_NONE && !buf.is_empty() {
                        return EINVAL;
                    }
                }
                if let Some(name) = chname {
                    for (i, c) in self.map.iter().enumerate() {
                        if name == c.name && (ch == AV_CHAN_NONE || ch == c.id) {
                            return i as i32;
                        }
                    }
                }
                // av_fallthrough to the AMBISONIC/NATIVE case
                ch = av_channel_from_string(s);
                if ch == AV_CHAN_NONE {
                    return EINVAL;
                }
                self.index_from_channel(ch)
            }
            AV_CHANNEL_ORDER_AMBISONIC | AV_CHANNEL_ORDER_NATIVE => {
                let ch = av_channel_from_string(s);
                if ch == AV_CHAN_NONE {
                    return EINVAL;
                }
                self.index_from_channel(ch)
            }
            _ => EINVAL,
        }
    }

    /// `av_channel_layout_channel_from_string()`.
    pub fn channel_from_string(&self, s: &str) -> i32 {
        let index = self.index_from_string(s);
        if index < 0 {
            return AV_CHAN_NONE;
        }
        self.channel_from_index(index as u32)
    }

    /// `av_channel_layout_standard()`: iterate the standard layout table.
    pub fn standard(opaque: &mut usize) -> Option<Self> {
        let i = *opaque;
        let (_, mask) = CHANNEL_LAYOUT_NAMES.get(i)?;
        *opaque = i + 1;
        Some(Self {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels: mask.count_ones() as i32,
            mask: *mask,
            map: Vec::new(),
        })
    }

    /// `av_channel_layout_subset()`.
    #[must_use]
    pub fn subset(&self, mask: u64) -> u64 {
        match self.order {
            AV_CHANNEL_ORDER_NATIVE | AV_CHANNEL_ORDER_AMBISONIC => self.mask & mask,
            AV_CHANNEL_ORDER_CUSTOM => {
                let mut ret = 0u64;
                for i in 0..64 {
                    if mask & (1u64 << i) != 0 && self.index_from_channel(i) >= 0 {
                        ret |= 1u64 << i;
                    }
                }
                ret
            }
            _ => 0,
        }
    }

    /// `av_channel_layout_retype()`.
    ///
    /// Returns 0 or 1 (1 = the conversion was lossy) on success, or a negative
    /// error code (`AVERROR(ENOSYS)` / `AVERROR(EINVAL)`).
    pub fn retype(&mut self, order: i32, flags: i32) -> i32 {
        let allow_lossy = flags & AV_CHANNEL_LAYOUT_RETYPE_FLAG_LOSSLESS == 0;

        if !self.check() {
            return EINVAL;
        }
        let order = if flags & AV_CHANNEL_LAYOUT_RETYPE_FLAG_CANONICAL != 0 {
            self.canonical_order()
        } else {
            order
        };
        if self.order == order {
            return 0;
        }
        match order {
            AV_CHANNEL_ORDER_UNSPEC => {
                let nb_channels = self.nb_channels;
                let lossy = if self.order == AV_CHANNEL_ORDER_CUSTOM {
                    self.map
                        .iter()
                        .any(|c| c.id != AV_CHAN_UNKNOWN || !c.name.is_empty())
                } else {
                    true
                };
                if !lossy || allow_lossy {
                    self.uninit();
                    self.order = AV_CHANNEL_ORDER_UNSPEC;
                    self.nb_channels = nb_channels;
                    return i32::from(lossy);
                }
                ENOSYS
            }
            AV_CHANNEL_ORDER_NATIVE => {
                if self.order == AV_CHANNEL_ORDER_CUSTOM {
                    let mask = self.masked_description(0);
                    if mask < 0 {
                        return ENOSYS;
                    }
                    let lossy = self.has_channel_names();
                    if !lossy || allow_lossy {
                        self.uninit();
                        match Self::from_mask(mask as u64) {
                            Ok(native) => {
                                *self = native;
                                return i32::from(lossy);
                            }
                            Err(e) => return e,
                        }
                    }
                }
                ENOSYS
            }
            AV_CHANNEL_ORDER_CUSTOM => {
                let mut custom = Self::default();
                let ret = custom.custom_init(self.nb_channels);
                if ret < 0 {
                    return ret;
                }
                if self.order != AV_CHANNEL_ORDER_UNSPEC {
                    for i in 0..self.nb_channels.max(0) as u32 {
                        if let Some(entry) = custom.map.get_mut(i as usize) {
                            entry.id = self.channel_from_index(i);
                        }
                    }
                }
                self.uninit();
                *self = custom;
                0
            }
            AV_CHANNEL_ORDER_AMBISONIC => {
                if self.order == AV_CHANNEL_ORDER_CUSTOM {
                    let nb_channels = self.nb_channels;
                    let Some(amb_order) = self.ambisonic_order() else {
                        return ENOSYS;
                    };
                    let mask = self.masked_description((amb_order + 1) * (amb_order + 1));
                    if mask < 0 {
                        return ENOSYS;
                    }
                    let lossy = self.has_channel_names();
                    if !lossy || allow_lossy {
                        self.uninit();
                        self.order = AV_CHANNEL_ORDER_AMBISONIC;
                        self.nb_channels = nb_channels;
                        self.mask = mask as u64;
                        return i32::from(lossy);
                    }
                }
                ENOSYS
            }
            _ => EINVAL,
        }
    }
}

// -------------------------------------------------------------------- frame

/// `AV_NUM_DATA_POINTERS`.
pub const AV_NUM_DATA_POINTERS: usize = 8;

/// `AV_FRAME_FLAG_*`.
pub mod frame_flag {
    pub const CORRUPT: i32 = 1 << 0;
    pub const KEY: i32 = 1 << 1;
    pub const DISCARD: i32 = 1 << 2;
    pub const INTERLACED: i32 = 1 << 3;
    pub const TOP_FIELD_FIRST: i32 = 1 << 4;
    pub const LOSSLESS: i32 = 1 << 5;
}

/// `AV_FRAME_CROP_*`.
pub mod frame_crop {
    pub const UNALIGNED: i32 = 1 << 0;
}

/// `enum AVFrameSideDataType` (frame.h), sequential values.
pub mod frame_side_data {
    pub const PANSCAN: i32 = 0;
    pub const A53_CC: i32 = 1;
    pub const STEREO3D: i32 = 2;
    pub const MATRIXENCODING: i32 = 3;
    pub const DOWNMIX_INFO: i32 = 4;
    pub const REPLAYGAIN: i32 = 5;
    pub const DISPLAYMATRIX: i32 = 6;
    pub const AFD: i32 = 7;
    pub const MOTION_VECTORS: i32 = 8;
    pub const SKIP_SAMPLES: i32 = 9;
    pub const AUDIO_SERVICE_TYPE: i32 = 10;
    pub const MASTERING_DISPLAY_METADATA: i32 = 11;
    pub const GOP_TIMECODE: i32 = 12;
    pub const SPHERICAL: i32 = 13;
    pub const CONTENT_LIGHT_LEVEL: i32 = 14;
    pub const ICC_PROFILE: i32 = 15;
    pub const S12M_TIMECODE: i32 = 16;
    pub const DYNAMIC_HDR_PLUS: i32 = 17;
    pub const REGIONS_OF_INTEREST: i32 = 18;
    pub const VIDEO_ENC_PARAMS: i32 = 19;
    pub const SEI_UNREGISTERED: i32 = 20;
    pub const FILM_GRAIN_PARAMS: i32 = 21;
    pub const DETECTION_BBOXES: i32 = 22;
    pub const DOVI_RPU_BUFFER: i32 = 23;
    pub const DOVI_METADATA: i32 = 24;
    pub const DYNAMIC_HDR_VIVID: i32 = 25;
    pub const AMBIENT_VIEWING_ENVIRONMENT: i32 = 26;
    pub const VIDEO_HINT: i32 = 27;
    pub const LCEVC: i32 = 28;
    pub const VIEW_ID: i32 = 29;
    pub const REFERENCE_DISPLAYS_3D: i32 = 30;
    pub const EXIF: i32 = 31;
    pub const DYNAMIC_HDR_SMPTE_2094_APP5: i32 = 32;
    pub const IAMF_MIX_GAIN_PARAM: i32 = 33;
    pub const IAMF_DEMIXING_INFO_PARAM: i32 = 34;
    pub const IAMF_RECON_GAIN_INFO_PARAM: i32 = 35;
    pub const RAW_COLOR_PARAMS: i32 = 36;
    pub const DOWNMIX_MATRIX: i32 = 37;
    pub const GAIN_MAP_PARAMS: i32 = 38;
}

/// `enum AVPictureType`.
pub mod picture_type {
    pub const NONE: i32 = 0;
    pub const I: i32 = 1;
    pub const P: i32 = 2;
    pub const B: i32 = 3;
    pub const S: i32 = 4;
    pub const SI: i32 = 5;
    pub const SP: i32 = 6;
    pub const BI: i32 = 7;
}

/// Color/alpha enum values used by the frame defaults
/// (`AVCOL_*_UNSPECIFIED`).
pub mod frame_color {
    pub const AVCOL_PRI_UNSPECIFIED: i32 = 2;
    pub const AVCOL_TRC_UNSPECIFIED: i32 = 2;
    pub const AVCOL_SPC_UNSPECIFIED: i32 = 2;
    pub const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
    pub const AVCHROMA_LOC_UNSPECIFIED: i32 = 0;
    pub const AVALPHA_MODE_UNSPECIFIED: i32 = 0;
}

/// `opaque` field: a type-erased shared user value (`void *` in C).
#[derive(Clone, Default)]
pub struct AVOpaque(pub Option<Arc<dyn Any + Send + Sync>>);

impl AVOpaque {
    /// Wrap a user value.
    #[must_use]
    pub fn new<T: Any + Send + Sync>(value: T) -> Self {
        Self(Some(Arc::new(value)))
    }

    /// Downcast the user value.
    #[must_use]
    pub fn get<T: Any>(&self) -> Option<&T> {
        self.0.as_ref()?.downcast_ref::<T>()
    }
}

impl fmt::Debug for AVOpaque {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Some(_) => f.write_str("Some(opaque)"),
            None => f.write_str("None"),
        }
    }
}

/// `AVFrameSideData`.
#[derive(Clone, Debug)]
pub struct AVFrameSideData {
    /// `AVFrameSideDataType`.
    pub type_: i32,
    /// Shared data buffer (C: `AVBufferRef *buf` + `data`/`size`).
    pub buf: AVBuffer,
    /// Per-entry metadata dictionary.
    pub metadata: Option<AVDictionary>,
}

impl AVFrameSideData {
    /// The side data payload.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        self.buf.as_slice()
    }

    /// Payload size.
    #[must_use]
    pub fn size(&self) -> usize {
        self.buf.len()
    }
}

/// `AVFrame` — decoded audio/video frame.
#[derive(Clone, Debug)]
pub struct AVFrame {
    /// Plane buffer pools (up to 8, like upstream `buf[8]`).
    pub buf: [Option<AVBuffer>; AV_NUM_DATA_POINTERS],
    /// Extra planes for audio with more than 8 channels
    /// (`extended_buf`/`nb_extended_buf`).
    pub extended_buf: Vec<AVBuffer>,
    /// Plane data offsets inside the plane's backing buffer (`data[8]`).
    pub data_offset: [usize; AV_NUM_DATA_POINTERS],
    /// Offsets for planes >= 8 inside `extended_buf[i - 8]`.
    pub extended_data_offset: Vec<usize>,
    /// Strides per plane (`linesize[8]`, negative = bottom-up/flipped).
    pub linesize: [i32; AV_NUM_DATA_POINTERS],
    /// Video dimensions (0 for audio).
    pub width: i32,
    pub height: i32,
    /// Audio samples per channel (0 for video).
    pub nb_samples: i32,
    /// `AVPixelFormat` (video) or `AVSampleFormat` (audio) integer.
    pub format: i32,
    /// `AVPictureType`.
    pub pict_type: i32,
    /// Sample aspect ratio.
    pub sample_aspect_ratio: AVRational,
    /// Presentation timestamp (frame time_base), or AV_NOPTS_VALUE.
    pub pts: i64,
    /// Decode timestamp copied from the originating packet.
    pub pkt_dts: i64,
    /// Frame time base.
    pub time_base: AVRational,
    /// Quality (1 good .. FF_LAMBDA_MAX bad).
    pub quality: i32,
    /// Frame owner's private pointer (`void *` in C).
    pub opaque: AVOpaque,
    /// Fields to repeat.
    pub repeat_pict: i32,
    /// Sample rate (audio).
    pub sample_rate: i32,
    /// `AV_FRAME_FLAG_*`.
    pub flags: i32,
    /// MPEG vs JPEG YUV range.
    pub color_range: i32,
    /// Color primaries.
    pub color_primaries: i32,
    /// Transfer characteristic.
    pub color_trc: i32,
    /// Colorspace.
    pub colorspace: i32,
    /// Chroma sample location.
    pub chroma_location: i32,
    /// Heuristic timestamp in stream time base.
    pub best_effort_timestamp: i64,
    /// Metadata dictionary.
    pub metadata: Option<AVDictionary>,
    /// Error flags (`AV_FRAME_FLAG_*` decode errors).
    pub decode_error_flags: i32,
    /// Position of the frame in the input stream (-1 unknown).
    pub pkt_pos: i64,
    /// Duration of the frame in time_base units.
    pub duration: i64,
    /// Hardware frames context.
    pub hw_frames_ctx: Option<AVBuffer>,
    /// Reference-counted opaque value.
    pub opaque_ref: Option<AVBuffer>,
    /// Cropping rectangle.
    pub crop_top: usize,
    pub crop_bottom: usize,
    pub crop_left: usize,
    pub crop_right: usize,
    /// Channel layout (audio).
    pub ch_layout: AVChannelLayout,
    /// Private reference owned by the frame's owner.
    pub private_ref: Option<AVBuffer>,
    /// Alpha mode.
    pub alpha_mode: i32,
    /// Side data entries.
    pub side_data: Vec<AVFrameSideData>,
    /// Packet duration in time_base ticks (model field kept from wave 0;
    /// upstream 9.1 uses `duration`).
    pub pkt_duration: i64,
    /// Legacy channel layout mask (model field kept from wave 0; upstream
    /// 9.1 uses `ch_layout`).
    pub channel_layout: u64,
    /// Legacy channel count (model field kept from wave 0; upstream 9.1
    /// uses `ch_layout`).
    pub channels: i32,
}

impl Default for AVFrame {
    fn default() -> Self {
        Self::new()
    }
}

impl AVFrame {
    /// `av_frame_alloc()` + `get_frame_defaults()`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Default::default(),
            extended_buf: Vec::new(),
            data_offset: [0; AV_NUM_DATA_POINTERS],
            extended_data_offset: Vec::new(),
            linesize: [0; AV_NUM_DATA_POINTERS],
            width: 0,
            height: 0,
            nb_samples: 0,
            format: -1,
            pict_type: picture_type::NONE,
            sample_aspect_ratio: AVRational::new(0, 1),
            pts: AV_NOPTS_VALUE,
            pkt_dts: AV_NOPTS_VALUE,
            time_base: AVRational::new(0, 1),
            quality: 0,
            opaque: AVOpaque::default(),
            repeat_pict: 0,
            sample_rate: 0,
            flags: 0,
            color_range: frame_color::AVCOL_RANGE_UNSPECIFIED,
            color_primaries: frame_color::AVCOL_PRI_UNSPECIFIED,
            color_trc: frame_color::AVCOL_TRC_UNSPECIFIED,
            colorspace: frame_color::AVCOL_SPC_UNSPECIFIED,
            chroma_location: frame_color::AVCHROMA_LOC_UNSPECIFIED,
            best_effort_timestamp: AV_NOPTS_VALUE,
            metadata: None,
            decode_error_flags: 0,
            pkt_pos: -1,
            duration: 0,
            hw_frames_ctx: None,
            opaque_ref: None,
            crop_top: 0,
            crop_bottom: 0,
            crop_left: 0,
            crop_right: 0,
            ch_layout: AVChannelLayout::default(),
            private_ref: None,
            alpha_mode: frame_color::AVALPHA_MODE_UNSPECIFIED,
            side_data: Vec::new(),
            pkt_duration: 0,
            channel_layout: 0,
            channels: 0,
        }
    }

    /// True when this is a video frame (or not an audio one).
    fn is_video(&self) -> bool {
        self.nb_samples == 0
    }

    /// Whether plane `i` exists.
    ///
    /// Two layouts are supported: the classic per-plane buffers
    /// (`buf[i]` set, used by other crates) and the `frame.c`
    /// single-allocation video layout (`buf[0]` only, planes at
    /// `data_offset[i]`).
    #[must_use]
    pub fn plane_exists(&self, i: usize) -> bool {
        if i >= AV_NUM_DATA_POINTERS {
            let j = i - AV_NUM_DATA_POINTERS;
            return self.extended_buf.get(j).is_some();
        }
        if self.buf[i].is_some() {
            return true;
        }
        if self.is_video() {
            return self.buf[0].is_some() && (i == 0 || self.data_offset[i] != 0);
        }
        false
    }

    /// Plane slice view (empty slice if the plane is absent).
    #[inline]
    pub fn plane(&self, i: usize) -> &[u8] {
        if i < AV_NUM_DATA_POINTERS {
            let b = match &self.buf[i] {
                Some(b) => b,
                None if self.is_video() && i != 0 && self.data_offset[i] != 0 => {
                    match &self.buf[0] {
                        Some(b) => b,
                        None => return &[],
                    }
                }
                None if self.is_video() && i == 0 => match &self.buf[0] {
                    Some(b) => b,
                    None => return &[],
                },
                None => return &[],
            };
            let off = self.data_offset[i].min(b.len());
            &b.as_slice()[off..]
        } else {
            let j = i - AV_NUM_DATA_POINTERS;
            match self.extended_buf.get(j) {
                Some(b) => {
                    let off = self.extended_data_offset.get(j).copied().unwrap_or(0).min(b.len());
                    &b.as_slice()[off..]
                }
                None => &[],
            }
        }
    }

    /// Mutable plane view — copy-on-write if the pool is shared.
    pub fn plane_mut(&mut self, i: usize) -> &mut [u8] {
        if i < AV_NUM_DATA_POINTERS {
            let use_slot = if self.buf[i].is_some() {
                i
            } else if self.is_video() {
                0
            } else {
                i
            };
            let off = self.data_offset[i];
            let buf = self.buf[use_slot]
                .as_mut()
                .expect("plane_mut on absent plane");
            let s = buf.make_mut();
            let off = off.min(s.len());
            &mut s[off..]
        } else {
            let j = i - AV_NUM_DATA_POINTERS;
            let off = self.extended_data_offset.get(j).copied().unwrap_or(0);
            let buf = self.extended_buf.get_mut(j).expect("plane_mut on absent plane");
            let s = buf.make_mut();
            let off = off.min(s.len());
            &mut s[off..]
        }
    }

    /// `av_frame_is_writable` — all present planes solely owned.
    pub fn is_writable(&self) -> bool {
        if self.buf[0].is_none() {
            return false;
        }
        self.buf
            .iter()
            .flatten()
            .all(|b| b.ref_count() == 1)
            && self.extended_buf.iter().all(|b| b.ref_count() == 1)
    }

    /// `av_frame_make_writable` analogue: detach shared planes (CoW).
    pub fn make_writable(&mut self) {
        for slot in self.buf.iter_mut().flatten() {
            let _ = slot.make_mut();
        }
        for slot in &mut self.extended_buf {
            let _ = slot.make_mut();
        }
    }

    /// `av_frame_clone` analogue: cheap refcount clone (shares pools).
    #[must_use]
    pub fn clone_ref(&self) -> Self {
        self.clone()
    }

    /// Set the legacy `channels`/`channel_layout` model fields from
    /// `ch_layout`.
    fn sync_legacy_channel_fields(&mut self) {
        self.channels = self.ch_layout.nb_channels;
        self.channel_layout = if self.ch_layout.order == AV_CHANNEL_ORDER_NATIVE {
            self.ch_layout.mask
        } else {
            0
        };
    }
}

/// Reference-counted byte buffer pool (`AVBufferRef` analogue).
#[derive(Debug, Clone)]
pub struct AVBuffer {
    inner: Arc<Vec<u8>>,
}

impl AVBuffer {
    /// Allocate a buffer of `size` zeroed bytes.
    #[must_use]
    pub fn new(size: usize) -> Self {
        Self {
            inner: Arc::new(vec![0u8; size]),
        }
    }

    /// Wrap existing bytes (cloned once into the pool — callers with hot
    /// paths should use [`AVBuffer::from_arc`]).
    #[must_use]
    pub fn from_bytes(data: &[u8]) -> Self {
        Self {
            inner: Arc::new(data.to_vec()),
        }
    }

    /// Wrap an existing `Arc<Vec<u8>>` with no copy.
    #[must_use]
    pub fn from_arc(inner: Arc<Vec<u8>>) -> Self {
        Self { inner }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.inner
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        Arc::make_mut(&mut self.inner).as_mut_slice()
    }

    /// Refcount (1 = sole owner). Mirrors `av_buffer_get_ref_count`.
    #[inline]
    pub fn ref_count(&self) -> usize {
        Arc::strong_count(&self.inner)
    }

    /// `av_buffer_is_writable` analogue: sole owner?
    #[inline]
    pub fn is_writable(&self) -> bool {
        self.ref_count() == 1
    }

    /// Copy-on-write mutable access (`av_buffer_make_writable` analogue).
    #[inline]
    pub fn make_mut(&mut self) -> &mut [u8] {
        Arc::make_mut(&mut self.inner).as_mut_slice()
    }

    #[inline]
    pub fn data_ptr(&self) -> *const u8 {
        self.inner.as_ptr()
    }
}

impl Default for AVBuffer {
    fn default() -> Self {
        Self::new(0)
    }
}

impl AsRef<[u8]> for AVBuffer {
    fn as_ref(&self) -> &[u8] {
        &self.inner
    }
}

/// Packet flags (`AV_PKT_FLAG_*` in libavcodec/packet.h).
pub mod pkt_flag {
    pub const KEY: i32 = 0x0001;
    pub const CORRUPT: i32 = 0x0002;
    pub const DISCARD: i32 = 0x0004;
    pub const TRUSTED: i32 = 0x0008;
    pub const DISPOSABLE: i32 = 0x0010;
}

/// `AVPacket` — compressed data unit with timestamps.
#[derive(Debug, Clone, Default)]
pub struct AVPacket {
    /// Payload pool (None = empty packet).
    pub buf: Option<AVBuffer>,
    /// Offset of payload within `buf` (prefix bytes before packet data).
    pub offset: usize,
    /// Presentation timestamp (stream time_base), or AV_NOPTS_VALUE.
    pub pts: i64,
    /// Decode timestamp (stream time_base), or AV_NOPTS_VALUE.
    pub dts: i64,
    /// Packet duration in stream time_base ticks (0 = unknown).
    pub duration: i64,
    /// Stream index within the container.
    pub stream_index: i32,
    /// `pkt_flag::*` bitmask.
    pub flags: i32,
    /// Position in the original file (-1 = unknown).
    pub pos: i64,
    /// Time base of pts/dts/duration.
    pub time_base: AVRational,
    /// Side data placeholder: raw (type, bytes) pairs (AVPacketSideData).
    pub side_data: Vec<(i32, Vec<u8>)>,
}

impl AVPacket {
    #[must_use]
    pub fn new(data: &[u8]) -> Self {
        Self {
            buf: Some(AVBuffer::from_bytes(data)),
            offset: 0,
            pts: AV_NOPTS_VALUE,
            dts: AV_NOPTS_VALUE,
            duration: 0,
            stream_index: 0,
            flags: 0,
            pos: -1,
            time_base: AVRational::new(0, 1),
            side_data: Vec::new(),
        }
    }

    #[inline]
    pub fn data(&self) -> &[u8] {
        match &self.buf {
            Some(b) => &b.as_slice()[self.offset..],
            // offset is always 0 when buf is None by construction
            None => &[],
        }
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.data().len()
    }

    #[inline]
    pub fn is_key(&self) -> bool {
        self.flags & pkt_flag::KEY != 0
    }

    /// `av_packet_make_writable` analogue: detach into sole ownership.
    pub fn make_writable(&mut self) -> &mut [u8] {
        let buf = self.buf.get_or_insert_with(|| AVBuffer::new(0));
        let off = self.offset;
        let slice = buf.make_mut();
        &mut slice[off..]
    }

    /// `av_new_packet`-style allocation with capacity (payload bytes).
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Some(AVBuffer::new(cap)),
            offset: 0,
            pts: AV_NOPTS_VALUE,
            dts: AV_NOPTS_VALUE,
            duration: 0,
            stream_index: 0,
            flags: 0,
            pos: -1,
            time_base: AVRational::new(0, 1),
            side_data: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------- frame.c

/// `get_frame_defaults()`: reset every field to its default.
fn get_frame_defaults(frame: &mut AVFrame) {
    *frame = AVFrame::new();
}

/// `av_frame_alloc()`.
#[must_use]
pub fn av_frame_alloc() -> AVFrame {
    AVFrame::new()
}

/// `av_frame_free()`.
pub fn av_frame_free(frame: &mut Option<AVFrame>) {
    if let Some(f) = frame.as_mut() {
        av_frame_unref(f);
    }
    *frame = None;
}

/// `av_frame_unref()`: release all references and reset to defaults.
pub fn av_frame_unref(frame: &mut AVFrame) {
    frame.side_data.clear();
    frame.buf = Default::default();
    frame.extended_buf.clear();
    frame.extended_data_offset.clear();
    frame.metadata = None;
    frame.hw_frames_ctx = None;
    frame.opaque_ref = None;
    frame.private_ref = None;
    get_frame_defaults(frame);
}

/// `av_image_check_size()` (pix_fmt = NONE path).
fn av_image_check_size(w: u32, h: u32) -> i32 {
    let w = i64::from(w);
    let h = i64::from(h);
    let mut stride = 8 * w;
    stride += 128 * 8;
    if w == 0
        || h == 0
        || w > i64::from(i32::MAX)
        || h > i64::from(i32::MAX)
        || stride >= i64::from(i32::MAX)
        || stride * (h + 128) >= i64::from(i32::MAX)
    {
        return EINVAL;
    }
    0
}

/// `ff_frame_get_video_buffer()`: allocate video planes into `buf[0]`.
pub fn ff_frame_get_video_buffer(frame: &mut AVFrame, align: i32) -> i32 {
    let Some(_desc) = av_pix_fmt_desc_get(frame.format) else {
        return EINVAL;
    };
    let ret = av_image_check_size(frame.width as u32, frame.height as u32);
    if ret < 0 {
        return ret;
    }
    let align = if align <= 0 { FRAME_ALIGN } else { align };
    let plane_padding = FRAME_ALIGN.max(align);

    if frame.linesize[0] == 0 {
        let mut i = 1i32;
        loop {
            let w = ffalign(i64::from(frame.width), i64::from(i)) as i32;
            match av_image_fill_linesizes(frame.format, w) {
                Ok(ls) => {
                    for (d, s) in frame.linesize.iter_mut().zip(ls.iter()) {
                        *d = *s;
                    }
                }
                Err(e) => return e.0,
            }
            if frame.linesize[0] & (align - 1) == 0 {
                break;
            }
            i += i;
            if i <= 0 {
                break;
            }
        }
        for i in 0..4 {
            if frame.linesize[i] != 0 {
                frame.linesize[i] = ffalign(i64::from(frame.linesize[i]), i64::from(align)) as i32;
            }
        }
    }

    let mut linesizes = [0i32; 4];
    linesizes.copy_from_slice(&frame.linesize[..4]);
    let padded_height = ffalign(i64::from(frame.height), 32) as i32;
    let sizes = match av_image_fill_plane_sizes(frame.format, padded_height, &linesizes) {
        Ok(s) => s,
        Err(e) => return e.0,
    };

    let mut total_size: usize = 4 * plane_padding as usize + 4 * align as usize;
    for s in sizes {
        let s = s.max(0) as usize;
        if s > usize::MAX - total_size {
            return EINVAL;
        }
        total_size += s;
    }

    frame.buf[0] = Some(AVBuffer::new(total_size));
    frame.data_offset = [0; AV_NUM_DATA_POINTERS];

    // av_image_fill_pointers(): plane i lives at data[i-1] + sizes[i-1],
    // only while sizes[i] != 0.
    let mut offsets = [0usize; 4];
    let mut present = [false; 4];
    present[0] = true;
    for i in 1..4 {
        if sizes[i] == 0 {
            break;
        }
        offsets[i] = offsets[i - 1] + sizes[i - 1] as usize;
        present[i] = true;
    }
    for i in 1..4 {
        if present[i] {
            offsets[i] += i * plane_padding as usize;
        }
        offsets[i] = align_offset(offsets[i], align);
    }
    for i in 0..4 {
        frame.data_offset[i] = if present[i] { offsets[i] } else { 0 };
    }
    frame.extended_data_offset.clear();
    0
}

/// `get_audio_buffer()`: allocate one buffer per audio plane.
fn get_audio_buffer(frame: &mut AVFrame, align: i32) -> i32 {
    let planar = av_sample_fmt_is_planar(frame.format);
    let channels = frame.ch_layout.nb_channels;
    let planes = if planar { channels } else { 1 };
    if frame.linesize[0] == 0 {
        let mut ls = frame.linesize[0];
        match av_samples_get_buffer_size(&mut ls, channels, frame.nb_samples, frame.format, align) {
            Ok(_) => frame.linesize[0] = ls,
            Err(e) => return e.0,
        }
    }
    let align = if align <= 0 { FRAME_ALIGN } else { align };
    if frame.linesize[0] as u64 > usize::MAX as u64 - align as u64 {
        return EINVAL;
    }
    let size = frame.linesize[0] as usize + align as usize;
    let padded = align_offset(0, align);

    for i in 0..planes.min(AV_NUM_DATA_POINTERS as i32) {
        frame.buf[i as usize] = Some(AVBuffer::new(size));
        frame.data_offset[i as usize] = padded;
    }
    frame.extended_buf.clear();
    frame.extended_data_offset.clear();
    for _ in 0..(planes - AV_NUM_DATA_POINTERS as i32) {
        frame.extended_buf.push(AVBuffer::new(size));
        frame.extended_data_offset.push(padded);
    }
    frame.sync_legacy_channel_fields();
    0
}

/// `av_frame_get_buffer()`: allocate a buffer for the frame's format and
/// dimensions.
pub fn av_frame_get_buffer(frame: &mut AVFrame, align: i32) -> i32 {
    if frame.format < 0 {
        return EINVAL;
    }
    if frame.width > 0 && frame.height > 0 {
        ff_frame_get_video_buffer(frame, align)
    } else if frame.nb_samples > 0 && frame.ch_layout.check() {
        get_audio_buffer(frame, align)
    } else {
        EINVAL
    }
}

/// `frame_copy_props()`: copy properties (and side data refs/copies).
fn frame_copy_props(dst: &mut AVFrame, src: &AVFrame, force_copy: bool) -> i32 {
    dst.pict_type = src.pict_type;
    dst.sample_aspect_ratio = src.sample_aspect_ratio;
    dst.crop_top = src.crop_top;
    dst.crop_bottom = src.crop_bottom;
    dst.crop_left = src.crop_left;
    dst.crop_right = src.crop_right;
    dst.pts = src.pts;
    dst.duration = src.duration;
    dst.repeat_pict = src.repeat_pict;
    dst.sample_rate = src.sample_rate;
    dst.opaque = src.opaque.clone();
    dst.pkt_dts = src.pkt_dts;
    dst.time_base = src.time_base;
    dst.quality = src.quality;
    dst.best_effort_timestamp = src.best_effort_timestamp;
    dst.flags = src.flags;
    dst.decode_error_flags = src.decode_error_flags;
    dst.color_primaries = src.color_primaries;
    dst.color_trc = src.color_trc;
    dst.colorspace = src.colorspace;
    dst.color_range = src.color_range;
    dst.chroma_location = src.chroma_location;
    dst.alpha_mode = src.alpha_mode;
    dst.pkt_duration = src.pkt_duration;
    dst.pkt_pos = src.pkt_pos;

    let _ = crate::opt::av_dict_copy(&mut dst.metadata, src.metadata.as_ref(), 0);

    for sd_src in &src.side_data {
        if sd_src.type_ == frame_side_data::PANSCAN
            && (src.width != dst.width || src.height != dst.height)
        {
            continue;
        }
        let buf = if force_copy {
            AVBuffer::from_bytes(sd_src.data())
        } else {
            sd_src.buf.clone()
        };
        let type_ = sd_src.type_;
        let ret = av_frame_new_side_data_from_buf(dst, type_, buf);
        match ret {
            None => {
                dst.side_data.clear();
                return ENOMEM;
            }
            Some(sd_dst) => {
                let _ = crate::opt::av_dict_copy(&mut sd_dst.metadata, sd_src.metadata.as_ref(), 0);
            }
        }
    }

    dst.private_ref = src.private_ref.clone();
    dst.opaque_ref = src.opaque_ref.clone();
    0
}

/// `av_frame_ref()`: make `dst` a reference to `src`.
pub fn av_frame_ref(dst: &mut AVFrame, src: &AVFrame) -> i32 {
    debug_assert!(dst.width == 0 && dst.height == 0);
    debug_assert!(dst.ch_layout.nb_channels == 0 && dst.ch_layout.order == AV_CHANNEL_ORDER_UNSPEC);

    dst.format = src.format;
    dst.width = src.width;
    dst.height = src.height;
    dst.nb_samples = src.nb_samples;

    let mut ret = frame_copy_props(dst, src, false);
    if ret < 0 {
        av_frame_unref(dst);
        return ret;
    }
    dst.ch_layout = src.ch_layout.clone();
    dst.sync_legacy_channel_fields();

    if src.buf[0].is_none() {
        ret = av_frame_get_buffer(dst, 0);
        if ret < 0 {
            av_frame_unref(dst);
            return ret;
        }
        ret = av_frame_copy(dst, src);
        if ret < 0 {
            av_frame_unref(dst);
            return ret;
        }
        return 0;
    }

    for i in 0..AV_NUM_DATA_POINTERS {
        dst.buf[i] = src.buf[i].clone();
    }
    dst.extended_buf = src.extended_buf.clone();
    dst.extended_data_offset = src.extended_data_offset.clone();
    dst.hw_frames_ctx = src.hw_frames_ctx.clone();
    dst.data_offset = src.data_offset;
    dst.linesize = src.linesize;
    0
}

/// `av_frame_replace()`: replace `dst`'s contents with `src`.
pub fn av_frame_replace(dst: &mut AVFrame, src: &AVFrame) -> i32 {
    if std::ptr::eq(dst, src) {
        return EINVAL;
    }
    let mut ret;
    if src.buf[0].is_none() {
        av_frame_unref(dst);
        if (0..4).any(|i| src.plane_exists(i)) {
            return av_frame_ref(dst, src);
        }
        ret = frame_copy_props(dst, src, false);
        if ret < 0 {
            av_frame_unref(dst);
            return ret;
        }
    }
    dst.format = src.format;
    dst.width = src.width;
    dst.height = src.height;
    dst.nb_samples = src.nb_samples;
    dst.ch_layout = src.ch_layout.clone();
    dst.sync_legacy_channel_fields();

    dst.side_data.clear();
    dst.metadata = None;
    ret = frame_copy_props(dst, src, false);
    if ret < 0 {
        av_frame_unref(dst);
        return ret;
    }

    for i in 0..AV_NUM_DATA_POINTERS {
        dst.buf[i] = src.buf[i].clone();
    }
    dst.extended_buf = src.extended_buf.clone();
    dst.extended_data_offset = src.extended_data_offset.clone();
    dst.hw_frames_ctx = src.hw_frames_ctx.clone();
    dst.data_offset = src.data_offset;
    dst.linesize = src.linesize;
    0
}

/// `av_frame_clone()`.
#[must_use]
pub fn av_frame_clone(src: &AVFrame) -> Option<AVFrame> {
    let mut ret = av_frame_alloc();
    if av_frame_ref(&mut ret, src) < 0 {
        None
    } else {
        Some(ret)
    }
}

/// `av_frame_move_ref()`: move everything from `src` to `dst` and reset
/// `src`.
pub fn av_frame_move_ref(dst: &mut AVFrame, src: &mut AVFrame) {
    debug_assert!(dst.width == 0 && dst.height == 0);
    debug_assert!(dst.ch_layout.nb_channels == 0 && dst.ch_layout.order == AV_CHANNEL_ORDER_UNSPEC);
    // The C code is `*dst = *src; get_frame_defaults(src);` (a shallow move;
    // the Rust clone bumps the Arc refcounts which the reset then drops).
    *dst = src.clone();
    get_frame_defaults(src);
}

/// `av_frame_is_writable()`.
#[must_use]
pub fn av_frame_is_writable(frame: &AVFrame) -> i32 {
    i32::from(frame.is_writable())
}

/// `av_frame_make_writable()`: ensure the frame data is solely owned.
pub fn av_frame_make_writable(frame: &mut AVFrame) -> i32 {
    if frame.is_writable() {
        return 0;
    }
    let mut tmp = AVFrame::new();
    tmp.format = frame.format;
    tmp.width = frame.width;
    tmp.height = frame.height;
    tmp.nb_samples = frame.nb_samples;
    tmp.ch_layout = frame.ch_layout.clone();
    let ret = if frame.hw_frames_ctx.is_some() {
        // av_hwframe_get_buffer() is not modeled.
        ENOSYS
    } else {
        av_frame_get_buffer(&mut tmp, 0)
    };
    if ret < 0 {
        return ret;
    }
    let ret = av_frame_copy(&mut tmp, frame);
    if ret < 0 {
        av_frame_unref(&mut tmp);
        return ret;
    }
    let ret = av_frame_copy_props(&mut tmp, frame);
    if ret < 0 {
        av_frame_unref(&mut tmp);
        return ret;
    }
    av_frame_unref(frame);
    *frame = tmp;
    0
}

/// `av_frame_copy_props()`.
pub fn av_frame_copy_props(dst: &mut AVFrame, src: &AVFrame) -> i32 {
    frame_copy_props(dst, src, true)
}

/// `av_frame_get_plane_buffer()`: the buffer backing plane `plane`.
#[must_use]
pub fn av_frame_get_plane_buffer(frame: &AVFrame, plane: i32) -> Option<AVBuffer> {
    let planes = if frame.nb_samples != 0 {
        let channels = frame.ch_layout.nb_channels;
        if channels == 0 {
            return None;
        }
        if av_sample_fmt_is_planar(frame.format) {
            channels
        } else {
            1
        }
    } else {
        4
    };
    if plane < 0 || plane >= planes {
        return None;
    }
    let p = plane as usize;
    if !frame.plane_exists(p) {
        return None;
    }
    if p >= AV_NUM_DATA_POINTERS {
        return frame.extended_buf.get(p - AV_NUM_DATA_POINTERS).cloned();
    }
    if frame.buf[p].is_some() {
        frame.buf[p].clone()
    } else {
        // Single-allocation video planes are views into buf[0].
        frame.buf[0].clone()
    }
}

/// `av_frame_new_side_data_from_buf()`.
pub fn av_frame_new_side_data_from_buf(
    frame: &mut AVFrame,
    type_: i32,
    buf: AVBuffer,
) -> Option<&mut AVFrameSideData> {
    if frame.side_data.len() >= (i32::MAX as usize).min(usize::MAX) {
        return None;
    }
    frame.side_data.push(AVFrameSideData {
        type_,
        buf,
        metadata: None,
    });
    frame.side_data.last_mut()
}

/// `av_frame_new_side_data()`.
pub fn av_frame_new_side_data(
    frame: &mut AVFrame,
    type_: i32,
    size: usize,
) -> Option<&mut AVFrameSideData> {
    let buf = AVBuffer::new(size);
    av_frame_new_side_data_from_buf(frame, type_, buf)
}

/// `av_frame_get_side_data()`: first entry of the given type.
#[must_use]
pub fn av_frame_get_side_data(frame: &AVFrame, type_: i32) -> Option<&AVFrameSideData> {
    frame.side_data.iter().find(|sd| sd.type_ == type_)
}

/// `av_frame_remove_side_data()`: remove every entry of the given type
/// (C swaps with the last entry).
pub fn av_frame_remove_side_data(frame: &mut AVFrame, type_: i32) {
    let mut i = frame.side_data.len();
    while i > 0 {
        i -= 1;
        if frame.side_data[i].type_ == type_ {
            frame.side_data.swap_remove(i);
        }
    }
}

/// `av_samples_copy()`: copy samples between two frames.
fn av_samples_copy(
    dst: &mut AVFrame,
    src: &AVFrame,
    dst_offset: i32,
    src_offset: i32,
    nb_samples: i32,
    nb_channels: i32,
    sample_fmt: i32,
) {
    let planar = av_sample_fmt_is_planar(sample_fmt);
    let planes = if planar { nb_channels } else { 1 };
    let block_align =
        av_get_bytes_per_sample(sample_fmt) * if planar { 1 } else { nb_channels };
    let data_size = nb_samples * block_align;
    debug_assert!(dst_offset >= 0 && src_offset >= 0 && nb_samples >= 0);
    for i in 0..planes.max(0) as usize {
        let d_off = dst_offset as usize * block_align as usize;
        let s_off = src_offset as usize * block_align as usize;
        let n = data_size.max(0) as usize;
        let src_plane = src.plane(i);
        let dst_plane = dst.plane_mut(i);
        if d_off + n <= dst_plane.len() && s_off + n <= src_plane.len() {
            dst_plane[d_off..d_off + n].copy_from_slice(&src_plane[s_off..s_off + n]);
        }
    }
}

/// `av_image_copy()` plane-by-plane copy.
fn av_image_copy(
    dst: &mut AVFrame,
    src: &AVFrame,
    pix_fmt: i32,
    width: i32,
    height: i32,
) {
    let Some(desc) = av_pix_fmt_desc_get(pix_fmt) else {
        return;
    };
    if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_HWACCEL != 0 {
        return;
    }
    if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_PALETTE != 0 {
        let bw = width.max(0) as usize;
        copy_plane(dst, 0, src, 0, bw, height);
        // palette plane: 4*256 bytes shared between frames
        let src_pal = src.plane(1);
        let dst_pal = dst.plane_mut(1);
        let n = 4 * 256;
        if src_pal.len() >= n && dst_pal.len() >= n {
            dst_pal[..n].copy_from_slice(&src_pal[..n]);
        }
        return;
    }
    let mut planes_nb = 0i32;
    for c in 0..desc.nb_components.max(0) as usize {
        planes_nb = planes_nb.max(desc.comp[c].plane + 1);
    }
    for i in 0..planes_nb as usize {
        let mut h = height;
        let bwidth = match av_image_get_linesize(pix_fmt, width, i) {
            Ok(b) => b,
            Err(_) => return,
        };
        if i == 1 || i == 2 {
            h = ceil_rshift(height, desc.log2_chroma_h);
        }
        copy_plane(dst, i, src, i, bwidth.max(0) as usize, h);
    }
}

/// One plane of `av_image_copy_plane()`.
fn copy_plane(
    dst: &mut AVFrame,
    plane: usize,
    src: &AVFrame,
    src_plane: usize,
    bytewidth: usize,
    height: i32,
) {
    let dst_ls = dst.linesize[plane] as isize;
    let src_ls = src.linesize[src_plane] as isize;
    let dst_len = dst.plane(plane).len();
    let src_len = src.plane(src_plane).len();
    // Collect the rows that are representable in our offset model, then copy.
    // Out-of-range rows (C data pointers moving backwards from the plane end)
    // are skipped instead of invoking C UB.
    let mut rows: Vec<(usize, usize)> = Vec::new();
    for y in 0..height.max(0) as isize {
        let d = y * dst_ls;
        let s = y * src_ls;
        if d < 0 || s < 0 {
            continue;
        }
        let (d, s) = (d as usize, s as usize);
        if d + bytewidth <= dst_len && s + bytewidth <= src_len {
            rows.push((d, s));
        }
    }
    for (d, s) in rows {
        let src_row = &src.plane(src_plane)[s..s + bytewidth];
        dst.plane_mut(plane)[d..d + bytewidth].copy_from_slice(src_row);
    }
}

/// `frame_copy_video()`.
fn frame_copy_video(dst: &mut AVFrame, src: &AVFrame) -> i32 {
    if dst.width < src.width || dst.height < src.height {
        return EINVAL;
    }
    if src.hw_frames_ctx.is_some() || dst.hw_frames_ctx.is_some() {
        // av_hwframe_transfer_data() is not modeled.
        return ENOSYS;
    }
    let planes = match crate::imgutils::av_pix_fmt_count_planes(dst.format) {
        Ok(p) => p,
        Err(e) => return e.0,
    };
    for i in 0..planes.max(0) as usize {
        if !dst.plane_exists(i) || !src.plane_exists(i) {
            return EINVAL;
        }
    }
    av_image_copy(dst, src, dst.format, src.width, src.height);
    0
}

/// `frame_copy_audio()`.
fn frame_copy_audio(dst: &mut AVFrame, src: &AVFrame) -> i32 {
    let planar = av_sample_fmt_is_planar(dst.format);
    let channels = dst.ch_layout.nb_channels;
    let planes = if planar { channels } else { 1 };
    if dst.nb_samples != src.nb_samples || dst.ch_layout.compare(&src.ch_layout) != 0 {
        return EINVAL;
    }
    for i in 0..planes.max(0) as usize {
        if !dst.plane_exists(i) || !src.plane_exists(i) {
            return EINVAL;
        }
    }
    let nb_samples = dst.nb_samples;
    av_samples_copy(dst, src, 0, 0, nb_samples, channels, dst.format);
    0
}

/// `av_frame_copy()`: copy raw frame data.
pub fn av_frame_copy(dst: &mut AVFrame, src: &AVFrame) -> i32 {
    if dst.format != src.format || dst.format < 0 {
        return EINVAL;
    }
    if dst.width > 0 && dst.height > 0 {
        frame_copy_video(dst, src)
    } else if dst.nb_samples > 0 && dst.ch_layout.check() {
        frame_copy_audio(dst, src)
    } else {
        EINVAL
    }
}

/// `calc_cropping_offsets()`.
fn calc_cropping_offsets(frame: &AVFrame, desc: &crate::pixdesc_data::PixDesc) -> Result<[isize; 4], i32> {
    let mut offsets = [0isize; 4];
    for i in 0..4 {
        if !frame.plane_exists(i) {
            break;
        }
        if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_PALETTE as u64 != 0 && i == 1 {
            offsets[i] = 0;
            break;
        }
        let shift_x = if i == 1 || i == 2 { desc.log2_chroma_w } else { 0 };
        let shift_y = if i == 1 || i == 2 { desc.log2_chroma_h } else { 0 };
        let comp = desc.comp[..desc.nb_components.max(0) as usize]
            .iter()
            .find(|c| c.plane == i as i32);
        let Some(comp) = comp else {
            return Err(AVERROR_BUG);
        };
        offsets[i] = (frame.crop_top >> shift_y) as isize * frame.linesize[i] as isize
            + (frame.crop_left >> shift_x) as isize * comp.step as isize;
    }
    Ok(offsets)
}

/// `av_frame_apply_cropping()`: apply the crop rectangle to the data
/// pointers.
pub fn av_frame_apply_cropping(frame: &mut AVFrame, flags: i32) -> i32 {
    if !(frame.width > 0 && frame.height > 0) {
        return EINVAL;
    }
    if frame.crop_left >= i32::MAX as usize - frame.crop_right
        || frame.crop_top >= i32::MAX as usize - frame.crop_bottom
        || frame.crop_left + frame.crop_right >= frame.width as usize
        || frame.crop_top + frame.crop_bottom >= frame.height as usize
    {
        return ERANGE;
    }
    let Some(desc) = av_pix_fmt_desc_get(frame.format) else {
        return AVERROR_BUG;
    };
    if desc.flags
        & (crate::pixfmt::AV_PIX_FMT_FLAG_BITSTREAM | crate::pixfmt::AV_PIX_FMT_FLAG_HWACCEL)
        != 0
    {
        frame.width -= frame.crop_right as i32;
        frame.height -= frame.crop_bottom as i32;
        frame.crop_right = 0;
        frame.crop_bottom = 0;
        return 0;
    }
    let mut offsets = match calc_cropping_offsets(frame, desc) {
        Ok(o) => o,
        Err(e) => return e,
    };
    if flags & frame_crop::UNALIGNED == 0 {
        let log2_crop_align = if frame.crop_left != 0 {
            frame.crop_left.trailing_zeros() as i32
        } else {
            i32::MAX
        };
        let mut min_log2_align = i32::MAX;
        for i in 0..4 {
            if !frame.plane_exists(i) {
                break;
            }
            let log2_align = if offsets[i] != 0 {
                (offsets[i] as u64).trailing_zeros() as i32
            } else {
                i32::MAX
            };
            min_log2_align = min_log2_align.min(log2_align);
        }
        if min_log2_align < 5 && log2_crop_align != i32::MAX {
            let shift = (5 + log2_crop_align - min_log2_align).clamp(0, 31) as u32;
            let mask = (1usize << shift) - 1;
            frame.crop_left &= !mask;
            offsets = match calc_cropping_offsets(frame, desc) {
                Ok(o) => o,
                Err(e) => return e,
            };
        }
    }
    for i in 0..4 {
        if !frame.plane_exists(i) {
            break;
        }
        if offsets[i] >= 0 {
            frame.data_offset[i] = frame.data_offset[i].saturating_add(offsets[i] as usize);
        } else {
            frame.data_offset[i] = frame.data_offset[i].saturating_sub((-offsets[i]) as usize);
        }
    }
    frame.width -= (frame.crop_left + frame.crop_right) as i32;
    frame.height -= (frame.crop_top + frame.crop_bottom) as i32;
    frame.crop_left = 0;
    frame.crop_right = 0;
    frame.crop_top = 0;
    frame.crop_bottom = 0;
    0
}

/// Compute one plane's stride the way `av_image_get_linesize` does for
/// packed/single-plane formats: `align_up(width_bytes_per_row)`.
///
/// `align` is a power of two (upstream passes 1/16/32/...). Returns None on
/// overflow or invalid geometry, where C returns a negative AVERROR.
pub fn plane_stride(width_bytes: i64, align: i64) -> Option<i32> {
    if width_bytes < 0 || align <= 0 || align & (align - 1) != 0 {
        return None;
    }
    let s = width_bytes
        .checked_add(align - 1)?
        .checked_div(align)?
        .checked_mul(align)?;
    i32::try_from(s).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixfmt::{AV_PIX_FMT_YUV420P, AV_PIX_FMT_NV12};

    #[test]
    fn buffer_refcount_and_cow() {
        let mut a = AVBuffer::from_bytes(b"hello");
        let b = a.clone();
        assert_eq!(a.ref_count(), 2);
        // mutation detaches (copy-on-write): b keeps the old contents
        a.make_mut()[0] = b'X';
        assert_eq!(a.as_slice(), b"Xello");
        assert_eq!(b.as_slice(), b"hello");
    }

    #[test]
    fn packet_basics() {
        let mut p = AVPacket::new(b"\x00\x01\x02\x03");
        assert_eq!(p.size(), 4);
        assert_eq!(p.data(), b"\x00\x01\x02\x03");
        p.flags = pkt_flag::KEY;
        assert!(p.is_key());
        assert_eq!(p.pts, AV_NOPTS_VALUE);
        let shared = p.clone(); // refcount clone, no copy
        assert_eq!(p.buf.as_ref().unwrap().ref_count(), 2);
        let m = p.make_writable();
        m[0] = 0xFF;
        assert_eq!(p.data()[0], 0xFF);
        assert_eq!(shared.data()[0], 0x00);
    }

    #[test]
    fn frame_plane_cow() {
        let mut f = AVFrame::new();
        f.width = 4;
        f.height = 2;
        f.format = 0; // AV_PIX_FMT_YUV420P
        f.buf[0] = Some(AVBuffer::from_bytes(&[1u8; 8]));
        f.linesize[0] = 4;
        let g = f.clone_ref();
        assert!(!f.is_writable());
        f.plane_mut(0)[0] = 9;
        assert_eq!(f.plane(0)[0], 9);
        assert_eq!(g.plane(0)[0], 1);
        assert!(f.is_writable());
    }

    #[test]
    fn stride_math() {
        assert_eq!(plane_stride(63, 32), Some(64));
        assert_eq!(plane_stride(64, 32), Some(64));
        assert_eq!(plane_stride(65, 1), Some(65));
        assert_eq!(plane_stride(-1, 32), None);
        assert_eq!(plane_stride(10, 3), None); // non-power-of-two align
    }

    #[test]
    fn channel_layout_names_and_masks() {
        let stereo = AVChannelLayout::from_string("stereo").unwrap();
        assert_eq!(stereo.order, AV_CHANNEL_ORDER_NATIVE);
        assert_eq!(stereo.mask, 0x3);
        assert_eq!(stereo.nb_channels, 2);
        assert_eq!(stereo.describe(), "stereo");
        assert!(stereo.check());

        let mask = AVChannelLayout::from_string("0x3").unwrap();
        assert_eq!(mask.describe(), "stereo");
        assert_eq!(mask.compare(&stereo), 0);

        let n = AVChannelLayout::from_string("2 channels").unwrap();
        assert_eq!(n.order, AV_CHANNEL_ORDER_UNSPEC);
        assert_eq!(n.nb_channels, 2);
        assert_eq!(n.describe(), "2 channels");

        let custom = AVChannelLayout::from_string("FL+FR").unwrap();
        assert_eq!(custom.order, AV_CHANNEL_ORDER_NATIVE);
        assert_eq!(custom.mask, 0x3);

        let three = AVChannelLayout::from_string("3c").unwrap();
        assert_eq!(three.nb_channels, 3);
        assert_eq!(three.order, AV_CHANNEL_ORDER_NATIVE);
        assert_eq!(three.describe(), "2.1");

        assert_eq!(AVChannelLayout::from_string("bogus"), Err(EINVAL));
        assert_eq!(AVChannelLayout::from_string("0"), Err(EINVAL));
    }

    #[test]
    fn video_buffer_alignment_and_padding() {
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_YUV420P;
        f.width = 64;
        f.height = 48;
        assert_eq!(av_frame_get_buffer(&mut f, 32), 0);
        // yuv420p 64x48: Y 64*48, U/V 32*24
        assert_eq!(f.linesize[0], 64);
        assert_eq!(f.linesize[1], 32);
        assert_eq!(f.linesize[2], 32);
        // one allocation, planes are views into it
        assert!(f.buf[0].as_ref().unwrap().len() > 64 * 48);
        assert!(f.plane_exists(1));
        assert!(f.plane_exists(2));
        assert!(!f.plane_exists(3));
        // 64-aligned base: align 32/64 -> no padding, align 128 -> 64 bytes
        assert_eq!(align_offset(0, 32), 0);
        assert_eq!(align_offset(0, 64), 0);
        assert_eq!(align_offset(0, 128), 64);
        assert_eq!(align_offset(64, 128), 64);
        // planes do not overlap
        let y_len = f.plane(0).len();
        let u_len = f.plane(1).len();
        assert!(y_len >= 64 * 48);
        assert!(u_len >= 32 * 24);
    }

    #[test]
    fn video_buffer_nv12() {
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_NV12;
        f.width = 32;
        f.height = 16;
        assert_eq!(av_frame_get_buffer(&mut f, 0), 0);
        // align defaults to 64: linesize 32 is padded up to 64
        assert_eq!(f.linesize[0], 64);
        assert_eq!(f.linesize[1], 64);
        assert!(f.plane_exists(1));
    }

    #[test]
    fn audio_buffer_planes() {
        use crate::samplefmt::{AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16};
        let mut f = AVFrame::new();
        f.format = AV_SAMPLE_FMT_S16;
        f.nb_samples = 100;
        f.ch_layout = AVChannelLayout::from_string("stereo").unwrap();
        assert_eq!(av_frame_get_buffer(&mut f, 0), 0);
        // align 0 rounds nb_samples up to 32: 128 samples * 2 bytes * 2 channels
        assert_eq!(f.linesize[0], 512);
        assert_eq!(f.buf[0].as_ref().unwrap().len(), 512 + FRAME_ALIGN as usize);
        assert!(f.buf[1].is_none()); // packed: one plane

        let mut g = AVFrame::new();
        g.format = AV_SAMPLE_FMT_FLTP;
        g.nb_samples = 10;
        g.ch_layout = AVChannelLayout::from_string("stereo").unwrap();
        assert_eq!(av_frame_get_buffer(&mut g, 0), 0);
        assert_eq!(g.linesize[0], 128); // 4 bytes * 32 (rounded up samples)
        assert!(g.buf[0].is_some());
        assert!(g.buf[1].is_some());
    }

    #[test]
    fn frame_ref_shares_buffers() {
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_YUV420P;
        f.width = 16;
        f.height = 16;
        f.pts = 42;
        f.ch_layout = AVChannelLayout::from_string("mono").unwrap();
        assert_eq!(av_frame_get_buffer(&mut f, 0), 0);
        let mut g = AVFrame::new();
        assert_eq!(av_frame_ref(&mut g, &f), 0);
        assert_eq!(g.pts, 42);
        assert_eq!(g.width, 16);
        assert_eq!(f.buf[0].as_ref().unwrap().ref_count(), 2);
        assert_eq!(av_frame_is_writable(&g), 0);
        assert_eq!(av_frame_make_writable(&mut g), 0);
        assert_eq!(av_frame_is_writable(&g), 1);
        // data was copied: writing g does not touch f
        g.plane_mut(0)[0] = 7;
        assert_eq!(f.plane(0)[0], 0);
        assert_eq!(g.plane(0)[0], 7);
    }

    #[test]
    fn frame_clone_unref_move() {
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_YUV420P;
        f.width = 8;
        f.height = 8;
        f.pts = 5;
        assert_eq!(av_frame_get_buffer(&mut f, 0), 0);
        let mut c = av_frame_clone(&f).expect("clone");
        assert_eq!(c.pts, 5);
        assert_eq!(f.buf[0].as_ref().unwrap().ref_count(), 2);
        av_frame_unref(&mut c);
        assert_eq!(c.format, -1);
        assert_eq!(c.pts, AV_NOPTS_VALUE);
        assert_eq!(f.buf[0].as_ref().unwrap().ref_count(), 1);

        let mut m = AVFrame::new();
        av_frame_move_ref(&mut m, &mut f);
        assert_eq!(m.pts, 5);
        assert_eq!(f.format, -1);
        assert!(f.buf[0].is_none());

        let mut opt = Some(m);
        av_frame_free(&mut opt);
        assert!(opt.is_none());
    }

    #[test]
    fn frame_copy_props_and_side_data() {
        let mut src = AVFrame::new();
        src.pts = 100;
        src.sample_aspect_ratio = AVRational::new(4, 3);
        src.color_primaries = 1;
        let sd = av_frame_new_side_data(&mut src, frame_side_data::PANSCAN, 8).unwrap();
        sd.buf.make_mut()[..4].copy_from_slice(&[1, 2, 3, 4]);
        let mut dst = AVFrame::new();
        dst.width = src.width;
        dst.height = src.height;
        assert_eq!(av_frame_copy_props(&mut dst, &src), 0);
        assert_eq!(dst.pts, 100);
        assert_eq!(dst.sample_aspect_ratio, AVRational::new(4, 3));
        assert_eq!(dst.color_primaries, 1);
        let copied = av_frame_get_side_data(&dst, frame_side_data::PANSCAN).unwrap();
        assert_eq!(&copied.data()[..4], &[1, 2, 3, 4]);
        // force_copy: independent buffer
        assert_eq!(src.side_data[0].buf.ref_count(), 1);
        av_frame_remove_side_data(&mut dst, frame_side_data::PANSCAN);
        assert!(av_frame_get_side_data(&dst, frame_side_data::PANSCAN).is_none());
    }

    #[test]
    fn frame_copy_video_data() {
        // gray 64x8: linesize == width, so whole-plane comparison is valid.
        let fmt = crate::pixfmt::AV_PIX_FMT_GRAY8;
        let mut a = AVFrame::new();
        a.format = fmt;
        a.width = 64;
        a.height = 8;
        assert_eq!(av_frame_get_buffer(&mut a, 32), 0);
        for (i, byte) in a.plane_mut(0).iter_mut().enumerate() {
            *byte = (i % 251) as u8;
        }
        let mut b = AVFrame::new();
        b.format = fmt;
        b.width = 64;
        b.height = 8;
        assert_eq!(av_frame_get_buffer(&mut b, 32), 0);
        assert_eq!(av_frame_copy(&mut b, &a), 0);
        assert_eq!(&a.plane(0)[..64 * 8], &b.plane(0)[..64 * 8]);
        assert_eq!(a.linesize[0], b.linesize[0]);
    }

    #[test]
    fn cropping_basics() {
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_YUV420P;
        f.width = 32;
        f.height = 32;
        assert_eq!(av_frame_get_buffer(&mut f, 32), 0);
        f.crop_top = 4;
        f.crop_left = 4;
        f.crop_right = 4;
        f.crop_bottom = 4;
        assert_eq!(av_frame_apply_cropping(&mut f, frame_crop::UNALIGNED), 0);
        assert_eq!(f.width, 24);
        assert_eq!(f.height, 24);
        // Y plane offset moved by 4*linesize + 4 (linesize 32 with align 32)
        assert_eq!(f.linesize[0], 32);
        assert_eq!(f.data_offset[0], 4 * 32 + 4);

        // No pixel format -> AVERROR_BUG (like the C desc lookup failure).
        let mut g = AVFrame::new();
        g.width = 10;
        g.height = 10;
        g.crop_left = 5;
        assert_eq!(av_frame_apply_cropping(&mut g, 0), AVERROR_BUG);
        // Crop rectangle out of range -> ERANGE.
        let mut h = AVFrame::new();
        h.width = 10;
        h.height = 10;
        h.crop_left = 10;
        assert_eq!(av_frame_apply_cropping(&mut h, 0), ERANGE);
    }

    #[test]
    fn cropping_alignment_adjustment() {
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_YUV420P;
        f.width = 64;
        f.height = 64;
        assert_eq!(av_frame_get_buffer(&mut f, 32), 0);
        assert_eq!(f.linesize[0], 64);
        f.crop_left = 3;
        f.crop_right = 2;
        // aligned mode rounds crop_left down to a multiple that keeps the
        // plane offsets 32-byte aligned.
        assert_eq!(av_frame_apply_cropping(&mut f, 0), 0);
        assert_eq!(f.crop_left, 0);
        assert_eq!(f.width, 62);
        assert_eq!(f.data_offset[0], 0);

        let mut g = AVFrame::new();
        g.format = AV_PIX_FMT_YUV420P;
        g.width = 64;
        g.height = 64;
        assert_eq!(av_frame_get_buffer(&mut g, 32), 0);
        g.crop_left = 3;
        g.crop_right = 2;
        assert_eq!(av_frame_apply_cropping(&mut g, frame_crop::UNALIGNED), 0);
        assert_eq!(g.crop_left, 0);
        assert_eq!(g.width, 59);
        assert_eq!(g.data_offset[0], 3);
        assert_eq!(g.data_offset[1] - 4096 - 64, 1); // (3 >> log2_chroma_w) * step 1
    }

    #[test]
    fn audio_extended_planes() {
        use crate::samplefmt::AV_SAMPLE_FMT_FLTP;
        let mut f = AVFrame::new();
        f.format = AV_SAMPLE_FMT_FLTP;
        f.nb_samples = 10;
        f.ch_layout = AVChannelLayout::from_string("10 channels").unwrap();
        assert_eq!(av_frame_get_buffer(&mut f, 0), 0);
        assert_eq!(f.buf.iter().flatten().count(), 8);
        assert_eq!(f.extended_buf.len(), 2);
        assert!(f.plane_exists(9));
        assert!(!f.plane_exists(10));
        // linesize: 10 samples rounded to 32 * 4 bytes
        assert_eq!(f.linesize[0], 128);
        assert_eq!(f.plane(9).len(), 128 + FRAME_ALIGN as usize);
        // ref shares the extended buffers
        let mut g = AVFrame::new();
        assert_eq!(av_frame_ref(&mut g, &f), 0);
        assert_eq!(g.extended_buf.len(), 2);
        assert_eq!(f.extended_buf[0].ref_count(), 2);
        assert_eq!(g.extended_data_offset, f.extended_data_offset);
        // plane buffer lookup
        assert!(av_frame_get_plane_buffer(&f, 9).is_some());
        assert!(av_frame_get_plane_buffer(&f, 10).is_none());
        // f + g + the returned clone\n        assert_eq!(av_frame_get_plane_buffer(&f, 9).unwrap().ref_count(), 3);
    }

    #[test]
    fn frame_replace() {
        let mut a = AVFrame::new();
        a.format = AV_PIX_FMT_YUV420P;
        a.width = 16;
        a.height = 16;
        a.pts = 7;
        assert_eq!(av_frame_get_buffer(&mut a, 0), 0);
        let mut b = AVFrame::new();
        b.format = AV_PIX_FMT_YUV420P;
        b.width = 32;
        b.height = 32;
        b.pts = 99;
        assert_eq!(av_frame_get_buffer(&mut b, 0), 0);
        assert_eq!(av_frame_replace(&mut b, &a), 0);
        assert_eq!(b.pts, 7);
        assert_eq!(b.width, 16);
        assert_eq!(b.buf[0].as_ref().unwrap().ref_count(), 2);
        // self replace is rejected
        let mut c = AVFrame::new();
        let ptr_self = &mut c as *mut AVFrame;
        let result = {
            // can't call with the same &mut twice through the safe API; the
            // check is on pointer identity, so exercise it via a raw alias
            // is not possible without unsafe. Instead verify the distinct
            // case above and the empty-src props path below.
            av_frame_replace(&mut c, &AVFrame::new())
        };
        assert_eq!(result, 0);
        let _ = ptr_self;
    }

    #[test]
    fn side_data_sharing() {
        let mut src = AVFrame::new();
        src.format = AV_PIX_FMT_YUV420P;
        src.width = 8;
        src.height = 8;
        assert_eq!(av_frame_get_buffer(&mut src, 0), 0);
        let sd = av_frame_new_side_data(&mut src, frame_side_data::STEREO3D, 8).unwrap();
        sd.buf.make_mut()[0] = 0xAA;
        // av_frame_ref shares side data buffers (force_copy = 0)
        let mut dst = AVFrame::new();
        assert_eq!(av_frame_ref(&mut dst, &src), 0);
        assert_eq!(src.side_data[0].buf.ref_count(), 2);
        // av_frame_copy_props duplicates them (force_copy = 1)
        let mut dst2 = AVFrame::new();
        assert_eq!(av_frame_copy_props(&mut dst2, &src), 0);
        assert_eq!(src.side_data[0].buf.ref_count(), 2); // dst shares, dst2 owns a copy
        assert_eq!(dst2.side_data[0].data()[0], 0xAA);
        dst2.side_data[0].buf.make_mut()[0] = 0xBB;
        assert_eq!(src.side_data[0].data()[0], 0xAA);
    }

    #[test]
    fn audio_copy_and_writable() {
        use crate::samplefmt::AV_SAMPLE_FMT_S16;
        let mut a = AVFrame::new();
        a.format = AV_SAMPLE_FMT_S16;
        a.nb_samples = 8;
        a.ch_layout = AVChannelLayout::from_string("stereo").unwrap();
        assert_eq!(av_frame_get_buffer(&mut a, 0), 0);
        for (i, b) in a.plane_mut(0).iter_mut().enumerate() {
            *b = i as u8;
        }
        let mut b = AVFrame::new();
        b.format = AV_SAMPLE_FMT_S16;
        b.nb_samples = 8;
        b.ch_layout = AVChannelLayout::from_string("stereo").unwrap();
        assert_eq!(av_frame_get_buffer(&mut b, 0), 0);
        assert_eq!(av_frame_copy(&mut b, &a), 0);
        assert_eq!(&a.plane(0)[..32], &b.plane(0)[..32]);
        // mismatched layout rejects
        b.ch_layout = AVChannelLayout::from_string("mono").unwrap();
        assert_eq!(av_frame_copy(&mut b, &a), EINVAL);
        // make_writable on a shared audio frame
        let mut c = a.clone_ref();
        assert_eq!(av_frame_is_writable(&c), 0);
        assert_eq!(av_frame_make_writable(&mut c), 0);
        assert_eq!(av_frame_is_writable(&c), 1);
    }

    #[test]
    fn get_buffer_errors() {
        let mut f = AVFrame::new();
        assert_eq!(av_frame_get_buffer(&mut f, 0), EINVAL); // format unset
        f.format = AV_PIX_FMT_YUV420P;
        assert_eq!(av_frame_get_buffer(&mut f, 0), EINVAL); // no dims
        f.width = i32::MAX / 2;
        f.height = i32::MAX / 2;
        assert_eq!(av_frame_get_buffer(&mut f, 0), EINVAL); // picture size invalid
        let mut a = AVFrame::new();
        a.format = crate::samplefmt::AV_SAMPLE_FMT_S16;
        a.nb_samples = 10;
        assert_eq!(av_frame_get_buffer(&mut a, 0), EINVAL); // no channel layout
    }

    #[test]
    fn channel_layout_describe_roundtrip() {
        for name in ["mono", "stereo", "5.1", "7.1", "5.1.4", "22.2", "quad"] {
            let l = AVChannelLayout::from_string(name).unwrap();
            assert_eq!(l.describe(), name);
            assert!(l.check());
        }
        let custom = AVChannelLayout::from_string("FL+UNK+USR20").unwrap();
        assert_eq!(custom.order, AV_CHANNEL_ORDER_CUSTOM);
        assert_eq!(custom.nb_channels, 3);
        assert_eq!(custom.describe(), "3 channels (FL+UNK+USR20)");
        let ambi = AVChannelLayout::from_string("ambisonic 1").unwrap();
        assert_eq!(ambi.nb_channels, 4);
        assert_eq!(ambi.describe(), "ambisonic 1");
        let unspec = AVChannelLayout::from_string("6 channels").unwrap();
        assert_eq!(unspec.describe(), "6 channels");
    }
}
