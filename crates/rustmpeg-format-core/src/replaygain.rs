//! `libavformat/replaygain.c` -- ReplayGain tag parsing (FFmpeg release/9.1).
//!
//! Ported literally:
//! - `parse_value()` (static helper; exposed here as [`parse_value`])
//! - `ff_replaygain_export_raw()`
//! - `ff_replaygain_export()`
//!
//! # Documented limits
//!
//! * `ff_replaygain_export_raw()` upstream allocates an
//!   `AV_PKT_DATA_REPLAYGAIN` side-data entry on
//!   `st->codecpar->coded_side_data`. The local `AVCodecParameters` has no
//!   `coded_side_data` field, so the payload is returned as
//!   `Option<AVReplayGain>`: `None` is the C early return (both gains
//!   `INT32_MIN`), `Some` is the attached side data. Allocation cannot fail
//!   in Rust, so the `AVERROR(ENOMEM)` path does not exist.
//! * `strtol()` is [`rustmpeg_util::opt::c_strtol`] with host `long` width,
//!   exactly like the C code: values that overflow a 32-bit `long` saturate on
//!   Windows (LLP64) and truncate through the `int db` assignment on LP64
//!   platforms.

use rustmpeg_util::opt::{AVDictionary, av_dict_get, c_strtol};

/// `AVReplayGain` (`libavutil/replaygain.h`): gains are in microbels
/// (100000 = 1 dB), peaks have 100000 = full scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AVReplayGain {
    /// Track replay gain in microbels; `INT32_MIN` when unknown.
    pub track_gain: i32,
    /// Peak track amplitude, 100000 = full scale; 0 when unknown.
    pub track_peak: u32,
    /// Album replay gain in microbels; `INT32_MIN` when unknown.
    pub album_gain: i32,
    /// Peak album amplitude, 100000 = full scale; 0 when unknown.
    pub album_peak: u32,
}

/// `parse_value()`: parse a ReplayGain value such as `"-7.23 dB"` into
/// microbels, returning `min` for a missing value or on overflow.
#[must_use]
pub fn parse_value(value: Option<&str>, min: i32) -> i32 {
    let Some(value) = value else {
        return min;
    };

    // value += strspn(value, " \t");
    let bytes = value.as_bytes();
    let mut start = 0usize;
    while start < bytes.len() && matches!(bytes[start], b' ' | b'\t') {
        start += 1;
    }
    // Only ASCII spaces/tabs are skipped, so `start` is a char boundary.
    let rest = &value[start..];

    let mut sign = 1i32;

    // if (*value == '-') sign = -1;
    if rest.as_bytes().first() == Some(&b'-') {
        sign = -1;
    }

    // db = strtol(value, &fraction, 0);
    let (db_long, end) = c_strtol(rest, 0);
    #[allow(clippy::unnecessary_cast)]
    let db = db_long as i32;

    // if (*fraction++ == '.') { ... }
    let fraction = rest.as_bytes().get(end..).unwrap_or(&[]);
    let mut scale = 10000i32;
    let mut mb = 0i32;
    if fraction.first() == Some(&b'.') {
        let mut i = 1usize;
        while fraction.get(i).is_some_and(u8::is_ascii_digit) && scale != 0 {
            mb += scale * i32::from(fraction[i] - b'0');
            scale /= 10;
            i += 1;
        }
    }

    if i64::from(db).abs() > i64::from((i32::MAX - mb) / 100_000) {
        return min;
    }

    db * 100_000 + sign * mb
}

/// `ff_replaygain_export_raw()`: build the ReplayGain payload, or `None`
/// when both gains are unknown (see the module docs for the side-data
/// adaptation).
#[must_use]
pub fn ff_replaygain_export_raw(tg: i32, tp: u32, ag: i32, ap: u32) -> Option<AVReplayGain> {
    if tg == i32::MIN && ag == i32::MIN {
        return None;
    }

    Some(AVReplayGain {
        track_gain: tg,
        track_peak: tp,
        album_gain: ag,
        album_peak: ap,
    })
}

/// C converts the parsed peak `int` to `uint32_t` implicitly.
#[allow(clippy::cast_sign_loss)]
fn convert_peak(v: Option<&str>) -> u32 {
    parse_value(v, 0) as u32
}

/// `ff_replaygain_export()`: read the four ReplayGain tags from `metadata`
/// and export them.
#[must_use]
pub fn ff_replaygain_export(metadata: Option<&AVDictionary>) -> Option<AVReplayGain> {
    let tg = av_dict_get(metadata, "REPLAYGAIN_TRACK_GAIN", None, 0);
    let tp = av_dict_get(metadata, "REPLAYGAIN_TRACK_PEAK", None, 0);
    let ag = av_dict_get(metadata, "REPLAYGAIN_ALBUM_GAIN", None, 0);
    let ap = av_dict_get(metadata, "REPLAYGAIN_ALBUM_PEAK", None, 0);

    ff_replaygain_export_raw(
        parse_value(tg.and_then(|e| e.value.as_deref()), i32::MIN),
        convert_peak(tp.and_then(|e| e.value.as_deref())),
        parse_value(ag.and_then(|e| e.value.as_deref()), i32::MIN),
        convert_peak(ap.and_then(|e| e.value.as_deref())),
    )
}
