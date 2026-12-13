//! `AVSampleFormat` values and helpers â€” port of `libavutil/samplefmt.h` +
//! `samplefmt.c` (upstream @ 6f15ff6). Enum order is ABI: NONE=-1, then
//! packed U8/S16/S32/FLT/DBL, planar U8P/S16P/S32P/FLTP/DBLP, S64, S64P, DSD.

pub const AV_SAMPLE_FMT_NONE: i32 = -1;
pub const AV_SAMPLE_FMT_U8: i32 = 0;
pub const AV_SAMPLE_FMT_S16: i32 = 1;
pub const AV_SAMPLE_FMT_S32: i32 = 2;
pub const AV_SAMPLE_FMT_FLT: i32 = 3;
pub const AV_SAMPLE_FMT_DBL: i32 = 4;
pub const AV_SAMPLE_FMT_U8P: i32 = 5;
pub const AV_SAMPLE_FMT_S16P: i32 = 6;
pub const AV_SAMPLE_FMT_S32P: i32 = 7;
pub const AV_SAMPLE_FMT_FLTP: i32 = 8;
pub const AV_SAMPLE_FMT_DBLP: i32 = 9;
pub const AV_SAMPLE_FMT_S64: i32 = 10;
pub const AV_SAMPLE_FMT_S64P: i32 = 11;
pub const AV_SAMPLE_FMT_DSD: i32 = 12;
pub const AV_SAMPLE_FMT_NB: i32 = 13;

struct Info {
    name: &'static str,
    bits: i32,
    planar: bool,
    altform: i32,
}

/// Index = fmt value (0..13). NONE(-1) has no entry.
const INFO: [Info; 13] = [
    Info { name: "u8", bits: 8, planar: false, altform: AV_SAMPLE_FMT_U8P },    // 0
    Info { name: "s16", bits: 16, planar: false, altform: AV_SAMPLE_FMT_S16P }, // 1
    Info { name: "s32", bits: 32, planar: false, altform: AV_SAMPLE_FMT_S32P }, // 2
    Info { name: "flt", bits: 32, planar: false, altform: AV_SAMPLE_FMT_FLTP }, // 3
    Info { name: "dbl", bits: 64, planar: false, altform: AV_SAMPLE_FMT_DBLP }, // 4
    Info { name: "u8p", bits: 8, planar: true, altform: AV_SAMPLE_FMT_U8 },     // 5
    Info { name: "s16p", bits: 16, planar: true, altform: AV_SAMPLE_FMT_S16 },  // 6
    Info { name: "s32p", bits: 32, planar: true, altform: AV_SAMPLE_FMT_S32 },  // 7
    Info { name: "fltp", bits: 32, planar: true, altform: AV_SAMPLE_FMT_FLT },  // 8
    Info { name: "dblp", bits: 64, planar: true, altform: AV_SAMPLE_FMT_DBL },  // 9
    Info { name: "s64", bits: 64, planar: false, altform: AV_SAMPLE_FMT_S64P }, // 10
    Info { name: "s64p", bits: 64, planar: true, altform: AV_SAMPLE_FMT_S64 },  // 11
    Info { name: "dsd", bits: 8, planar: false, altform: AV_SAMPLE_FMT_DSD },   // 12
];

fn info(fmt: i32) -> Option<&'static Info> {
    if fmt < 0 || fmt >= AV_SAMPLE_FMT_NB {
        None
    } else {
        Some(&INFO[fmt as usize])
    }
}

/// `av_get_sample_fmt_name` (NULL â†’ None).
pub fn av_get_sample_fmt_name(fmt: i32) -> Option<&'static str> {
    info(fmt).map(|i| i.name)
}

/// `av_get_sample_fmt` (NONE on unknown).
pub fn av_get_sample_fmt(name: &str) -> i32 {
    INFO.iter()
        .position(|i| i.name == name)
        .map(|i| i as i32)
        .unwrap_or(AV_SAMPLE_FMT_NONE)
}

/// `av_get_alt_sample_fmt(fmt, planar)`.
pub fn av_get_alt_sample_fmt(fmt: i32, planar: bool) -> i32 {
    match info(fmt) {
        None => AV_SAMPLE_FMT_NONE,
        Some(i) => {
            if i.planar == planar {
                fmt
            } else {
                i.altform
            }
        }
    }
}

/// `av_get_packed_sample_fmt`.
pub fn av_get_packed_sample_fmt(fmt: i32) -> i32 {
    av_get_alt_sample_fmt(fmt, false)
}

/// `av_get_planar_sample_fmt`.
pub fn av_get_planar_sample_fmt(fmt: i32) -> i32 {
    av_get_alt_sample_fmt(fmt, true)
}

/// `av_get_bytes_per_sample`.
pub fn av_get_bytes_per_sample(fmt: i32) -> i32 {
    info(fmt).map(|i| i.bits >> 3).unwrap_or(0)
}

/// `av_sample_fmt_is_planar` (C returns int 0/1).
pub fn av_sample_fmt_is_planar(fmt: i32) -> bool {
    info(fmt).map(|i| i.planar).unwrap_or(false)
}

/// `av_get_sample_fmt_string` simplified: `%-6s   %2d ` (C snprintf; truncated
/// to buffer size like C). Returns filled length written (without NUL).
pub fn av_get_sample_fmt_string(buf: &mut [u8], fmt: i32) -> usize {
    let s: String = if fmt < 0 {
        "name    depth".to_string()
    } else if let Some(i) = info(fmt) {
        format!("{:<6}   {:>2} ", i.name, i.bits)
    } else {
        String::new()
    };
    let bytes = s.as_bytes();
    let n = bytes.len().min(buf.len().saturating_sub(1));
    buf[..n].copy_from_slice(&bytes[..n]);
    if !buf.is_empty() {
        buf[n] = 0;
    }
    n
}

/// `av_samples_get_buffer_size(linesize, nb_channels, nb_samples, fmt, align)`
/// - literal port of samplefmt.c: returns total size, sets `*linesize`.
/// `align==0` auto-selects: align=1 and nb_samples rounded up to 32 samples.
pub fn av_samples_get_buffer_size(
    linesize: &mut i32,
    nb_channels: i32,
    nb_samples_in: i32,
    fmt: i32,
    align_in: i32,
) -> Result<i32, crate::error::AvError> {
    use crate::error::AvError;
    let sample_size = av_get_bytes_per_sample(fmt);
    let planar = av_sample_fmt_is_planar(fmt);
    if sample_size == 0 || nb_samples_in <= 0 || nb_channels <= 0 {
        return Err(AvError::from_errno(22));
    }
    let (align, nb_samples) = if align_in == 0 {
        if nb_samples_in > i32::MAX - 31 {
            return Err(AvError::from_errno(22));
        }
        (1i64, ((nb_samples_in as i64 + 31) / 32 * 32) as i32)
    } else {
        (align_in as i64, nb_samples_in)
    };
    if nb_channels as i64 > i32::MAX as i64 / align
        || (nb_channels as i64 * nb_samples as i64)
            > (i32::MAX as i64 - align * nb_channels as i64) / sample_size as i64
    {
        return Err(AvError::from_errno(22));
    }
    let ffallign = |v: i64| (v + align - 1) / align * align;
    let line_size: i64 = if planar {
        ffallign(nb_samples as i64 * sample_size as i64)
    } else {
        ffallign(nb_samples as i64 * sample_size as i64 * nb_channels as i64)
    };
    *linesize = line_size as i32;
    Ok(if planar {
        (line_size * nb_channels as i64) as i32
    } else {
        line_size as i32
    })
}

/// `av_samples_set_silence` fill byte (0x80 for U8/U8P, 0x69 for DSD, else 0).
pub fn av_samples_silence_fill(fmt: i32) -> u8 {
    if fmt == AV_SAMPLE_FMT_U8 || fmt == AV_SAMPLE_FMT_U8P {
        0x80
    } else if fmt == AV_SAMPLE_FMT_DSD {
        0x69
    } else {
        0x00
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enum_values_and_names() {
        assert_eq!(AV_SAMPLE_FMT_NONE, -1);
        assert_eq!(AV_SAMPLE_FMT_U8, 0);
        assert_eq!(AV_SAMPLE_FMT_FLTP, 8);
        assert_eq!(AV_SAMPLE_FMT_S64, 10);
        assert_eq!(AV_SAMPLE_FMT_S64P, 11);
        assert_eq!(AV_SAMPLE_FMT_DSD, 12);
        assert_eq!(AV_SAMPLE_FMT_NB, 13);
        assert_eq!(av_get_sample_fmt_name(AV_SAMPLE_FMT_FLTP), Some("fltp"));
        assert_eq!(av_get_sample_fmt_name(AV_SAMPLE_FMT_NONE), None);
        assert_eq!(av_get_sample_fmt_name(99), None);
        assert_eq!(av_get_sample_fmt("s16"), AV_SAMPLE_FMT_S16);
        assert_eq!(av_get_sample_fmt("bogus"), AV_SAMPLE_FMT_NONE);
        assert_eq!(av_get_bytes_per_sample(AV_SAMPLE_FMT_S16), 2);
        assert_eq!(av_get_bytes_per_sample(AV_SAMPLE_FMT_FLT), 4);
        assert_eq!(av_get_bytes_per_sample(AV_SAMPLE_FMT_NONE), 0);
        assert!(av_sample_fmt_is_planar(AV_SAMPLE_FMT_S16P));
        assert!(!av_sample_fmt_is_planar(AV_SAMPLE_FMT_S16));
        assert_eq!(av_get_packed_sample_fmt(AV_SAMPLE_FMT_FLTP), AV_SAMPLE_FMT_FLT);
        assert_eq!(av_get_planar_sample_fmt(AV_SAMPLE_FMT_FLT), AV_SAMPLE_FMT_FLTP);
        assert_eq!(av_get_alt_sample_fmt(AV_SAMPLE_FMT_U8, true), AV_SAMPLE_FMT_U8P);
        assert_eq!(av_get_alt_sample_fmt(-5, true), AV_SAMPLE_FMT_NONE);
    }

    #[test]
    fn buffer_size_math() {
        let mut ls: i32 = 0;
        let r = av_samples_get_buffer_size(&mut ls, 2, 100, AV_SAMPLE_FMT_S16, 1).unwrap();
        assert_eq!((r, ls), (400, 400));
        let r = av_samples_get_buffer_size(&mut ls, 2, 100, AV_SAMPLE_FMT_S16P, 1).unwrap();
        assert_eq!((r, ls), (400, 200));
        let r = av_samples_get_buffer_size(&mut ls, 1, 101, AV_SAMPLE_FMT_FLT, 32).unwrap();
        assert_eq!(r, 416);
        // align=0: samples rounded up to multiple of 32 (101 -> 128), mono flt: 512
        let r = av_samples_get_buffer_size(&mut ls, 1, 101, AV_SAMPLE_FMT_FLT, 0).unwrap();
        assert_eq!(r, 512);
        assert!(av_samples_get_buffer_size(&mut ls, 1, 100, 99, 1).is_err());
        assert!(av_samples_get_buffer_size(&mut ls, 0, 100, AV_SAMPLE_FMT_S16, 1).is_err());
        assert_eq!(av_samples_silence_fill(AV_SAMPLE_FMT_U8P), 0x80);
        assert_eq!(av_samples_silence_fill(AV_SAMPLE_FMT_DSD), 0x69);
        assert_eq!(av_samples_silence_fill(AV_SAMPLE_FMT_FLT), 0x00);
    }

    #[test]
    fn fmt_string_header() {
        let mut buf = [0u8; 32];
        let n = av_get_sample_fmt_string(&mut buf, -1);
        let s = String::from_utf8_lossy(&buf[..n]);
        assert!(s.starts_with("name"), "{:?}", s);
        let mut buf = [0u8; 32];
        let n = av_get_sample_fmt_string(&mut buf, AV_SAMPLE_FMT_S16);
        let s = String::from_utf8_lossy(&buf[..n]);
        assert!(s.starts_with("s16"), "{:?}", s);
    }
}
