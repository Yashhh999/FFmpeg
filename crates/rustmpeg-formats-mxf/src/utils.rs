//! Small infrastructure ports used by the MXF demuxer: `AVIOContext` access
//! helpers (libavformat/aviobuf.c), string readers, UUID/hex formatting,
//! `av_timegm` and `av_get_bits_per_sample`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_util::{AVERROR_INVALIDDATA, AVERROR_EOF};

/// `SEEK_SET`.
pub const SEEK_SET: i32 = 0;
/// `SEEK_CUR`.
pub const SEEK_CUR: i32 = 1;
/// `SEEK_END`.
pub const SEEK_END: i32 = 2;

/// `avio_r8`: one byte, 0 at EOF (aviobuf.c).
pub fn avio_r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `avio_rb16`: big-endian 16-bit, missing bytes read as zero.
pub fn avio_rb16(io: &mut dyn AvioRead) -> u16 {
    (u16::from(avio_r8(io)) << 8) | u16::from(avio_r8(io))
}

/// `avio_rl16`.
pub fn avio_rl16(io: &mut dyn AvioRead) -> u16 {
    u16::from(avio_r8(io)) | (u16::from(avio_r8(io)) << 8)
}

/// `avio_rb24`.
pub fn avio_rb24(io: &mut dyn AvioRead) -> u32 {
    (u32::from(avio_r8(io)) << 16) | (u32::from(avio_r8(io)) << 8) | u32::from(avio_r8(io))
}

/// `avio_rb32`.
pub fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    (u32::from(avio_rb16(io)) << 16) | u32::from(avio_rb16(io))
}

/// `avio_rl32`.
pub fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    (u32::from(avio_rl16(io))) | (u32::from(avio_rl16(io)) << 16)
}

/// `avio_rb64`.
pub fn avio_rb64(io: &mut dyn AvioRead) -> u64 {
    (u64::from(avio_rb32(io)) << 32) | u64::from(avio_rb32(io))
}

/// `avio_read`: fill `buf` as far as possible; returns the number of bytes
/// read (short at EOF, never negative in this port since AvioRead reports
/// EOF as 0 bytes).
pub fn avio_read(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut total = 0usize;
    while total < buf.len() {
        let n = io.avio_read(&mut buf[total..])?;
        if n == 0 {
            break;
        }
        total += n;
    }
    Ok(total)
}

/// `ffio_read_size`: read exactly `buf.len()` bytes or fail with
/// `AVERROR_INVALIDDATA`.
pub fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    if avio_read(io, buf)? != buf.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `avio_skip`: relative seek (all MXF call sites are forward).
pub fn avio_skip(io: &mut dyn AvioRead, offset: i64) -> i64 {
    if offset >= 0 {
        io.avio_seek(offset, SEEK_CUR).unwrap_or(-1)
    } else {
        let mut left = (-offset) as u64;
        let mut buf = [0u8; 1024];
        while left > 0 {
            let n = buf.len().min(left as usize);
            match avio_read(io, &mut buf[..n]) {
                Ok(got) if got > 0 => left -= got as u64,
                _ => return -1,
            }
        }
        0
    }
}

/// `avio_seek`.
pub fn avio_seek(io: &mut dyn AvioRead, offset: i64, whence: i32) -> Result<i64, i32> {
    io.avio_seek(offset, whence)
}

/// `avio_tell`.
pub fn avio_tell(io: &mut dyn AvioRead) -> i64 {
    io.avio_tell()
}

/// `avio_feof`.
pub fn avio_feof(io: &mut dyn AvioRead) -> bool {
    io.avio_eof()
}

/// `avio_size`.
pub fn avio_size(io: &mut dyn AvioRead) -> i64 {
    io.avio_size()
}

/// `avio_get_str`: read a NUL-terminated string of at most `maxlen` bytes.
/// Returns the bytes read (NUL included when present) like upstream, and the
/// string content (without the terminator) in the vector.
pub fn avio_get_str(io: &mut dyn AvioRead, maxlen: i32) -> (Vec<u8>, usize) {
    let mut out = Vec::new();
    if maxlen <= 0 {
        return (out, 0);
    }
    let buflen = maxlen as usize;
    for i in 0..buflen {
        let b = avio_r8(io);
        if b == 0 {
            return (out, i + 1);
        }
        out.push(b);
    }
    (out, buflen)
}

/// `avio_get_str16`: UTF-16 (BE or LE) to UTF-8. Stops at a NUL code unit.
/// Mirrors the C byte-wise encoder (no surrogate-pair handling, exactly like
/// aviobuf.c).
pub fn avio_get_str16(io: &mut dyn AvioRead, maxlen: i32, be: bool) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    let mut maxlen = maxlen;
    while maxlen >= 2 {
        maxlen -= 2;
        let v = if be { avio_rb16(io) } else { avio_rl16(io) };
        if v == 0 {
            break;
        }
        if v < 0x80 {
            out.push(v as u8);
        } else if v < 0x800 {
            out.push(0xC0 | ((v >> 6) as u8));
            out.push(0x80 | ((v & 0x3F) as u8));
        } else {
            out.push(0xE0 | ((v >> 12) as u8));
            out.push(0x80 | (((v >> 6) & 0x3F) as u8));
            out.push(0x80 | ((v & 0x3F) as u8));
        }
    }
    out
}

/// `av_get_packet`: read up to `size` bytes into a packet payload. Returns
/// the payload (possibly short) or `AVERROR_EOF` when nothing is left.
/// Reads incrementally like `av_append_packet`, so a bogus huge KLV length
/// cannot force a huge allocation.
pub fn av_get_packet(io: &mut dyn AvioRead, size: i64) -> Result<Vec<u8>, i32> {
    if size <= 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut left = size as u64;
    let mut chunk = [0u8; 65536];
    while left > 0 {
        let want = (left.min(chunk.len() as u64)) as usize;
        let n = io.avio_read(&mut chunk[..want])?;
        if n == 0 {
            break;
        }
        out.extend_from_slice(&chunk[..n]);
        left -= n as u64;
    }
    if out.is_empty() {
        return Err(AVERROR_EOF);
    }
    Ok(out)
}

/// `av_shrink_packet`: keep only the first `size` payload bytes. Upstream
/// ignores non-positive sizes and sizes past the end.
pub fn av_shrink_packet(data: &mut Vec<u8>, size: i32) {
    if size <= 0 || size as usize > data.len() {
        return;
    }
    data.truncate(size as usize);
}

/// `ff_data_to_hex` (libavutil/hex.c): hex-encode `src`, uppercase when
/// `lowercase` is false.
#[must_use]
pub fn ff_data_to_hex(src: &[u8], lowercase: bool) -> String {
    const UC: &[u8; 16] = b"0123456789ABCDEF";
    const LC: &[u8; 16] = b"0123456789abcdef";
    let table = if lowercase { LC } else { UC };
    let mut out = String::with_capacity(src.len() * 2);
    for &b in src {
        out.push(table[(b >> 4) as usize] as char);
        out.push(table[(b & 0xF) as usize] as char);
    }
    out
}

/// `av_uuid_unparse` (libavutil/uuid.c).
#[must_use]
pub fn av_uuid_unparse(uuid: &[u8; 16]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        uuid[0], uuid[1], uuid[2], uuid[3], uuid[4], uuid[5], uuid[6], uuid[7],
        uuid[8], uuid[9], uuid[10], uuid[11], uuid[12], uuid[13], uuid[14], uuid[15]
    )
}

/// `av_timegm` (libavutil/parseutils.c): `timegm`/days-from-civil without
/// relying on libc. `tm_year` is years since 1900, `tm_mon` 0-based.
#[must_use]
pub fn av_timegm(year_since_1900: i32, mon0: i32, mday: i32, hour: i32, min: i32, sec: i32) -> i64 {
    let year = i64::from(year_since_1900) + 1900;
    let month = i64::from(mon0) + 1; // 1..=12
    let day = i64::from(mday);
    // Howard Hinnant's days_from_civil (proleptic Gregorian).
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    days * 86_400 + i64::from(hour) * 3600 + i64::from(min) * 60 + i64::from(sec)
}

/// Format a microsecond timestamp as `YYYY-MM-DD HH:MM:SS` (UTC).
///
/// Upstream `ff_dict_set_timestamp` uses `localtime_r`; Rust's std has no
/// local time zone, so this renders UTC (documented limit).
#[must_use]
pub fn format_timestamp(timestamp_us: i64) -> String {
    let seconds = timestamp_us.div_euclid(1_000_000);
    let days = seconds.div_euclid(86_400);
    let secs_of_day = seconds.rem_euclid(86_400);
    let (year, month, day) = days_to_civil(days);
    let hh = secs_of_day / 3600;
    let mm = secs_of_day / 60 % 60;
    let ss = secs_of_day % 60;
    format!("{year:04}-{month:02}-{day:02} {hh:02}:{mm:02}:{ss:02}")
}

fn days_to_civil(z_in: i64) -> (i64, i64, i64) {
    let z = z_in + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `av_get_exact_bits_per_sample` (libavcodec/utils.c subset sufficient for
/// MXF PCM handling).
#[must_use]
pub fn av_get_exact_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_PCM_ALAW | AV_CODEC_ID_PCM_MULAW | AV_CODEC_ID_PCM_S8
        | AV_CODEC_ID_PCM_U8 => 8,
        AV_CODEC_ID_PCM_S16BE | AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_U16BE
        | AV_CODEC_ID_PCM_U16LE => 16,
        AV_CODEC_ID_PCM_S24BE | AV_CODEC_ID_PCM_S24LE | AV_CODEC_ID_PCM_U24BE
        | AV_CODEC_ID_PCM_U24LE | AV_CODEC_ID_PCM_S24DAUD => 24,
        AV_CODEC_ID_PCM_S32BE | AV_CODEC_ID_PCM_S32LE | AV_CODEC_ID_PCM_U32BE
        | AV_CODEC_ID_PCM_U32LE | AV_CODEC_ID_PCM_F32BE | AV_CODEC_ID_PCM_F32LE => 32,
        AV_CODEC_ID_PCM_F64BE | AV_CODEC_ID_PCM_F64LE | AV_CODEC_ID_PCM_S64BE
        | AV_CODEC_ID_PCM_S64LE => 64,
        _ => 0,
    }
}

/// `av_get_bits_per_sample`.
#[must_use]
pub fn av_get_bits_per_sample(codec_id: i32) -> i32 {
    // MXF uses this for PCM and MPEG audio; the exact table above covers the
    // PCM cases and the MXF-specific default (0) matches upstream for the
    // rest.
    av_get_exact_bits_per_sample(codec_id)
}

/// `av_get_media_type_string`.
#[must_use]
pub fn av_get_media_type_string(media_type: i32) -> &'static str {
    match media_type {
        AVMEDIA_TYPE_VIDEO => "video",
        AVMEDIA_TYPE_AUDIO => "audio",
        AVMEDIA_TYPE_SUBTITLE => "subtitle",
        AVMEDIA_TYPE_DATA => "data",
        AVMEDIA_TYPE_ATTACHMENT => "attachment",
        _ => "",
    }
}

/// `is_pcm`: "normal" PCM codecs are a contiguous id range.
#[must_use]
pub fn is_pcm(codec_id: i32) -> bool {
    codec_id >= AV_CODEC_ID_PCM_S16LE && codec_id < AV_CODEC_ID_PCM_S24DAUD
}
