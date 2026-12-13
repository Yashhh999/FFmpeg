//! AVERROR codes and `av_strerror`, ported from `libavutil/error.h` + `error.c`.
//!
//! Tag errors pack four bytes little-endian (`MKTAG`) and negate:
//! `FFERRTAG(a,b,c,d) = -(a | b<<8 | c<<16 | d<<24)`. POSIX errors negate errno.
//! All constants are bit-exact with upstream (verified against error.h).

/// `AVERROR(e)` for a POSIX errno value: `-(e)`.
#[inline]
pub const fn averror(e: i32) -> i32 {
    -e
}

/// `AVUNERROR(e)`: inverse of [`averror`] — recover the POSIX errno.
#[inline]
pub const fn avunerror(e: i32) -> i32 {
    -e
}

/// `MKTAG(a, b, c, d)` — four bytes packed little-endian into one i32.
#[inline]
pub const fn mktag(a: u8, b: u8, c: u8, d: u8) -> i32 {
    (a as i32) | ((b as i32) << 8) | ((c as i32) << 16) | ((d as i32) << 24)
}

/// `FFERRTAG(a, b, c, d) = -(MKTAG(a, b, c, d))`.
#[inline]
pub const fn fferrtag(a: u8, b: u8, c: u8, d: u8) -> i32 {
    -mktag(a, b, c, d)
}

pub const AVERROR_BSF_NOT_FOUND: i32 = fferrtag(0xF8, b'B', b'S', b'F');
pub const AVERROR_BUG: i32 = fferrtag(b'B', b'U', b'G', b'!');
pub const AVERROR_BUFFER_TOO_SMALL: i32 = fferrtag(b'B', b'U', b'F', b'S');
pub const AVERROR_DECODER_NOT_FOUND: i32 = fferrtag(0xF8, b'D', b'E', b'C');
pub const AVERROR_DEMUXER_NOT_FOUND: i32 = fferrtag(0xF8, b'D', b'E', b'M');
pub const AVERROR_ENCODER_NOT_FOUND: i32 = fferrtag(0xF8, b'E', b'N', b'C');
pub const AVERROR_EOF: i32 = fferrtag(b'E', b'O', b'F', b' ');
pub const AVERROR_EXIT: i32 = fferrtag(b'E', b'X', b'I', b'T');
pub const AVERROR_EXTERNAL: i32 = fferrtag(b'E', b'X', b'T', b' ');
pub const AVERROR_FILTER_NOT_FOUND: i32 = fferrtag(0xF8, b'F', b'I', b'L');
pub const AVERROR_INVALIDDATA: i32 = fferrtag(b'I', b'N', b'D', b'A');
pub const AVERROR_MUXER_NOT_FOUND: i32 = fferrtag(0xF8, b'M', b'U', b'X');
pub const AVERROR_OPTION_NOT_FOUND: i32 = fferrtag(0xF8, b'O', b'P', b'T');
pub const AVERROR_PATCHWELCOME: i32 = fferrtag(b'P', b'A', b'W', b'E');
pub const AVERROR_PROTOCOL_NOT_FOUND: i32 = fferrtag(0xF8, b'P', b'R', b'O');
pub const AVERROR_STREAM_NOT_FOUND: i32 = fferrtag(0xF8, b'S', b'T', b'R');
pub const AVERROR_BUG2: i32 = fferrtag(b'B', b'U', b'G', b' ');
pub const AVERROR_UNKNOWN: i32 = fferrtag(b'U', b'N', b'K', b'N');
/// Requested feature is flagged experimental.
pub const AVERROR_EXPERIMENTAL: i32 = -0x2bb2_afa8;
/// Input changed between calls. Reconfiguration is required.
pub const AVERROR_INPUT_CHANGED: i32 = -0x636e_6701;
/// Output changed between calls. Reconfiguration is required.
pub const AVERROR_OUTPUT_CHANGED: i32 = -0x636e_6702;
/// `AVERROR_INPUT_CHANGED | AVERROR_OUTPUT_CHANGED` (from error.c).
pub const AVERROR_INPUT_AND_OUTPUT_CHANGED: i32 =
    AVERROR_INPUT_CHANGED | AVERROR_OUTPUT_CHANGED;

pub const AVERROR_HTTP_BAD_REQUEST: i32 = fferrtag(0xF8, b'4', b'0', b'0');
pub const AVERROR_HTTP_UNAUTHORIZED: i32 = fferrtag(0xF8, b'4', b'0', b'1');
pub const AVERROR_HTTP_FORBIDDEN: i32 = fferrtag(0xF8, b'4', b'0', b'3');
pub const AVERROR_HTTP_NOT_FOUND: i32 = fferrtag(0xF8, b'4', b'0', b'4');
pub const AVERROR_HTTP_TOO_MANY_REQUESTS: i32 = fferrtag(0xF8, b'4', b'2', b'9');
pub const AVERROR_HTTP_OTHER_4XX: i32 = fferrtag(0xF8, b'4', b'X', b'X');
pub const AVERROR_HTTP_SERVER_ERROR: i32 = fferrtag(0xF8, b'5', b'X', b'X');

/// `AV_ERROR_MAX_STRING_SIZE`.
pub const AV_ERROR_MAX_STRING_SIZE: usize = 64;

/// `AV_NOPTS_VALUE` — the "no timestamp" sentinel (`INT64_MIN`).
pub const AV_NOPTS_VALUE: i64 = i64::MIN;

/// String table + entries exactly as in upstream `libavutil/error.c`.
/// `BUG2` shares the `BUG` description (upstream `E2` mapping).
const ERROR_TABLE: &[(i32, &str)] = &[
    (AVERROR_BSF_NOT_FOUND, "Bitstream filter not found"),
    (AVERROR_BUG, "Internal bug, should not have happened"),
    (AVERROR_BUG2, "Internal bug, should not have happened"),
    (AVERROR_BUFFER_TOO_SMALL, "Buffer too small"),
    (AVERROR_DECODER_NOT_FOUND, "Decoder not found"),
    (AVERROR_DEMUXER_NOT_FOUND, "Demuxer not found"),
    (AVERROR_ENCODER_NOT_FOUND, "Encoder not found"),
    (AVERROR_EOF, "End of file"),
    (AVERROR_EXIT, "Immediate exit requested"),
    (AVERROR_EXTERNAL, "Generic error in an external library"),
    (AVERROR_FILTER_NOT_FOUND, "Filter not found"),
    (AVERROR_INPUT_CHANGED, "Input changed"),
    (AVERROR_INVALIDDATA, "Invalid data found when processing input"),
    (AVERROR_MUXER_NOT_FOUND, "Muxer not found"),
    (AVERROR_OPTION_NOT_FOUND, "Option not found"),
    (AVERROR_OUTPUT_CHANGED, "Output changed"),
    (
        AVERROR_PATCHWELCOME,
        "Not yet implemented in FFmpeg, patches welcome",
    ),
    (AVERROR_PROTOCOL_NOT_FOUND, "Protocol not found"),
    (AVERROR_STREAM_NOT_FOUND, "Stream not found"),
    (AVERROR_UNKNOWN, "Unknown error occurred"),
    (AVERROR_EXPERIMENTAL, "Experimental feature"),
    (AVERROR_INPUT_AND_OUTPUT_CHANGED, "Input and output changed"),
    (AVERROR_HTTP_BAD_REQUEST, "Server returned 400 Bad Request"),
    (
        AVERROR_HTTP_UNAUTHORIZED,
        "Server returned 401 Unauthorized (authorization failed)",
    ),
    (AVERROR_HTTP_FORBIDDEN, "Server returned 403 Forbidden (access denied)"),
    (AVERROR_HTTP_NOT_FOUND, "Server returned 404 Not Found"),
    (
        AVERROR_HTTP_TOO_MANY_REQUESTS,
        "Server returned 429 Too Many Requests",
    ),
    (
        AVERROR_HTTP_OTHER_4XX,
        "Server returned 4XX Client Error, but not one of 40{0,1,3,4}",
    ),
    (AVERROR_HTTP_SERVER_ERROR, "Server returned 5XX Server Error reply"),
];

/// POSIX errno descriptions from upstream `STRERROR_LIST` (used when the
/// platform has no `strerror_r`; messages match C `strerror` on Linux/glibc
/// and are the exact strings FFmpeg ships for that fallback path).
fn posix_strerror(errno_: i32) -> Option<&'static str> {
    // errno values per Linux asm-generic (the table FFmpeg embeds).
    Some(match errno_ {
        1 => "Operation not permitted",
        2 => "No such file or directory",
        3 => "No such process",
        4 => "Interrupted system call",
        5 => "I/O error",
        6 => "No such device or address",
        7 => "Argument list too long",
        9 => "Bad file descriptor",
        11 => "Resource temporarily unavailable",
        12 => "Cannot allocate memory",
        13 => "Permission denied",
        14 => "Bad address",
        16 => "Device or resource busy",
        17 => "File exists",
        18 => "Cross-device link",
        19 => "No such device",
        20 => "Not a directory",
        21 => "Is a directory",
        22 => "Invalid argument",
        24 => "Too many open files",
        26 => "Text file busy",
        27 => "File too large",
        28 => "No space left on device",
        29 => "Illegal seek",
        30 => "Read-only file system",
        32 => "Broken pipe",
        33 => "Numerical argument out of domain",
        34 => "Result too large",
        36 => "File name too long",
        38 => "Function not implemented",
        39 => "Directory not empty",
        40 => "Too many levels of symbolic links",
        84 => "Illegal byte sequence",
        95 => "Operation not supported",
        110 => "Connection timed out",
        // Remaining upstream STRERROR_LIST entries by name:
        // ECHILD=10, EDEADLK=35, EMFILE=24 (above), EMLINK=31,
        // ENFILE=23, ENOLCK=46, ENOMEM=12 (above), ENOSPC=28 (above),
        // ENOSYS=38 (above), ENOTEMPTY=39 (above), ENOTTY=25, ENXIO=6 (above),
        // EPERM=1 (above), EPIPE=32 (above), ERANGE=34 (above),
        // EROFS=30 (above), ESPIPE=29 (above), ESRCH=3 (above),
        // EXDEV=18 (above), EDOM=33 (above), EFBIG=27 (above),
        // EILSEQ=84 (above), EINTR=4 (above), EINVAL=22 (above).
        10 => "No child processes",
        23 => "Too many open files in system",
        25 => "Inappropriate I/O control operation",
        31 => "Too many links",
        35 => "Resource deadlock avoided",
        46 => "No locks available",
        _ => return None,
    })
}

/// Port of `av_strerror`: copies the description for `errnum` into `errbuf`
/// (always NUL-terminating when `errbuf_size > 0`, like `av_strlcpy`).
///
/// Returns 0 on success (known tag error or known POSIX errno), negative on
/// fallback ("Error number %d occurred"). Upstream with `strerror_r` returns
/// `AVERROR(strerror_r(...))` which is 0 on success; unknown errnos there
/// still format "Error number %d occurred" but return the strerror_r error.
pub fn av_strerror(errnum: i32, errbuf: &mut [u8]) -> i32 {
    if errbuf.is_empty() {
        return -1;
    }
    // Upstream checks entries in table order; INPUT_AND_OUTPUT_CHANGED
    // (= INPUT_CHANGED | OUTPUT_CHANGED) must win over the single bits,
    // so test the combined code first.
    if errnum == AVERROR_INPUT_AND_OUTPUT_CHANGED {
        copy_into(errbuf, b"Input and output changed");
        return 0;
    }
    for &(num, desc) in ERROR_TABLE {
        if errnum == num && num != AVERROR_INPUT_AND_OUTPUT_CHANGED {
            copy_into(errbuf, desc.as_bytes());
            return 0;
        }
    }
    if let Some(desc) = posix_strerror(avunerror(errnum)) {
        copy_into(errbuf, desc.as_bytes());
        return 0;
    }
    let msg = alloc_gnu_error(errnum);
    let nul = msg.iter().position(|&b| b == 0).unwrap_or(msg.len());
    copy_into(errbuf, &msg[..nul]);
    -1
}

fn alloc_gnu_error(errnum: i32) -> [u8; 32] {
    // Format "Error number %d occurred" without heap allocation.
    let mut buf = [0u8; 32];
    let prefix = b"Error number ";
    let suffix = b" occurred";
    let mut len = 0usize;
    for &b in prefix {
        buf[len] = b;
        len += 1;
    }
    // itoa (handles i32::MIN).
    let mut n = errnum.unsigned_abs() as u64;
    let neg = errnum < 0;
    let mut tmp = [0u8; 12];
    let mut tlen = 0usize;
    loop {
        tmp[tlen] = b'0' + (n % 10) as u8;
        tlen += 1;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if neg {
        buf[len] = b'-';
        len += 1;
    }
    for i in (0..tlen).rev() {
        buf[len] = tmp[i];
        len += 1;
    }
    for &b in suffix {
        buf[len] = b;
        len += 1;
    }
    buf
}

fn copy_into(dst: &mut [u8], src: &[u8]) {
    // av_strlcpy semantics: copy at most dst.len()-1 bytes, always NUL-terminate.
    let n = src.len().min(dst.len() - 1);
    dst[..n].copy_from_slice(&src[..n]);
    dst[n] = 0;
}

/// Port of `av_make_error_string`: returns the buffer after filling it.
pub fn av_make_error_string<'a>(errbuf: &'a mut [u8], errnum: i32) -> &'a mut [u8] {
    let _ = av_strerror(errnum, errbuf);
    errbuf
}

/// Convenience: format an error code to a `String` (upstream `av_err2str`
/// returns a stack buffer; Rust callers get an owned string via the i32
/// round-trip — used at CLI/log boundaries only).
#[must_use]
pub fn av_err2str(errnum: i32) -> String {
    let mut buf = [0u8; AV_ERROR_MAX_STRING_SIZE];
    let _ = av_strerror(errnum, &mut buf);
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Rust-internal error type wrapping the exact AVERROR i32 value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AvError(pub i32);

impl AvError {
    #[inline]
    pub const fn new(code: i32) -> Self {
        Self(code)
    }
    #[inline]
    pub const fn from_errno(e: i32) -> Self {
        Self(averror(e))
    }
    #[inline]
    pub const fn code(self) -> i32 {
        self.0
    }
    #[inline]
    pub const fn is_eof(self) -> bool {
        self.0 == AVERROR_EOF
    }
}

impl core::fmt::Display for AvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&av_err2str(self.0))
    }
}

impl std::error::Error for AvError {}

/// `Result` alias used across rustmpeg crates.
pub type AvResult<T> = Result<T, AvError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_values_match_upstream() {
        // MKTAG('I','N','D','A') little-endian = 0x41444E49; negated:
        assert_eq!(AVERROR_INVALIDDATA, -0x4144_4E49_i32);
        // AVERROR_EOF = -MKTAG('E','O','F',' ') = -(0x20_46_4F_45)
        assert_eq!(AVERROR_EOF, -0x2046_4F45_i32);
        // AVERROR_BSF_NOT_FOUND = -MKTAG(0xF8,'B','S','F')
        assert_eq!(AVERROR_BSF_NOT_FOUND, -(0x46_53_42_F8_i32));
        assert_eq!(AVERROR_EXPERIMENTAL, -0x2bb2_afa8);
        assert_eq!(AVERROR_INPUT_CHANGED, -0x636e_6701);
        assert_eq!(averror(22), -22);
        assert_eq!(avunerror(-22), 22);
    }

    #[test]
    fn strerror_exact_strings() {
        assert_eq!(av_err2str(AVERROR_INVALIDDATA), "Invalid data found when processing input");
        assert_eq!(av_err2str(AVERROR_EOF), "End of file");
        assert_eq!(av_err2str(AVERROR_BUG), "Internal bug, should not have happened");
        assert_eq!(av_err2str(AVERROR_BUG2), "Internal bug, should not have happened");
        assert_eq!(av_err2str(AVERROR_BUFFER_TOO_SMALL), "Buffer too small");
        assert_eq!(av_err2str(AVERROR_EXPERIMENTAL), "Experimental feature");
        assert_eq!(av_err2str(averror(22)), "Invalid argument");
        assert_eq!(av_err2str(averror(2)), "No such file or directory");
        assert_eq!(av_err2str(AVERROR_HTTP_NOT_FOUND), "Server returned 404 Not Found");
        assert_eq!(av_err2str(AVERROR_INPUT_AND_OUTPUT_CHANGED), "Input and output changed");
    }

    #[test]
    fn strerror_unknown_and_truncation() {
        assert_eq!(av_err2str(123456), "Error number 123456 occurred");
        assert_eq!(av_err2str(-987), "Error number -987 occurred");
        let mut tiny = [0u8; 8];
        assert_eq!(av_strerror(AVERROR_EOF, &mut tiny), 0);
        assert_eq!(&tiny, b"End of \0"); // truncated + NUL terminated
        let mut empty: [u8; 0] = [];
        assert_eq!(av_strerror(AVERROR_EOF, &mut empty), -1);
        let mut buf = [0u8; 64];
        assert_eq!(av_strerror(AVERROR_EOF, &mut buf), 0);
    }
}

/// Display version used by ffprobe -version line.
pub const VERSION_FOR_PROBE: &str = "9.1-rustmpeg";
