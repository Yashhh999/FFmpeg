//! `libavutil/bprint.c` + `bprint.h`: the [`AVBPrint`] progressive buffer.
//!
//! Literal port of FFmpeg 9.1 `libavutil/bprint.c`. `AVBPrint` keeps the exact
//! C bookkeeping: `len` is the total length that *would* have been written,
//! `size` the allocated room and `size_max` the hard limit, so a truncated
//! buffer still reports the full length and [`AVBPrint::av_bprint_is_complete`]
//! is false exactly when the C one would be.
//!
//! # Rust model
//!
//! * The C `str` pointer + `reserved_internal_buffer` are modeled by an owned
//!   `Vec<u8>`; the automatic storage is still the ABI size of the padded C
//!   struct (`FF_PAD_STRUCTURE(AVBPrint, 1024)`), i.e. 1004 bytes on 64-bit.
//! * `av_bprint_init_for_buffer()` cannot hand back a foreign pointer in safe
//!   Rust, so it initializes a fixed-size (`size == size_max`) buffer; the
//!   content is retrieved with [`AVBPrint::av_bprint_finalize`] exactly like
//!   the C `ret_str` path.
//! * The variadic `av_bprintf()` / `av_vbprintf()` take `fmt::Arguments`
//!   (`av_bprintf(&mut bp, format_args!(...))`).
//! * `av_bprint_strftime()` uses a small POSIX `strftime` subset (the same
//!   directives FFmpeg's own callers use); the buffering/retry logic around it
//!   is the literal C algorithm.

use std::fmt;

use crate::avstring::{AV_ESCAPE_FLAG_STRICT, AV_ESCAPE_FLAG_WHITESPACE, AVEscapeMode};
use crate::parseutils::Tm;

/// `AV_BPRINT_SIZE_UNLIMITED`.
pub const AV_BPRINT_SIZE_UNLIMITED: u32 = u32::MAX;
/// `AV_BPRINT_SIZE_AUTOMATIC`.
pub const AV_BPRINT_SIZE_AUTOMATIC: u32 = 1;
/// `AV_BPRINT_SIZE_COUNT_ONLY`.
pub const AV_BPRINT_SIZE_COUNT_ONLY: u32 = 0;

/// Size of the C struct's internal storage: `sizeof(AVBPrint)` is 1024
/// (`FF_PAD_STRUCTURE`) and `reserved_internal_buffer` is at offset 20 on a
/// 64-bit platform (`char *str` + three `unsigned`), so 1004 bytes remain.
pub const AV_BPRINT_AUTOMATIC_SIZE: u32 = 1024 - 20;

const EIO: i32 = crate::error::averror(5);
const AVERROR_INVALIDDATA: i32 = crate::error::AVERROR_INVALIDDATA;

/// `AVBPrint`: a progressively written, always NUL-terminated byte buffer.
#[derive(Clone, Debug)]
pub struct AVBPrint {
    /// Allocation of `size` bytes; `data[min(len, size - 1)]` is the NUL.
    data: Vec<u8>,
    /// `unsigned len`: total length written (may exceed `size - 1`).
    len: u32,
    /// `unsigned size`: allocated bytes.
    size: u32,
    /// `unsigned size_max`: hard limit.
    size_max: u32,
}

impl Default for AVBPrint {
    fn default() -> Self {
        let mut b = Self {
            data: Vec::new(),
            len: 0,
            size: 0,
            size_max: 0,
        };
        b.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
        b
    }
}

impl AVBPrint {
    /// C `av_bprint_room(buf)` macro.
    fn room(&self) -> u32 {
        self.size - self.len.min(self.size)
    }

    /// Total length written so far (the C `buf->len`).
    #[must_use]
    pub fn len(&self) -> u32 {
        self.len
    }

    /// Allocated size (the C `buf->size`).
    #[must_use]
    pub fn size(&self) -> u32 {
        self.size
    }

    /// Hard limit (the C `buf->size_max`).
    #[must_use]
    pub fn size_max(&self) -> u32 {
        self.size_max
    }

    /// True when nothing has been written.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// `av_bprint_is_complete()`: the buffer is not truncated.
    #[must_use]
    pub fn av_bprint_is_complete(&self) -> bool {
        self.len < self.size
    }

    /// The NUL-terminated C string contents (without the terminator).
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        if self.size == 0 {
            &[]
        } else {
            &self.data[..self.len.min(self.size - 1) as usize]
        }
    }

    /// The contents as a lossy UTF-8 string.
    #[must_use]
    pub fn to_string_lossy(&self) -> String {
        String::from_utf8_lossy(self.as_bytes()).into_owned()
    }

    /// Mutable view of the NUL-terminated contents (without the terminator).
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.size == 0 {
            return &mut [];
        }
        let n = self.len.min(self.size - 1) as usize;
        &mut self.data[..n]
    }

    /// `av_bprint_init()`.
    pub fn av_bprint_init(&mut self, size_init: u32, size_max: u32) {
        let size_max = if size_max == AV_BPRINT_SIZE_AUTOMATIC {
            AV_BPRINT_AUTOMATIC_SIZE
        } else {
            size_max
        };
        let size = AV_BPRINT_AUTOMATIC_SIZE.min(size_max);
        self.data = vec![0u8; size as usize];
        self.len = 0;
        self.size = size;
        self.size_max = size_max;
        if let Some(first) = self.data.first_mut() {
            *first = 0;
        }
        if size_init > self.size {
            self.alloc(size_init - 1);
        }
    }

    /// `av_bprint_init_for_buffer()`.
    ///
    /// The external buffer is not borrowed: the print buffer is initialized
    /// with `size == size_max == size` and the result is read back with
    /// [`Self::av_bprint_finalize`] (a `size` of 0 is the C count-only path).
    pub fn av_bprint_init_for_buffer(&mut self, size: u32) {
        if size == 0 {
            self.av_bprint_init(0, AV_BPRINT_SIZE_COUNT_ONLY);
            return;
        }
        self.data = vec![0u8; size as usize];
        self.len = 0;
        self.size = size;
        self.size_max = size;
    }

    /// `av_bprint_alloc()`: grow the allocation to hold `room` more bytes.
    fn alloc(&mut self, room: u32) -> i32 {
        if self.size == self.size_max {
            return EIO;
        }
        if !self.av_bprint_is_complete() {
            return AVERROR_INVALIDDATA; // it is already truncated anyway
        }
        let min_size = self
            .len
            .wrapping_add(1)
            .wrapping_add((u32::MAX.wrapping_sub(self.len).wrapping_sub(1)).min(room));
        let mut new_size = if self.size > self.size_max / 2 {
            self.size_max
        } else {
            self.size * 2
        };
        if new_size < min_size {
            new_size = self.size_max.min(min_size);
        }
        // av_realloc: the old `len + 1` bytes are preserved (Vec::resize keeps
        // every existing element and zero-fills the tail).
        self.data.resize(new_size as usize, 0);
        self.size = new_size;
        0
    }

    /// `av_bprint_grow()`.
    fn grow(&mut self, extra_len: u32) {
        // arbitrary margin to avoid small overflows
        let extra_len = extra_len.min(u32::MAX - 5 - self.len);
        self.len += extra_len;
        if self.size != 0 {
            let idx = self.len.min(self.size - 1) as usize;
            self.data[idx] = 0;
        }
    }

    /// `av_vbprintf()` with the format arguments already expanded.
    pub fn av_bprintf(&mut self, args: fmt::Arguments<'_>) {
        let text = args.to_string();
        self.av_bprint_append_data(text.as_bytes());
    }

    /// `av_bprint_chars()`.
    pub fn av_bprint_chars(&mut self, c: u8, n: u32) {
        loop {
            let room = self.room();
            if n < room {
                break;
            }
            if self.alloc(n) != 0 {
                break;
            }
        }
        let room = self.room();
        if room != 0 {
            let real_n = n.min(room - 1);
            let start = self.len as usize;
            self.data[start..start + real_n as usize].fill(c);
        }
        self.grow(n);
    }

    /// `av_bprint_append_data()`.
    pub fn av_bprint_append_data(&mut self, data: &[u8]) {
        let size = u32::try_from(data.len()).unwrap_or(u32::MAX);
        loop {
            let room = self.room();
            if size < room {
                break;
            }
            if self.alloc(size) != 0 {
                break;
            }
        }
        let room = self.room();
        if room != 0 {
            let real_n = size.min(room - 1) as usize;
            let start = self.len as usize;
            self.data[start..start + real_n].copy_from_slice(&data[..real_n]);
        }
        self.grow(size);
    }

    /// `av_bprint_strftime()`.
    pub fn av_bprint_strftime(&mut self, fmt: &str, tm: &Tm) {
        let fmt_len = fmt.len() as u32;
        if fmt.is_empty() {
            return;
        }
        let mut l = 0u32;
        loop {
            let mut room = self.room();
            if room != 0 {
                let out = strftime(fmt, tm);
                if out.len() < room as usize {
                    let start = self.len as usize;
                    self.data[start..start + out.len()].copy_from_slice(out.as_bytes());
                    l = u32::try_from(out.len()).unwrap_or(u32::MAX);
                    break;
                }
            }

            // Due to the limitations of strftime() it is not possible to know
            // if the output buffer is too small or the output is empty.
            if room >> 8 > fmt_len {
                break;
            }

            room = if room == 0 {
                fmt_len + 1
            } else if room <= i32::MAX as u32 / 2 {
                room * 2
            } else {
                i32::MAX as u32
            };
            if self.alloc(room) != 0 {
                // impossible to grow, try to manage something useful anyway
                let room = self.room();
                if room < 1024 {
                    // 1k should be enough to format any real date+time string
                    let out = strftime(fmt, tm);
                    if !out.is_empty() && out.len() < 1024 {
                        self.av_bprintf(format_args!("{out}"));
                        return;
                    }
                }
                if room != 0 {
                    // add a stock string and force truncation
                    const TXT: &[u8] = b"[truncated strftime output]";
                    let start = self.len as usize;
                    self.data[start..start + room as usize].fill(b'!');
                    let n = TXT.len().min(room as usize);
                    self.data[start..start + n].copy_from_slice(&TXT[..n]);
                    self.grow(room);
                }
                return;
            }
        }
        self.grow(l);
    }

    /// `av_bprint_get_buffer()`: reserve `size` bytes for external writing,
    /// returning the writable area and its actual size.
    pub fn av_bprint_get_buffer(&mut self, size: u32) -> (&mut [u8], u32) {
        if size > self.room() {
            self.alloc(size);
        }
        let actual_size = self.room();
        if actual_size == 0 {
            return (&mut [], 0);
        }
        let start = self.len as usize;
        let end = start + actual_size as usize;
        (&mut self.data[start..end], actual_size)
    }

    /// `av_bprint_clear()`.
    pub fn av_bprint_clear(&mut self) {
        if self.len != 0 {
            if let Some(first) = self.data.first_mut() {
                *first = 0;
            }
            self.len = 0;
        }
    }

    /// `av_bprint_finalize()`.
    ///
    /// `ret_str` receives the C string contents (without the trailing NUL)
    /// when `Some`; the C `real_size` bookkeeping is still applied to `size`.
    pub fn av_bprint_finalize(&mut self, ret_str: Option<&mut Option<Vec<u8>>>) -> i32 {
        let real_size = (self.len + 1).min(self.size);
        if let Some(slot) = ret_str {
            *slot = Some(self.as_bytes().to_vec());
        }
        self.size = real_size;
        0
    }

    /// [`Self::av_bprint_finalize`] returning a UTF-8 string (lossy on
    /// invalid input, which the C caller would treat as raw bytes anyway).
    pub fn av_bprint_finalize_string(&mut self, ret_str: Option<&mut Option<String>>) -> i32 {
        let real_size = (self.len + 1).min(self.size);
        if let Some(slot) = ret_str {
            *slot = Some(self.to_string_lossy());
        }
        self.size = real_size;
        0
    }

    /// `av_bprint_escape()`.
    pub fn av_bprint_escape(
        &mut self,
        src: &str,
        special_chars: Option<&str>,
        mode: AVEscapeMode,
        flags: i32,
    ) {
        let mode = if mode == AVEscapeMode::Auto {
            AVEscapeMode::Backslash // TODO(upstream): implement a heuristic
        } else {
            mode
        };
        const WHITESPACES: &[u8] = b" \n\t\r";
        let bytes = src.as_bytes();
        let special = special_chars.map(str::as_bytes).unwrap_or(&[]);
        match mode {
            AVEscapeMode::Quote => {
                self.av_bprint_chars(b'\'', 1);
                for &c in bytes {
                    if c == b'\'' {
                        self.av_bprint_append_data(b"'\\''");
                    } else {
                        self.av_bprint_chars(c, 1);
                    }
                }
                self.av_bprint_chars(b'\'', 1);
            }
            AVEscapeMode::Xml => {
                for &c in bytes {
                    match c {
                        b'&' => self.av_bprint_append_data(b"&amp;"),
                        b'<' => self.av_bprint_append_data(b"&lt;"),
                        b'>' => self.av_bprint_append_data(b"&gt;"),
                        b'\'' if flags & crate::avstring::AV_ESCAPE_FLAG_XML_SINGLE_QUOTES != 0 => {
                            self.av_bprint_append_data(b"&apos;");
                        }
                        b'"' if flags & crate::avstring::AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES != 0 => {
                            self.av_bprint_append_data(b"&quot;");
                        }
                        _ => self.av_bprint_chars(c, 1),
                    }
                }
            }
            // AV_ESCAPE_MODE_BACKSLASH or unknown
            _ => {
                for (i, &c) in bytes.iter().enumerate() {
                    let is_first_last = i == 0 || i + 1 == bytes.len();
                    let is_ws = WHITESPACES.contains(&c);
                    let is_strictly_special = special.contains(&c);
                    let is_special = is_strictly_special
                        || c == b'\''
                        || c == b'\\'
                        || (is_ws && flags & AV_ESCAPE_FLAG_WHITESPACE != 0);
                    if is_strictly_special
                        || (flags & AV_ESCAPE_FLAG_STRICT == 0
                            && (is_special || (is_ws && is_first_last)))
                    {
                        self.av_bprint_chars(b'\\', 1);
                    }
                    self.av_bprint_chars(c, 1);
                }
            }
        }
    }
}

/// `strftime()` subset used by [`AVBPrint::av_bprint_strftime`] and log.c.
///
/// Supported directives: `%Y %y %m %d %e %H %M %S %I %p %j %a %A %b %B %n %t
/// %%` and the compound `%T %R %F`. Unknown directives are copied verbatim,
/// like glibc. Locale-dependent names use the C locale (English).
#[must_use]
pub fn strftime(fmt: &str, tm: &Tm) -> String {
    const WDAY: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const WDAY_FULL: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    const MON: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    const MON_FULL: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];

    let wday = usize::try_from(tm.tm_wday)
        .ok()
        .filter(|w| *w < 7)
        .unwrap_or(0);
    let mon = usize::try_from(tm.tm_mon)
        .ok()
        .filter(|m| *m < 12)
        .unwrap_or(0);
    let year = tm.tm_year + 1900;
    let hour12 = {
        let h = tm.tm_hour % 12;
        if h == 0 { 12 } else { h }
    };
    let mut out = String::with_capacity(fmt.len());
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&year.to_string()),
            Some('y') => out.push_str(&format!("{:02}", year.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{:02}", tm.tm_mon + 1)),
            Some('d') => out.push_str(&format!("{:02}", tm.tm_mday)),
            Some('e') => out.push_str(&format!("{:2}", tm.tm_mday)),
            Some('H') => out.push_str(&format!("{:02}", tm.tm_hour)),
            Some('M') => out.push_str(&format!("{:02}", tm.tm_min)),
            Some('S') => out.push_str(&format!("{:02}", tm.tm_sec)),
            Some('I') => out.push_str(&format!("{hour12:02}")),
            Some('p') => out.push_str(if tm.tm_hour < 12 { "AM" } else { "PM" }),
            Some('j') => out.push_str(&format!("{:03}", tm.tm_yday + 1)),
            Some('a') => out.push_str(WDAY[wday]),
            Some('A') => out.push_str(WDAY_FULL[wday]),
            Some('b') => out.push_str(MON[mon]),
            Some('B') => out.push_str(MON_FULL[mon]),
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('%') => out.push('%'),
            Some('T') => out.push_str(&format!(
                "{:02}:{:02}:{:02}",
                tm.tm_hour, tm.tm_min, tm.tm_sec
            )),
            Some('R') => out.push_str(&format!("{:02}:{:02}", tm.tm_hour, tm.tm_min)),
            Some('F') => out.push_str(&format!("{}-{:02}-{:02}", year, tm.tm_mon + 1, tm.tm_mday)),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_only() {
        let mut b = AVBPrint::default();
        b.av_bprint_init(0, AV_BPRINT_SIZE_COUNT_ONLY);
        b.av_bprint_append_data(b"hello");
        assert_eq!((b.len(), b.size(), b.as_bytes()), (5, 0, &[][..]));
        assert!(!b.av_bprint_is_complete());
    }

    #[test]
    fn truncated_length_is_kept() {
        let mut b = AVBPrint::default();
        b.av_bprint_init(0, 8);
        b.av_bprint_append_data(b"0123456789");
        assert_eq!(b.len(), 10);
        assert_eq!(b.size(), 8);
        assert_eq!(b.as_bytes(), b"0123456");
        assert!(!b.av_bprint_is_complete());
    }

    #[test]
    fn automatic_holds_1004() {
        let mut b = AVBPrint::default();
        b.av_bprint_init(0, AV_BPRINT_SIZE_AUTOMATIC);
        assert_eq!(b.size_max(), AV_BPRINT_AUTOMATIC_SIZE);
        b.av_bprint_chars(b'x', AV_BPRINT_AUTOMATIC_SIZE - 1);
        assert_eq!(b.len(), AV_BPRINT_AUTOMATIC_SIZE - 1);
        assert!(b.av_bprint_is_complete());
        b.av_bprint_chars(b'y', 1);
        assert_eq!(b.len(), AV_BPRINT_AUTOMATIC_SIZE);
        assert!(!b.av_bprint_is_complete());
    }
}
