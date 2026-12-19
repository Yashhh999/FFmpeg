//! `libavutil/file_open.c` + `file_open.h` (release/9.1) port: UTF-8 aware
//! `open()` wrappers and temporary-file creation.
//!
//! API mapping vs the C header:
//! * `avpriv_open()` returns a [`std::fs::File`] instead of a raw `int` fd;
//!   the POSIX `O_*` flag bits below select the same access mode, create/
//!   exclusive/truncate/append behaviour, and `mode` is applied on Unix
//!   (`OpenOptionsExt`) and ignored on Windows, as MSVCRT mostly ignores it.
//! * `avpriv_fopen_utf8()` returns a [`std::fs::File`] instead of `FILE *`
//!   after the same literal mode-string switch (`r`/`w`/`a`, then `+`/`b`,
//!   anything else is `EINVAL`).
//! * `avpriv_tempfile()` returns `(File, PathBuf)`; `mkstemp`'s `XXXXXX`
//!   suffix is a random 6-character alphanumeric token.
//!
//! On Windows C converts the UTF-8 name to wide characters (`_wsopen`); Rust
//! `Path`/`str` file APIs are already Unicode, so that layer disappears.
//! `O_CLOEXEC`/`O_NOINHERIT` are no-ops (Rust opens non-inheritable handles).
//! Errors are the negative `AVERROR(errno)` values: `std::io::Error` is
//! mapped to the POSIX errno table used across this port, so the codes stay
//! platform independent.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::error::averror;
use crate::log::{av_log, AV_LOG_ERROR};
use crate::opt::{AVClass, OptObject};

// POSIX errno values (the table `rustmpeg-util`'s error strings describe).
pub const ENOENT: i32 = 2;
pub const EIO: i32 = 5;
pub const EBADF: i32 = 9;
pub const ENOMEM: i32 = 12;
pub const EACCES: i32 = 13;
pub const EEXIST: i32 = 17;
pub const EINVAL: i32 = 22;
pub const ENOSPC: i32 = 28;
pub const EPIPE: i32 = 32;
pub const ERANGE: i32 = 34;
pub const ENOSYS: i32 = 38;

/// `LIBAVUTIL_VERSION_INT` of release/9.1 (61.19.100): classes compare
/// against it before honouring `log_level_offset_offset`.
pub const LIBAVUTIL_VERSION_INT: i32 = (61 << 16) | (19 << 8) | 100;

// POSIX <fcntl.h> bits (the C file includes the platform's fcntl.h; callers
// only test bits, so the values are our own contract).
pub const O_RDONLY: i32 = 0;
pub const O_WRONLY: i32 = 1;
pub const O_RDWR: i32 = 2;
pub const O_CREAT: i32 = 0o100;
pub const O_EXCL: i32 = 0o200;
pub const O_TRUNC: i32 = 0o1000;
pub const O_APPEND: i32 = 0o2000;
/// No binary/text distinction in Rust (both platforms open binary here).
pub const O_BINARY: i32 = 0;
pub const O_CLOEXEC: i32 = 0;
pub const O_NOINHERIT: i32 = 0;

/// Map a `std::io::Error` to the POSIX errno the C code would have seen.
///
/// Same policy as `rustmpeg-format-core`'s errno module: raw OS errors are
/// only trusted on Unix; on Windows the `ErrorKind` is mapped so the port
/// keeps POSIX numbers.
#[must_use]
pub fn from_io_error(err: &io::Error) -> i32 {
    if cfg!(unix) {
        if let Some(raw) = err.raw_os_error() {
            return raw;
        }
    }
    match err.kind() {
        io::ErrorKind::NotFound => ENOENT,
        io::ErrorKind::PermissionDenied => EACCES,
        io::ErrorKind::InvalidInput | io::ErrorKind::InvalidData => EINVAL,
        io::ErrorKind::BrokenPipe => EPIPE,
        io::ErrorKind::TimedOut => 110, // ETIMEDOUT
        io::ErrorKind::AlreadyExists => EEXIST,
        io::ErrorKind::OutOfMemory => ENOMEM,
        _ => EIO,
    }
}

/// The `FileLogContext` class of file_open.c: `log_offset` lives at offset 4
/// and `av_log` adds it to the level (for levels >= AV_LOG_FATAL).
#[must_use]
pub fn file_log_ctx(class_name: &'static str, log_offset: i32) -> OptObject {
    let class = AVClass {
        class_name,
        version: LIBAVUTIL_VERSION_INT,
        log_level_offset_offset: 4,
        ..AVClass::new(class_name)
    };
    let mut obj = OptObject::with_size(Arc::new(class), 8);
    obj.set_log_level_offset(log_offset);
    obj
}

/// `int avpriv_open(const char *filename, int flags, ...)`.
///
/// `mode` is the variadic `mode_t` argument (only used with `O_CREAT`).
pub fn avpriv_open(filename: &str, flags: i32, mode: u32) -> Result<File, i32> {
    let mut opts = OpenOptions::new();

    let access = flags & (O_RDONLY | O_WRONLY | O_RDWR);
    match access {
        O_RDONLY => {
            opts.read(true);
        }
        O_WRONLY => {
            opts.write(true);
        }
        O_RDWR => {
            opts.read(true);
            opts.write(true);
        }
        _ => return Err(averror(EINVAL)), // O_ACCMODE == 3 is invalid
    }

    let create = flags & O_CREAT != 0;
    let exclusive = flags & O_EXCL != 0;
    let truncate = flags & O_TRUNC != 0;
    let append = flags & O_APPEND != 0;

    #[cfg(unix)]
    let set_mode = |opts: &mut OpenOptions| {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(mode);
    };
    #[cfg(not(unix))]
    let set_mode = |_opts: &mut OpenOptions| {
        let _ = mode;
    };

    if create && access == O_RDONLY {
        // C can open(O_RDONLY|O_CREAT); OpenOptions cannot, so create the
        // file with a write handle first (same mode/exclusive rules) and
        // reopen it read-only below.
        let mut create_opts = OpenOptions::new();
        create_opts.write(true);
        if exclusive {
            create_opts.create_new(true);
        } else {
            create_opts.create(true);
        }
        if truncate {
            create_opts.truncate(true);
        }
        set_mode(&mut create_opts);
        create_opts
            .open(filename)
            .map_err(|e| averror(from_io_error(&e)))?;
    } else {
        if create {
            if exclusive {
                opts.create_new(true);
            } else {
                opts.create(true);
            }
        }
        if truncate {
            opts.truncate(true);
        }
        if append && access != O_RDONLY {
            opts.append(true);
        }
        set_mode(&mut opts);
    }

    opts.open(filename).map_err(|e| averror(from_io_error(&e)))
}

/// `FILE *avpriv_fopen_utf8(const char *path, const char *mode)`.
///
/// The C mode parser is kept literally; `NULL` with `errno = EINVAL` becomes
/// `Err(EINVAL)`.
pub fn avpriv_fopen_utf8(path: &str, mode: &str) -> Result<File, i32> {
    let mut chars = mode.chars();
    let mut access = match chars.next() {
        Some('r') => O_RDONLY,
        Some('w') => O_CREAT | O_WRONLY | O_TRUNC,
        Some('a') => O_CREAT | O_WRONLY | O_APPEND,
        _ => return Err(averror(EINVAL)),
    };
    for m in chars {
        match m {
            '+' => {
                access &= !(O_RDONLY | O_WRONLY);
                access |= O_RDWR;
            }
            'b' => {
                // O_BINARY is 0 in this port: no text/binary distinction.
                access |= O_BINARY;
            }
            _ => return Err(averror(EINVAL)),
        }
    }
    avpriv_open(path, access, 0o666)
}

/// `mkstemp()`'s random `XXXXXX`: 6 characters from `[a-zA-Z0-9]`.
fn random_suffix() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    const CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

    let mut s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
        ^ u64::from(std::process::id());
    s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(COUNTER.fetch_add(1, Ordering::Relaxed));
    (0..6)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            CHARS[((s >> 33) as usize) % CHARS.len()] as char
        })
        .collect()
}

/// `int avpriv_tempfile(const char *prefix, char **filename, int log_offset,
///                     void *log_ctx)`.
///
/// Returns the open file and its name. Like C it first tries the system
/// temporary directory and then the current directory (the `_WIN32` retry).
pub fn avpriv_tempfile(prefix: &str, log_offset: i32) -> Result<(File, PathBuf), i32> {
    let ctx = file_log_ctx("TEMPFILE", log_offset);
    let mut last_name = PathBuf::new();
    let mut last_err = EIO;

    for dir in [std::env::temp_dir(), PathBuf::from(".")] {
        for _ in 0..100 {
            let candidate = dir.join(format!("{prefix}{}", random_suffix()));
            let mut opts = OpenOptions::new();
            opts.read(true).write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                // mkstemp creates the file 0600.
                opts.mode(0o600);
            }
            match opts.open(&candidate) {
                Ok(file) => return Ok((file, candidate)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    last_name = candidate;
                    continue;
                }
                Err(e) => {
                    last_err = from_io_error(&e);
                    last_name = candidate;
                    break;
                }
            }
        }
    }

    av_log(
        Some(&ctx),
        AV_LOG_ERROR,
        &format!(
            "ff_tempfile: Cannot open temporary file {}\n",
            last_name.display()
        ),
    );
    Err(averror(last_err))
}
