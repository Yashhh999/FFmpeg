//! POSIX errno values used by the AVIO/URL ports.
//!
//! FFmpeg's C code spells errors as `AVERROR(Exxx)`. The numbers are the
//! asm-generic (Linux) values, the same table `rustmpeg-util`'s error
//! descriptions use; the port therefore has one platform-independent set of
//! codes even when built on Windows. `std::io::Error` values are mapped onto
//! these codes by [`from_io_error`].

pub const ENOENT: i32 = 2;
pub const EINTR: i32 = 4;
pub const EIO: i32 = 5;
pub const EBADF: i32 = 9;
pub const EAGAIN: i32 = 11;
pub const ENOMEM: i32 = 12;
pub const EACCES: i32 = 13;
pub const EEXIST: i32 = 17;
pub const EINVAL: i32 = 22;
pub const EPIPE: i32 = 32;
pub const ERANGE: i32 = 34;
pub const ENOSYS: i32 = 38;
pub const ETIMEDOUT: i32 = 110;

/// Map a `std::io::Error` to the POSIX errno the C code would have observed.
///
/// `raw_os_error()` is only trusted when the platform is a Unix (where the
/// numbers are the POSIX ones); on Windows the `ErrorKind` mapping is used so
/// the port keeps the reference platform's codes.
#[must_use]
pub fn from_io_error(err: &std::io::Error) -> i32 {
    if cfg!(unix) {
        if let Some(raw) = err.raw_os_error() {
            return raw;
        }
    }
    match err.kind() {
        std::io::ErrorKind::NotFound => ENOENT,
        std::io::ErrorKind::PermissionDenied => EACCES,
        std::io::ErrorKind::InvalidInput | std::io::ErrorKind::InvalidData => EINVAL,
        std::io::ErrorKind::BrokenPipe => EPIPE,
        std::io::ErrorKind::TimedOut => ETIMEDOUT,
        std::io::ErrorKind::AlreadyExists => EEXIST,
        _ => EIO,
    }
}
