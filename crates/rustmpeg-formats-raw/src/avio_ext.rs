//! Small AVIO helpers shared by the MODS, RKA and id RoQ ports.
//!
//! `EofTracked` reproduces C's sticky `AVIOContext.eof_reached` flag: it is set
//! only when a read actually hits EOF (or fails), and cleared by a successful
//! seek. `MemoryIo::avio_eof` is positional, which differs while the cursor
//! sits exactly at the end without a read attempt. The `avio_r*` readers are
//! the usual `libavformat/aviobuf.c` integer helpers (zero at EOF/error).

use rustmpeg_format_core::avio::AvioRead;

/// AVIO view carrying C's `eof_reached` flag.
pub struct EofTracked<'a> {
    io: &'a mut dyn AvioRead,
    eof: &'a mut bool,
}

impl<'a> EofTracked<'a> {
    pub fn new(io: &'a mut dyn AvioRead, eof: &'a mut bool) -> Self {
        Self { io, eof }
    }
}

impl AvioRead for EofTracked<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        match self.io.avio_read(buf) {
            // A short read means the underlying source hit EOF while
            // satisfying the request, so C's fill_buffer already set
            // eof_reached.
            Ok(n) => {
                if n < buf.len() {
                    *self.eof = true;
                }
                Ok(n)
            }
            Err(e) => {
                *self.eof = true;
                Err(e)
            }
        }
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        self.io.avio_read_line(buf)
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let r = self.io.avio_seek(offset, whence);
        if r.is_ok() {
            *self.eof = false;
        }
        r
    }

    fn avio_tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    fn avio_size(&self) -> i64 {
        self.io.avio_size()
    }

    fn avio_eof(&self) -> bool {
        *self.eof
    }
}

/// `avio_r8`: returns 0 at EOF/error.
pub fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl16`.
pub fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    lo | (hi << 8)
}

/// `avio_rl24`.
pub fn avio_rl24(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_r8(io);
    lo | (hi << 16)
}

/// `avio_rl32`.
pub fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
}

/// `avio_rb16`.
#[allow(dead_code)]
pub fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
}

/// `avio_rb32`.
#[allow(dead_code)]
pub fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_rb16(io);
    (hi << 16) | lo
}

/// `avio_skip`: seek when possible, otherwise read and discard.
pub fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}
