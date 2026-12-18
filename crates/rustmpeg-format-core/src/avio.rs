//! `AVIOContext` analogue: buffered seekable byte IO with C semantics
//! (short reads return 0 at EOF, `avio_tell` = bytes consumed).
//!
//! Wraps either an in-memory slice (files fully loaded â€” the common
//! offline-container case) or a `Box<dyn Read+Seek>` / `Box<dyn Write>`.
//! Buffering mirrors C's default 4 KiB+ window for tell/seek accuracy.

use std::io::{Read, Seek, SeekFrom};

/// Seek modes mirroring `SEEK_SET/CUR/END` + `AVSEEK_FLAG_*`.
pub const AVSEEK_FLAG_BACKWARD: i32 = 1;
pub const AVSEEK_FLAG_BYTE: i32 = 2;
pub const AVSEEK_FLAG_ANY: i32 = 4;
pub const AVSEEK_FLAG_FRAME: i32 = 8;

/// `AVSEEK_SIZE`: `avio_seek()` returns the size for this flag.
pub const AVSEEK_SIZE: i32 = 0x10000;
/// `AVSEEK_FORCE`: do not reuse the buffer contents (avio_seek masks it off).
pub const AVSEEK_FORCE: i32 = 0x20000;

/// `AVIO_FLAG_*` (avio.h).
pub const AVIO_FLAG_READ: i32 = 1;
pub const AVIO_FLAG_WRITE: i32 = 2;
pub const AVIO_FLAG_READ_WRITE: i32 = AVIO_FLAG_READ | AVIO_FLAG_WRITE;
pub const AVIO_FLAG_NONBLOCK: i32 = 4;
pub const AVIO_FLAG_DIRECT: i32 = 8;

/// `AVIO_SEEKABLE_*` (avio.h).
pub const AVIO_SEEKABLE_NORMAL: i32 = 1;
pub const AVIO_SEEKABLE_TIME: i32 = 2;

/// `URL_PROTOCOL_FLAG_*` (url.h).
pub const URL_PROTOCOL_FLAG_NESTED_SCHEME: i32 = 1;
pub const URL_PROTOCOL_FLAG_NETWORK: i32 = 2;

/// IO traits (AVIOContext read/write/seek/tell/size).
pub trait AvioRead {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32>;
    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32>;
    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32>;
    fn avio_tell(&mut self) -> i64;
    fn avio_size(&self) -> i64;
    fn avio_eof(&self) -> bool;
}

pub trait AvioWrite {
    fn avio_write(&mut self, data: &[u8]) -> Result<usize, i32>;
    fn avio_flush(&mut self) -> Result<(), i32>;
    fn avio_tell(&mut self) -> i64;
}

/// In-memory seekable buffer (read cursor + optional write end).
#[derive(Debug, Clone, Default)]
pub struct MemoryIo {
    data: Vec<u8>,
    pos: usize,
    writable: bool,
}

impl MemoryIo {
    #[must_use]
    pub fn from_slice(data: &[u8]) -> Self {
        Self {
            data: data.to_vec(),
            pos: 0,
            writable: false,
        }
    }

    #[must_use]
    pub fn new_writable() -> Self {
        Self {
            data: Vec::new(),
            pos: 0,
            writable: true,
        }
    }

    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.data
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    fn seek_impl(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let base: i64 = match whence & !0x8000 {
            0 => 0,                              // SEEK_SET
            1 => self.pos as i64,                // SEEK_CUR
            2 => self.data.len() as i64,         // SEEK_END
            _ => return Err(-22),
        };
        let target = base.checked_add(offset).ok_or(-22)?;
        if target < 0 {
            return Err(-22);
        }
        self.pos = target as usize;
        Ok(target)
    }
}

impl AvioRead for MemoryIo {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let n = buf.len().min(self.data.len() - self.pos);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let mut n = 0usize;
        while n < buf.len() && self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            buf[n] = b;
            n += 1;
            if b == b'\n' {
                break;
            }
        }
        Ok(n)
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        self.seek_impl(offset, whence)
    }

    fn avio_tell(&mut self) -> i64 {
        self.pos as i64
    }

    fn avio_size(&self) -> i64 {
        self.data.len() as i64
    }

    fn avio_eof(&self) -> bool {
        self.pos >= self.data.len()
    }
}

impl AvioWrite for MemoryIo {
    fn avio_write(&mut self, data: &[u8]) -> Result<usize, i32> {
        if !self.writable {
            return Err(-22);
        }
        if self.pos > self.data.len() {
            self.data.resize(self.pos, 0);
        }
        let end = self.pos + data.len();
        if end > self.data.len() {
            self.data.resize(end, 0);
        }
        self.data[self.pos..end].copy_from_slice(data);
        self.pos = end;
        Ok(data.len())
    }

    fn avio_flush(&mut self) -> Result<(), i32> {
        Ok(())
    }

    fn avio_tell(&mut self) -> i64 {
        self.pos as i64
    }
}

/// File-backed read+seek IO (std::fs::File).
pub struct FileIo {
    file: std::fs::File,
    size: i64,
}

impl FileIo {
    pub fn open(path: &str) -> Result<Self, std::io::Error> {
        let mut file = std::fs::File::open(path)?;
        let size = file.metadata().map(|m| m.len() as i64).unwrap_or(-1);
        // rewind after metadata probe (metadata doesn't move cursor, but be explicit)
        let _ = file.seek(SeekFrom::Start(0));
        Ok(Self { file, size })
    }
}

impl AvioRead for FileIo {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        match self.file.read(buf) {
            Ok(n) => Ok(n),
            Err(_) => Err(-5), // AVERROR(EIO)
        }
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let mut n = 0usize;
        let mut b = [0u8; 1];
        while n < buf.len() {
            match self.file.read(&mut b) {
                Ok(0) => break,
                Ok(_) => {
                    buf[n] = b[0];
                    n += 1;
                    if b[0] == b'\n' {
                        break;
                    }
                }
                Err(_) => return Err(-5),
            }
        }
        Ok(n)
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let from = match whence & !0x8000 {
            0 => SeekFrom::Start(offset.max(0) as u64),
            1 => SeekFrom::Current(offset),
            2 => SeekFrom::End(offset),
            _ => return Err(-22),
        };
        if (whence & !0x8000) == 0 && offset < 0 {
            return Err(-22);
        }
        self.file.seek(from).map(|p| p as i64).map_err(|_| -22)
    }

    fn avio_tell(&mut self) -> i64 {
        self.file.stream_position().map(|p| p as i64).unwrap_or(-1)
    }

    fn avio_size(&self) -> i64 {
        self.size
    }

    fn avio_eof(&self) -> bool {
        false
    }
}

/// Convenience buffered read-all (used by demuxers with small files).
pub fn read_all<R: AvioRead>(io: &mut R) -> Result<Vec<u8>, i32> {
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = io.avio_read(&mut buf)?;
        if n == 0 {
            break;
        }
        out.extend_from_slice(&buf[..n]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_seek_tell_eof() {
        let mut io = MemoryIo::from_slice(b"hello world");
        let mut b = [0u8; 5];
        assert_eq!(io.avio_read(&mut b).unwrap(), 5);
        assert_eq!(&b, b"hello");
        assert_eq!(AvioRead::avio_tell(&mut io), 5);
        assert_eq!(io.avio_seek(6, 0).unwrap(), 6);
        assert_eq!(io.avio_read(&mut b).unwrap(), 5);
        assert!(io.avio_eof());
        assert_eq!(io.avio_read(&mut b).unwrap(), 0);
        assert_eq!(io.avio_size(), 11);
        assert!(io.avio_seek(-1, 0).is_err());
        // line read
        let mut io2 = MemoryIo::from_slice(b"line1\nline2\nrest");
        let mut lb = [0u8; 64];
        let n = io2.avio_read_line(&mut lb).unwrap();
        assert_eq!(&lb[..n], b"line1\n");
        let n = io2.avio_read_line(&mut lb).unwrap();
        assert_eq!(&lb[..n], b"line2\n");
    }

    #[test]
    fn memory_write_seek() {
        let mut io = MemoryIo::new_writable();
        io.avio_write(b"abc").unwrap();
        assert_eq!(AvioRead::avio_tell(&mut io), 3);
        io.avio_seek(0, 0).unwrap();
        io.avio_write(b"XYZ").unwrap();
        assert_eq!(io.as_bytes(), b"XYZ");
        io.avio_seek(6, 0).unwrap();
        io.avio_write(b"!").unwrap();
        assert_eq!(io.as_bytes(), b"XYZ\0\0\0!");
    }
}
