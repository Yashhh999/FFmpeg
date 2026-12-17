//! `AVIOContext` read helper mirroring aviobuf.c semantics on top of the
//! workspace `AvioRead` trait: `avio_r8/rl16/rl32/rl64`, `avio_read`,
//! `ffio_read_size`, `ff_get_guid`, `avio_skip`, `avio_seek`, `avio_feof` and
//! `avio_get_str16le`.

use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_util::AVERROR_EOF;

use crate::asf::put_utf8_guarded;
use crate::guid::AsfGuid;

/// `AVERROR(EINVAL)` in this repo's Linux-errno convention.
pub const AVERROR_EINVAL: i32 = rustmpeg_util::averror(22);

/// Reader state: the wrapped IO plus AVIO's sticky EOF/error bookkeeping.
pub struct AsfReader<'a> {
    pub io: &'a mut dyn AvioRead,
    eof_reached: bool,
    error: i32,
}

impl<'a> AsfReader<'a> {
    pub fn new(io: &'a mut dyn AvioRead) -> Self {
        Self {
            io,
            eof_reached: false,
            error: 0,
        }
    }

    /// `avio_r8` - returns 0 at EOF and records it.
    pub fn r8(&mut self) -> i32 {
        let mut b = [0u8; 1];
        match self.io.avio_read(&mut b) {
            Ok(1) => i32::from(b[0]),
            Ok(_) => {
                self.eof_reached = true;
                0
            }
            Err(e) => {
                self.eof_reached = true;
                self.error = e;
                0
            }
        }
    }

    pub fn rl16(&mut self) -> u16 {
        u16::from(self.r8() as u8) | (u16::from(self.r8() as u8) << 8)
    }

    pub fn rl32(&mut self) -> u32 {
        u32::from(self.rl16()) | (u32::from(self.rl16()) << 16)
    }

    pub fn rl64(&mut self) -> u64 {
        u64::from(self.rl32()) | (u64::from(self.rl32()) << 32)
    }

    /// `avio_read` - fills as much as the protocol provides; returns
    /// `AVERROR_EOF` when nothing could be read at EOF, else the byte count.
    pub fn read(&mut self, buf: &mut [u8]) -> i32 {
        let size1 = buf.len();
        let mut off = 0usize;
        while off < buf.len() {
            match self.io.avio_read(&mut buf[off..]) {
                Ok(0) => {
                    self.eof_reached = true;
                    break;
                }
                Ok(n) => off += n,
                Err(e) => {
                    self.eof_reached = true;
                    self.error = e;
                    break;
                }
            }
        }
        if size1 == off {
            if self.error != 0 {
                return self.error;
            }
            if self.feof() {
                return AVERROR_EOF;
            }
        }
        off as i32
    }

    /// `ffio_read_size`: exactly `buf.len()` bytes or an error
    /// (`AVERROR_EOF` on a short read).
    pub fn read_size(&mut self, buf: &mut [u8]) -> i32 {
        let ret = self.read(buf);
        if ret != buf.len() as i32 {
            if ret < 0 {
                return ret;
            }
            return AVERROR_EOF;
        }
        ret
    }

    /// `ff_get_guid`: on error the destination is zeroed and the error
    /// returned.
    pub fn guid(&mut self) -> Result<AsfGuid, i32> {
        let mut g: AsfGuid = [0; 16];
        let ret = self.read_size(&mut g);
        if ret < 0 {
            return Err(ret);
        }
        Ok(g)
    }

    /// `ff_get_guid` ignoring the return value (destination zeroed on error).
    pub fn guid_or_zero(&mut self) -> AsfGuid {
        self.guid().unwrap_or([0; 16])
    }

    pub fn skip(&mut self, n: i64) {
        let _ = self.seek(n, 1);
    }

    pub fn seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let res = self.io.avio_seek(offset, whence);
        if res.is_ok() {
            self.eof_reached = false;
        }
        res
    }

    pub fn tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    pub fn size(&self) -> i64 {
        self.io.avio_size()
    }

    /// `avio_feof` (sticky flag; a successful seek clears it).
    pub fn feof(&mut self) -> bool {
        self.eof_reached
    }

    /// Sticky error recorded by the last failing read (`pb->error`).
    pub fn error(&self) -> i32 {
        self.error
    }

    /// `avio_get_str16le`: read at most `maxlen` bytes of UTF-16LE into a
    /// string of at most `buflen` bytes (NUL excluded), returning the number
    /// of 16-bit bytes consumed (`ret` in aviobuf.c).
    pub fn get_str16le(&mut self, maxlen: i32, buflen: usize) -> (String, i32) {
        let mut q: Vec<u8> = Vec::new();
        let mut ret: i32 = 0;
        if buflen == 0 {
            return (String::new(), AVERROR_EINVAL);
        }
        while ret + 1 < maxlen {
            // GET_UTF16(ch, (ret += 2) <= maxlen ? avio_rl16(pb) : 0, break;)
            ret += 2;
            let mut val: u32 = if ret <= maxlen {
                u32::from(self.rl16())
            } else {
                0
            };
            let hi = val.wrapping_sub(0xD800);
            if hi < 0x800 {
                ret += 2;
                let second: u32 = if ret <= maxlen {
                    u32::from(self.rl16())
                } else {
                    0
                };
                val = second.wrapping_sub(0xDC00);
                if val > 0x3FF || hi > 0x3FF {
                    break;
                }
                val = val.wrapping_add((hi << 10) + 0x10000);
            }
            if val == 0 {
                break;
            }
            put_utf8_guarded(val, &mut q, buflen);
        }
        (String::from_utf8_lossy(&q).into_owned(), ret)
    }
}
