//! Small write-side AVIO helpers shared by the RSO and SoX muxers.
//!
//! `AvioWrite` is write-only, so the seek-back trailer updates of
//! `rsoenc.c` / `soxenc.c` are expressed through [`AvioWriteSeek`] (same
//! pattern as the FLAC muxer) and a buffer-patching helper for callers that
//! own the finished file.

use rustmpeg_format_core::avio::{AvioRead, AvioWrite};

/// Seekable write IO: `AvioWrite` plus `avio_seek`. Automatically
/// implemented by types that implement both `AvioWrite` and `AvioRead`
/// (e.g. `MemoryIo`).
pub trait AvioWriteSeek: AvioWrite {
    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32>;
}

impl<T: AvioWrite + AvioRead> AvioWriteSeek for T {
    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        AvioRead::avio_seek(self, offset, whence)
    }
}

fn write_all(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
    let n = io.avio_write(data)?;
    if n == data.len() {
        Ok(())
    } else {
        Err(-5) // AVERROR(EIO): short write
    }
}

/// `avio_wb16`.
pub fn wb16(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    write_all(io, &(v as u16).to_be_bytes())
}

/// `avio_wb32`.
pub fn wb32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    write_all(io, &v.to_be_bytes())
}

/// `avio_wb64`.
pub fn wb64(io: &mut dyn AvioWrite, v: u64) -> Result<(), i32> {
    write_all(io, &v.to_be_bytes())
}

/// `avio_wl32`.
pub fn wl32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    write_all(io, &v.to_le_bytes())
}

/// `avio_wl64`.
pub fn wl64(io: &mut dyn AvioWrite, v: u64) -> Result<(), i32> {
    write_all(io, &v.to_le_bytes())
}

/// `ffio_wfourcc`.
pub fn wfourcc(io: &mut dyn AvioWrite, tag: &[u8; 4]) -> Result<(), i32> {
    write_all(io, tag)
}

/// `ffio_fill(pb, 0, count)`.
pub fn fill_zero(io: &mut dyn AvioWrite, count: usize) -> Result<(), i32> {
    let zeros = [0u8; 64];
    let mut left = count;
    while left > 0 {
        let n = left.min(zeros.len());
        write_all(io, &zeros[..n])?;
        left -= n;
    }
    Ok(())
}
