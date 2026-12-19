//! `libavutil/file.c` + `file.h` (release/9.1) port: whole-file mapping helpers.
//!
//! API mapping vs the C header:
//! * `av_file_map()` returns `Result<Vec<u8>, i32>` (the `uint8_t **bufptr` /
//!   `size_t *size` out-parameters become the vector). An empty file is
//!   `Ok(vec![])`, matching C's success with `*bufptr = NULL, *size = 0`.
//! * `av_file_unmap()` takes the buffer back and releases it; like C it does
//!   nothing when `size == 0` or the pointer is NULL (an empty vector).
//! * `av_file_map_shared()`/`av_file_unmap_shared()` take the [`File`]
//!   explicitly: safe Rust cannot create a memory mapping, so the region is
//!   read eagerly (extending the file to `size` like the C shared mapping
//!   does) and written back on unmap. The final file contents are those of a
//!   real shared mapping; intermediate cross-process visibility is not.
//!
//! This is the `HAVE_MAPVIEWOFFILE` platform path in C (Windows); the private
//! mapping is replaced by a read into an owned buffer, which is byte-identical
//! to the `!HAVE_MMAP` branch but without the unchecked short-read.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};

use crate::error::{av_err2str, averror};
use crate::file_open::{avpriv_open, file_log_ctx, from_io_error, EINVAL, O_RDONLY};
use crate::log::{av_log, AV_LOG_ERROR};

/// `int av_file_map(const char *filename, uint8_t **bufptr, size_t *size,
///                  int log_offset, void *log_ctx)`.
pub fn av_file_map(filename: &str, log_offset: i32) -> Result<Vec<u8>, i32> {
    let ctx = file_log_ctx("FILE", log_offset);

    let mut file = avpriv_open(filename, O_RDONLY, 0).map_err(|err| {
        av_log(
            Some(&ctx),
            AV_LOG_ERROR,
            &format!("Cannot read file '{filename}': {}\n", av_err2str(err)),
        );
        err
    })?;

    let metadata = file.metadata().map_err(|e| {
        let err = averror(from_io_error(&e));
        av_log(
            Some(&ctx),
            AV_LOG_ERROR,
            &format!("Error occurred in fstat(): {}\n", av_err2str(err)),
        );
        err
    })?;

    let file_size = metadata.len();
    // st_size > SIZE_MAX can only happen on 32-bit platforms.
    if file_size > usize::MAX as u64 {
        av_log(
            Some(&ctx),
            AV_LOG_ERROR,
            &format!("File size for file '{filename}' is too big\n"),
        );
        return Err(averror(EINVAL));
    }
    let size = file_size as usize;
    if size == 0 {
        return Ok(Vec::new());
    }

    // map_file(): private read-only view of the first size bytes.
    let mut buf = vec![0u8; size];
    if let Err(e) = file.read_exact(&mut buf) {
        let err = averror(from_io_error(&e));
        av_log(
            Some(&ctx),
            AV_LOG_ERROR,
            &format!("Cannot map file '{filename}': {}\n", av_err2str(err)),
        );
        return Err(err);
    }
    Ok(buf)
}

/// `void av_file_unmap(uint8_t *bufptr, size_t size)`.
///
/// Like C it does nothing for `size == 0` or an empty buffer; otherwise the
/// buffer is released (left empty).
pub fn av_file_unmap(bufptr: &mut Vec<u8>, size: usize) {
    if size == 0 || bufptr.is_empty() {
        return;
    }
    *bufptr = Vec::new();
}

/// `int av_file_map_shared(int fd, size_t size, void **bufptr)`.
///
/// See the module docs for the safe-Rust approximation: the file is extended
/// to `size` when shorter and the bytes are read into a buffer that
/// [`av_file_unmap_shared`] writes back.
pub fn av_file_map_shared(file: &mut File, size: usize) -> Result<Vec<u8>, i32> {
    if size == 0 {
        return Err(averror(EINVAL));
    }

    let current_len = file
        .metadata()
        .map_err(|e| averror(from_io_error(&e)))?
        .len();
    if current_len < size as u64 {
        // The Windows mapping object extends the file to the mapped size.
        file.set_len(size as u64)
            .map_err(|e| averror(from_io_error(&e)))?;
    }

    let mut buf = vec![0u8; size];
    file.seek(SeekFrom::Start(0))
        .map_err(|e| averror(from_io_error(&e)))?;
    file.read_exact(&mut buf)
        .map_err(|e| averror(from_io_error(&e)))?;
    Ok(buf)
}

/// `void av_file_unmap_shared(void *bufptr, size_t size)`.
///
/// Writes the buffer back to `file` (the safe-Rust stand-in for unmapping;
/// see the module docs). Only `bufptr[..size]` is written.
pub fn av_file_unmap_shared(file: &mut File, bufptr: &[u8], size: usize) -> Result<(), i32> {
    if size == 0 || bufptr.is_empty() {
        return Ok(());
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|e| averror(from_io_error(&e)))?;
    file.write_all(&bufptr[..size.min(bufptr.len())])
        .map_err(|e| averror(from_io_error(&e)))?;
    file.flush().map_err(|e| averror(from_io_error(&e)))?;
    Ok(())
}
