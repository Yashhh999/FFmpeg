//! `libavformat/aviobuf.c` + the `AVIOContext` half of `libavformat/avio.c`.
//!
//! Literal port of release/9.1. The C `AVIOContext`/`FFIOContext` pair is one
//! [`AVIOContext<O>`] struct here: C keeps private fields in `FFIOContext`
//! (the public `AVIOContext` is its first member and `ffiocontext()` casts
//! between them); Rust has no such layout trick, so the two are merged and the
//! `FFIOContext` fields are documented as such.
//!
//! # Rust model
//!
//! * C pointers into the buffer are byte offsets (`buf_ptr`, `buf_end`,
//!   `buf_ptr_max`, `checksum_ptr`); `buffer` is a `Vec<u8>` whose length is
//!   always `buffer_size`.
//! * The `opaque` `void *` is the generic parameter `O`; the packet callbacks
//!   are boxed `FnMut`s receiving `&mut O`, exactly the C signatures.
//! * `read_packet`/`write_packet`/`seek` can be `None` like the C NULL
//!   function pointers.
//! * Functions taking `AVIOContext *` take `&mut self`; the C NULL checks on
//!   the context itself cannot happen in safe Rust (documented per function).
//! * `av_malloc` failure paths (`AVERROR(ENOMEM)`) are not modellable: `Vec`
//!   allocation aborts on OOM. The paths that *react* to an already failed
//!   allocation are kept.
//!
//! Everything else keeps the C control flow, including the EOF/error latch:
//! `eof_reached` is sticky until `avio_feof()` clears it and retries
//! `fill_buffer()`, and `error == AVERROR(EAGAIN)` is cleared on the next fill
//! while any other error stays latched.
//!
//! # Traps kept from C
//!
//! * `retry_transfer_wrapper()` (url.rs) loops forever if a protocol returns
//!   0 for a non-empty request without EAGAIN/EOF. Built-in protocols map a
//!   zero read to `AVERROR_EOF` exactly like `file.c` does.
//! * `avio_read()`'s direct path has the same property: a `read_packet`
//!   returning 0 forever spins (upstream relies on `max_packet_size`
//!   protocols never doing that).
//! * `avio_get_str()` does not consume the terminating NUL when `maxlen`
//!   bytes were read first; the next call returns 1 for that NUL.
//! * `avio_get_str16le/be()` return value counts `ret += 2` per code unit even
//!   when a surrogate's second unit lies past `maxlen`, so it can exceed
//!   `maxlen`; it also does not skip the rest of the string.
//! * `ffio_read_leb()` keeps only the first five 7-bit groups (later ones are
//!   read and discarded) and consumes at most eight bytes.
//! * `ffio_write_lines()` advances past `len + 1` input bytes for the last
//!   line even when no line break was found.
//! * Seeking within the buffer clears `eof_reached` even when no I/O happens.
//!
//! # Ported with a Rust model
//!
//! * `ffio_copy_url_options()`: C queries the AVIOContext/URLContext
//!   `AVOption` fields with `av_opt_get(..., AV_OPT_SEARCH_CHILDREN)`. The
//!   port has no `AVClass` on the AVIO context, so those option values live
//!   in [`AVIOContext::url_opts`] (ordered name/value pairs, first match wins
//!   - the same lookup order the C option tree gives).
//! * `ffio_rewind_with_probe_data()`: the C `unsigned char **bufp` probe
//!   allocation is a `&mut Vec<u8>`; on success it is moved into the context
//!   (C aliases it as `s->buffer`, so the caller must not free it either).
//!   On the C error paths the buffer is freed, modelled by emptying the Vec.
//! * `ffio_write_lines()`: `ending == NULL` is `None`; `size < 0` means the C
//!   `strlen(buf)`, i.e. the length up to the first NUL.
//! * `avio_get_str16le/be()`: the `GET_UTF16`/`PUT_UTF8` macros of
//!   `libavutil/common.h` are expanded literally, including the `ret` side
//!   effects of the `GET_16BIT` expression and the guarded UTF-8 store.
//!
//! Allocation failure paths (`AVERROR(ENOMEM)` from `av_malloc`) are still not
//! representable: `Vec` aborts on OOM.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::return_self_not_must_use
)]

use std::fmt;

use rustmpeg_util::bprint::AVBPrint;
use rustmpeg_util::char::av_log2;
use rustmpeg_util::crc::{AvCrcId, av_crc, av_crc_get_table};
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_INVALIDDATA, averror};
use rustmpeg_util::opt::{AV_DICT_DONT_STRDUP_VAL, AVDictionary, av_dict_set};

use crate::avio::{
    AVIO_FLAG_READ, AVIO_FLAG_WRITE, AVIO_SEEKABLE_NORMAL, AVSEEK_FORCE, AVSEEK_SIZE,
};
use crate::errno;

/// `IO_BUFFER_SIZE` (aviobuf.c / avio.c).
pub const IO_BUFFER_SIZE: i32 = 32768;
/// `SHORT_SEEK_THRESHOLD`.
pub const SHORT_SEEK_THRESHOLD: i32 = 32768;
/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
pub const AV_INPUT_BUFFER_PADDING_SIZE: i32 = 64;
/// `NETWORK_IO_BUFFER_SIZE` (avio.c).
pub const NETWORK_IO_BUFFER_SIZE: i32 = 262144;
/// `SEEK_SET`/`SEEK_CUR`/`SEEK_END` as passed to seek callbacks.
pub const SEEK_SET: i32 = 0;
pub const SEEK_CUR: i32 = 1;
pub const SEEK_END: i32 = 2;

/// `AVIO_DATA_MARKER_*` (avio.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AVIODataMarkerType {
    #[default]
    Unknown,
    Header,
    SyncPoint,
    BoundaryPoint,
    Trailer,
    FlushPoint,
}

impl AVIODataMarkerType {
    /// Numeric value in upstream `enum AVIODataMarkerType`.
    #[must_use]
    pub const fn as_i32(self) -> i32 {
        match self {
            Self::Unknown => 0,
            Self::Header => 1,
            Self::SyncPoint => 2,
            Self::BoundaryPoint => 3,
            Self::Trailer => 4,
            Self::FlushPoint => 5,
        }
    }
}

/// `FFBPrintReadStringMode` (aviobuf.c): stop at NUL only, or at NUL/CR/LF.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FFBPrintReadStringMode {
    String = 0,
    Line = 1,
}

/// `int (*read_packet)(void *opaque, uint8_t *buf, int buf_size)`.
pub type ReadPacketFn<O> = Box<dyn FnMut(&mut O, &mut [u8]) -> i32>;
/// `int (*write_packet)(void *opaque, const uint8_t *buf, int buf_size)`.
pub type WritePacketFn<O> = Box<dyn FnMut(&mut O, &[u8]) -> i32>;
/// `int64_t (*seek)(void *opaque, int64_t offset, int whence)`.
pub type SeekFn<O> = Box<dyn FnMut(&mut O, i64, i32) -> i64>;
/// `int (*write_data_type)(void *opaque, const uint8_t *buf, int buf_size,
/// enum AVIODataMarkerType type, int64_t time)`.
pub type WriteDataTypeFn<O> = Box<dyn FnMut(&mut O, &[u8], AVIODataMarkerType, i64) -> i32>;
/// `int (*read_pause)(void *opaque, int pause)`.
pub type ReadPauseFn<O> = Box<dyn FnMut(&mut O, i32) -> i32>;
/// `int64_t (*read_seek)(void *opaque, int stream_index, int64_t timestamp, int flags)`.
pub type ReadSeekFn<O> = Box<dyn FnMut(&mut O, i32, i64, i32) -> i64>;
/// `unsigned long (*update_checksum)(unsigned long c, const uint8_t *p, unsigned int len)`.
/// The C `unsigned long` is modelled as `u32` (the AVCRC word).
pub type UpdateChecksumFn = fn(u32, &[u8]) -> u32;

/// `AVIOContext` merged with its private `FFIOContext` tail.
pub struct AVIOContext<O = ()> {
    // ---- AVIOContext (public fields) ----
    pub buffer: Vec<u8>,
    pub buffer_size: i32,
    pub buf_ptr: usize,
    pub buf_end: usize,
    pub buf_ptr_max: usize,
    pub opaque: O,
    pub read_packet: Option<ReadPacketFn<O>>,
    pub write_packet: Option<WritePacketFn<O>>,
    pub seek: Option<SeekFn<O>>,
    pub pos: i64,
    /// `int eof_reached` in C.
    pub eof_reached: bool,
    /// Latched error (`AVERROR_*`), 0 when none.
    pub error: i32,
    pub write_flag: bool,
    pub seekable: i32,
    /// `int direct`.
    pub direct: bool,
    pub max_packet_size: i32,
    pub min_packet_size: i32,
    pub protocol_whitelist: Option<String>,
    pub protocol_blacklist: Option<String>,
    pub read_pause: Option<ReadPauseFn<O>>,
    pub read_seek: Option<ReadSeekFn<O>>,
    pub write_data_type: Option<WriteDataTypeFn<O>>,
    pub ignore_boundary_point: bool,
    pub checksum: u32,
    pub checksum_ptr: usize,
    pub update_checksum: Option<UpdateChecksumFn>,

    // ---- FFIOContext (private in C) ----
    /// Original buffer size before probe data grew it.
    pub orig_buffer_size: i32,
    /// Threshold below which `avio_seek()` skips instead of seeking.
    pub short_seek_threshold: i32,
    /// Maximum allowed position for `ffio_limit()`, -1 disables.
    pub maxsize: i64,
    /// `short_seek_get` callback (URLContext: `ffurl_get_short_seek`).
    pub short_seek_get: Option<fn(&mut O) -> i32>,
    pub current_type: AVIODataMarkerType,
    pub last_time: i64,
    pub bytes_read: i64,
    pub bytes_written: i64,
    pub seek_count: i32,
    pub writeout_count: i32,
    pub written_output_size: i64,

    // ---- Rust model of AVIOContext/URLContext AVOptions ----
    /// `AVOption` values of the `AVIOContext` and of its `URLContext` child
    /// (`headers`, `user_agent`, `cookies`, `http_proxy`, `referer`,
    /// `rw_timeout`, `icy`, `prefer_libcurl`), consulted by
    /// [`AVIOContext::ffio_copy_url_options`]. C reaches them with
    /// `av_opt_get(pb, name, AV_OPT_SEARCH_CHILDREN, ...)`; the port keeps an
    /// ordered name/value list where the first match wins, mirroring the
    /// option-tree lookup order.
    pub url_opts: Vec<(String, String)>,
}

impl<O> AVIOContext<O> {
    /// `ffio_init_context()`: build a context over `buffer`.
    ///
    /// `buffer` is resized to `buffer_size` (the C contract is that the
    /// caller passes an allocation of exactly that size).
    pub fn ffio_init_context(
        mut buffer: Vec<u8>,
        buffer_size: i32,
        write_flag: bool,
        opaque: O,
        read_packet: Option<ReadPacketFn<O>>,
        write_packet: Option<WritePacketFn<O>>,
        seek: Option<SeekFn<O>>,
    ) -> Self {
        if buffer_size >= 0 {
            buffer.resize(buffer_size as usize, 0);
        }
        let seekable = if seek.is_some() {
            AVIO_SEEKABLE_NORMAL
        } else {
            0
        };
        let mut s = Self {
            buffer,
            buffer_size,
            buf_ptr: 0,
            buf_end: 0,
            buf_ptr_max: 0,
            opaque,
            read_packet,
            write_packet,
            seek,
            pos: 0,
            eof_reached: false,
            error: 0,
            write_flag: false,
            seekable,
            direct: false,
            max_packet_size: 0,
            min_packet_size: 0,
            protocol_whitelist: None,
            protocol_blacklist: None,
            read_pause: None,
            read_seek: None,
            write_data_type: None,
            ignore_boundary_point: false,
            checksum: 0,
            checksum_ptr: 0,
            update_checksum: None,
            orig_buffer_size: buffer_size,
            short_seek_threshold: SHORT_SEEK_THRESHOLD,
            maxsize: 0,
            short_seek_get: None,
            current_type: AVIODataMarkerType::Unknown,
            last_time: i64::MIN,
            bytes_read: 0,
            bytes_written: 0,
            seek_count: 0,
            writeout_count: 0,
            written_output_size: 0,
            url_opts: Vec::new(),
        };
        s.url_resetbuf(if write_flag {
            AVIO_FLAG_WRITE
        } else {
            AVIO_FLAG_READ
        });
        if s.read_packet.is_none() && !write_flag {
            s.pos = i64::from(buffer_size);
            s.buf_end = buffer_size.max(0) as usize;
        }
        s
    }

    /// `avio_alloc_context()` (allocation failure is not representable).
    pub fn avio_alloc_context(
        buffer: Vec<u8>,
        buffer_size: i32,
        write_flag: bool,
        opaque: O,
        read_packet: Option<ReadPacketFn<O>>,
        write_packet: Option<WritePacketFn<O>>,
        seek: Option<SeekFn<O>>,
    ) -> Self {
        Self::ffio_init_context(
            buffer,
            buffer_size,
            write_flag,
            opaque,
            read_packet,
            write_packet,
            seek,
        )
    }

    /// `url_resetbuf()`.
    fn url_resetbuf(&mut self, flags: i32) {
        debug_assert!(flags == AVIO_FLAG_WRITE || flags == AVIO_FLAG_READ);
        if flags & AVIO_FLAG_WRITE != 0 {
            self.buf_end = self.buffer_size.max(0) as usize;
            self.write_flag = true;
        } else {
            self.buf_end = 0;
            self.write_flag = false;
        }
    }

    /// `set_buf_size()`.
    fn set_buf_size(&mut self, buf_size: i32) -> i32 {
        self.buffer = vec![0; buf_size.max(0) as usize];
        self.orig_buffer_size = buf_size;
        self.buffer_size = buf_size;
        self.buf_ptr = 0;
        self.buf_ptr_max = 0;
        self.url_resetbuf(if self.write_flag {
            AVIO_FLAG_WRITE
        } else {
            AVIO_FLAG_READ
        });
        0
    }

    /// Number of bytes between `buf_ptr` and `buf_end` (C pointer difference;
    /// the C code can in principle produce a negative value, treated as 0
    /// here to stay memory-safe).
    fn buffered(&self) -> i64 {
        (self.buf_end as i64) - (self.buf_ptr as i64)
    }

    /// `writeout()`.
    fn writeout(&mut self, data: &[u8]) {
        if self.error == 0 {
            let ret = if let Some(wdt) = self.write_data_type.as_mut() {
                wdt(&mut self.opaque, data, self.current_type, self.last_time)
            } else if let Some(wp) = self.write_packet.as_mut() {
                wp(&mut self.opaque, data)
            } else {
                0
            };
            if ret < 0 {
                self.error = ret;
            } else {
                let len = data.len() as i64;
                self.bytes_written += len;
                if self.pos + len > self.written_output_size {
                    self.written_output_size = self.pos + len;
                }
            }
        }
        if matches!(
            self.current_type,
            AVIODataMarkerType::SyncPoint | AVIODataMarkerType::BoundaryPoint
        ) {
            self.current_type = AVIODataMarkerType::Unknown;
        }
        self.last_time = i64::MIN;
        self.writeout_count += 1;
        self.pos += data.len() as i64;
    }

    /// `flush_buffer()`.
    fn flush_buffer(&mut self) {
        self.buf_ptr_max = self.buf_ptr_max.max(self.buf_ptr);
        if self.write_flag && self.buf_ptr_max > 0 {
            // The write callback receives the buffer contents. Take the
            // buffer out so `&mut self` and `&self.buffer` cannot alias.
            let buffer = std::mem::take(&mut self.buffer);
            let len = self.buf_ptr_max.min(buffer.len());
            self.writeout(&buffer[..len]);
            self.buffer = buffer;
            if let Some(update) = self.update_checksum {
                let end = self.buf_ptr_max.min(self.buffer.len());
                let start = self.checksum_ptr.min(end);
                self.checksum = update(self.checksum, &self.buffer[start..end]);
                self.checksum_ptr = 0;
            }
        }
        self.buf_ptr = 0;
        self.buf_ptr_max = 0;
        if !self.write_flag {
            self.buf_end = 0;
        }
    }

    /// `read_packet_wrapper()` into an external slice.
    fn read_packet_external(&mut self, buf: &mut [u8]) -> i32 {
        let ret = match self.read_packet.as_mut() {
            Some(f) => f(&mut self.opaque, buf),
            None => averror(errno::EINVAL),
        };
        debug_assert!(ret != 0 || self.max_packet_size != 0);
        ret
    }

    /// `fill_buffer()`.
    fn fill_buffer(&mut self) {
        let max_buffer_size = if self.max_packet_size != 0 {
            self.max_packet_size
        } else {
            IO_BUFFER_SIZE
        };
        let dst = if self.buf_end as i64 + i64::from(max_buffer_size) <= i64::from(self.buffer_size)
        {
            self.buf_end
        } else {
            0
        };
        let mut len = self.buffer_size - dst as i32;

        if self.error == averror(errno::EAGAIN) {
            self.error = 0;
            self.eof_reached = false;
        }

        // can't fill the buffer without read_packet, just set EOF if appropriate
        if self.read_packet.is_none() && self.buf_ptr >= self.buf_end {
            self.eof_reached = true;
        }

        // no need to do anything if EOF already reached
        if self.eof_reached {
            return;
        }

        if self.update_checksum.is_some() && dst == 0 {
            if self.buf_end > self.checksum_ptr {
                if let Some(update) = self.update_checksum {
                    self.checksum =
                        update(self.checksum, &self.buffer[self.checksum_ptr..self.buf_end]);
                }
            }
            self.checksum_ptr = 0;
        }

        // make buffer smaller in case it ended up large after probing
        if self.read_packet.is_some()
            && self.orig_buffer_size != 0
            && self.buffer_size > self.orig_buffer_size
            && len >= self.orig_buffer_size
        {
            if dst == 0 && self.buf_ptr != dst {
                let ret = self.set_buf_size(self.orig_buffer_size);
                debug_assert_eq!(ret, 0);
                self.checksum_ptr = 0;
            }
            len = self.orig_buffer_size;
        }

        if len < 0 {
            len = 0;
        }
        let ret = if let Some(f) = self.read_packet.as_mut() {
            f(&mut self.opaque, &mut self.buffer[dst..dst + len as usize])
        } else {
            averror(errno::EINVAL)
        };
        debug_assert!(ret != 0 || self.max_packet_size != 0);
        if ret == AVERROR_EOF {
            // do not modify buffer if EOF reached so that a seek back can
            // be done without rereading data
            self.eof_reached = true;
        } else if ret < 0 {
            self.eof_reached = true;
            self.error = ret;
        } else {
            let n = ret as usize;
            self.pos += n as i64;
            self.buf_ptr = dst;
            self.buf_end = dst + n;
            self.bytes_read += n as i64;
        }
    }

    /// `avio_read()`: read up to `buf.len()` bytes.
    ///
    /// Returns the number of bytes read, `AVERROR_EOF` at end of file, or a
    /// latched error. C takes an `int size`; here the slice length is the
    /// size.
    pub fn avio_read(&mut self, buf: &mut [u8]) -> i32 {
        let size1 = buf.len() as i32;
        let mut size = size1;
        let mut consumed = 0usize;

        while size > 0 {
            let mut len = self.buffered().min(i64::from(size));
            if len < 0 {
                len = 0;
            }
            let len = len as usize;
            if len == 0 || self.write_flag {
                if (self.direct || size > self.buffer_size)
                    && self.update_checksum.is_none()
                    && self.read_packet.is_some()
                {
                    // bypass the buffer and read data directly into buf
                    if self.error == averror(errno::EAGAIN) {
                        self.error = 0;
                        self.eof_reached = false;
                    }
                    let end = consumed + size as usize;
                    let ret = self.read_packet_external(&mut buf[consumed..end]);
                    if ret == AVERROR_EOF {
                        self.eof_reached = true;
                        break;
                    } else if ret < 0 {
                        self.eof_reached = true;
                        self.error = ret;
                        break;
                    } else {
                        let n = ret as usize;
                        self.pos += n as i64;
                        self.bytes_read += n as i64;
                        size -= ret;
                        consumed += n;
                        // reset the buffer
                        self.buf_ptr = 0;
                        self.buf_end = 0;
                    }
                } else {
                    self.fill_buffer();
                    if self.buffered() <= 0 {
                        break;
                    }
                }
            } else {
                buf[consumed..consumed + len]
                    .copy_from_slice(&self.buffer[self.buf_ptr..self.buf_ptr + len]);
                consumed += len;
                self.buf_ptr += len;
                size -= len as i32;
            }
        }
        if size1 == size {
            if self.error != 0 {
                return self.error;
            }
            if self.avio_feof() {
                return AVERROR_EOF;
            }
        }
        size1 - size
    }

    /// `ffio_read_size()`: read exactly `buf.len()` bytes or fail with
    /// `AVERROR_INVALIDDATA` (EOF and short reads both map to it).
    pub fn ffio_read_size(&mut self, buf: &mut [u8]) -> i32 {
        let size = buf.len() as i32;
        let ret = self.avio_read(buf);
        if ret == size {
            return ret;
        }
        if ret < 0 && ret != AVERROR_EOF {
            return ret;
        }
        AVERROR_INVALIDDATA
    }

    /// `avio_read_partial()`: one buffer's worth of data at most.
    ///
    /// C's `size < 0` check cannot happen with a slice.
    pub fn avio_read_partial(&mut self, buf: &mut [u8]) -> i32 {
        let size = buf.len();
        if self.read_packet.is_some() && self.write_flag {
            let ret = self.read_packet_external(&mut buf[..size]);
            if ret > 0 {
                self.pos += i64::from(ret);
            }
            return ret;
        }

        let mut len = self.buffered().max(0) as usize;
        if len == 0 {
            self.fill_buffer();
            len = self.buffered().max(0) as usize;
        }
        if len > size {
            len = size;
        }
        buf[..len].copy_from_slice(&self.buffer[self.buf_ptr..self.buf_ptr + len]);
        self.buf_ptr += len;
        if len == 0 {
            if self.error != 0 {
                return self.error;
            }
            if self.avio_feof() {
                return AVERROR_EOF;
            }
        }
        len as i32
    }

    /// `ffio_read_indirect()`: if the requested range is already buffered,
    /// hand out a borrowed view into the buffer (C `*data = s->buf_ptr`) and
    /// advance past it; otherwise read into `buf` and hand that back.
    ///
    /// The C output pointer is modelled by the returned slice: it borrows
    /// either the context buffer or `buf` for the same lifetime, exactly the
    /// aliasing the C contract imposes on the caller. On the read path the
    /// whole of `buf` is returned (C always sets `*data = buf`, even on
    /// error); only `ret` bytes are valid.
    pub fn ffio_read_indirect<'a>(&'a mut self, buf: &'a mut [u8]) -> (i32, &'a [u8]) {
        if self.buffered() >= buf.len() as i64 && !self.write_flag {
            let start = self.buf_ptr;
            self.buf_ptr += buf.len();
            (buf.len() as i32, &self.buffer[start..start + buf.len()])
        } else {
            let ret = self.avio_read(&mut buf[..]);
            (ret, &*buf)
        }
    }

    /// `avio_r8()`: read one byte, 0 at EOF (the error is not surfaced).
    pub fn avio_r8(&mut self) -> i32 {
        if self.buf_ptr >= self.buf_end {
            self.fill_buffer();
        }
        if self.buf_ptr < self.buf_end {
            let b = self.buffer[self.buf_ptr];
            self.buf_ptr += 1;
            return i32::from(b);
        }
        0
    }

    /// `avio_rl16()`.
    pub fn avio_rl16(&mut self) -> u32 {
        if self.buffered() >= 2 {
            let v = u16::from_le_bytes([self.buffer[self.buf_ptr], self.buffer[self.buf_ptr + 1]]);
            self.buf_ptr += 2;
            u32::from(v)
        } else {
            let a = self.avio_r8();
            let b = self.avio_r8() << 8;
            (a | b) as u32
        }
    }

    /// `avio_rl24()`.
    pub fn avio_rl24(&mut self) -> u32 {
        if self.buffered() >= 3 {
            let b = &self.buffer[self.buf_ptr..self.buf_ptr + 3];
            self.buf_ptr += 3;
            u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16)
        } else {
            let a = self.avio_rl16();
            let b = (self.avio_r8() as u32) << 16;
            a | b
        }
    }

    /// `avio_rl32()`.
    pub fn avio_rl32(&mut self) -> u32 {
        if self.buffered() >= 4 {
            let v = u32::from_le_bytes([
                self.buffer[self.buf_ptr],
                self.buffer[self.buf_ptr + 1],
                self.buffer[self.buf_ptr + 2],
                self.buffer[self.buf_ptr + 3],
            ]);
            self.buf_ptr += 4;
            v
        } else {
            let a = u32::from(self.avio_rl16());
            let b = (u32::from(self.avio_rl16())) << 16;
            a | b
        }
    }

    /// `avio_rl64()`.
    pub fn avio_rl64(&mut self) -> u64 {
        if self.buffered() >= 8 {
            let mut v = [0u8; 8];
            v.copy_from_slice(&self.buffer[self.buf_ptr..self.buf_ptr + 8]);
            self.buf_ptr += 8;
            u64::from_le_bytes(v)
        } else {
            let a = u64::from(self.avio_rl32());
            let b = u64::from(self.avio_rl32()) << 32;
            a | b
        }
    }

    /// `avio_rb16()`.
    pub fn avio_rb16(&mut self) -> u32 {
        if self.buffered() >= 2 {
            let v = u16::from_be_bytes([self.buffer[self.buf_ptr], self.buffer[self.buf_ptr + 1]]);
            self.buf_ptr += 2;
            u32::from(v)
        } else {
            let a = (self.avio_r8() as u32) << 8;
            let b = self.avio_r8() as u32;
            a | b
        }
    }

    /// `avio_rb24()`.
    pub fn avio_rb24(&mut self) -> u32 {
        if self.buffered() >= 3 {
            let b = &self.buffer[self.buf_ptr..self.buf_ptr + 3];
            self.buf_ptr += 3;
            (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2])
        } else {
            let a = self.avio_rb16() << 8;
            let b = self.avio_r8() as u32;
            a | b
        }
    }

    /// `avio_rb32()`.
    pub fn avio_rb32(&mut self) -> u32 {
        if self.buffered() >= 4 {
            let v = u32::from_be_bytes([
                self.buffer[self.buf_ptr],
                self.buffer[self.buf_ptr + 1],
                self.buffer[self.buf_ptr + 2],
                self.buffer[self.buf_ptr + 3],
            ]);
            self.buf_ptr += 4;
            v
        } else {
            let a = self.avio_rb16() << 16;
            let b = self.avio_rb16();
            a | b
        }
    }

    /// `avio_rb64()`.
    pub fn avio_rb64(&mut self) -> u64 {
        if self.buffered() >= 8 {
            let mut v = [0u8; 8];
            v.copy_from_slice(&self.buffer[self.buf_ptr..self.buf_ptr + 8]);
            self.buf_ptr += 8;
            u64::from_be_bytes(v)
        } else {
            let a = u64::from(self.avio_rb32()) << 32;
            let b = u64::from(self.avio_rb32());
            a | b
        }
    }

    /// `ff_get_line()`: read up to and including the newline (or CR, with a
    /// one-byte pushback when CR is not followed by LF).
    ///
    /// `buf` is the C `maxlen` bytes; the result is NUL-terminated when there
    /// is room and the return value is the number of bytes stored.
    pub fn ff_get_line(&mut self, buf: &mut [u8]) -> i32 {
        let maxlen = buf.len();
        let mut i = 0usize;
        let mut c = self.avio_r8();
        loop {
            if c != 0 && i + 1 < maxlen {
                buf[i] = c as u8;
                i += 1;
            }
            if !(c != i32::from(b'\n') && c != i32::from(b'\r') && c != 0) {
                break;
            }
            c = self.avio_r8();
        }
        if c == i32::from(b'\r') && self.avio_r8() != i32::from(b'\n') && !self.avio_feof() {
            self.avio_skip(-1);
        }
        if i < buf.len() {
            buf[i] = 0;
        }
        i as i32
    }

    /// `ff_get_chomp_line()`: `ff_get_line()` with trailing whitespace
    /// removed.
    pub fn ff_get_chomp_line(&mut self, buf: &mut [u8]) -> i32 {
        let mut len = self.ff_get_line(buf);
        while len > 0 && rustmpeg_util::avstring::av_isspace(buf[len as usize - 1]) {
            len -= 1;
            buf[len as usize] = 0;
        }
        len
    }

    /// `ff_read_line_to_bprint_overwrite()`: read one line (up to and
    /// including LF/CR) into `bp`, replacing its contents. Returns the number
    /// of bytes stored, `AVERROR_EOF` at end of input, or `AVERROR(ENOMEM)`
    /// when `bp` truncated the data.
    pub fn ff_read_line_to_bprint_overwrite(&mut self, bp: &mut AVBPrint) -> i64 {
        self.read_string_to_bprint_overwrite(bp, FFBPrintReadStringMode::Line, -1)
    }

    /// `ff_read_string_to_bprint_overwrite()`: read at most `max_len` bytes
    /// (negative: until NUL/EOF) into `bp`, replacing its contents.
    pub fn ff_read_string_to_bprint_overwrite(&mut self, bp: &mut AVBPrint, max_len: i64) -> i64 {
        self.read_string_to_bprint_overwrite(bp, FFBPrintReadStringMode::String, max_len)
    }

    /// `read_string_to_bprint_overwrite()`.
    fn read_string_to_bprint_overwrite(
        &mut self,
        bp: &mut AVBPrint,
        mode: FFBPrintReadStringMode,
        max_len: i64,
    ) -> i64 {
        bp.av_bprint_clear();
        let ret = self.read_string_to_bprint(bp, mode, max_len);
        if ret < 0 {
            return ret;
        }
        if !bp.av_bprint_is_complete() {
            return i64::from(averror(errno::ENOMEM));
        }
        i64::from(bp.len())
    }

    /// `read_string_to_bprint()`: shared body of the line/string readers.
    ///
    /// A NUL byte always ends the read; in line mode CR/LF do too (a CR not
    /// followed by LF is pushed back). `max_len < 0` means unlimited, and
    /// `max_len == 0` reads nothing.
    fn read_string_to_bprint(
        &mut self,
        bp: &mut AVBPrint,
        mode: FFBPrintReadStringMode,
        max_len: i64,
    ) -> i64 {
        let mut tmp = [0u8; 1024];
        let mut read: i64 = 0;
        if max_len == 0 {
            return 0;
        }
        let mut c: i32;
        let mut end: bool;
        loop {
            let mut len = 0usize;
            loop {
                c = self.avio_r8();
                end = (mode == FFBPrintReadStringMode::Line
                    && (c == i32::from(b'\r') || c == i32::from(b'\n')))
                    || c == 0;
                if !end {
                    tmp[len] = c as u8;
                    len += 1;
                }
                if end || len >= tmp.len() || !(max_len < 0 || (read + len as i64) < max_len) {
                    break;
                }
            }
            bp.av_bprint_append_data(&tmp[..len]);
            read += len as i64;
            if end || !(max_len < 0 || read < max_len) {
                break;
            }
        }
        if mode == FFBPrintReadStringMode::Line
            && c == i32::from(b'\r')
            && self.avio_r8() != i32::from(b'\n')
            && !self.avio_feof()
        {
            self.avio_skip(-1);
        }
        if c == 0 && self.error != 0 {
            return i64::from(self.error);
        }
        if c == 0 && read == 0 && self.avio_feof() {
            return i64::from(AVERROR_EOF);
        }
        read
    }

    /// `avio_get_str()`: read a NUL-terminated string, at most `maxlen` bytes
    /// consumed and `buf.len()` bytes stored (including the terminator).
    pub fn avio_get_str(&mut self, maxlen: i32, buf: &mut [u8]) -> i32 {
        if buf.is_empty() {
            return averror(errno::EINVAL);
        }
        // reserve 1 byte for terminating 0
        let buflen = (buf.len() as i64 - 1).min(i64::from(maxlen));
        let mut i: i32 = 0;
        while i64::from(i) < buflen {
            let c = self.avio_r8();
            buf[i as usize] = c as u8;
            if c == 0 {
                return i + 1;
            }
            i += 1;
        }
        buf[i as usize] = 0;
        while i < maxlen {
            if self.avio_r8() == 0 {
                return i + 1;
            }
            i += 1;
        }
        maxlen
    }

    /// `avio_get_str16le()`: read a UTF-16LE string of at most `maxlen`
    /// bytes, convert it to UTF-8 into `buf` (at most `buf.len()` bytes
    /// including the terminator) and return the number of 16-bit input bytes
    /// consumed.
    pub fn avio_get_str16le(&mut self, maxlen: i32, buf: &mut [u8]) -> i32 {
        self.avio_get_str16(maxlen, buf, false)
    }

    /// `avio_get_str16be()`.
    pub fn avio_get_str16be(&mut self, maxlen: i32, buf: &mut [u8]) -> i32 {
        self.avio_get_str16(maxlen, buf, true)
    }

    /// `GET_STR16` body shared by the le/be wrappers.
    ///
    /// Literal expansion of the macro: every `GET_16BIT` evaluation first does
    /// `ret += 2` and reads a code unit only while `ret <= maxlen` (otherwise
    /// it yields 0), and an invalid surrogate pair executes `break`. `ret` is
    /// the C return value; it can exceed `maxlen` because the surrogate's
    /// second read is counted before it turns out to be out of range.
    fn avio_get_str16(&mut self, maxlen: i32, buf: &mut [u8], be: bool) -> i32 {
        let buflen = buf.len() as i32;
        if buflen <= 0 {
            return averror(errno::EINVAL);
        }
        let mut ret: i32 = 0;
        let mut q: usize = 0;
        while ret + 1 < maxlen {
            // GET_UTF16(ch, (ret += 2) <= maxlen ? read(pb) : 0, break;)
            ret += 2;
            let v = if ret <= maxlen {
                if be {
                    self.avio_rb16()
                } else {
                    self.avio_rl16()
                }
            } else {
                0
            };
            let mut ch = v & 0xffff;
            let hi = ch.wrapping_sub(0xD800);
            let mut invalid = false;
            if hi < 0x800 {
                ret += 2;
                let v = if ret <= maxlen {
                    if be {
                        self.avio_rb16()
                    } else {
                        self.avio_rl16()
                    }
                } else {
                    0
                };
                ch = (v & 0xffff).wrapping_sub(0xDC00);
                if ch > 0x3FF || hi > 0x3FF {
                    invalid = true;
                } else {
                    ch += (hi << 10) + 0x10000;
                }
            }
            if invalid {
                break;
            }
            if ch == 0 {
                break;
            }
            // PUT_UTF8(ch, tmp, if (q - buf < buflen - 1) *q++ = tmp;)
            put_utf8_guarded(buf, &mut q, buflen, ch);
        }
        buf[q] = 0;
        ret
    }

    /// `avio_put_str16le()`: write `text` (a C byte string) as UTF-16LE plus
    /// a terminating 0 code unit. Returns the number of bytes written
    /// (including the terminator), or `AVERROR(EINVAL)` when `text` is not
    /// valid UTF-8 (the converted prefix and the terminator are still
    /// written, exactly like C).
    pub fn avio_put_str16le(&mut self, text: &[u8]) -> i32 {
        self.put_str16(text, false)
    }

    /// `avio_put_str16be()`.
    pub fn avio_put_str16be(&mut self, text: &[u8]) -> i32 {
        self.put_str16(text, true)
    }

    /// `put_str16()`: `GET_UTF8` decode, `PUT_UTF16` encode, with the C
    /// `goto invalid` path (log + EINVAL, stop only when the byte that
    /// failed was the NUL terminator).
    fn put_str16(&mut self, text: &[u8], be: bool) -> i32 {
        let mut q: usize = 0;
        let mut ret: i32 = 0;
        let mut err: i32 = 0;
        while text.get(q).copied().unwrap_or(0) != 0 {
            match get_utf8(text, &mut q) {
                Ok(ch) => {
                    // PUT_UTF16(ch, tmp16, write16(tmp16); ret += 2;)
                    if ch < 0x10000 {
                        self.write16(ch, be);
                        ret += 2;
                    } else {
                        self.write16(0xD800 | ((ch - 0x10000) >> 10), be);
                        ret += 2;
                        self.write16(0xDC00 | ((ch - 0x10000) & 0x3FF), be);
                        ret += 2;
                    }
                }
                Err(()) => {
                    // av_log(s, AV_LOG_ERROR, "Invalid UTF8 sequence ...")
                    err = averror(errno::EINVAL);
                    // if (!*(q-1)) break;  (past the slice = the NUL)
                    if text.get(q - 1).copied().unwrap_or(0) == 0 {
                        break;
                    }
                }
            }
        }
        self.write16(0, be);
        if err != 0 {
            return err;
        }
        ret + 2
    }

    /// `be ? avio_wb16(s, v) : avio_wl16(s, v)`.
    fn write16(&mut self, v: u32, be: bool) {
        if be {
            self.avio_wb16(v);
        } else {
            self.avio_wl16(v);
        }
    }

    /// `ffio_read_varlen()`: read a 7-bit-per-byte variable-length unsigned
    /// value (high bit = continuation). Overflows wrap like the C `uint64_t`.
    pub fn ffio_read_varlen(&mut self) -> u64 {
        let mut val: u64 = 0;
        loop {
            let tmp = self.avio_r8();
            val = val.wrapping_shl(7).wrapping_add((tmp & 127) as u64);
            if tmp & 128 == 0 {
                break;
            }
        }
        val
    }

    /// `ffio_read_leb()`: read an LEB128 unsigned value. Only the first five
    /// groups fit the C `unsigned`; later groups are read and discarded, and
    /// at most eight bytes are consumed.
    pub fn ffio_read_leb(&mut self) -> u32 {
        let mut leb: u32 = 0;
        let mut i: i32 = 0;
        loop {
            let byte = self.avio_r8();
            let bits = (byte & 0x7f) as u32;
            let more = byte & 0x80;
            if i <= 4 {
                leb |= bits << (i * 7);
            }
            i += 1;
            if i == 8 || more == 0 {
                break;
            }
        }
        leb
    }

    /// `ffio_write_leb()`: write `val` as LEB128. `val == 0` still writes one
    /// zero byte (`av_log2(0) == 0` => length 1).
    pub fn ffio_write_leb(&mut self, val: u32) {
        let len = (av_log2(val) + 7) / 7;
        for i in 0..len {
            let mut byte = ((val >> (7 * i)) & 0x7f) as u8;
            if i < len - 1 {
                byte |= 0x80;
            }
            self.avio_w8(i32::from(byte));
        }
    }

    /// `ffio_write_lines()`: write every line of `buf` (lines end at CR or
    /// LF) followed by `ending` (default `"\n"`), folding CRLF into a single
    /// line break.
    ///
    /// `size < 0` means the C `strlen(buf)`: the data up to the first NUL.
    /// The caller must guarantee `size` bytes are available (C reads out of
    /// bounds otherwise; Rust panics).
    pub fn ffio_write_lines(&mut self, buf: &[u8], size: i32, ending: Option<&[u8]>) {
        let ending: &[u8] = ending.unwrap_or(b"\n");
        let mut remaining: i64 = if size < 0 {
            buf.iter().position(|&b| b == 0).unwrap_or(buf.len()) as i64
        } else {
            i64::from(size)
        };
        let mut off: usize = 0;
        while remaining > 0 {
            let mut len = 0usize;
            let mut last: u8 = 0;
            while (len as i64) < remaining {
                last = buf[off + len];
                if last == b'\r' || last == b'\n' {
                    break;
                }
                len += 1;
            }
            self.avio_write(&buf[off..off + len]);
            self.avio_write(ending);
            off += len + 1;
            remaining -= (len + 1) as i64;
            if remaining > 0 && last == b'\r' && buf[off] == b'\n' {
                off += 1;
                remaining -= 1;
            }
        }
    }

    /// `ffio_copy_url_options()`: copy the non-empty URL options
    /// (`headers`, `user_agent`, `cookies`, `http_proxy`, `referer`,
    /// `rw_timeout`, `icy`, `prefer_libcurl`, in that order) into
    /// `avio_opts`.
    ///
    /// C calls `av_opt_get()` on the context and its children; here the
    /// values come from [`Self::url_opts`] (first match wins) and a missing
    /// name behaves like a failed `av_opt_get`. An existing but empty value is
    /// skipped and leaves an existing dictionary entry untouched. Returns the
    /// last `av_dict_set()` result (0 when everything was set).
    pub fn ffio_copy_url_options(&self, avio_opts: &mut Option<AVDictionary>) -> i32 {
        const OPTS: [&str; 8] = [
            "headers",
            "user_agent",
            "cookies",
            "http_proxy",
            "referer",
            "rw_timeout",
            "icy",
            "prefer_libcurl",
        ];
        let mut ret = 0;
        for opt in OPTS {
            let Some(buf) = self
                .url_opts
                .iter()
                .find(|(name, _)| name == opt)
                .map(|(_, value)| value.as_str())
            else {
                continue;
            };
            if !buf.is_empty() {
                ret = av_dict_set(avio_opts, Some(opt), Some(buf), AV_DICT_DONT_STRDUP_VAL);
                if ret < 0 {
                    return ret;
                }
            }
        }
        ret
    }

    /// `avio_put_str()`: write `str` plus a terminating NUL (or just the NUL
    /// for `None`); returns the number of bytes written.
    pub fn avio_put_str(&mut self, text: Option<&str>) -> i32 {
        match text {
            Some(t) => {
                let len = t.len() as i32 + 1;
                self.avio_write(t.as_bytes());
                self.avio_w8(0);
                len
            }
            None => {
                self.avio_w8(0);
                1
            }
        }
    }

    /// `avio_w8()`: write one byte.
    pub fn avio_w8(&mut self, b: i32) {
        debug_assert!((-128..=255).contains(&b));
        if self.buffer.is_empty() {
            // Degenerate C case (buffer_size 0) would be a wild store; the
            // safe port drops the byte after flushing.
            self.flush_buffer();
            return;
        }
        if self.buf_ptr >= self.buffer.len() {
            self.flush_buffer();
        }
        if self.buf_ptr < self.buffer.len() {
            self.buffer[self.buf_ptr] = b as u8;
            self.buf_ptr += 1;
        }
        if self.buf_ptr >= self.buf_end {
            self.flush_buffer();
        }
    }

    /// `avio_wl16()`.
    pub fn avio_wl16(&mut self, val: u32) {
        self.avio_w8((val & 0xff) as i32);
        self.avio_w8(((val >> 8) & 0xff) as i32);
    }

    /// `avio_wb16()`.
    pub fn avio_wb16(&mut self, val: u32) {
        self.avio_w8(((val >> 8) & 0xff) as i32);
        self.avio_w8((val & 0xff) as i32);
    }

    /// `avio_wl24()`.
    pub fn avio_wl24(&mut self, val: u32) {
        self.avio_wl16(val & 0xffff);
        self.avio_w8(((val >> 16) & 0xff) as i32);
    }

    /// `avio_wb24()`.
    pub fn avio_wb24(&mut self, val: u32) {
        self.avio_wb16((val >> 8) & 0xffff);
        self.avio_w8((val & 0xff) as i32);
    }

    /// `avio_wl32()`.
    pub fn avio_wl32(&mut self, val: u32) {
        self.avio_w8((val & 0xff) as i32);
        self.avio_w8(((val >> 8) & 0xff) as i32);
        self.avio_w8(((val >> 16) & 0xff) as i32);
        self.avio_w8(((val >> 24) & 0xff) as i32);
    }

    /// `avio_wb32()`.
    pub fn avio_wb32(&mut self, val: u32) {
        self.avio_w8(((val >> 24) & 0xff) as i32);
        self.avio_w8(((val >> 16) & 0xff) as i32);
        self.avio_w8(((val >> 8) & 0xff) as i32);
        self.avio_w8((val & 0xff) as i32);
    }

    /// `avio_wl64()`.
    pub fn avio_wl64(&mut self, val: u64) {
        self.avio_wl32((val & 0xffff_ffff) as u32);
        self.avio_wl32((val >> 32) as u32);
    }

    /// `avio_wb64()`.
    pub fn avio_wb64(&mut self, val: u64) {
        self.avio_wb32((val >> 32) as u32);
        self.avio_wb32((val & 0xffff_ffff) as u32);
    }

    /// `avio_print_string_array()`: write each string until the C NULL
    /// terminator (a Rust slice has no terminator; empty strings are kept).
    pub fn avio_print_string_array(&mut self, strings: &[&str]) {
        for string in strings {
            self.avio_write(string.as_bytes());
        }
    }

    /// `ffio_fill()`: write `count` copies of `b`.
    pub fn ffio_fill(&mut self, b: i32, mut count: i64) {
        while count > 0 {
            let len = self.buffered().min(count).max(0) as usize;
            let end = (self.buf_ptr + len).min(self.buffer.len());
            for x in &mut self.buffer[self.buf_ptr..end] {
                *x = b as u8;
            }
            self.buf_ptr += len;
            if self.buf_ptr >= self.buf_end {
                self.flush_buffer();
            }
            count -= len as i64;
            if len == 0 && self.buffer.is_empty() {
                break;
            }
        }
    }

    /// `avio_write()`: write `buf` through the buffer.
    pub fn avio_write(&mut self, buf: &[u8]) {
        if buf.is_empty() {
            return;
        }
        if self.direct && self.update_checksum.is_none() {
            self.avio_flush();
            self.writeout(buf);
            return;
        }
        if self.buffer.is_empty() {
            // Degenerate C case (buffer_size 0): write through directly.
            self.writeout(buf);
            return;
        }
        let mut off = 0usize;
        loop {
            let len = self.buffered().min((buf.len() - off) as i64).max(0) as usize;
            let len = len.min(self.buffer.len() - self.buf_ptr);
            self.buffer[self.buf_ptr..self.buf_ptr + len].copy_from_slice(&buf[off..off + len]);
            self.buf_ptr += len;
            if self.buf_ptr >= self.buf_end {
                self.flush_buffer();
            }
            off += len;
            if off >= buf.len() {
                break;
            }
        }
    }

    /// `avio_flush()`.
    pub fn avio_flush(&mut self) {
        let seekback = if self.write_flag {
            (self.buf_ptr as i64 - self.buf_ptr_max as i64).min(0)
        } else {
            0
        };
        self.flush_buffer();
        if seekback != 0 {
            self.avio_seek(seekback, SEEK_CUR);
        }
    }

    /// `avio_seek()`.
    pub fn avio_seek(&mut self, mut offset: i64, mut whence: i32) -> i64 {
        whence &= !AVSEEK_FORCE; // force flag does nothing

        if whence & AVSEEK_SIZE != 0 {
            return self.seek_call(offset, AVSEEK_SIZE);
        }

        let buffer_size = self.buf_end as i64;
        // pos is the absolute position that the beginning of s->buffer
        // corresponds to in the file
        let mut pos = self.pos - if self.write_flag { 0 } else { buffer_size };

        if whence != SEEK_CUR && whence != SEEK_SET {
            return i64::from(averror(errno::EINVAL));
        }

        if whence == SEEK_CUR {
            let offset1 = pos + self.buf_ptr as i64;
            if offset == 0 {
                return offset1;
            }
            if offset > i64::MAX - offset1 {
                return i64::from(averror(errno::EINVAL));
            }
            offset += offset1;
        }
        if offset < 0 {
            return i64::from(averror(errno::EINVAL));
        }

        let mut short_seek = self.short_seek_threshold;
        if let Some(get) = self.short_seek_get {
            let tmp = get(&mut self.opaque);
            short_seek = tmp.max(short_seek);
        }

        let offset1 = offset - pos; // relative offset from beginning of buffer
        self.buf_ptr_max = self.buf_ptr_max.max(self.buf_ptr);
        if (!self.direct || self.seek.is_none())
            && offset1 >= 0
            && offset1
                <= if self.write_flag {
                    self.buf_ptr_max as i64
                } else {
                    buffer_size
                }
        {
            // can do the seek inside the buffer
            self.buf_ptr = offset1 as usize;
        } else if (self.seekable & AVIO_SEEKABLE_NORMAL == 0
            || offset1 <= buffer_size + i64::from(short_seek))
            && !self.write_flag
            && offset1 >= 0
            && (!self.direct || self.seek.is_none())
        {
            while self.pos < offset && !self.eof_reached {
                self.fill_buffer();
            }
            if self.eof_reached {
                return AVERROR_EOF.into();
            }
            self.buf_ptr = (self.buf_end as i64 - (self.pos - offset)).max(0) as usize;
        } else if !self.write_flag
            && offset1 < 0
            && offset1 > -i64::from(buffer_size.max(0) >> 1)
            && self.seek.is_some()
            && offset > 0
        {
            pos -= i64::from(buffer_size.max(0) >> 1).min(pos);
            let res = self.seek_call(pos, SEEK_SET);
            if res < 0 {
                return res;
            }
            self.buf_end = 0;
            self.buf_ptr = 0;
            self.pos = pos;
            self.eof_reached = false;
            self.fill_buffer();
            return self.avio_seek(offset, SEEK_SET);
        } else {
            if self.write_flag {
                self.flush_buffer();
            }
            if self.seek.is_none() {
                return i64::from(averror(errno::EPIPE));
            }
            let res = self.seek_call(offset, SEEK_SET);
            if res < 0 {
                return res;
            }
            self.seek_count += 1;
            if !self.write_flag {
                self.buf_end = 0;
            }
            self.checksum_ptr = 0;
            self.buf_ptr = 0;
            self.buf_ptr_max = 0;
            self.pos = offset;
        }
        self.eof_reached = false;
        offset
    }

    /// `avio_tell()` (`avio_seek(s, 0, SEEK_CUR)`).
    pub fn avio_tell(&mut self) -> i64 {
        self.avio_seek(0, SEEK_CUR)
    }

    /// `avio_skip()`.
    pub fn avio_skip(&mut self, offset: i64) -> i64 {
        self.avio_seek(offset, SEEK_CUR)
    }

    /// `avio_size()`.
    pub fn avio_size(&mut self) -> i64 {
        if self.written_output_size != 0 {
            return self.written_output_size;
        }
        if self.seek.is_none() {
            return i64::from(averror(errno::ENOSYS));
        }
        let mut size = self.seek_call(0, AVSEEK_SIZE);
        if size < 0 {
            size = self.seek_call(-1, SEEK_END);
            if size < 0 {
                return size;
            }
            size += 1;
            self.seek_call(self.pos, SEEK_SET);
        }
        size
    }

    /// `avio_feof()`.
    ///
    /// The C int flag is cleared once and `fill_buffer()` retried, so callers
    /// can recover from a transient EOF (e.g. EAGAIN on a network stream).
    pub fn avio_feof(&mut self) -> bool {
        if self.eof_reached {
            self.eof_reached = false;
            self.fill_buffer();
        }
        self.eof_reached
    }

    /// `avio_pause()`.
    pub fn avio_pause(&mut self, pause: i32) -> i32 {
        match self.read_pause.as_mut() {
            Some(f) => f(&mut self.opaque, pause),
            None => averror(errno::ENOSYS),
        }
    }

    /// `avio_seek_time()`.
    pub fn avio_seek_time(&mut self, stream_index: i32, timestamp: i64, flags: i32) -> i64 {
        let Some(f) = self.read_seek.as_mut() else {
            return i64::from(averror(errno::ENOSYS));
        };
        let mut ret = f(&mut self.opaque, stream_index, timestamp, flags);
        if ret >= 0 {
            // Flush buffer
            self.buf_ptr = self.buf_end;
            let pos = self.seek_call(0, SEEK_CUR);
            if pos >= 0 {
                self.pos = pos;
            } else if pos != i64::from(averror(errno::ENOSYS)) {
                ret = pos;
            }
        }
        ret
    }

    /// `avio_read_to_bprint()`: copy up to `max_size` bytes into `pb`.
    pub fn avio_read_to_bprint(&mut self, pb: &mut AVBPrint, mut max_size: usize) -> i32 {
        let mut buf = [0u8; 1024];
        while max_size > 0 {
            let want = max_size.min(buf.len());
            let ret = self.avio_read(&mut buf[..want]);
            if ret == AVERROR_EOF {
                return 0;
            }
            if ret <= 0 {
                return ret;
            }
            pb.av_bprint_append_data(&buf[..ret as usize]);
            if !pb.av_bprint_is_complete() {
                return averror(errno::ENOMEM);
            }
            max_size -= ret as usize;
        }
        0
    }

    /// `avio_vprintf()`/`avio_printf()`: format through an `AVBPrint` of
    /// `INT_MAX` and write the result.
    pub fn avio_printf(&mut self, args: fmt::Arguments<'_>) -> i32 {
        let mut bp = AVBPrint::default();
        bp.av_bprint_init(0, i32::MAX as u32);
        bp.av_bprintf(args);
        if !bp.av_bprint_is_complete() {
            self.error = averror(errno::ENOMEM);
            return averror(errno::ENOMEM);
        }
        self.avio_write(bp.as_bytes());
        bp.len() as i32
    }

    /// `ffio_init_checksum()`.
    pub fn ffio_init_checksum(&mut self, update: Option<UpdateChecksumFn>, checksum: u32) {
        self.update_checksum = update;
        if update.is_some() {
            self.checksum = checksum;
            self.checksum_ptr = self.buf_ptr;
        }
    }

    /// `ffio_get_checksum()`.
    pub fn ffio_get_checksum(&mut self) -> u32 {
        if let Some(update) = self.update_checksum {
            let end = self.buf_ptr.min(self.buffer.len());
            let start = self.checksum_ptr.min(end);
            self.checksum = update(self.checksum, &self.buffer[start..end]);
        }
        self.update_checksum = None;
        self.checksum
    }

    /// `update_checksum()` static helper (does not reset `checksum_ptr`).
    fn update_checksum(&mut self) {
        if self.update_checksum.is_some() && self.buf_ptr > self.checksum_ptr {
            if let Some(update) = self.update_checksum {
                let end = self.buf_ptr.min(self.buffer.len());
                let start = self.checksum_ptr.min(end);
                self.checksum = update(self.checksum, &self.buffer[start..end]);
            }
        }
    }

    /// `ffio_ensure_seekback()`: guarantee that `buf_size` bytes can be
    /// seeked back over on a non-seekable stream.
    pub fn ffio_ensure_seekback(&mut self, buf_size: i64) -> i32 {
        let max_buffer_size = if self.max_packet_size != 0 {
            self.max_packet_size
        } else {
            IO_BUFFER_SIZE
        };
        let filled = self.buffered().max(0);

        if buf_size <= filled {
            return 0;
        }
        if buf_size > i64::from(i32::MAX) - i64::from(max_buffer_size) {
            return averror(errno::EINVAL);
        }
        let buf_size = buf_size + i64::from(max_buffer_size) - 1;

        if buf_size + self.buf_ptr as i64 <= i64::from(self.buffer_size)
            || self.seekable != 0
            || self.read_packet.is_none()
        {
            return 0;
        }
        debug_assert!(!self.write_flag);

        if buf_size <= i64::from(self.buffer_size) {
            self.update_checksum();
            self.buffer
                .copy_within(self.buf_ptr..self.buf_ptr + filled as usize, 0);
        } else {
            let mut buffer = vec![0u8; buf_size as usize];
            self.update_checksum();
            let n = filled as usize;
            buffer[..n].copy_from_slice(&self.buffer[self.buf_ptr..self.buf_ptr + n]);
            self.buffer = buffer;
            self.buffer_size = buf_size as i32;
        }
        self.buf_ptr = 0;
        self.buf_end = filled as usize;
        self.checksum_ptr = 0;
        0
    }

    /// `ffio_limit()`: clamp a packet size to the remaining input.
    pub fn ffio_limit(&mut self, mut size: i32) -> i32 {
        if self.maxsize >= 0 {
            let pos = self.avio_tell();
            let mut remaining = self.maxsize - pos;
            if remaining < i64::from(size) {
                let newsize = self.avio_size();
                if self.maxsize == 0 || self.maxsize < newsize {
                    self.maxsize = newsize - i64::from(newsize == 0);
                }
                if pos > self.maxsize && self.maxsize >= 0 {
                    self.maxsize = i64::from(averror(errno::EIO));
                }
                if self.maxsize >= 0 {
                    remaining = self.maxsize - pos;
                }
            }
            if self.maxsize >= 0 && remaining < i64::from(size) && size > 1 {
                size = (remaining + i64::from(remaining == 0)) as i32;
            }
        }
        size
    }

    /// `ffio_realloc_buf()`: grow the IO buffer to `buf_size`, keeping the
    /// pending data (written bytes for an output context, unread bytes for an
    /// input context). Shrinking is a no-op, and an empty buffer goes through
    /// `set_buf_size()`.
    pub fn ffio_realloc_buf(&mut self, buf_size: i32) -> i32 {
        if self.buffer_size == 0 {
            return self.set_buf_size(buf_size);
        }
        if buf_size <= self.buffer_size {
            return 0;
        }
        // C uses int pointer differences; a negative value (buf_ptr past
        // buf_end) would be UB on the C side, clamped to 0 here.
        let data_size: i64 = if self.write_flag {
            self.buf_ptr as i64
        } else {
            self.buf_end as i64 - self.buf_ptr as i64
        };
        let mut buffer = vec![0u8; buf_size as usize];
        if data_size > 0 {
            let n = data_size as usize;
            if self.write_flag {
                buffer[..n].copy_from_slice(&self.buffer[..n]);
            } else {
                buffer[..n].copy_from_slice(&self.buffer[self.buf_ptr..self.buf_ptr + n]);
            }
        }
        self.buffer = buffer;
        self.orig_buffer_size = buf_size;
        self.buffer_size = buf_size;
        self.buf_ptr = if self.write_flag {
            data_size as usize
        } else {
            0
        };
        if self.write_flag {
            self.buf_ptr_max = data_size as usize;
        }
        self.buf_end = if self.write_flag {
            self.buffer_size as usize
        } else {
            (self.buf_ptr as i64 + data_size).max(0) as usize
        };
        0
    }

    /// `ffio_rewind_with_probe_data()`: prepend `bufp` (the probe data,
    /// `buf_size` valid bytes) to the data already buffered, so the following
    /// reads see the probed bytes again.
    ///
    /// The C `unsigned char **bufp` allocation is modelled by `&mut Vec<u8>`:
    /// on success the Vec is moved into the context (C sets `s->buffer = buf`,
    /// aliasing `*bufp`, so the caller must not free it either) and is left
    /// empty; on the error paths C frees it, modelled by emptying it. The
    /// caller must pass at least `buf_size` bytes in `bufp` (C reads the
    /// allocation blindly).
    pub fn ffio_rewind_with_probe_data(&mut self, bufp: &mut Vec<u8>, buf_size: i32) -> i32 {
        if self.write_flag {
            *bufp = Vec::new();
            return averror(errno::EINVAL);
        }

        let buffer_size = self.buf_end as i64;
        // The buffers must touch or overlap.
        let buffer_start = self.pos - buffer_size;
        if buffer_start > i64::from(buf_size) {
            *bufp = Vec::new();
            return averror(errno::EINVAL);
        }

        let overlap = i64::from(buf_size) - buffer_start;
        let new_size = i64::from(buf_size) + buffer_size - overlap;

        let alloc_size = i64::from(self.buffer_size).max(new_size);
        if alloc_size > i64::from(buf_size) {
            // av_realloc_f(buf, 1, alloc_size); allocation failure is not
            // representable (Vec aborts on OOM).
            bufp.resize(alloc_size as usize, 0);
        }

        let mut buf_size = buf_size;
        if new_size > i64::from(buf_size) {
            let dst = buf_size as usize;
            let src = overlap as usize;
            let n = (buffer_size - overlap) as usize;
            bufp[dst..dst + n].copy_from_slice(&self.buffer[src..src + n]);
            buf_size = new_size as i32;
        }

        self.buffer = std::mem::take(bufp);
        self.buf_ptr = 0;
        // C: s->buffer_size = alloc_size. Note alloc_size can be smaller than
        // buf_size (when buffer_start < 0), leaving buffer.len() > buffer_size
        // exactly like the C allocation of buf_size bytes with a smaller
        // recorded buffer_size.
        self.buffer_size = alloc_size as i32;
        self.pos = i64::from(buf_size);
        self.buf_end = buf_size as usize;
        self.eof_reached = false;

        0
    }

    /// `avio_write_marker()`.
    pub fn avio_write_marker(&mut self, time: i64, mut type_: AVIODataMarkerType) {
        if type_ == AVIODataMarkerType::FlushPoint {
            if self.buf_ptr as i64 >= i64::from(self.min_packet_size) {
                self.avio_flush();
            }
            return;
        }
        if self.write_data_type.is_none() {
            return;
        }
        // If ignoring boundary points, just treat it as unknown
        if type_ == AVIODataMarkerType::BoundaryPoint && self.ignore_boundary_point {
            type_ = AVIODataMarkerType::Unknown;
        }
        // Avoid unnecessary flushes if we are already in non-header/trailer
        // data and setting the type to unknown
        if type_ == AVIODataMarkerType::Unknown
            && (self.current_type != AVIODataMarkerType::Header
                && self.current_type != AVIODataMarkerType::Trailer)
        {
            return;
        }
        match type_ {
            AVIODataMarkerType::Header | AVIODataMarkerType::Trailer => {
                // For header/trailer, ignore a new marker of the same type
                if type_ == self.current_type {
                    return;
                }
            }
            _ => {}
        }
        // Flush the previous data and mark the start of the new data.
        self.avio_flush();
        self.current_type = type_;
        self.last_time = time;
    }

    fn seek_call(&mut self, offset: i64, whence: i32) -> i64 {
        match self.seek.as_mut() {
            Some(f) => f(&mut self.opaque, offset, whence),
            None => i64::from(averror(errno::ENOSYS)),
        }
    }
}

impl AVIOContext<()> {
    /// `ffio_init_read_context()`.
    pub fn ffio_init_read_context(buffer: Vec<u8>, buffer_size: i32) -> AVIOContext<()> {
        AVIOContext::ffio_init_context(buffer, buffer_size, false, (), None, None, None)
    }

    /// `ffio_init_write_context()`.
    pub fn ffio_init_write_context(buffer: Vec<u8>, buffer_size: i32) -> AVIOContext<()> {
        AVIOContext::ffio_init_context(buffer, buffer_size, true, (), None, None, None)
    }
}

impl<O> AVIOContext<O> {
    /// `avio_close()` for the context part: flush, then drop. The URLContext
    /// close lives in [`crate::url`].
    ///
    /// Returns the latched error (0 if none), like `avio_close()` after a
    /// successful protocol close.
    pub fn avio_close(&mut self) -> i32 {
        self.avio_flush();
        let error = self.error;
        self.protocol_whitelist = None;
        self.protocol_blacklist = None;
        error
    }
}

/// `avio_context_free()`: free the context and its protocol lists.
pub fn avio_context_free<O>(ps: &mut Option<AVIOContext<O>>) {
    if let Some(mut s) = ps.take() {
        s.protocol_whitelist = None;
        s.protocol_blacklist = None;
    }
}

// ---------------------------------------------------------------------------
// Dynamic buffer (output into memory)
// ---------------------------------------------------------------------------

/// `DynBuffer` (the `opaque` of a dynamic-buffer `AVIOContext`).
///
/// The C struct embeds `io_buffer` inline; here the IO buffer is the
/// `AVIOContext`'s own `buffer` (they are the same memory in C) and only its
/// size is kept.
#[derive(Debug, Default)]
pub struct DynBuffer {
    pub pos: i32,
    pub size: i32,
    pub allocated_size: i32,
    pub buffer: Vec<u8>,
    pub io_buffer_size: i32,
}

/// `dyn_buf_write()`.
pub fn dyn_buf_write(d: &mut DynBuffer, buf: &[u8]) -> i32 {
    let new_size = d.pos as u32 + buf.len() as u32;
    if new_size < d.pos as u32 || new_size > i32::MAX as u32 {
        return averror(errno::ERANGE);
    }
    if new_size > d.allocated_size as u32 {
        let mut new_allocated_size = if d.allocated_size != 0 {
            d.allocated_size as u32
        } else {
            new_size
        };
        while new_size > new_allocated_size {
            new_allocated_size += new_allocated_size / 2 + 1;
        }
        let new_allocated_size = new_allocated_size.min(i32::MAX as u32);
        d.buffer.resize(new_allocated_size as usize, 0);
        d.allocated_size = new_allocated_size as i32;
    }
    let pos = d.pos as usize;
    d.buffer[pos..pos + buf.len()].copy_from_slice(buf);
    d.pos = new_size as i32;
    if d.pos > d.size {
        d.size = d.pos;
    }
    buf.len() as i32
}

/// `dyn_packet_buf_write()`: 4-byte big-endian size header, then the data.
pub fn dyn_packet_buf_write(d: &mut DynBuffer, buf: &[u8]) -> i32 {
    let header = (buf.len() as u32).to_be_bytes();
    let ret = dyn_buf_write(d, &header);
    if ret < 0 {
        return ret;
    }
    dyn_buf_write(d, buf)
}

/// `dyn_buf_seek()` (note: returns 0 on success, not the new position).
pub fn dyn_buf_seek(d: &mut DynBuffer, mut offset: i64, whence: i32) -> i64 {
    if whence == SEEK_CUR {
        offset += i64::from(d.pos);
    } else if whence == SEEK_END {
        offset += i64::from(d.size);
    }
    if offset < 0 {
        return i64::from(averror(errno::EINVAL));
    }
    if offset > i64::from(i32::MAX) {
        return i64::from(averror(errno::ERANGE));
    }
    d.pos = offset as i32;
    0
}

/// `null_buf_write()`.
pub fn null_buf_write(d: &mut DynBuffer, buf: &[u8]) -> i32 {
    if d.pos as u32 + buf.len() as u32 > i32::MAX as u32 {
        return averror(errno::ERANGE);
    }
    d.pos += buf.len() as i32;
    if d.pos > d.size {
        d.size = d.pos;
    }
    buf.len() as i32
}

fn url_open_dyn_buf_internal(max_packet_size: i32) -> AVIOContext<DynBuffer> {
    let io_buffer_size = if max_packet_size != 0 {
        max_packet_size
    } else {
        1024
    };
    let d = DynBuffer {
        pos: 0,
        size: 0,
        allocated_size: 0,
        buffer: Vec::new(),
        io_buffer_size,
    };
    let write_packet: WritePacketFn<DynBuffer> = if max_packet_size != 0 {
        Box::new(dyn_packet_buf_write)
    } else {
        Box::new(dyn_buf_write)
    };
    let seek: Option<SeekFn<DynBuffer>> = if max_packet_size != 0 {
        None
    } else {
        Some(Box::new(dyn_buf_seek))
    };
    let mut s = AVIOContext::ffio_init_context(
        vec![0; io_buffer_size as usize],
        io_buffer_size,
        true,
        d,
        None,
        Some(write_packet),
        seek,
    );
    s.max_packet_size = max_packet_size;
    s
}

/// `avio_open_dyn_buf()`.
pub fn avio_open_dyn_buf() -> AVIOContext<DynBuffer> {
    url_open_dyn_buf_internal(0)
}

/// `ffio_open_dyn_packet_buf()`.
pub fn ffio_open_dyn_packet_buf(max_packet_size: i32) -> Result<AVIOContext<DynBuffer>, i32> {
    if max_packet_size <= 0 {
        return Err(averror(errno::EINVAL));
    }
    Ok(url_open_dyn_buf_internal(max_packet_size))
}

/// `avio_get_dyn_buf()`.
///
/// C returns a borrowed pointer into either the IO buffer or the dynamic
/// buffer; the safe port returns an owned copy of the same bytes (the flush
/// decision, which is the observable behavior, is identical).
pub fn avio_get_dyn_buf(s: &mut AVIOContext<DynBuffer>) -> (i32, Vec<u8>) {
    if s.error == 0 && s.opaque.size == 0 {
        let len = s.buf_ptr.max(s.buf_ptr_max);
        let len = len.min(s.buffer.len());
        return (len as i32, s.buffer[..len].to_vec());
    }
    s.avio_flush();
    let size = s.opaque.size.max(0) as usize;
    let size = size.min(s.opaque.buffer.len());
    (s.opaque.size, s.opaque.buffer[..size].to_vec())
}

/// `ffio_reset_dyn_buf()`: reset the context, keeping the IO buffer size,
/// write callback, seek callback and max packet size.
pub fn ffio_reset_dyn_buf(s: &mut AVIOContext<DynBuffer>) {
    let max_packet_size = s.max_packet_size;
    let io_buffer_size = s.opaque.io_buffer_size;
    let d = std::mem::take(&mut s.opaque);
    let write_packet = s.write_packet.take();
    let seek = s.seek.take();
    *s = AVIOContext::ffio_init_context(
        vec![0; io_buffer_size as usize],
        io_buffer_size,
        true,
        d,
        None,
        write_packet,
        seek,
    );
    s.max_packet_size = max_packet_size;
    s.opaque.pos = 0;
    s.opaque.size = 0;
}

/// `avio_close_dyn_buf()`: flush, pad with `AV_INPUT_BUFFER_PADDING_SIZE`
/// zeroes (except for packetized buffers), and return
/// `(size - padding, buffer)`.
pub fn avio_close_dyn_buf(mut s: AVIOContext<DynBuffer>) -> (i32, Vec<u8>) {
    let mut padding = 0;
    // don't attempt to pad fixed-size packet buffers
    if s.max_packet_size == 0 {
        s.ffio_fill(0, i64::from(AV_INPUT_BUFFER_PADDING_SIZE));
        padding = AV_INPUT_BUFFER_PADDING_SIZE;
    }
    s.avio_flush();
    let d = s.opaque;
    let size = d.size.max(0) as usize;
    let mut buffer = d.buffer;
    buffer.truncate(size.min(buffer.len()));
    (d.size - padding, buffer)
}

/// `ffio_free_dyn_buf()`.
pub fn ffio_free_dyn_buf(s: &mut Option<AVIOContext<DynBuffer>>) {
    if let Some(mut ctx) = s.take() {
        ctx.opaque.buffer = Vec::new();
    }
}

/// `ffio_open_null_buf()`: an output context that only counts bytes.
pub fn ffio_open_null_buf() -> AVIOContext<DynBuffer> {
    let mut s = url_open_dyn_buf_internal(0);
    s.write_packet = Some(Box::new(null_buf_write));
    s
}

/// `ffio_close_null_buf()`: flush and return `error` if set, else the size.
pub fn ffio_close_null_buf(mut s: AVIOContext<DynBuffer>) -> i32 {
    s.avio_flush();
    if s.error != 0 { s.error } else { s.opaque.size }
}

// ---------------------------------------------------------------------------
// CRC update helpers (`ffio_init_checksum()` callbacks)
// ---------------------------------------------------------------------------

/// `ff_crc04C11DB7_update()`: update the CRC-32/ISO-HDLC (IEEE, non-reflected)
/// checksum with `buf`.
// The C name is kept for the registry; it is not Rust style.
#[allow(non_snake_case)]
pub fn ff_crc04C11DB7_update(checksum: u32, buf: &[u8]) -> u32 {
    match av_crc_get_table(AvCrcId::Crc32Ieee) {
        Some(table) => av_crc(table, checksum, buf),
        // Impossible: the standard tables are built in.
        None => checksum,
    }
}

/// `ff_crcEDB88320_update()`: update the CRC-32 (IEEE, reflected) checksum.
#[allow(non_snake_case)]
pub fn ff_crcEDB88320_update(checksum: u32, buf: &[u8]) -> u32 {
    match av_crc_get_table(AvCrcId::Crc32IeeeLe) {
        Some(table) => av_crc(table, checksum, buf),
        None => checksum,
    }
}

/// `ff_crcA001_update()`: update the CRC-16/ARC (ANSI, reflected) checksum.
#[allow(non_snake_case)]
pub fn ff_crcA001_update(checksum: u32, buf: &[u8]) -> u32 {
    match av_crc_get_table(AvCrcId::Crc16AnsiLe) {
        Some(table) => av_crc(table, checksum, buf),
        None => checksum,
    }
}

/// `GET_UTF8(val, GET_BYTE, ERROR)` from `libavutil/common.h`: decode one
/// UTF-8 code point from `buf` at `q`, advancing `q`. Reads past the end
/// return 0, which is the C NUL terminator of a string. `Err(())` is the C
/// `ERROR` expression. Arithmetic wraps like the C `uint32_t`.
fn get_utf8(buf: &[u8], q: &mut usize) -> Result<u32, ()> {
    let mut next = || {
        let b = buf.get(*q).copied().unwrap_or(0);
        *q += 1;
        b
    };
    let mut val = u32::from(next());
    let mut top = (val & 128) >> 1;
    if (val & 0xc0) == 0x80 || val >= 0xFE {
        return Err(());
    }
    while val & top != 0 {
        let tmp = u32::from(next()).wrapping_sub(128);
        if tmp >> 6 != 0 {
            return Err(());
        }
        val = val.wrapping_shl(6).wrapping_add(tmp);
        top <<= 5;
    }
    Ok(val & top.wrapping_shl(1).wrapping_sub(1))
}

/// `PUT_UTF8(val, tmp, if (q - buf < buflen - 1) *q++ = tmp;)` from
/// `libavutil/common.h`: encode one code point as UTF-8, storing at most
/// `buflen - 1` bytes so `buf` stays NUL-terminable.
fn put_utf8_guarded(buf: &mut [u8], q: &mut usize, buflen: i32, val: u32) {
    let mut emit = |tmp: u8, q: &mut usize| {
        if (*q as i32) < buflen - 1 {
            buf[*q] = tmp;
            *q += 1;
        }
    };
    let in_ = val;
    if in_ < 0x80 {
        emit(in_ as u8, q);
    } else {
        // Only reached with a valid UCS-4 value decoded from UTF-16
        // (<= 0x10FFFF), so `bytes` <= 4 and no C shift overflow occurs.
        let bytes = (av_log2(in_) + 4) / 5;
        let mut shift = (bytes - 1) * 6;
        emit(((256 - (256 >> bytes)) as u32 | (in_ >> shift)) as u8, q);
        while shift >= 6 {
            shift -= 6;
            emit((0x80 | ((in_ >> shift) & 0x3f)) as u8, q);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_read_context_defaults() {
        let s: AVIOContext<()> = AVIOContext::ffio_init_read_context(vec![0; 16], 16);
        assert_eq!(s.buffer_size, 16);
        assert_eq!(s.buf_ptr, 0);
        // No read_packet and read mode: C presets pos/buf_end to buffer_size.
        assert_eq!(s.buf_end, 16);
        assert_eq!(s.pos, 16);
        assert!(!s.write_flag);
        assert_eq!(s.seekable, 0);
        assert_eq!(s.short_seek_threshold, SHORT_SEEK_THRESHOLD);
    }

    #[test]
    fn init_write_context_defaults() {
        let s: AVIOContext<()> = AVIOContext::ffio_init_write_context(vec![0; 16], 16);
        assert!(s.write_flag);
        assert_eq!(s.buf_end, 16);
    }

    #[test]
    fn init_without_read_packet_presets_eof_position() {
        let s: AVIOContext<()> =
            AVIOContext::ffio_init_context(vec![0; 8], 8, false, (), None, None, None);
        assert_eq!(s.pos, 8);
        assert_eq!(s.buf_end, 8);
    }

    #[test]
    fn dyn_buf_seek_returns_zero() {
        let mut d = DynBuffer::default();
        d.size = 10;
        assert_eq!(dyn_buf_seek(&mut d, 4, SEEK_SET), 0);
        assert_eq!(d.pos, 4);
        assert_eq!(
            dyn_buf_seek(&mut d, -5, SEEK_SET),
            i64::from(averror(errno::EINVAL))
        );
    }
}
