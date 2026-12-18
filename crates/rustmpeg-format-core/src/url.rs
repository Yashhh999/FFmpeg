//! `libavformat/avio.c` + `libavformat/url.h`: the URL protocol layer.
//!
//! Literal port of release/9.1. `URLProtocol` is the protocol vtable,
//! `URLContext` the per-connection state. The C `void *priv_data` /
//! `void *opaque` are modelled by [`URLPrivData`], a tagged union of the
//! private data the built-in protocols need (file descriptor / memory
//! buffer); custom protocols cannot stash arbitrary data there.
//!
//! Built-in protocols: `file` (std::fs) and `mem` (`mem:<hex>` initial
//! contents, read/write/seek), enough to exercise the whole open path. The
//! C protocol registry is a global list; here it is an explicit
//! [`UrlProtocolRegistry`] argument (documented deviation, no hidden global
//! state).
//!
//! # Not ported
//!
//! Network protocols and their `rw_timeout`/`prefer_libcurl` handling,
//! `subfile`/`crypto`/`data` option-string parsing (`url_alloc_for_protocol`'s
//! `name,...` suffix), directory IO (`avio_open_dir` and friends),
//! `ffurl_move()`/`ffurl_delete()`, `avio_accept()`/`avio_handshake()`, and
//! `AVClass`/`AVOption`-based protocol private options. `AVDictionary`
//! options are the explicit whitelist/blacklist/rw_timeout fields here.

use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::time::{Duration, Instant};

use rustmpeg_util::avstring::av_match_list;
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_EXIT, AVERROR_PROTOCOL_NOT_FOUND, averror};

use crate::avio::{
    AVIO_FLAG_DIRECT, AVIO_FLAG_NONBLOCK, AVIO_FLAG_READ, AVIO_FLAG_WRITE, AVIO_SEEKABLE_NORMAL,
    AVIO_SEEKABLE_TIME, AVSEEK_FORCE, AVSEEK_SIZE, URL_PROTOCOL_FLAG_NESTED_SCHEME,
    URL_PROTOCOL_FLAG_NETWORK,
};
use crate::aviobuf::{AVIOContext, SEEK_CUR, SEEK_END, SEEK_SET, SeekFn};
use crate::errno;

/// `AVIOInterruptCB` callback: non-zero means "abort".
pub type InterruptFn = Box<dyn FnMut() -> i32>;

/// `AVIOInterruptCB` (the callback; the `opaque` is captured by the closure).
#[derive(Default)]
pub struct AVIOInterruptCB {
    pub callback: Option<InterruptFn>,
}

impl AVIOInterruptCB {
    pub fn new<F: FnMut() -> i32 + 'static>(f: F) -> Self {
        Self {
            callback: Some(Box::new(f)),
        }
    }
}

impl std::fmt::Debug for AVIOInterruptCB {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVIOInterruptCB")
            .field("callback", &self.callback.as_ref().map(|_| "<fn>"))
            .finish()
    }
}

/// Private data of a [`URLContext`] (C `priv_data`).
#[derive(Debug, Default)]
pub enum URLPrivData {
    #[default]
    None,
    /// `FileContext.fd` of the file protocol.
    File(std::fs::File),
    /// In-memory byte stream of the `mem` protocol.
    Memory { data: Vec<u8>, pos: usize },
}

/// Protocol open callback (`int (*url_open)(URLContext *h, const char *url, int flags)`).
pub type UrlOpenFn = fn(&mut URLContext, &str, i32) -> i32;
/// Protocol read callback.
pub type UrlReadFn = fn(&mut URLContext, &mut [u8]) -> i32;
/// Protocol write callback.
pub type UrlWriteFn = fn(&mut URLContext, &[u8]) -> i32;
/// Protocol seek callback.
pub type UrlSeekFn = fn(&mut URLContext, i64, i32) -> i64;
/// Protocol close callback.
pub type UrlCloseFn = fn(&mut URLContext) -> i32;
/// Protocol read-pause callback.
pub type UrlReadPauseFn = fn(&mut URLContext, i32) -> i32;
/// Protocol read-seek callback.
pub type UrlReadSeekFn = fn(&mut URLContext, i32, i64, i32) -> i64;
/// Protocol file-handle callback.
pub type UrlGetFileHandleFn = fn(&mut URLContext) -> i64;
/// Protocol check callback.
pub type UrlCheckFn = fn(&mut URLContext, i32) -> i32;
/// Protocol short-seek callback.
pub type UrlGetShortSeekFn = fn(&mut URLContext) -> i32;

/// `URLProtocol` (url.h).
pub struct URLProtocol {
    pub name: &'static str,
    pub flags: i32,
    pub default_whitelist: Option<&'static str>,
    pub url_open: Option<UrlOpenFn>,
    pub url_read: Option<UrlReadFn>,
    pub url_write: Option<UrlWriteFn>,
    pub url_seek: Option<UrlSeekFn>,
    pub url_close: Option<UrlCloseFn>,
    pub url_read_pause: Option<UrlReadPauseFn>,
    pub url_read_seek: Option<UrlReadSeekFn>,
    pub url_get_file_handle: Option<UrlGetFileHandleFn>,
    pub url_check: Option<UrlCheckFn>,
    pub url_get_short_seek: Option<UrlGetShortSeekFn>,
}

/// `URLContext`.
pub struct URLContext {
    pub prot: Option<&'static URLProtocol>,
    pub filename: String,
    pub flags: i32,
    pub is_streamed: bool,
    pub is_connected: bool,
    pub uses_network: bool,
    pub max_packet_size: i32,
    pub min_packet_size: i32,
    pub rw_timeout: i64,
    pub protocol_whitelist: Option<String>,
    pub protocol_blacklist: Option<String>,
    pub priv_data: URLPrivData,
    pub interrupt_callback: AVIOInterruptCB,
}

impl std::fmt::Debug for URLContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("URLContext")
            .field("prot", &self.prot.map(|p| p.name))
            .field("filename", &self.filename)
            .field("flags", &self.flags)
            .field("is_streamed", &self.is_streamed)
            .field("is_connected", &self.is_connected)
            .field("uses_network", &self.uses_network)
            .field("max_packet_size", &self.max_packet_size)
            .field("min_packet_size", &self.min_packet_size)
            .field("rw_timeout", &self.rw_timeout)
            .field("protocol_whitelist", &self.protocol_whitelist)
            .field("protocol_blacklist", &self.protocol_blacklist)
            .finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------
// file protocol
// ---------------------------------------------------------------------------

/// Strip the `file:` prefix (`av_strstart(filename, "file:", &filename)`).
fn file_strip_prefix(filename: &str) -> &str {
    filename.strip_prefix("file:").unwrap_or(filename)
}

fn file_open(h: &mut URLContext, filename: &str, flags: i32) -> i32 {
    let path = file_strip_prefix(filename);
    let mut opts = OpenOptions::new();
    if flags & AVIO_FLAG_WRITE != 0 && flags & AVIO_FLAG_READ != 0 {
        opts.read(true).write(true).create(true);
    } else if flags & AVIO_FLAG_WRITE != 0 {
        opts.write(true).create(true);
    } else {
        opts.read(true);
    }
    match opts.open(path) {
        Ok(f) => {
            h.priv_data = URLPrivData::File(f);
            0
        }
        Err(e) => averror(errno::from_io_error(&e)),
    }
}

fn file_read(h: &mut URLContext, buf: &mut [u8]) -> i32 {
    match &mut h.priv_data {
        URLPrivData::File(f) => match f.read(buf) {
            // file.c: (ret == 0 && size) ? AVERROR_EOF : ret
            Ok(0) if !buf.is_empty() => AVERROR_EOF,
            Ok(n) => n as i32,
            Err(e) => averror(errno::from_io_error(&e)),
        },
        _ => averror(errno::EBADF),
    }
}

fn file_write(h: &mut URLContext, buf: &[u8]) -> i32 {
    match &mut h.priv_data {
        URLPrivData::File(f) => match f.write(buf) {
            Ok(n) => n as i32,
            Err(e) => averror(errno::from_io_error(&e)),
        },
        _ => averror(errno::EBADF),
    }
}

fn file_seek(h: &mut URLContext, pos: i64, whence: i32) -> i64 {
    let URLPrivData::File(f) = &mut h.priv_data else {
        return i64::from(averror(errno::EBADF));
    };
    if whence == AVSEEK_SIZE {
        return match f.metadata() {
            Ok(m) => m.len() as i64,
            Err(e) => i64::from(averror(errno::from_io_error(&e))),
        };
    }
    let from = match whence {
        SEEK_SET if pos >= 0 => SeekFrom::Start(pos as u64),
        SEEK_SET => return i64::from(averror(errno::EINVAL)),
        SEEK_CUR => SeekFrom::Current(pos),
        SEEK_END => SeekFrom::End(pos),
        _ => return i64::from(averror(errno::EINVAL)),
    };
    match f.seek(from) {
        Ok(p) => p as i64,
        Err(e) => i64::from(averror(errno::from_io_error(&e))),
    }
}

fn file_close(_h: &mut URLContext) -> i32 {
    0
}

fn file_check(h: &mut URLContext, mask: i32) -> i32 {
    let path = file_strip_prefix(&h.filename);
    let Ok(meta) = std::fs::metadata(path) else {
        // access() failure: the C code reports the requested flag as absent.
        return 0;
    };
    let mut ret = 0;
    if mask & AVIO_FLAG_READ != 0 {
        ret |= AVIO_FLAG_READ;
    }
    // C uses access(W_OK); `readonly` is the portable std approximation.
    if mask & AVIO_FLAG_WRITE != 0 && !meta.permissions().readonly() {
        ret |= AVIO_FLAG_WRITE;
    }
    ret
}

/// `ff_file_protocol`.
pub static FILE_PROTOCOL: URLProtocol = URLProtocol {
    name: "file",
    flags: 0,
    default_whitelist: None,
    url_open: Some(file_open),
    url_read: Some(file_read),
    url_write: Some(file_write),
    url_seek: Some(file_seek),
    url_close: Some(file_close),
    url_read_pause: None,
    url_read_seek: None,
    url_get_file_handle: None,
    url_check: Some(file_check),
    url_get_short_seek: None,
};

// ---------------------------------------------------------------------------
// mem protocol (test in-memory stream; Rust-only, mirrors a seekable stream)
// ---------------------------------------------------------------------------

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    let b = s.as_bytes();
    if b.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(b.len() / 2);
    for pair in b.chunks_exact(2) {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        out.push((hi * 16 + lo) as u8);
    }
    Some(out)
}

fn mem_open(h: &mut URLContext, filename: &str, _flags: i32) -> i32 {
    let payload = filename.strip_prefix("mem:").unwrap_or("");
    let Some(data) = hex_decode(payload) else {
        return averror(errno::EINVAL);
    };
    h.priv_data = URLPrivData::Memory { data, pos: 0 };
    0
}

fn mem_read(h: &mut URLContext, buf: &mut [u8]) -> i32 {
    let URLPrivData::Memory { data, pos } = &mut h.priv_data else {
        return averror(errno::EBADF);
    };
    let n = buf.len().min(data.len().saturating_sub(*pos));
    if n == 0 && !buf.is_empty() {
        // Same contract as file.c: signal EOF instead of a zero read (the
        // retry wrapper would spin on 0 forever).
        return AVERROR_EOF;
    }
    buf[..n].copy_from_slice(&data[*pos..*pos + n]);
    *pos += n;
    n as i32
}

fn mem_write(h: &mut URLContext, buf: &[u8]) -> i32 {
    let URLPrivData::Memory { data, pos } = &mut h.priv_data else {
        return averror(errno::EBADF);
    };
    let end = *pos + buf.len();
    if end > data.len() {
        data.resize(end, 0);
    }
    data[*pos..end].copy_from_slice(buf);
    *pos = end;
    buf.len() as i32
}

fn mem_seek(h: &mut URLContext, offset: i64, whence: i32) -> i64 {
    let URLPrivData::Memory { data, pos } = &mut h.priv_data else {
        return i64::from(averror(errno::EBADF));
    };
    if whence == AVSEEK_SIZE {
        return data.len() as i64;
    }
    let base = match whence {
        SEEK_SET => 0,
        SEEK_CUR => *pos as i64,
        SEEK_END => data.len() as i64,
        _ => return i64::from(averror(errno::EINVAL)),
    };
    let Some(target) = base.checked_add(offset) else {
        return i64::from(averror(errno::EINVAL));
    };
    if target < 0 {
        return i64::from(averror(errno::EINVAL));
    }
    *pos = target as usize;
    target
}

fn mem_close(_h: &mut URLContext) -> i32 {
    0
}

/// In-memory protocol (Rust-side stand-in for the C `mem` protocol).
pub static MEM_PROTOCOL: URLProtocol = URLProtocol {
    name: "mem",
    flags: 0,
    default_whitelist: None,
    url_open: Some(mem_open),
    url_read: Some(mem_read),
    url_write: Some(mem_write),
    url_seek: Some(mem_seek),
    url_close: Some(mem_close),
    url_read_pause: None,
    url_read_seek: None,
    url_get_file_handle: None,
    url_check: None,
    url_get_short_seek: None,
};

// ---------------------------------------------------------------------------
// protocol registry / url_find_protocol
// ---------------------------------------------------------------------------

/// Ordered protocol list (`ffurl_get_protocols` in C).
#[derive(Default)]
pub struct UrlProtocolRegistry {
    protocols: Vec<&'static URLProtocol>,
}

impl UrlProtocolRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registry with the built-in `file` and `mem` protocols.
    #[must_use]
    pub fn with_default_protocols() -> Self {
        let mut r = Self::new();
        r.register(&FILE_PROTOCOL);
        r.register(&MEM_PROTOCOL);
        r
    }

    pub fn register(&mut self, prot: &'static URLProtocol) {
        self.protocols.push(prot);
    }

    #[must_use]
    pub fn protocols(&self) -> &[&'static URLProtocol] {
        &self.protocols
    }

    /// `url_find_protocol()`: resolve a filename to a protocol.
    #[must_use]
    pub fn find_protocol(&self, filename: &str) -> Option<&'static URLProtocol> {
        const URL_SCHEME_CHARS: &[u8] =
            b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-.";
        let bytes = filename.as_bytes();
        let proto_len = bytes
            .iter()
            .take_while(|c| URL_SCHEME_CHARS.contains(c))
            .count();

        let at = |i: usize| bytes.get(i).copied().unwrap_or(0);
        let is_dos_path = cfg!(windows) && at(0) != 0 && at(1) == b':';
        let subfile_after = bytes
            .get(proto_len + 1..)
            .is_some_and(|s| s.contains(&b':'));
        let use_file = (at(proto_len) != b':'
            && (!filename.starts_with("subfile,") || !subfile_after))
            || is_dos_path;

        let proto_str: &str = if use_file {
            "file"
        } else {
            let end = proto_len.min(127);
            &filename[..end]
        };
        let proto_nested = match proto_str.find('+') {
            Some(i) => &proto_str[..i],
            None => proto_str,
        };

        for &up in &self.protocols {
            if proto_str == up.name {
                return Some(up);
            }
            if up.flags & URL_PROTOCOL_FLAG_NESTED_SCHEME != 0 && proto_nested == up.name {
                return Some(up);
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// URLContext lifecycle
// ---------------------------------------------------------------------------

/// `url_alloc_for_protocol()`.
///
/// The C `subfile` option-string parsing is not ported (no subfile protocol).
fn url_alloc_for_protocol(
    up: &'static URLProtocol,
    filename: &str,
    flags: i32,
) -> Result<URLContext, i32> {
    if flags & AVIO_FLAG_READ != 0 && up.url_read.is_none() {
        return Err(averror(errno::EIO));
    }
    if flags & AVIO_FLAG_WRITE != 0 && up.url_write.is_none() {
        return Err(averror(errno::EIO));
    }
    Ok(URLContext {
        prot: Some(up),
        filename: filename.to_string(),
        flags,
        is_streamed: false, // default = not streamed
        is_connected: false,
        uses_network: up.flags & URL_PROTOCOL_FLAG_NETWORK != 0,
        max_packet_size: 0, // default: stream file
        min_packet_size: 0,
        rw_timeout: 0,
        protocol_whitelist: None,
        protocol_blacklist: None,
        priv_data: URLPrivData::None,
        interrupt_callback: AVIOInterruptCB::default(),
    })
}

/// `ffurl_alloc()`.
pub fn ffurl_alloc(
    filename: &str,
    flags: i32,
    registry: &UrlProtocolRegistry,
) -> Result<URLContext, i32> {
    match registry.find_protocol(filename) {
        Some(up) => url_alloc_for_protocol(up, filename, flags),
        None => Err(AVERROR_PROTOCOL_NOT_FOUND),
    }
}

/// `ff_check_interrupt()`.
pub fn ff_check_interrupt(cb: &mut AVIOInterruptCB) -> i32 {
    match cb.callback.as_mut() {
        Some(f) => f(),
        None => 0,
    }
}

/// `ffurl_connect()`.
pub fn ffurl_connect(uc: &mut URLContext) -> i32 {
    let Some(prot) = uc.prot else {
        return averror(errno::EINVAL);
    };
    if let Some(whitelist) = &uc.protocol_whitelist {
        if !av_match_list(prot.name, whitelist, b',') {
            return averror(errno::EINVAL);
        }
    }
    if let Some(blacklist) = &uc.protocol_blacklist {
        if av_match_list(prot.name, blacklist, b',') {
            return averror(errno::EINVAL);
        }
    }
    if uc.protocol_whitelist.is_none() {
        if let Some(dw) = prot.default_whitelist {
            uc.protocol_whitelist = Some(dw.to_string());
        }
    }

    let err = match prot.url_open {
        Some(open) => {
            // C passes a pointer into the context; Rust passes an owned copy
            // so `&mut uc` and the filename cannot alias.
            let filename = uc.filename.clone();
            open(uc, &filename, uc.flags)
        }
        None => averror(errno::EINVAL),
    };
    if err != 0 {
        return err;
    }
    uc.is_connected = true;
    // We must be careful here as ffurl_seek() could be slow, for example for
    // http.
    if uc.flags & AVIO_FLAG_WRITE != 0 || prot.name == "file" {
        if !uc.is_streamed && ffurl_seek2(uc, 0, SEEK_SET) < 0 {
            uc.is_streamed = true;
        }
    }
    0
}

/// `ffurl_open_whitelist()` (the `AVDictionary` options are the explicit
/// `whitelist`/`blacklist` arguments here).
pub fn ffurl_open_whitelist(
    filename: &str,
    flags: i32,
    whitelist: Option<&str>,
    blacklist: Option<&str>,
    registry: &UrlProtocolRegistry,
) -> Result<URLContext, i32> {
    let mut uc = ffurl_alloc(filename, flags, registry)?;
    uc.protocol_whitelist = whitelist.map(str::to_string);
    uc.protocol_blacklist = blacklist.map(str::to_string);
    let ret = ffurl_connect(&mut uc);
    if ret != 0 {
        let _ = ffurl_close(uc);
        return Err(ret);
    }
    Ok(uc)
}

/// `ffurl_read2()`.
pub fn ffurl_read2(h: &mut URLContext, buf: &mut [u8]) -> i32 {
    if h.flags & AVIO_FLAG_READ == 0 {
        return averror(errno::EIO);
    }
    retry_transfer_wrapper(h, 1, |h, off| match h.prot.and_then(|p| p.url_read) {
        Some(f) => f(h, &mut buf[off..]),
        None => averror(errno::EIO),
    })
}

/// `ffurl_read_complete()`.
pub fn ffurl_read_complete(h: &mut URLContext, buf: &mut [u8]) -> i32 {
    if h.flags & AVIO_FLAG_READ == 0 {
        return averror(errno::EIO);
    }
    let size = buf.len();
    retry_transfer_wrapper(h, size, |h, off| match h.prot.and_then(|p| p.url_read) {
        Some(f) => f(h, &mut buf[off..]),
        None => averror(errno::EIO),
    })
}

/// `ffurl_write2()`.
pub fn ffurl_write2(h: &mut URLContext, buf: &[u8]) -> i32 {
    if h.flags & AVIO_FLAG_WRITE == 0 {
        return averror(errno::EIO);
    }
    // avoid sending too big packets
    if h.max_packet_size != 0 && (buf.len() as i64) > i64::from(h.max_packet_size) {
        return averror(errno::EIO);
    }
    retry_transfer_wrapper(h, buf.len(), |h, off| {
        match h.prot.and_then(|p| p.url_write) {
            Some(f) => f(h, &buf[off..]),
            None => averror(errno::EIO),
        }
    })
}

/// `ffurl_seek2()`.
pub fn ffurl_seek2(h: &mut URLContext, pos: i64, whence: i32) -> i64 {
    let Some(prot) = h.prot else {
        return i64::from(averror(errno::EINVAL));
    };
    let Some(seek) = prot.url_seek else {
        return i64::from(averror(errno::ENOSYS));
    };
    seek(h, pos, whence & !AVSEEK_FORCE)
}

/// `ffurl_size()`.
pub fn ffurl_size(h: &mut URLContext) -> i64 {
    let mut size = ffurl_seek2(h, 0, AVSEEK_SIZE);
    if size < 0 {
        let pos = ffurl_seek2(h, 0, SEEK_CUR);
        size = ffurl_seek2(h, -1, SEEK_END);
        if size < 0 {
            return size;
        }
        size += 1;
        ffurl_seek2(h, pos, SEEK_SET);
    }
    size
}

/// `ffurl_close()`.
pub fn ffurl_close(mut h: URLContext) -> i32 {
    let mut ret = 0;
    if h.is_connected {
        if let Some(close) = h.prot.and_then(|p| p.url_close) {
            ret = close(&mut h);
        }
    }
    ret
}

/// `ffurl_closep()`.
pub fn ffurl_closep(h: &mut Option<URLContext>) -> i32 {
    match h.take() {
        Some(ctx) => ffurl_close(ctx),
        None => 0,
    }
}

/// `ffurl_get_short_seek()`.
pub fn ffurl_get_short_seek(h: &mut URLContext) -> i32 {
    match h.prot.and_then(|p| p.url_get_short_seek) {
        Some(f) => f(h),
        None => averror(errno::ENOSYS),
    }
}

/// `retry_transfer_wrapper()`: keep transferring until `size_min` bytes were
/// moved, `AVERROR_EOF` (with a partial result returned), a hard error, or
/// the non-block flag short-circuits. `transfer` performs one protocol call
/// for the byte range starting at the given offset.
fn retry_transfer_wrapper<F>(h: &mut URLContext, size_min: usize, mut transfer: F) -> i32
where
    F: FnMut(&mut URLContext, usize) -> i32,
{
    let mut len: i32 = 0;
    let mut fast_retries = 5;
    let mut wait_since: Option<Instant> = None;

    while (len as usize) < size_min {
        if ff_check_interrupt(&mut h.interrupt_callback) != 0 {
            return AVERROR_EXIT;
        }
        let ret = transfer(h, len as usize);
        if ret == averror(errno::EINTR) {
            continue;
        }
        if h.flags & AVIO_FLAG_NONBLOCK != 0 {
            return ret;
        }
        let mut ret = ret;
        if ret == averror(errno::EAGAIN) {
            ret = 0;
            if fast_retries > 0 {
                fast_retries -= 1;
            } else {
                if h.rw_timeout != 0 {
                    let now = Instant::now();
                    match wait_since {
                        None => wait_since = Some(now),
                        Some(t0) => {
                            let elapsed = now.duration_since(t0);
                            if elapsed > Duration::from_micros(h.rw_timeout.max(0) as u64) {
                                return averror(errno::EIO);
                            }
                        }
                    }
                }
                std::thread::sleep(Duration::from_micros(1000));
            }
        } else if ret == AVERROR_EOF {
            return if len > 0 { len } else { AVERROR_EOF };
        } else if ret < 0 {
            return ret;
        }
        if ret > 0 {
            fast_retries = fast_retries.max(2);
            wait_since = None;
        }
        len += ret;
    }
    len
}

// ---------------------------------------------------------------------------
// AVIOContext over a URLContext (`ffio_fdopen` and friends)
// ---------------------------------------------------------------------------

/// `ffio_fdopen()`: wrap a connected URLContext in an AVIOContext.
pub fn ffio_fdopen(h: URLContext) -> Result<AVIOContext<URLContext>, i32> {
    let max_packet_size = h.max_packet_size;
    let mut buffer_size = if max_packet_size != 0 {
        max_packet_size // no need to bufferize more than one packet
    } else if h.uses_network && h.flags & AVIO_FLAG_WRITE == 0 {
        crate::aviobuf::NETWORK_IO_BUFFER_SIZE
    } else {
        crate::aviobuf::IO_BUFFER_SIZE
    };
    if h.flags & AVIO_FLAG_WRITE == 0 && h.is_streamed {
        if buffer_size > i32::MAX / 2 {
            return Err(averror(errno::EINVAL));
        }
        buffer_size *= 2;
    }
    let write_flag = h.flags & AVIO_FLAG_WRITE != 0;
    // C always passes both ffurl_read2 and ffurl_write2 to avio_alloc_context().
    let read_packet = Some(
        Box::new(|h: &mut URLContext, buf: &mut [u8]| ffurl_read2(h, buf))
            as crate::aviobuf::ReadPacketFn<URLContext>,
    );
    let write_packet = Some(
        Box::new(|h: &mut URLContext, buf: &[u8]| ffurl_write2(h, buf))
            as crate::aviobuf::WritePacketFn<URLContext>,
    );
    let seek: Option<SeekFn<URLContext>> =
        Some(Box::new(|h, off, whence| ffurl_seek2(h, off, whence)));

    let mut s = AVIOContext::avio_alloc_context(
        vec![0; buffer_size.max(0) as usize],
        buffer_size,
        write_flag,
        h,
        read_packet,
        write_packet,
        seek,
    );
    if let Some(wl) = s.opaque.protocol_whitelist.clone() {
        s.protocol_whitelist = Some(wl);
    }
    if let Some(bl) = s.opaque.protocol_blacklist.clone() {
        s.protocol_blacklist = Some(bl);
    }
    s.direct = s.opaque.flags & AVIO_FLAG_DIRECT != 0;
    s.seekable = if s.opaque.is_streamed {
        0
    } else {
        AVIO_SEEKABLE_NORMAL
    };
    s.max_packet_size = max_packet_size;
    s.min_packet_size = s.opaque.min_packet_size;
    if let Some(prot) = s.opaque.prot {
        if let Some(f) = prot.url_read_pause {
            s.read_pause = Some(Box::new(f));
        }
        if let Some(f) = prot.url_read_seek {
            s.read_seek = Some(Box::new(f));
            s.seekable |= AVIO_SEEKABLE_TIME;
        }
    }
    s.short_seek_get = Some(ffurl_get_short_seek);
    Ok(s)
}

/// `ffio_open_whitelist2()`.
pub fn ffio_open_whitelist(
    filename: &str,
    flags: i32,
    whitelist: Option<&str>,
    blacklist: Option<&str>,
    registry: &UrlProtocolRegistry,
) -> Result<AVIOContext<URLContext>, i32> {
    let h = ffurl_open_whitelist(filename, flags, whitelist, blacklist, registry)?;
    ffio_fdopen(h)
}

/// `avio_open2()` (the `AVDictionary`/`AVIOInterruptCB` options are explicit
/// arguments here; the interrupt callback is installed on the URLContext by
/// the caller).
pub fn avio_open2(
    filename: &str,
    flags: i32,
    registry: &UrlProtocolRegistry,
) -> Result<AVIOContext<URLContext>, i32> {
    ffio_open_whitelist(filename, flags, None, None, registry)
}

/// `avio_open()`.
pub fn avio_open(
    filename: &str,
    flags: i32,
    registry: &UrlProtocolRegistry,
) -> Result<AVIOContext<URLContext>, i32> {
    avio_open2(filename, flags, registry)
}

/// `avio_find_protocol_name()`.
#[must_use]
pub fn avio_find_protocol_name(url: &str, registry: &UrlProtocolRegistry) -> Option<&'static str> {
    registry.find_protocol(url).map(|p| p.name)
}

/// `avio_check()`.
pub fn avio_check(url: &str, flags: i32, registry: &UrlProtocolRegistry) -> i32 {
    let mut h = match ffurl_alloc(url, flags, registry) {
        Ok(h) => h,
        Err(e) => return e,
    };
    let ret = match h.prot.and_then(|p| p.url_check) {
        Some(check) => check(&mut h, flags),
        None => {
            let ret = ffurl_connect(&mut h);
            if ret >= 0 { flags } else { ret }
        }
    };
    let _ = ffurl_close(h);
    ret
}

/// `avio_close()` for a URL-backed context: flush, then close the protocol.
/// A protocol close error wins over the latched AVIO error, as in C.
pub fn avio_close(mut s: AVIOContext<URLContext>) -> i32 {
    let error = s.avio_close();
    let h = s.opaque;
    let ret = ffurl_close(h);
    if ret < 0 { ret } else { error }
}

/// `avio_closep()`.
pub fn avio_closep(s: &mut Option<AVIOContext<URLContext>>) -> i32 {
    match s.take() {
        Some(ctx) => avio_close(ctx),
        None => 0,
    }
}
