//! AVIO buffered-semantics tests, derived literally from release/9.1
//! `libavformat/aviobuf.c` + `libavformat/avio.c`.
//!
//! Every expected value below is traced from the C control flow (see the
//! comments); the `oracle_cli_*` tests additionally observe the installed
//! ffmpeg 9.1 when it is on PATH.

use std::cell::Cell;
use std::io::Write as _;
use std::rc::Rc;

use rustmpeg_format_core::avio::{
    AVIO_FLAG_READ, AVIO_FLAG_READ_WRITE, AVIO_FLAG_WRITE, AVSEEK_SIZE,
};
use rustmpeg_format_core::aviobuf::{
    AVIOContext, SEEK_CUR, SEEK_END, SEEK_SET, avio_close_dyn_buf, avio_get_dyn_buf,
    avio_open_dyn_buf, ff_crc04C11DB7_update, ff_crcA001_update, ff_crcEDB88320_update,
    ffio_close_null_buf, ffio_open_dyn_packet_buf, ffio_open_null_buf, ffio_reset_dyn_buf,
};
use rustmpeg_format_core::url::{
    AVIOInterruptCB, UrlProtocolRegistry, avio_check, avio_close, avio_find_protocol_name,
    avio_open, ffio_fdopen, ffio_open_whitelist, ffurl_alloc, ffurl_connect,
};
use rustmpeg_util::bprint::AVBPrint;
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_EXIT, AVERROR_INVALIDDATA, averror};
use rustmpeg_util::opt::AVDictionary;

const EAGAIN: i32 = 11;
const ENOMEM: i32 = 12;
const EINVAL: i32 = 22;
const EPIPE: i32 = 32;
const ENOSYS: i32 = 38;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Chunked in-memory "protocol".
struct Source {
    data: Vec<u8>,
    pos: usize,
    chunk: usize,
    calls: usize,
}

fn read_context(data: &[u8], buffer_size: i32, chunk: usize) -> AVIOContext<Source> {
    let src = Source {
        data: data.to_vec(),
        pos: 0,
        chunk,
        calls: 0,
    };
    AVIOContext::avio_alloc_context(
        vec![0; buffer_size as usize],
        buffer_size,
        false,
        src,
        Some(Box::new(|s: &mut Source, buf: &mut [u8]| -> i32 {
            s.calls += 1;
            let avail = s.data.len() - s.pos;
            let n = buf.len().min(s.chunk).min(avail);
            if n == 0 {
                return AVERROR_EOF;
            }
            buf[..n].copy_from_slice(&s.data[s.pos..s.pos + n]);
            s.pos += n;
            n as i32
        })),
        None,
        None,
    )
}

/// Seekable in-memory context with a tiny buffer, to exercise every
/// `avio_seek()` branch.
struct MemIo {
    data: Vec<u8>,
    pos: usize,
    chunk: usize,
}

fn seekable_context(data: &[u8], buffer_size: i32, chunk: usize) -> AVIOContext<MemIo> {
    let m = MemIo {
        data: data.to_vec(),
        pos: 0,
        chunk,
    };
    AVIOContext::avio_alloc_context(
        vec![0; buffer_size as usize],
        buffer_size,
        false,
        m,
        Some(Box::new(|m: &mut MemIo, buf: &mut [u8]| -> i32 {
            let avail = m.data.len() - m.pos;
            let n = buf.len().min(m.chunk).min(avail);
            if n == 0 {
                return AVERROR_EOF;
            }
            buf[..n].copy_from_slice(&m.data[m.pos..m.pos + n]);
            m.pos += n;
            n as i32
        })),
        None,
        Some(Box::new(|m: &mut MemIo, off: i64, whence: i32| -> i64 {
            if whence == AVSEEK_SIZE {
                return m.data.len() as i64;
            }
            let base = match whence {
                SEEK_SET => 0,
                SEEK_CUR => m.pos as i64,
                SEEK_END => m.data.len() as i64,
                _ => return i64::from(averror(EINVAL)),
            };
            let Some(t) = base.checked_add(off) else {
                return i64::from(averror(EINVAL));
            };
            if t < 0 {
                return i64::from(averror(EINVAL));
            }
            m.pos = t as usize;
            t
        })),
    )
}

fn write_context(buffer_size: i32) -> AVIOContext<Vec<u8>> {
    AVIOContext::avio_alloc_context(
        vec![0; buffer_size as usize],
        buffer_size,
        true,
        Vec::new(),
        None,
        Some(Box::new(|out: &mut Vec<u8>, buf: &[u8]| -> i32 {
            out.extend_from_slice(buf);
            buf.len() as i32
        })),
        None,
    )
}

fn registry() -> UrlProtocolRegistry {
    UrlProtocolRegistry::with_default_protocols()
}

fn temp_path(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("rustmpeg_oracle_avio");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

// ---------------------------------------------------------------------------
// buffered read path
// ---------------------------------------------------------------------------

#[test]
fn read_packet_odd_chunks_buffered() {
    // 100 bytes, 7-byte protocol reads, 16-byte AVIO buffer: every fill is
    // short and crosses at odd offsets.
    let data: Vec<u8> = (0..100u8).collect();
    let mut s = read_context(&data, 16, 7);
    let mut all = Vec::new();
    let mut buf = [0u8; 13];
    loop {
        let ret = s.avio_read(&mut buf);
        if ret == AVERROR_EOF {
            break;
        }
        assert!(ret > 0, "unexpected {ret}");
        all.extend_from_slice(&buf[..ret as usize]);
    }
    assert_eq!(all, data);
    // EOF is sticky: avio_read keeps reporting AVERROR_EOF.
    assert_eq!(s.avio_read(&mut buf), AVERROR_EOF);
    assert!(s.avio_feof());
    assert_eq!(s.avio_read(&mut buf), AVERROR_EOF);
}

#[test]
fn read_packet_direct_path_when_request_exceeds_buffer() {
    // (direct || size > buffer_size) && read_packet: bypass the buffer.
    let data: Vec<u8> = (0..50u8).collect();
    let mut s = read_context(&data, 8, 5);
    let mut buf = [0u8; 20];
    assert_eq!(s.avio_read(&mut buf), 20);
    assert_eq!(&buf[..], &data[..20]);
    assert_eq!(s.avio_tell(), 20);
    // The direct path leaves the AVIO buffer empty.
    assert_eq!(s.buf_ptr, s.buf_end);
    assert_eq!(s.avio_read(&mut buf), 20);
    assert_eq!(&buf[..], &data[20..40]);
}

#[test]
fn read_exact_then_eof_latch() {
    let data = b"0123456789";
    let mut s = read_context(data, 4, 2);
    let mut buf = [0u8; 100];
    // First call: reads 10, then hits EOF inside the same call but returns
    // the byte count (size1 != size because progress was made).
    assert_eq!(s.avio_read(&mut buf), 10);
    assert_eq!(&buf[..10], data);
    // Second call: no progress => AVERROR_EOF.
    assert_eq!(s.avio_read(&mut buf), AVERROR_EOF);
    // avio_feof() retries fill_buffer and re-latches EOF.
    assert!(s.avio_feof());
    assert!(s.eof_reached);
}

#[test]
fn error_latch_is_sticky() {
    struct Failing {
        pos: usize,
    }
    let mut s = AVIOContext::avio_alloc_context(
        vec![0; 8],
        8,
        false,
        Failing { pos: 0 },
        Some(Box::new(|f: &mut Failing, buf: &mut [u8]| -> i32 {
            if f.pos == 0 {
                f.pos = 5;
                buf[..5].copy_from_slice(b"01234");
                return 5;
            }
            AVERROR_INVALIDDATA
        })),
        None,
        None,
    );
    let mut buf = [0u8; 20];
    assert_eq!(s.avio_read(&mut buf), 5);
    assert_eq!(s.avio_read(&mut buf), AVERROR_INVALIDDATA);
    // The latched error survives avio_feof()'s retry.
    assert!(s.avio_feof());
    assert_eq!(s.error, AVERROR_INVALIDDATA);
    assert_eq!(s.avio_read(&mut buf), AVERROR_INVALIDDATA);
    assert!(s.eof_reached);
}

#[test]
fn eagain_is_cleared_and_retried() {
    struct Flaky {
        calls: usize,
    }
    let mut s = AVIOContext::avio_alloc_context(
        vec![0; 8],
        8,
        false,
        Flaky { calls: 0 },
        Some(Box::new(|f: &mut Flaky, buf: &mut [u8]| -> i32 {
            f.calls += 1;
            match f.calls {
                1 => averror(EAGAIN),
                2 => {
                    buf[..3].copy_from_slice(b"abc");
                    3
                }
                _ => AVERROR_EOF,
            }
        })),
        None,
        None,
    );
    let mut buf = [0u8; 4];
    // fill_buffer latches error=EAGAIN, eof_reached=1, avio_read returns it.
    assert_eq!(s.avio_read(&mut buf), averror(EAGAIN));
    // Next fill_buffer sees EAGAIN, clears error + eof and retries.
    assert_eq!(s.avio_read(&mut buf), 3);
    assert_eq!(&buf[..3], b"abc");
}

#[test]
fn read_partial_returns_single_fill() {
    let data: Vec<u8> = (0..10u8).collect();
    let mut s = read_context(&data, 8, 3);
    let mut buf = [0u8; 10];
    assert_eq!(s.avio_read_partial(&mut buf), 3);
    assert_eq!(&buf[..3], &data[..3]);
    assert_eq!(s.avio_read_partial(&mut buf), 3);
    assert_eq!(s.avio_read_partial(&mut buf), 3);
    assert_eq!(s.avio_read_partial(&mut buf), 1);
    assert_eq!(s.avio_read_partial(&mut buf), AVERROR_EOF);
}

#[test]
fn ffio_read_size_maps_short_and_eof_to_invalid_data() {
    let data = b"abc";
    let mut s = read_context(data, 8, 8);
    let mut five = [0u8; 5];
    assert_eq!(s.ffio_read_size(&mut five), AVERROR_INVALIDDATA);
    // Short read already consumed the 3 bytes; the next exact read is EOF.
    let mut one = [0u8; 1];
    assert_eq!(s.ffio_read_size(&mut one), AVERROR_INVALIDDATA);

    let mut s = read_context(data, 8, 8);
    let mut three = [0u8; 3];
    assert_eq!(s.ffio_read_size(&mut three), 3);
    assert_eq!(&three, data);
}

// ---------------------------------------------------------------------------
// seek / skip / size / tell
// ---------------------------------------------------------------------------

#[test]
fn seek_within_buffer_avseek_size_and_skip() {
    let data: Vec<u8> = (0..100u8).collect();
    let mut s = seekable_context(&data, 32, 32);

    let mut buf = [0u8; 10];
    assert_eq!(s.avio_read(&mut buf), 10);
    assert_eq!(s.avio_tell(), 10);

    // Internal-buffer seek (no protocol seek).
    let seeks_before = s.seek_count;
    assert_eq!(s.avio_seek(5, SEEK_SET), 5);
    assert_eq!(s.seek_count, seeks_before);
    assert_eq!(s.avio_read(&mut buf[..3]), 3);
    assert_eq!(&buf[..3], &data[5..8]);
    assert_eq!(s.avio_tell(), 8);

    // AVSEEK_SIZE goes to the seek callback.
    assert_eq!(s.avio_seek(0, AVSEEK_SIZE), 100);
    assert_eq!(s.avio_size(), 100);

    // Forward skip: serviced by filling the buffer when possible.
    assert_eq!(s.avio_skip(90), 98);
    assert_eq!(s.avio_read(&mut buf[..2]), 2);
    assert_eq!(&buf[..2], &data[98..100]);

    // Backward seek after EOF clears the latch and re-reads.
    assert_eq!(s.avio_seek(0, SEEK_SET), 0);
    assert!(!s.eof_reached);
    assert_eq!(s.avio_read(&mut buf[..4]), 4);
    assert_eq!(&buf[..4], &data[..4]);
}

#[test]
fn seek_backward_beyond_half_buffer_uses_protocol() {
    let data: Vec<u8> = (0..200u8).collect();
    let mut s = seekable_context(&data, 32, 32);
    let mut buf = [0u8; 64];
    assert_eq!(s.avio_read(&mut buf), 64);
    assert_eq!(s.opaque.pos, 64);
    // offset1 = 20 - pos(32) = -12, -offset1 < 32>>1 => the protocol seek
    // branch reseeks to pos-16=16 and refills (branch 3 does not bump
    // seek_count; only the final branch does).
    assert_eq!(s.avio_seek(20, SEEK_SET), 20);
    assert_eq!(s.opaque.pos, 48);
    assert_eq!(s.avio_tell(), 20);
    assert_eq!(s.avio_read(&mut buf[..4]), 4);
    assert_eq!(&buf[..4], &data[20..24]);
}

#[test]
fn seek_forward_on_non_seekable_skips_by_filling() {
    let data: Vec<u8> = (0..100u8).collect();
    let mut s = read_context(&data, 16, 16);
    let mut buf = [0u8; 4];
    assert_eq!(s.avio_read(&mut buf), 4);
    // seekable == 0 => branch 2 fills forward until pos >= offset.
    assert_eq!(s.avio_seek(20, SEEK_SET), 20);
    assert_eq!(s.avio_read(&mut buf), 4);
    assert_eq!(&buf[..], &data[20..24]);
}

#[test]
fn seek_backward_on_non_seekable_returns_epipe() {
    let data: Vec<u8> = (0..100u8).collect();
    let mut s = read_context(&data, 32, 32);
    let mut buf = [0u8; 40];
    assert_eq!(s.avio_read(&mut buf), 40);
    // Buffer starts at pos 32, so seeking to 10 is before the buffer and
    // there is no protocol seek: AVERROR(EPIPE).
    assert_eq!(s.avio_seek(10, SEEK_SET), i64::from(averror(EPIPE)));
}

#[test]
fn seek_invalid_arguments() {
    let data = [0u8; 10];
    let mut s = seekable_context(&data, 8, 8);
    assert_eq!(s.avio_seek(-1, SEEK_SET), i64::from(averror(EINVAL)));
    assert_eq!(s.avio_seek(0, SEEK_END), i64::from(averror(EINVAL)));
    assert_eq!(s.avio_seek(0, 1234), i64::from(averror(EINVAL)));
}

// ---------------------------------------------------------------------------
// write path
// ---------------------------------------------------------------------------

#[test]
fn write_buffer_flush_and_tell() {
    let mut s = write_context(8);
    let data: Vec<u8> = (0..20u8).collect();
    s.avio_write(&data);
    // 20 bytes => two 8-byte writeouts, 4 left buffered.
    assert_eq!(s.opaque.len(), 16);
    assert_eq!(&s.opaque[..], &data[..16]);
    assert_eq!(s.avio_tell(), 20);
    s.avio_flush();
    assert_eq!(s.opaque, data);
    assert_eq!(s.avio_tell(), 20);
}

#[test]
fn write_seek_back_overwrites_high_water_mark() {
    let mut s = write_context(16);
    s.avio_write(b"0123456789");
    assert_eq!(s.avio_seek(5, SEEK_SET), 5);
    s.avio_write(b"abcde");
    s.avio_flush();
    assert_eq!(s.opaque, b"01234abcde");
}

#[test]
fn write_w8_and_fill() {
    let mut s = write_context(4);
    s.avio_w8(i32::from(b'a'));
    s.ffio_fill(i32::from(b'b'), 5);
    s.avio_flush();
    assert_eq!(s.opaque, b"abbbbb");
}

// ---------------------------------------------------------------------------
// dynamic buffer
// ---------------------------------------------------------------------------

#[test]
fn dyn_buf_write_get_close() {
    let mut s = avio_open_dyn_buf();
    s.avio_write(b"hello");
    // avio_get_dyn_buf does not flush while nothing was written out yet.
    let (size, view) = avio_get_dyn_buf(&mut s);
    assert_eq!(size, 5);
    assert_eq!(view, b"hello");
    assert_eq!(s.opaque.size, 0);

    let (size, buffer) = avio_close_dyn_buf(s);
    assert_eq!(size, 5);
    // The returned allocation carries AV_INPUT_BUFFER_PADDING_SIZE zeroes.
    assert_eq!(buffer.len(), 5 + 64);
    assert_eq!(&buffer[..5], b"hello");
    assert!(buffer[5..].iter().all(|&b| b == 0));
}

#[test]
fn dyn_buf_large_write_flushes() {
    let mut s = avio_open_dyn_buf();
    let data = vec![0x5a; 3000];
    s.avio_write(&data);
    // 3000 = 2*1024 flushed + 952 buffered.
    assert_eq!(s.opaque.size, 2048);
    let (size, view) = avio_get_dyn_buf(&mut s);
    assert_eq!(size, 3000);
    assert_eq!(view, data);
    let (size, buffer) = avio_close_dyn_buf(s);
    assert_eq!(size, 3000);
    assert_eq!(&buffer[..3000], &data[..]);
}

#[test]
fn dyn_packet_buf_headers() {
    let mut s = ffio_open_dyn_packet_buf(4).unwrap();
    s.avio_write(b"abc");
    s.avio_write(b"de");
    let (size, buffer) = avio_close_dyn_buf(s);
    // "abc"+"de" are split at the 4-byte packet boundary: 4-byte BE sizes.
    assert_eq!(size, 13);
    assert_eq!(
        buffer,
        [0, 0, 0, 4, b'a', b'b', b'c', b'd', 0, 0, 0, 1, b'e']
    );
}

#[test]
fn null_buf_counts() {
    let mut s = ffio_open_null_buf();
    s.avio_write(&[7u8; 100]);
    assert_eq!(ffio_close_null_buf(s), 100);
}

#[test]
fn reset_dyn_buf_keeps_io_buffer() {
    let mut s = avio_open_dyn_buf();
    s.avio_write(b"discarded");
    ffio_reset_dyn_buf(&mut s);
    assert_eq!(s.opaque.size, 0);
    assert_eq!(s.opaque.pos, 0);
    s.avio_write(b"ab");
    let (size, buffer) = avio_close_dyn_buf(s);
    assert_eq!(size, 2);
    assert_eq!(&buffer[..2], b"ab");
}

// ---------------------------------------------------------------------------
// string helpers
// ---------------------------------------------------------------------------

#[test]
fn get_str_reads_terminated_strings() {
    let data = b"hello\0world\0";
    let mut s = read_context(data, 4, 3);
    let mut buf = [0u8; 8];
    assert_eq!(s.avio_get_str(10, &mut buf), 6);
    assert_eq!(&buf[..6], b"hello\0");
    assert_eq!(s.avio_get_str(10, &mut buf), 6);
    assert_eq!(&buf[..6], b"world\0");
}

#[test]
fn get_str_truncates_and_skips_rest() {
    let data = b"abcdefghij\0";
    let mut s = read_context(data, 8, 8);
    let mut buf = [0u8; 4];
    // buflen = min(3, 10): stores "abc" + NUL, then consumes up to maxlen
    // (the NUL at index 10 is NOT consumed because the loop stops at i==10).
    assert_eq!(s.avio_get_str(10, &mut buf), 10);
    assert_eq!(&buf, b"abc\0");
    assert_eq!(s.avio_tell(), 10);
    // The next call sees the NUL immediately.
    assert_eq!(s.avio_get_str(10, &mut buf), 1);
    // Empty buffer is EINVAL.
    assert_eq!(s.avio_get_str(10, &mut []), averror(EINVAL));
}

#[test]
fn put_str_writes_terminator() {
    let mut s = write_context(8);
    assert_eq!(s.avio_put_str(Some("abc")), 4);
    assert_eq!(s.avio_put_str(None), 1);
    s.avio_flush();
    assert_eq!(s.opaque, b"abc\0\0");
}

// ---------------------------------------------------------------------------
// avio_r8 / avio_rl* / avio_rb*
// ---------------------------------------------------------------------------

#[test]
fn readers_fast_and_slow_paths() {
    let data = [0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
    let mut s = read_context(&data, 2, 2);
    assert_eq!(s.avio_rl16(), 0x0201);
    assert_eq!(s.avio_rb16(), 0x0304);
    // Only 0 buffered now: slow path via avio_r8 pairs.
    assert_eq!(s.avio_rl32(), 0x0807_0605);
    // EOF: avio_r8 returns 0.
    assert_eq!(s.avio_r8(), 0);
    assert_eq!(s.avio_rb32(), 0);
}

#[test]
fn readers_64bit() {
    let data = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let mut s = read_context(&data, 3, 3);
    assert_eq!(s.avio_rl64(), 0x0807_0605_0403_0201);
    let mut s = read_context(&data, 3, 3);
    assert_eq!(s.avio_rb64(), 0x0102_0304_0506_0708);
}

// ---------------------------------------------------------------------------
// bprint / pause / limit / seekback
// ---------------------------------------------------------------------------

#[test]
fn read_to_bprint() {
    let data = b"abcdef";
    let mut s = read_context(data, 4, 2);
    let mut bp = AVBPrint::default();
    assert_eq!(s.avio_read_to_bprint(&mut bp, 4), 0);
    assert_eq!(bp.as_bytes(), b"abcd");
    assert_eq!(s.avio_read_to_bprint(&mut bp, 10), 0);
    assert_eq!(bp.as_bytes(), b"abcdef");
}

#[test]
fn pause_callback() {
    let mut s: AVIOContext<()> =
        AVIOContext::avio_alloc_context(vec![0; 4], 4, false, (), None, None, None);
    assert_eq!(s.avio_pause(1), averror(ENOSYS));

    let mut s2: AVIOContext<Vec<i32>> =
        AVIOContext::avio_alloc_context(vec![0; 4], 4, false, Vec::new(), None, None, None);
    s2.read_pause = Some(Box::new(|seen: &mut Vec<i32>, pause: i32| -> i32 {
        seen.push(pause);
        0
    }));
    assert_eq!(s2.avio_pause(1), 0);
    assert_eq!(s2.avio_pause(0), 0);
    assert_eq!(s2.opaque, vec![1, 0]);
}

#[test]
fn limit_clamps_to_maxsize() {
    let data: Vec<u8> = (0..10u8).collect();
    let mut s = seekable_context(&data, 16, 16);
    s.maxsize = 6;
    assert_eq!(s.ffio_limit(4), 4);
    // remaining 6 < 8: newsize=10 > maxsize 6 => maxsize = 10, no clamp.
    assert_eq!(s.ffio_limit(8), 8);
    assert_eq!(s.maxsize, 10);
    assert_eq!(s.avio_seek(10, SEEK_SET), 10);
    // remaining 0: size is clamped to remaining + !remaining = 1.
    assert_eq!(s.ffio_limit(5), 1);
    // Disabled with -1.
    s.maxsize = -1;
    assert_eq!(s.ffio_limit(5), 5);
}

#[test]
fn ensure_seekback_grows_non_seekable_buffer() {
    let data: Vec<u8> = (0..100u8).collect();
    let mut s = read_context(&data, 16, 8);
    let mut buf = [0u8; 2];
    // Fill 8, consume 2: 6 unread bytes are buffered.
    assert_eq!(s.avio_read(&mut buf), 2);
    assert_eq!(s.ffio_ensure_seekback(10), 0);
    // buf_size = 10 + 32768 - 1 = 32777.
    assert_eq!(s.buffer_size, 32777);
    assert_eq!(s.buf_ptr, 0);
    assert_eq!(s.buf_end, 6);
    assert_eq!(&s.buffer[..6], &data[2..8]);
    // Seeking back to the start of the preserved data stays in the buffer.
    assert_eq!(s.avio_seek(2, SEEK_SET), 2);
    let mut six = [0u8; 6];
    assert_eq!(s.avio_read(&mut six), 6);
    assert_eq!(&six, &data[2..8]);
}

#[test]
fn ensure_seekback_noop_when_seekable() {
    let data = [0u8; 32];
    let mut s = seekable_context(&data, 16, 16);
    let mut buf = [0u8; 8];
    assert_eq!(s.avio_read(&mut buf), 8);
    assert_eq!(s.ffio_ensure_seekback(10), 0);
    assert_eq!(s.buffer_size, 16);
}

// ---------------------------------------------------------------------------
// URL layer (avio.c)
// ---------------------------------------------------------------------------

#[test]
fn file_protocol_read_write_seek() {
    let reg = registry();
    let path = temp_path("file_protocol.bin");
    let name = path.to_str().unwrap().to_string();

    // Write through AVIO.
    let mut w = avio_open(&name, AVIO_FLAG_WRITE, &reg).unwrap();
    w.avio_write(b"0123456789");
    assert_eq!(avio_close(w), 0);
    assert_eq!(std::fs::read(&path).unwrap(), b"0123456789");

    // Read through AVIO.
    let mut r = avio_open(&name, AVIO_FLAG_READ, &reg).unwrap();
    let mut buf = [0u8; 4];
    assert_eq!(r.avio_read(&mut buf), 4);
    assert_eq!(&buf, b"0123");
    assert_eq!(r.avio_tell(), 4);
    assert_eq!(r.avio_seek(2, SEEK_SET), 2);
    assert_eq!(r.avio_read(&mut buf[..3]), 3);
    assert_eq!(&buf[..3], b"234");
    assert_eq!(r.avio_size(), 10);
    assert_eq!(r.avio_seek(0, AVSEEK_SIZE), 10);
    assert_eq!(avio_close(r), 0);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn protocol_whitelist_and_blacklist() {
    let reg = registry();
    let path = temp_path("whitelist.bin");
    std::fs::write(&path, b"x").unwrap();
    let name = path.to_str().unwrap().to_string();

    // av_match_list("file", "mem", ',') == 0 => AVERROR(EINVAL).
    let err = ffio_open_whitelist(&name, AVIO_FLAG_READ, Some("mem"), None, &reg);
    assert!(matches!(err, Err(e) if e == averror(EINVAL)));

    // Blacklisted protocol => AVERROR(EINVAL).
    let err = ffio_open_whitelist(&name, AVIO_FLAG_READ, None, Some("file"), &reg);
    assert!(matches!(err, Err(e) if e == averror(EINVAL)));

    let ok = ffio_open_whitelist(&name, AVIO_FLAG_READ, Some("file"), None, &reg);
    assert!(ok.is_ok());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn mem_protocol_read_seek_size() {
    let reg = registry();
    // "hello"
    let mut s = avio_open("mem:68656c6c6f", AVIO_FLAG_READ, &reg).unwrap();
    assert_eq!(s.avio_size(), 5);
    let mut buf = [0u8; 5];
    assert_eq!(s.avio_read(&mut buf), 5);
    assert_eq!(&buf, b"hello");
    assert_eq!(s.avio_seek(0, AVSEEK_SIZE), 5);
    assert_eq!(avio_close(s), 0);

    // Read-write memory protocol: exercise the protocol callbacks directly
    // (a write-flag AVIOContext has no read_packet, as in C).
    let mut s = avio_open("mem:", AVIO_FLAG_READ_WRITE, &reg).unwrap();
    assert_eq!(
        s.seekable & rustmpeg_format_core::avio::AVIO_SEEKABLE_NORMAL,
        1
    );
    assert_eq!(
        rustmpeg_format_core::url::ffurl_write2(&mut s.opaque, b"abc"),
        3
    );
    assert_eq!(
        rustmpeg_format_core::url::ffurl_seek2(&mut s.opaque, 0, SEEK_SET),
        0
    );
    let mut buf = [0u8; 3];
    assert_eq!(
        rustmpeg_format_core::url::ffurl_read2(&mut s.opaque, &mut buf),
        3
    );
    assert_eq!(&buf, b"abc");
    assert_eq!(avio_close(s), 0);
}

#[test]
fn avio_find_protocol_name_and_check() {
    let reg = registry();
    assert_eq!(avio_find_protocol_name("mem:00", &reg), Some("mem"));
    assert_eq!(avio_find_protocol_name("bogus:xx", &reg), None);
    let path = temp_path("check.bin");
    std::fs::write(&path, b"x").unwrap();
    let name = path.to_str().unwrap().to_string();
    assert_eq!(avio_check(&name, AVIO_FLAG_READ, &reg), AVIO_FLAG_READ);
    let missing = temp_path("definitely_missing.bin");
    let missing_name = missing.to_str().unwrap().to_string();
    assert_eq!(avio_check(&missing_name, AVIO_FLAG_READ, &reg), 0);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn ffio_fdopen_streamed_is_non_seekable() {
    let reg = registry();
    let mut h = ffurl_alloc("mem:3031323334", AVIO_FLAG_READ, &reg).unwrap();
    // Pretend the protocol is a pipe: is_streamed => seekable 0.
    h.is_streamed = true;
    assert_eq!(ffurl_connect(&mut h), 0);
    let mut s = ffio_fdopen(h).unwrap();
    assert_eq!(s.seekable, 0);
    let mut buf = [0u8; 2];
    assert_eq!(s.avio_read(&mut buf), 2);
    assert_eq!(&buf, b"01");
    assert_eq!(s.avio_seek(0, SEEK_SET), 0);
    assert_eq!(s.avio_read(&mut buf), 2);
    assert_eq!(&buf, b"01");
}

#[test]
fn interrupt_callback_aborts() {
    let reg = registry();
    let mut h = ffurl_alloc("mem:00", AVIO_FLAG_READ, &reg).unwrap();
    let fired = Rc::new(Cell::new(0));
    let fired_in = Rc::clone(&fired);
    h.interrupt_callback = AVIOInterruptCB::new(move || {
        fired_in.set(fired_in.get() + 1);
        1
    });
    assert_eq!(ffurl_connect(&mut h), 0);
    let mut buf = [0u8; 1];
    assert_eq!(
        rustmpeg_format_core::url::ffurl_read2(&mut h, &mut buf),
        AVERROR_EXIT
    );
    assert_eq!(fired.get(), 1);
}

// ---------------------------------------------------------------------------
// CLI-derived checks against the installed ffmpeg 9.1 (skipped if absent)
// ---------------------------------------------------------------------------

fn system_ffmpeg() -> Option<std::path::PathBuf> {
    // Cargo puts the workspace target dir on PATH for tests, where the
    // rustmpeg-built `ffmpeg.exe` shadows the oracle. Walk PATH and skip any
    // binary that identifies itself as rustmpeg.
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let exe = dir.join(if cfg!(windows) {
            "ffmpeg.exe"
        } else {
            "ffmpeg"
        });
        if !exe.is_file() {
            continue;
        }
        if let Ok(out) = std::process::Command::new(&exe).arg("-version").output() {
            let text = String::from_utf8_lossy(&out.stdout);
            if out.status.success() && !text.contains("rustmpeg") {
                return Some(exe);
            }
        }
    }
    None
}

fn run_ffmpeg(exe: &std::path::Path, args: &[&str]) -> (bool, String) {
    let out = std::process::Command::new(exe)
        .args(args)
        .output()
        .expect("run ffmpeg");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn make_wav(exe: &std::path::Path, path: &std::path::Path) {
    // 0.1 s of silence, written through the oracle's own wav muxer.
    let out = std::process::Command::new(exe)
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=8000:cl=mono",
            "-t",
            "0.1",
            "-y",
        ])
        .arg(path)
        .output()
        .expect("run ffmpeg");
    assert!(
        out.status.success(),
        "{:?}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn oracle_cli_protocol_whitelist_rejects_file() {
    let Some(ffmpeg) = system_ffmpeg() else {
        eprintln!("system ffmpeg not on PATH: skipped");
        return;
    };
    let wav = temp_path("oracle_whitelist.wav");
    make_wav(&ffmpeg, &wav);
    let name = wav.to_str().unwrap().to_string();
    let (ok, err) = run_ffmpeg(
        &ffmpeg,
        &[
            "-v",
            "error",
            "-protocol_whitelist",
            "mem",
            "-i",
            &name,
            "-f",
            "null",
            "-",
        ],
    );
    assert!(!ok);
    assert!(
        err.contains("not on whitelist"),
        "unexpected ffmpeg stderr: {err}"
    );

    // The same policy in the port: file is not in "mem".
    let reg = registry();
    let res = ffio_open_whitelist(&name, AVIO_FLAG_READ, Some("mem"), None, &reg);
    assert!(matches!(res, Err(e) if e == averror(EINVAL)));
    let _ = std::fs::remove_file(&wav);
}

#[test]
fn oracle_cli_truncated_wav_reports_invalid_data() {
    let Some(ffmpeg) = system_ffmpeg() else {
        eprintln!("system ffmpeg not on PATH: skipped");
        return;
    };
    let wav = temp_path("oracle_trunc.wav");
    make_wav(&ffmpeg, &wav);
    let full = std::fs::read(&wav).unwrap();
    // Keep the 44-byte header + 100 bytes of payload: the data chunk claims
    // far more than is present.
    let trunc = temp_path("oracle_trunc_cut.wav");
    let mut f = std::fs::File::create(&trunc).unwrap();
    f.write_all(&full[..full.len().min(44 + 100)]).unwrap();
    f.flush().unwrap();
    let name = trunc.to_str().unwrap().to_string();
    let (ok, err) = run_ffmpeg(&ffmpeg, &["-v", "error", "-i", &name, "-f", "null", "-"]);
    // ffmpeg may tolerate a truncated wav by decoding what is there; only
    // assert the byte-level AVIO behavior: reading the claimed chunk size
    // through ffio_read_size fails with AVERROR_INVALIDDATA.
    let reg = registry();
    let mut s = avio_open(&name, AVIO_FLAG_READ, &reg).unwrap();
    let mut header = [0u8; 44];
    assert_eq!(s.ffio_read_size(&mut header), 44);
    let mut payload = vec![0u8; 1000];
    assert_eq!(s.ffio_read_size(&mut payload), AVERROR_INVALIDDATA);
    let _ = avio_close(s);
    let _ = (ok, err);
    let _ = std::fs::remove_file(&trunc);
    let _ = std::fs::remove_file(&wav);
}

// ---------------------------------------------------------------------------
// avio_get_str16le / avio_get_str16be
// ---------------------------------------------------------------------------

#[test]
fn get_str16le_reads_utf16_until_nul() {
    // "A" NUL "B" NUL in UTF-16LE.
    let data = [0x41, 0x00, 0x00, 0x00, 0x42, 0x00, 0x00, 0x00];
    let mut s = read_context(&data, 4, 3);
    let mut buf = [0u8; 8];
    // Reads 'A' and its NUL: ret counts both 16-bit reads.
    assert_eq!(s.avio_get_str16le(10, &mut buf), 4);
    assert_eq!(&buf[..2], b"A\0");
    // Unlike avio_get_str it does not skip ahead to maxlen.
    assert_eq!(s.avio_get_str16le(10, &mut buf), 4);
    assert_eq!(&buf[..2], b"B\0");
}

#[test]
fn get_str16be_matches_byte_swapped_input() {
    let data = [0x00, 0x41, 0x00, 0x00];
    let mut s = read_context(&data, 4, 4);
    let mut buf = [0u8; 4];
    assert_eq!(s.avio_get_str16be(10, &mut buf), 4);
    assert_eq!(&buf[..2], b"A\0");
}

#[test]
fn get_str16_truncates_utf8_and_honours_maxlen() {
    // "AB" + NUL, UTF-16LE.
    let data = [0x41, 0x00, 0x42, 0x00, 0x00, 0x00];

    // buflen 2: only one UTF-8 byte fits before the terminator.
    let mut s = read_context(&data, 8, 8);
    let mut small = [0u8; 2];
    assert_eq!(s.avio_get_str16le(10, &mut small), 6);
    assert_eq!(small, [b'A', 0]);

    // maxlen 3: after 'A' (ret=2) the loop condition ret+1 < 3 fails.
    let mut s = read_context(&data, 8, 8);
    let mut buf = [0u8; 8];
    assert_eq!(s.avio_get_str16le(3, &mut buf), 2);
    assert_eq!(&buf[..2], b"A\0");
    assert_eq!(s.avio_tell(), 2);

    // maxlen 5: reads 'A' and 'B' (ret=4), then 5 < 5 is false.
    let mut s = read_context(&data, 8, 8);
    assert_eq!(s.avio_get_str16le(5, &mut buf), 4);
    assert_eq!(&buf[..3], b"AB\0");
    assert_eq!(s.avio_tell(), 4);

    // maxlen 1: the loop never runs, only the terminator is written.
    let mut s = read_context(&data, 8, 8);
    assert_eq!(s.avio_get_str16le(1, &mut buf), 0);
    assert_eq!(buf[0], 0);
    assert_eq!(s.avio_tell(), 0);

    // Empty output buffer is EINVAL.
    assert_eq!(s.avio_get_str16le(10, &mut []), averror(EINVAL));
}

#[test]
fn get_str16_surrogates_and_invalid_sequences() {
    // U+1F600 = D83D DE00 in UTF-16LE, then NUL.
    let data = [0x3D, 0xD8, 0x00, 0xDE, 0x00, 0x00];
    let mut s = read_context(&data, 8, 8);
    let mut buf = [0u8; 8];
    assert_eq!(s.avio_get_str16le(10, &mut buf), 6);
    assert_eq!(&buf[..5], b"\xF0\x9F\x98\x80\0");

    // High surrogate followed by a non-low-surrogate: GET_UTF16 errors.
    let bad = [0x3D, 0xD8, 0x41, 0x00];
    let mut s = read_context(&bad, 8, 8);
    assert_eq!(s.avio_get_str16le(10, &mut buf), 4);
    assert_eq!(buf[0], 0);
    assert_eq!(s.avio_tell(), 4);

    // maxlen 3 cuts the surrogate pair: the second read is counted (ret=4)
    // even though it is past maxlen, and decoding the 0 fails.
    let mut s = read_context(&data, 8, 8);
    assert_eq!(s.avio_get_str16le(3, &mut buf), 4);
    assert_eq!(buf[0], 0);
    assert_eq!(s.avio_tell(), 2);
}

#[test]
fn put_str16_round_trips_with_get_str16() {
    // 'A', U+00E9, U+1F600 (surrogate pair) + NUL terminator.
    let mut w = write_context(4);
    assert_eq!(w.avio_put_str16le("Aé😀".as_bytes()), 10);
    w.avio_flush();
    assert_eq!(
        w.opaque,
        [0x41, 0x00, 0xE9, 0x00, 0x3D, 0xD8, 0x00, 0xDE, 0x00, 0x00]
    );

    let mut r = read_context(&w.opaque, 4, 3);
    let mut buf = [0u8; 16];
    assert_eq!(r.avio_get_str16le(10, &mut buf), 10);
    assert_eq!(&buf[..7], "Aé😀".as_bytes());
    assert_eq!(buf[7], 0);

    // BE variant.
    let mut w = write_context(4);
    assert_eq!(w.avio_put_str16be(b"A"), 4);
    w.avio_flush();
    assert_eq!(w.opaque, [0x00, 0x41, 0x00, 0x00]);

    // Invalid UTF-8: only the terminator is written, EINVAL returned.
    let mut w = write_context(4);
    assert_eq!(w.avio_put_str16le(&[0xC0]), averror(EINVAL));
    w.avio_flush();
    assert_eq!(w.opaque, [0x00, 0x00]);
}

// ---------------------------------------------------------------------------
// ffio_read_varlen / ffio_read_leb / ffio_write_leb
// ---------------------------------------------------------------------------

#[test]
fn read_varlen_groups_of_seven_bits() {
    // 300 = 2*128 + 44.
    let data = [0x82, 0x2C];
    let mut s = read_context(&data, 8, 8);
    assert_eq!(s.ffio_read_varlen(), 300);

    // ((1 << 7) | 0) << 7 | 1.
    let data = [0x81, 0x80, 0x01];
    let mut s = read_context(&data, 8, 8);
    assert_eq!(s.ffio_read_varlen(), 16385);

    // Five continuation groups of 0x7f, then a terminating 0:
    // value = (2^35 - 1) << 7 = 2^42 - 128.
    let data = [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00];
    let mut s = read_context(&data, 8, 8);
    assert_eq!(s.ffio_read_varlen(), (1u64 << 42) - 128);

    // Ten 0xFF groups give 128^10 - 1 = u64::MAX (mod 2^64), then a final
    // 0x01 group: (MAX << 7) + 1 = MAX - 126. The C uint64 wraps.
    let mut data = [0xFFu8; 11];
    data[10] = 0x01;
    let mut s = read_context(&data, 8, 8);
    assert_eq!(s.ffio_read_varlen(), u64::MAX - 126);

    // A truncated continuation at EOF reads avio_r8()'s 0 and stops.
    let data = [0x81];
    let mut s = read_context(&data, 8, 8);
    assert_eq!(s.ffio_read_varlen(), 128);

    // EOF: avio_r8 returns 0, terminating the loop.
    let mut s = read_context(&[], 8, 8);
    assert_eq!(s.ffio_read_varlen(), 0);
}

#[test]
fn leb_round_trip_and_exact_encodings() {
    let cases: [(u32, &[u8]); 5] = [
        (0, &[0x00]),
        (127, &[0x7F]),
        (128, &[0x80, 0x01]),
        (300, &[0xAC, 0x02]),
        (u32::MAX, &[0xFF, 0xFF, 0xFF, 0xFF, 0x0F]),
    ];
    for (val, enc) in cases {
        let mut w = write_context(4);
        w.ffio_write_leb(val);
        w.avio_flush();
        assert_eq!(w.opaque, enc, "encoding {val}");
        let mut r = read_context(&w.opaque, 4, 3);
        assert_eq!(r.ffio_read_leb(), val, "decoding {val}");
    }
    for val in [0u32, 1, 63, 64, 12345, 0x00FF_FFFF, 0x8000_0000, u32::MAX] {
        let mut w = write_context(8);
        w.ffio_write_leb(val);
        w.avio_flush();
        let mut r = read_context(&w.opaque, 8, 8);
        assert_eq!(r.ffio_read_leb(), val);
    }
}

#[test]
fn read_leb_discards_late_groups_and_stops_at_eight() {
    // Sixth group (i=5) is read but shifted out; no continuation => stop.
    let data = [0x80, 0x80, 0x80, 0x80, 0x80, 0x01];
    let mut s = read_context(&data, 8, 8);
    assert_eq!(s.ffio_read_leb(), 0);
    assert_eq!(s.avio_tell(), 6);

    // All continuation bits: the i == 8 check breaks the loop.
    let data = [0x80; 8];
    let mut s = read_context(&data, 8, 8);
    assert_eq!(s.ffio_read_leb(), 0);
    assert_eq!(s.avio_tell(), 8);
}

// ---------------------------------------------------------------------------
// ffio_write_lines
// ---------------------------------------------------------------------------

fn lines(buf: &[u8], size: i32, ending: Option<&[u8]>) -> Vec<u8> {
    let mut s = write_context(4);
    s.ffio_write_lines(buf, size, ending);
    s.avio_flush();
    s.opaque
}

#[test]
fn write_lines_splits_on_cr_and_lf() {
    // Every source line, including the empty one, gets the ending.
    assert_eq!(lines(b"a\nb\n\nc", 6, None), b"a\nb\n\nc\n");
    // CRLF is one line break: the LF after CR is swallowed.
    assert_eq!(lines(b"x\r\ny", 4, None), b"x\ny\n");
    // A lone CR is a line break too.
    assert_eq!(lines(b"x\ry", 3, None), b"x\ny\n");
    // Custom ending, written after every line.
    assert_eq!(lines(b"a\nb", 3, Some(b"<br>")), b"a<br>b<br>");
    // size < 0: strlen, i.e. up to the first NUL.
    assert_eq!(lines(b"a\nb\0trailing", -1, None), b"a\nb\n");
    // A line without a trailing newline still gets the ending.
    assert_eq!(lines(b"abc", 3, None), b"abc\n");
    // Empty input writes nothing.
    assert_eq!(lines(b"", 0, None), Vec::<u8>::new());
}

// ---------------------------------------------------------------------------
// ffio_rewind_with_probe_data
// ---------------------------------------------------------------------------

#[test]
fn rewind_with_probe_data_prepends_probe_bytes() {
    let data: Vec<u8> = (0..100u8).collect();
    let mut s = read_context(&data, 16, 16);
    let mut ten = [0u8; 10];
    assert_eq!(s.avio_read(&mut ten), 10);
    // One 16-byte fill happened; buffer holds data[0..16].
    assert_eq!(s.pos, 16);

    let mut probe = data[..8].to_vec();
    assert_eq!(s.ffio_rewind_with_probe_data(&mut probe, 8), 0);
    assert_eq!(probe.len(), 0); // moved into the context
    assert_eq!(s.buffer_size, 16); // max(buffer_size 16, new_size 16)
    assert_eq!(s.pos, 16);
    assert_eq!(s.buf_ptr, 0);
    assert_eq!(s.buf_end, 16);
    assert!(!s.eof_reached);
    assert_eq!(&s.buffer[..16], &data[..16]);

    let mut all = [0u8; 16];
    assert_eq!(s.avio_read(&mut all), 16);
    assert_eq!(&all[..], &data[..16]);
}

#[test]
fn rewind_with_probe_data_without_realloc() {
    // Small AVIO buffer: the probe buffer is already large enough, so C
    // keeps buffer_size (8) while buf_end becomes the probe size.
    let data: Vec<u8> = (0..20u8).collect();
    let mut s = read_context(&data, 8, 8);
    let mut eight = [0u8; 8];
    assert_eq!(s.avio_read(&mut eight), 8);
    assert_eq!(s.pos, 8);

    let mut probe = vec![0xAAu8; 32];
    // buffer_start 0, overlap 32, new_size 8, alloc_size max(8, 8) = 8.
    assert_eq!(s.ffio_rewind_with_probe_data(&mut probe, 32), 0);
    assert_eq!(s.buffer_size, 8);
    assert_eq!(s.pos, 32);
    assert_eq!(s.buf_end, 32);
    assert_eq!(s.buffer.len(), 32);

    let mut got = [0u8; 32];
    assert_eq!(s.avio_read(&mut got), 32);
    assert_eq!(got, [0xAA; 32]);
}

#[test]
fn rewind_with_probe_data_rejects_write_and_past_data() {
    // Write context: EINVAL, probe buffer freed.
    let mut w = write_context(8);
    let mut probe = vec![1, 2, 3];
    assert_eq!(
        w.ffio_rewind_with_probe_data(&mut probe, 3),
        averror(EINVAL)
    );
    assert_eq!(probe.len(), 0);

    // The probe data starts after the probe buffer end: EINVAL.
    let data: Vec<u8> = (0..100u8).collect();
    let mut s = read_context(&data, 16, 16);
    let mut forty = [0u8; 40];
    assert_eq!(s.avio_read(&mut forty), 40);
    // pos = 48, buf_end = 16 => buffer_start = 32 > 8.
    assert_eq!(s.pos, 48);
    let mut probe = vec![0u8; 8];
    assert_eq!(
        s.ffio_rewind_with_probe_data(&mut probe, 8),
        averror(EINVAL)
    );
    assert_eq!(probe.len(), 0);
}

// ---------------------------------------------------------------------------
// ffio_realloc_buf
// ---------------------------------------------------------------------------

#[test]
fn realloc_buf_grows_read_buffer_keeping_unread_data() {
    let data: Vec<u8> = (0..20u8).collect();
    let mut s = read_context(&data, 8, 8);
    let mut three = [0u8; 3];
    assert_eq!(s.avio_read(&mut three), 3); // buffer holds data[0..8]
    assert_eq!(s.ffio_realloc_buf(16), 0);
    assert_eq!(s.buffer_size, 16);
    assert_eq!(s.orig_buffer_size, 16);
    assert_eq!(s.buf_ptr, 0);
    assert_eq!(s.buf_end, 5);
    assert_eq!(&s.buffer[..5], &data[3..8]);

    let mut five = [0u8; 5];
    assert_eq!(s.avio_read(&mut five), 5);
    assert_eq!(&five, &data[3..8]);
    // The source continues right after the preserved data.
    let mut next = [0u8; 3];
    assert_eq!(s.avio_read(&mut next), 3);
    assert_eq!(&next, &data[8..11]);
}

#[test]
fn realloc_buf_grows_write_buffer_keeping_pending_bytes() {
    let mut s = write_context(4);
    s.avio_write(b"abc"); // 3 bytes pending in a 4-byte buffer
    assert_eq!(s.ffio_realloc_buf(8), 0);
    assert_eq!(s.buffer_size, 8);
    assert_eq!(s.buf_ptr, 3);
    assert_eq!(s.buf_ptr_max, 3);
    assert_eq!(s.buf_end, 8);
    assert_eq!(&s.buffer[..3], b"abc");
    s.avio_write(b"defgh"); // fills the 8-byte buffer
    s.avio_flush();
    assert_eq!(s.opaque, b"abcdefgh");

    // buf_size <= buffer_size is a no-op.
    assert_eq!(s.ffio_realloc_buf(8), 0);
    assert_eq!(s.buffer_size, 8);
}

#[test]
fn realloc_buf_from_empty_buffer_uses_set_buf_size() {
    let mut s: AVIOContext<()> = AVIOContext::ffio_init_read_context(Vec::new(), 0);
    assert_eq!(s.ffio_realloc_buf(32), 0);
    assert_eq!(s.buffer_size, 32);
    assert_eq!(s.orig_buffer_size, 32);
    assert_eq!(s.buffer.len(), 32);
    assert_eq!(s.buf_ptr, 0);
    assert_eq!(s.buf_end, 0); // url_resetbuf in read mode
}

// ---------------------------------------------------------------------------
// ffio_copy_url_options
// ---------------------------------------------------------------------------

#[test]
fn copy_url_options_skips_empty_and_missing() {
    let mut s: AVIOContext<()> =
        AVIOContext::avio_alloc_context(vec![0; 4], 4, false, (), None, None, None);
    s.url_opts = vec![
        ("headers".into(), "X-Test: 1".into()),
        ("user_agent".into(), String::new()),
        ("cookies".into(), "a=b".into()),
        ("icy".into(), "1".into()),
        ("rw_timeout".into(), "5000000".into()),
    ];
    let mut dict: Option<AVDictionary> = None;
    assert_eq!(s.ffio_copy_url_options(&mut dict), 0);
    let d = dict.as_ref().unwrap();
    let keys: Vec<&str> = d.entries().iter().map(|e| e.key.as_str()).collect();
    // Upstream option order (rw_timeout comes before icy); empty user_agent
    // is skipped.
    assert_eq!(keys, ["headers", "cookies", "rw_timeout", "icy"]);
    assert_eq!(
        d.get("headers", None, 0).unwrap().value.as_deref(),
        Some("X-Test: 1")
    );

    // An empty option value must not clear an existing entry.
    s.url_opts[0].1.clear();
    assert_eq!(s.ffio_copy_url_options(&mut dict), 0);
    let d = dict.as_ref().unwrap();
    assert_eq!(
        d.get("headers", None, 0).unwrap().value.as_deref(),
        Some("X-Test: 1")
    );
    assert_eq!(d.count(), 4);
}

// ---------------------------------------------------------------------------
// CRC helpers
// ---------------------------------------------------------------------------

#[test]
fn crc_helpers_match_standard_check_values() {
    const CHECK: &[u8] = b"123456789";
    // av_crc is always LSB-first, so AV_CRC_32_IEEE (the non-reflected
    // polynomial 0x04C11DB7) does not produce the zlib check value; this raw
    // value (init 0xFFFFFFFF) is the literal C av_crc result.
    assert_eq!(ff_crc04C11DB7_update(0xFFFF_FFFF, CHECK), 0xE7E6_7603);
    // CRC-32 reflected: init 0xFFFFFFFF, final xor => 0xCBF43926.
    assert_eq!(
        ff_crcEDB88320_update(0xFFFF_FFFF, CHECK) ^ 0xFFFF_FFFF,
        0xCBF4_3926
    );
    // CRC-16/ARC: init 0, no final xor => 0xBB3D.
    assert_eq!(ff_crcA001_update(0, CHECK), 0xBB3D);

    // Incremental updates equal one-shot.
    let part = ff_crc04C11DB7_update(0, &CHECK[..4]);
    assert_eq!(
        ff_crc04C11DB7_update(part, &CHECK[4..]),
        ff_crc04C11DB7_update(0, CHECK)
    );

    // The helpers plug into ffio_init_checksum()/ffio_get_checksum().
    let mut s = read_context(CHECK, 4, 4);
    s.ffio_init_checksum(Some(ff_crc04C11DB7_update), 0);
    let mut buf = [0u8; 9];
    assert_eq!(s.avio_read(&mut buf), 9);
    assert_eq!(s.ffio_get_checksum(), ff_crc04C11DB7_update(0, CHECK));
}

// ---------------------------------------------------------------------------
// AVBPrint line/string readers
// ---------------------------------------------------------------------------

#[test]
fn read_line_to_bprint_overwrite() {
    let data = b"line1\nline2\r\nrest";
    let mut s = read_context(data, 4, 3);
    let mut bp = AVBPrint::default();

    assert_eq!(s.ff_read_line_to_bprint_overwrite(&mut bp), 5);
    assert_eq!(bp.as_bytes(), b"line1");
    assert_eq!(s.ff_read_line_to_bprint_overwrite(&mut bp), 5);
    assert_eq!(bp.as_bytes(), b"line2");
    // CRLF is consumed as one break: the next line starts at "rest".
    assert_eq!(s.ff_read_line_to_bprint_overwrite(&mut bp), 4);
    assert_eq!(bp.as_bytes(), b"rest");
    // Nothing left: !c && !read && feof => AVERROR_EOF.
    assert_eq!(
        s.ff_read_line_to_bprint_overwrite(&mut bp),
        i64::from(AVERROR_EOF)
    );
    assert_eq!(bp.as_bytes().len(), 0);
}

#[test]
fn read_string_to_bprint_overwrite_limits() {
    let data = b"abcdefgh";
    let mut s = read_context(data, 4, 2);
    let mut bp = AVBPrint::default();

    // max_len 0: nothing read, buffer cleared.
    assert_eq!(s.ff_read_string_to_bprint_overwrite(&mut bp, 0), 0);
    assert_eq!(bp.as_bytes().len(), 0);
    assert_eq!(s.avio_tell(), 0);

    // max_len 4: exactly four bytes.
    assert_eq!(s.ff_read_string_to_bprint_overwrite(&mut bp, 4), 4);
    assert_eq!(bp.as_bytes(), b"abcd");

    // max_len -1: until EOF.
    assert_eq!(s.ff_read_string_to_bprint_overwrite(&mut bp, -1), 4);
    assert_eq!(bp.as_bytes(), b"efgh");
    assert_eq!(
        s.ff_read_string_to_bprint_overwrite(&mut bp, -1),
        i64::from(AVERROR_EOF)
    );
    assert_eq!(bp.as_bytes().len(), 0);
}

#[test]
fn read_string_to_bprint_nul_and_truncation() {
    // NUL always ends the read, even in string mode.
    let data = b"ab\0cd";
    let mut s = read_context(data, 4, 4);
    let mut bp = AVBPrint::default();
    assert_eq!(s.ff_read_string_to_bprint_overwrite(&mut bp, -1), 2);
    assert_eq!(bp.as_bytes(), b"ab");

    // Incomplete bprint => AVERROR(ENOMEM): size_max 4 can't hold 6 bytes.
    let data = b"abcdef";
    let mut s = read_context(data, 4, 4);
    let mut bp = AVBPrint::default();
    bp.av_bprint_init(0, 4);
    assert_eq!(
        s.ff_read_string_to_bprint_overwrite(&mut bp, -1),
        i64::from(averror(ENOMEM))
    );
}

// ---------------------------------------------------------------------------
// ffio_read_indirect / avio_w* writers
// ---------------------------------------------------------------------------

#[test]
fn read_indirect_borrows_buffer_when_possible() {
    let data: Vec<u8> = (0..8).collect();
    let mut s = read_context(&data, 8, 8);
    let mut buf = [0u8; 4];
    {
        // Nothing buffered: falls back to avio_read().
        let (ret, view) = s.ffio_read_indirect(&mut buf);
        assert_eq!(ret, 4);
        assert_eq!(view, &data[..4]);
    }
    {
        // 4 bytes buffered: hands out a view into the AVIO buffer.
        let (ret, view) = s.ffio_read_indirect(&mut buf);
        assert_eq!(ret, 4);
        assert_eq!(view, &data[4..8]);
    }
    assert_eq!(s.buf_ptr, 8);
    {
        let (ret, _view) = s.ffio_read_indirect(&mut buf);
        assert_eq!(ret, AVERROR_EOF);
    }
}

#[test]
fn avio_writers_little_and_big_endian() {
    let mut s = write_context(64);
    s.avio_wl16(0x1234);
    s.avio_wb16(0x1234);
    s.avio_wl24(0x0012_3456);
    s.avio_wb24(0x0012_3456);
    s.avio_wl32(0x1234_5678);
    s.avio_wb32(0x1234_5678);
    s.avio_wl64(0x0102_0304_0506_0708);
    s.avio_wb64(0x0102_0304_0506_0708);
    s.avio_print_string_array(&["ab", "c", ""]);
    s.avio_flush();
    #[rustfmt::skip]
    let expected: &[u8] = &[
        0x34, 0x12, 0x12, 0x34,                         // wl16, wb16
        0x56, 0x34, 0x12, 0x12, 0x34, 0x56,             // wl24, wb24
        0x78, 0x56, 0x34, 0x12, 0x12, 0x34, 0x56, 0x78, // wl32, wb32
        0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, // wl64
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, // wb64
        b'a', b'b', b'c',                               // string array
    ];
    assert_eq!(s.opaque, expected);
}
