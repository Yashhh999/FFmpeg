//! `libavutil/fifo.c` + `fifo.h` (release/9.1) port: the generic ring-buffer
//! FIFO `AVFifo`.
//!
//! The C object is opaque; here [`AVFifo`] has private fields and the same
//! public function set (`av_fifo_alloc2`, `av_fifo_write`, `av_fifo_peek`,
//! ...). Raw buffers become byte slices: a call handling `nb_elems` elements
//! needs `nb_elems * elem_size` bytes. The `AVFifoCB` callbacks keep the C
//! `(opaque, buf, nb_elems)` contract as Rust closures
//! `FnMut(&mut O, &mut [u8], &mut usize) -> i32`.
//!
//! The layout and the algorithms are literal: `offset_r`/`offset_w` are
//! element indices into a wrapped ring, `is_empty` disambiguates
//! `offset_r == offset_w`, and `av_fifo_grow2` moves the wrapped head of the
//! data to the newly allocated tail exactly like the C `memcpy`/`memmove`
//! pair.
//!
//! Differences forced by safe Rust:
//! * The `AVFifo` struct itself lives on the stack, so C's `av_mallocz()`
//!   failure for the struct cannot be modelled; the element buffer still
//!   goes through [`crate::mem`] and therefore honours `av_max_alloc`.
//! * A callback that claims more elements than fit in the buffer slice is
//!   clamped (C would overrun it).
//! * `av_fifo_drain2` keeps the C `av_assert0` as a Rust panic.

use crate::error::averror;
use crate::mem::{av_max_alloc_get, av_realloc_array, av_size_mult, EINVAL, ENOMEM};

/// POSIX `ENOSPC` (also the MSVC value).
pub const ENOSPC: i32 = 28;

/// `AV_FIFO_FLAG_AUTO_GROW`: resize on writes, up to the grow limit.
pub const AV_FIFO_FLAG_AUTO_GROW: u32 = 1 << 0;

/// by default the FIFO can be auto-grown to 1MB
const AUTO_GROW_DEFAULT_BYTES: usize = 1024 * 1024;

/// `struct AVFifo` (fifo.h is opaque; the fields are fifo.c's).
pub struct AVFifo {
    buffer: Option<Vec<u8>>,

    elem_size: usize,
    nb_elems: usize,
    offset_r: usize,
    offset_w: usize,
    /// distinguishes the ambiguous situation `offset_r == offset_w`
    is_empty: bool,

    flags: u32,
    auto_grow_limit: usize,
}

impl core::fmt::Debug for AVFifo {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AVFifo")
            .field("buffer_len", &self.buffer.as_ref().map_or(0, Vec::len))
            .field("elem_size", &self.elem_size)
            .field("nb_elems", &self.nb_elems)
            .field("offset_r", &self.offset_r)
            .field("offset_w", &self.offset_w)
            .field("is_empty", &self.is_empty)
            .field("flags", &self.flags)
            .field("auto_grow_limit", &self.auto_grow_limit)
            .finish()
    }
}

/// `AVFifo *av_fifo_alloc2(size_t nb_elems, size_t elem_size,
///                        unsigned int flags)`.
///
/// Returns `None` for `elem_size == 0` and when the initial buffer cannot be
/// allocated (C returns `NULL`).
#[must_use]
pub fn av_fifo_alloc2(nb_elems: usize, elem_size: usize, flags: u32) -> Option<AVFifo> {
    if elem_size == 0 {
        return None;
    }

    let buffer = if nb_elems != 0 {
        Some(av_realloc_array(None, nb_elems, elem_size)?)
    } else {
        None
    };

    Some(AVFifo {
        buffer,
        nb_elems,
        elem_size,
        offset_r: 0,
        offset_w: 0,
        is_empty: true,
        flags,
        // FFMAX(AUTO_GROW_DEFAULT_BYTES / elem_size, 1)
        auto_grow_limit: (AUTO_GROW_DEFAULT_BYTES / elem_size).max(1),
    })
}

/// `void av_fifo_auto_grow_limit(AVFifo *f, size_t max_elems)`.
pub fn av_fifo_auto_grow_limit(f: &mut AVFifo, max_elems: usize) {
    f.auto_grow_limit = max_elems;
}

/// `size_t av_fifo_elem_size(const AVFifo *f)`.
#[must_use]
pub fn av_fifo_elem_size(f: &AVFifo) -> usize {
    f.elem_size
}

/// `size_t av_fifo_can_read(const AVFifo *f)`.
#[must_use]
pub fn av_fifo_can_read(f: &AVFifo) -> usize {
    if f.offset_w <= f.offset_r && !f.is_empty {
        return f.nb_elems - f.offset_r + f.offset_w;
    }
    f.offset_w - f.offset_r
}

/// `size_t av_fifo_can_write(const AVFifo *f)`.
#[must_use]
pub fn av_fifo_can_write(f: &AVFifo) -> usize {
    f.nb_elems - av_fifo_can_read(f)
}

/// `int av_fifo_grow2(AVFifo *f, size_t inc)`.
pub fn av_fifo_grow2(f: &mut AVFifo, inc: usize) -> i32 {
    if inc > usize::MAX - f.nb_elems {
        return averror(EINVAL);
    }

    let new_nb_elems = f.nb_elems + inc;
    let mut new_size = 0usize;
    // av_realloc_array(): overflow-checked multiply; a failure is NULL, which
    // grow2 reports as ENOMEM.
    if av_size_mult(new_nb_elems, f.elem_size, &mut new_size) < 0 {
        return averror(ENOMEM);
    }

    // av_realloc() keeps the old block on failure in C; Vec cannot express
    // that, so reserve in place and leave `buffer` untouched on failure.
    let mut buf = f.buffer.take().unwrap_or_default();
    if new_size > av_max_alloc_get()
        || buf
            .try_reserve_exact(new_size.saturating_sub(buf.len()))
            .is_err()
    {
        f.buffer = Some(buf);
        return averror(ENOMEM);
    }
    buf.resize(new_size, 0);

    // move the data from the beginning of the ring buffer
    // to the newly allocated space
    if f.offset_w <= f.offset_r && !f.is_empty {
        let es = f.elem_size;
        let copy = inc.min(f.offset_w);
        buf.copy_within(0..copy * es, f.nb_elems * es);
        if copy < f.offset_w {
            buf.copy_within(copy * es..f.offset_w * es, 0);
            f.offset_w -= copy;
        } else {
            f.offset_w = if copy == inc { 0 } else { f.nb_elems + copy };
        }
    }

    f.buffer = Some(buf);
    f.nb_elems += inc;

    0
}

/// `static int fifo_check_space(AVFifo *f, size_t to_write)`.
fn fifo_check_space(f: &mut AVFifo, to_write: usize) -> i32 {
    let can_write = av_fifo_can_write(f);
    let need_grow = if to_write > can_write {
        to_write - can_write
    } else {
        0
    };

    if need_grow == 0 {
        return 0;
    }

    let can_grow = if f.auto_grow_limit > f.nb_elems {
        f.auto_grow_limit - f.nb_elems
    } else {
        0
    };
    if (f.flags & AV_FIFO_FLAG_AUTO_GROW) != 0 && need_grow <= can_grow {
        // allocate a bit more than necessary, if we can
        let inc = if need_grow < can_grow / 2 {
            need_grow * 2
        } else {
            can_grow
        };
        return av_fifo_grow2(f, inc);
    }

    averror(ENOSPC)
}

/// `static int fifo_write_common(AVFifo *f, const uint8_t *buf,
///                              size_t *nb_elems, AVFifoCB read_cb,
///                              void *opaque)`.
fn fifo_write_common<O, F>(
    f: &mut AVFifo,
    buf: &[u8],
    nb_elems: &mut usize,
    mut read_cb: Option<F>,
    opaque: &mut O,
) -> i32
where
    F: FnMut(&mut O, &mut [u8], &mut usize) -> i32,
{
    let mut to_write = *nb_elems;
    let mut ret = fifo_check_space(f, to_write);
    if ret < 0 {
        return ret;
    }
    ret = 0;

    let mut offset_w = f.offset_w;
    let mut buf_pos = 0usize;
    let es = f.elem_size;

    while to_write > 0 {
        let max_len = (f.nb_elems - offset_w).min(to_write);
        let mut len = max_len;
        {
            let start = offset_w * es;
            let wptr = &mut f.buffer.as_mut().expect("fifo buffer")[start..start + max_len * es];
            if let Some(cb) = read_cb.as_mut() {
                ret = cb(opaque, wptr, &mut len);
                // C trusts the callback; clamp so the slice math stays valid.
                len = len.min(max_len);
                if ret < 0 || len == 0 {
                    break;
                }
            } else {
                wptr.copy_from_slice(&buf[buf_pos..buf_pos + max_len * es]);
                buf_pos += max_len * es;
            }
        }
        offset_w += len;
        if offset_w >= f.nb_elems {
            offset_w = 0;
        }
        to_write -= len;
    }
    f.offset_w = offset_w;

    if *nb_elems != to_write {
        f.is_empty = false;
    }
    *nb_elems -= to_write;

    ret
}

/// `int av_fifo_write(AVFifo *f, const void *buf, size_t nb_elems)`.
///
/// Panics if `buf` is shorter than `nb_elems * av_fifo_elem_size(f)` (C would
/// read past it).
pub fn av_fifo_write(f: &mut AVFifo, buf: &[u8], nb_elems: usize) -> i32 {
    let mut nb_elems = nb_elems;
    fifo_write_common(
        f,
        buf,
        &mut nb_elems,
        None::<fn(&mut (), &mut [u8], &mut usize) -> i32>,
        &mut (),
    )
}

/// `int av_fifo_write_from_cb(AVFifo *f, AVFifoCB read_cb, void *opaque,
///                           size_t *nb_elems)`.
pub fn av_fifo_write_from_cb<O, F>(
    f: &mut AVFifo,
    read_cb: F,
    opaque: &mut O,
    nb_elems: &mut usize,
) -> i32
where
    F: FnMut(&mut O, &mut [u8], &mut usize) -> i32,
{
    fifo_write_common(f, &[], nb_elems, Some(read_cb), opaque)
}

/// `static int fifo_peek_common(const AVFifo *f, uint8_t *buf,
///                             size_t *nb_elems, size_t offset,
///                             AVFifoCB write_cb, void *opaque)`.
fn fifo_peek_common<O, F>(
    f: &AVFifo,
    buf: &mut [u8],
    nb_elems: &mut usize,
    offset: usize,
    mut write_cb: Option<F>,
    opaque: &mut O,
) -> i32
where
    F: FnMut(&mut O, &mut [u8], &mut usize) -> i32,
{
    let mut to_read = *nb_elems;
    let mut offset_r = f.offset_r;
    let can_read = av_fifo_can_read(f);
    let mut ret = 0;

    if offset > can_read || to_read > can_read - offset {
        *nb_elems = 0;
        return averror(EINVAL);
    }

    if offset_r >= f.nb_elems - offset {
        offset_r -= f.nb_elems - offset;
    } else {
        offset_r += offset;
    }

    let mut buf_pos = 0usize;
    let es = f.elem_size;
    while to_read > 0 {
        let max_len = (f.nb_elems - offset_r).min(to_read);
        let mut len = max_len;
        {
            let start = offset_r * es;
            let rptr = &f.buffer.as_ref().expect("fifo buffer")[start..start + max_len * es];
            if let Some(cb) = write_cb.as_mut() {
                // C hands the callback the live FIFO buffer; here it gets a
                // copy (the FIFO holds `&AVFifo`), so any mutation a callback
                // makes is not written back. The logical FIFO contents after
                // the call are identical for callbacks that only read.
                let mut tmp = rptr.to_vec();
                ret = cb(opaque, &mut tmp, &mut len);
                len = len.min(max_len);
                if ret < 0 || len == 0 {
                    break;
                }
            } else {
                buf[buf_pos..buf_pos + max_len * es].copy_from_slice(rptr);
                buf_pos += max_len * es;
            }
        }
        offset_r += len;
        if offset_r >= f.nb_elems {
            offset_r = 0;
        }
        to_read -= len;
    }

    *nb_elems -= to_read;

    ret
}

/// `int av_fifo_read(AVFifo *f, void *buf, size_t nb_elems)`.
pub fn av_fifo_read(f: &mut AVFifo, buf: &mut [u8], nb_elems: usize) -> i32 {
    let mut nb_elems = nb_elems;
    let ret = fifo_peek_common(
        f,
        buf,
        &mut nb_elems,
        0,
        None::<fn(&mut (), &mut [u8], &mut usize) -> i32>,
        &mut (),
    );
    av_fifo_drain2(f, nb_elems);
    ret
}

/// `int av_fifo_read_to_cb(AVFifo *f, AVFifoCB write_cb, void *opaque,
///                         size_t *nb_elems)`.
pub fn av_fifo_read_to_cb<O, F>(
    f: &mut AVFifo,
    write_cb: F,
    opaque: &mut O,
    nb_elems: &mut usize,
) -> i32
where
    F: FnMut(&mut O, &mut [u8], &mut usize) -> i32,
{
    let ret = fifo_peek_common(f, &mut [], nb_elems, 0, Some(write_cb), opaque);
    av_fifo_drain2(f, *nb_elems);
    ret
}

/// `int av_fifo_peek(const AVFifo *f, void *buf, size_t nb_elems,
///                   size_t offset)`.
pub fn av_fifo_peek(f: &AVFifo, buf: &mut [u8], nb_elems: usize, offset: usize) -> i32 {
    let mut nb_elems = nb_elems;
    fifo_peek_common(
        f,
        buf,
        &mut nb_elems,
        offset,
        None::<fn(&mut (), &mut [u8], &mut usize) -> i32>,
        &mut (),
    )
}

/// `int av_fifo_peek_to_cb(const AVFifo *f, AVFifoCB write_cb, void *opaque,
///                        size_t *nb_elems, size_t offset)`.
pub fn av_fifo_peek_to_cb<O, F>(
    f: &AVFifo,
    write_cb: F,
    opaque: &mut O,
    nb_elems: &mut usize,
    offset: usize,
) -> i32
where
    F: FnMut(&mut O, &mut [u8], &mut usize) -> i32,
{
    fifo_peek_common(f, &mut [], nb_elems, offset, Some(write_cb), opaque)
}

/// `void av_fifo_drain2(AVFifo *f, size_t size)`.
///
/// Panics where C has `av_assert0(cur_size >= size)`.
pub fn av_fifo_drain2(f: &mut AVFifo, size: usize) {
    let cur_size = av_fifo_can_read(f);

    assert!(cur_size >= size, "av_fifo_drain2: can_read >= size");
    if cur_size == size {
        f.is_empty = true;
    }

    if f.offset_r >= f.nb_elems - size {
        f.offset_r -= f.nb_elems - size;
    } else {
        f.offset_r += size;
    }
}

/// `void av_fifo_reset2(AVFifo *f)`.
pub fn av_fifo_reset2(f: &mut AVFifo) {
    f.offset_r = 0;
    f.offset_w = 0;
    f.is_empty = true;
}

/// `void av_fifo_freep2(AVFifo **f)`.
pub fn av_fifo_freep2(f: &mut Option<AVFifo>) {
    *f = None;
}
