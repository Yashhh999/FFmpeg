//! `libavutil/buffer.c` (release/9.1) port: reference-counted buffers and
//! buffer pools.
//!
//! The C types map onto Rust as follows:
//!
//! | C | Rust |
//! |---|------|
//! | `AVBuffer` (refcounted data + free callback) | private `BufferInner` shared through `Arc`; the atomic refcount *is* `Arc`'s |
//! | `AVBufferRef` (one reference: buffer + data + size) | [`AVBufferRef`] (`Arc` + data offset + size) |
//! | `AVBufferPool` | [`AVBufferPool`] (`Arc<PoolInner>`) |
//! | `void (*free)(void *opaque, uint8_t *data)` | [`AVBufferFree`] (`fn(Option<&mut dyn Any>, Vec<u8>)`) |
//! | `void *opaque` | [`AVBufferOpaque`] (`Box<dyn Any + Send + Sync>`) |
//!
//! Ownership of the data is carried by `Vec<u8>`: the free callback receives
//! the vector by value, exactly where C hands the data pointer back to the
//! callback. The pool's refcount is the `Arc` strong count of
//! `PoolInner`: the caller holds one reference, every buffer handed out holds
//! one through its release callback, and the pool is flushed/freed when the
//! last one goes away - the C `atomic_uint refcount` dance.
//!
//! `av_malloc`/`av_mallocz`/`av_realloc` allocation failures are modelled with
//! `crate::mem`'s process-wide `av_max_alloc` limit, so the upstream OOM
//! injection tests behave the same: the data allocation goes through
//! [`crate::mem::av_malloc`], and the metadata allocations that Rust would do
//! inside `Arc::new` are checked against the same limit before allocating
//! (C's `av_mallocz(sizeof(*buf))`).
//!
//! Limit: `crate::mem::av_malloc` zeroes fresh memory while C's `av_malloc`
//! leaves it uninitialized, so [`av_buffer_alloc`] returns zeroed data and
//! [`av_buffer_realloc`] zeroes grown bytes (upstream only guarantees zeros
//! for `av_buffer_allocz`).
//!
//! `BUFFER_FLAG_NO_FREE` is kept for source fidelity, but it is a no-op: it
//! told C not to `av_free()` an `AVBuffer` embedded in a pool entry, while in
//! Rust the `Arc` allocation is always released by the `Arc` itself.

use std::any::Any;
use std::sync::{Arc, Mutex};

use crate::error::averror;

/// `AV_BUFFER_FLAG_READONLY` (buffer.h): always treat the buffer as
/// read-only, even when it has only one reference.
pub const AV_BUFFER_FLAG_READONLY: i32 = 1 << 0;

/// `BUFFER_FLAG_REALLOCATABLE` (buffer_internal.h): the buffer was
/// `av_realloc()`ed, so it is reallocatable.
pub const BUFFER_FLAG_REALLOCATABLE: i32 = 1 << 0;

/// `BUFFER_FLAG_NO_FREE` (buffer_internal.h): no-op in Rust, see the module
/// docs.
pub const BUFFER_FLAG_NO_FREE: i32 = 1 << 1;

const ENOMEM: i32 = averror(12);

/// C `void *opaque`: arbitrary caller state carried by a buffer or pool.
pub type AVBufferOpaque = Box<dyn Any + Send + Sync>;

/// C `void (*free)(void *opaque, uint8_t *data)`: the data vector is the C
/// data pointer (ownership moves into the callback).
pub type AVBufferFree = fn(Option<&mut (dyn Any + Send + Sync)>, Vec<u8>);

/// The shared `AVBuffer` (buffer_internal.h): data, free callback, opaque,
/// flags. Refcounting comes from the surrounding `Arc`.
struct BufferInner {
    data: Vec<u8>,
    free: AVBufferFree,
    opaque: Option<AVBufferOpaque>,
    flags: i32,
    flags_internal: i32,
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        let data = std::mem::take(&mut self.data);
        (self.free)(self.opaque.as_deref_mut(), data);
    }
}

/// `AVBufferRef` (buffer.h): one reference to a shared buffer.
pub struct AVBufferRef {
    inner: Arc<BufferInner>,
    /// Offset of this reference's view inside `inner.data` (C: `ref->data -
    /// ref->buffer->data`).
    data_off: usize,
    size: usize,
}

impl Clone for AVBufferRef {
    /// Refcount bump only (`av_buffer_ref` without the allocation).
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            data_off: self.data_off,
            size: self.size,
        }
    }
}

impl std::fmt::Debug for AVBufferRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVBufferRef")
            .field("size", &self.size)
            .field("refcount", &self.ref_count())
            .finish()
    }
}

impl AVBufferRef {
    fn from_parts(
        data: Vec<u8>,
        free: AVBufferFree,
        opaque: Option<AVBufferOpaque>,
        flags: i32,
        flags_internal: i32,
    ) -> Self {
        let size = data.len();
        Self {
            inner: Arc::new(BufferInner {
                data,
                free,
                opaque,
                flags,
                flags_internal,
            }),
            data_off: 0,
            size,
        }
    }

    /// The bytes this reference describes (`ref->data`/`ref->size`).
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.inner.data[self.data_off..self.data_off + self.size]
    }

    /// Mutable view of the data when this is the only reference (and the
    /// buffer is not read-only). C hands out `ref->data` unconditionally;
    /// safe Rust can only do so when no other reference can observe it.
    pub fn data_mut(&mut self) -> Option<&mut [u8]> {
        if self.inner.flags & AV_BUFFER_FLAG_READONLY != 0 {
            return None;
        }
        let off = self.data_off;
        let size = self.size;
        let inner = Arc::get_mut(&mut self.inner)?;
        Some(&mut inner.data[off..off + size])
    }

    /// Mutable view; panics unless the buffer is unique.
    fn data_mut_unique(&mut self) -> &mut [u8] {
        let off = self.data_off;
        let size = self.size;
        let inner = Arc::get_mut(&mut self.inner).expect("buffer must be unique");
        &mut inner.data[off..off + size]
    }

    /// Size of this reference's view (`ref->size`).
    #[must_use]
    pub fn size(&self) -> usize {
        self.size
    }

    /// `av_buffer_get_ref_count()`.
    #[must_use]
    pub fn ref_count(&self) -> i32 {
        Arc::strong_count(&self.inner) as i32
    }

    /// `av_buffer_is_writable()`.
    #[must_use]
    pub fn is_writable(&self) -> bool {
        if self.inner.flags & AV_BUFFER_FLAG_READONLY != 0 {
            return false;
        }
        Arc::strong_count(&self.inner) == 1
    }

    /// Take the data, the free callback and the opaque out of a (normally
    /// freshly allocated and therefore unique) reference, leaving a drop
    /// that runs the default release on nothing. Used by the pool to model
    /// `pool_alloc_buffer()` taking over the allocated buffer.
    fn into_parts(self) -> (Vec<u8>, AVBufferFree, Option<AVBufferOpaque>) {
        let mut this = self;
        if let Some(inner) = Arc::get_mut(&mut this.inner) {
            let data = std::mem::take(&mut inner.data);
            let free = std::mem::replace(&mut inner.free, av_buffer_default_free);
            let opaque = inner.opaque.take();
            (data, free, opaque)
        } else {
            // The reference is shared. C would still take over the buffer; in
            // Rust we can only copy the visible bytes and drop the reference.
            (this.data().to_vec(), av_buffer_default_free, None)
        }
    }
}

/// Model of a C metadata allocation (`av_mallocz(sizeof(*x))`): succeeds
/// unless the process-wide `av_max_alloc` limit is smaller.
fn alloc_ok(size: usize) -> bool {
    crate::mem::av_max_alloc_get() >= size
}

/// `av_buffer_default_free()`: release the data (the `Vec` owns it).
pub fn av_buffer_default_free(_opaque: Option<&mut (dyn Any + Send + Sync)>, data: Vec<u8>) {
    drop(data);
}

/// `av_buffer_create()`: wrap existing data with a free callback.
pub fn av_buffer_create(
    data: Vec<u8>,
    free: Option<AVBufferFree>,
    opaque: Option<AVBufferOpaque>,
    flags: i32,
) -> Option<AVBufferRef> {
    // C: av_mallocz(sizeof(AVBuffer)) then av_mallocz(sizeof(AVBufferRef)).
    if !alloc_ok(core::mem::size_of::<BufferInner>()) {
        return None;
    }
    if !alloc_ok(core::mem::size_of::<AVBufferRef>()) {
        return None;
    }
    Some(AVBufferRef::from_parts(
        data,
        free.unwrap_or(av_buffer_default_free),
        opaque,
        flags,
        0,
    ))
}

/// `av_buffer_alloc()`: allocate `size` bytes (zeroed in this port, since
/// [`crate::mem::av_malloc`] zeroes) and wrap them.
pub fn av_buffer_alloc(size: usize) -> Option<AVBufferRef> {
    let data = crate::mem::av_malloc(size)?;
    av_buffer_create(data, Some(av_buffer_default_free), None, 0)
}

/// `av_buffer_allocz()`: like [`av_buffer_alloc`] (already zeroed).
pub fn av_buffer_allocz(size: usize) -> Option<AVBufferRef> {
    av_buffer_alloc(size)
}

/// `av_buffer_ref()`: a new reference to the same buffer (NULL/None when
/// the C reference allocation would fail).
pub fn av_buffer_ref(buf: &AVBufferRef) -> Option<AVBufferRef> {
    if !alloc_ok(core::mem::size_of::<AVBufferRef>()) {
        return None;
    }
    Some(buf.clone())
}

/// `av_buffer_unref()`: drop one reference (`AVBufferRef **` → `&mut
/// Option`), releasing the buffer when it was the last one.
pub fn av_buffer_unref(buf: &mut Option<AVBufferRef>) {
    *buf = None;
}

/// `av_buffer_is_writable()`.
pub fn av_buffer_is_writable(buf: &AVBufferRef) -> bool {
    buf.is_writable()
}

/// `av_buffer_get_opaque()`.
pub fn av_buffer_get_opaque(buf: &AVBufferRef) -> Option<&(dyn Any + Send + Sync)> {
    buf.inner.opaque.as_deref()
}

/// `av_buffer_get_ref_count()`.
pub fn av_buffer_get_ref_count(buf: &AVBufferRef) -> i32 {
    buf.ref_count()
}

/// `av_buffer_make_writable()`: copy-on-write into a fresh sole-owned
/// buffer when shared or read-only.
pub fn av_buffer_make_writable(pbuf: &mut AVBufferRef) -> i32 {
    if pbuf.is_writable() {
        return 0;
    }

    let Some(mut newbuf) = av_buffer_alloc(pbuf.size) else {
        return ENOMEM;
    };

    newbuf.data_mut_unique().copy_from_slice(pbuf.data());

    // buffer_replace(pbuf, &newbuf)
    *pbuf = newbuf;

    0
}

/// `av_buffer_realloc()`: grow/shrink a reference, reusing the allocation
/// when the buffer is sole-owned, reallocatable and not offset.
pub fn av_buffer_realloc(pbuf: &mut Option<AVBufferRef>, size: usize) -> i32 {
    let Some(buf) = pbuf.as_mut() else {
        // allocate a new reallocatable buffer
        let Some(data) = crate::mem::av_realloc(None, size) else {
            return ENOMEM;
        };
        let Some(mut buf) = av_buffer_create(data, Some(av_buffer_default_free), None, 0) else {
            return ENOMEM;
        };
        if let Some(inner) = Arc::get_mut(&mut buf.inner) {
            inner.flags_internal |= BUFFER_FLAG_REALLOCATABLE;
        }
        *pbuf = Some(buf);
        return 0;
    };

    if buf.size == size {
        return 0;
    }

    if buf.inner.flags_internal & BUFFER_FLAG_REALLOCATABLE == 0
        || !buf.is_writable()
        || buf.data_off != 0
    {
        // cannot realloc, allocate a new reallocable buffer and copy data
        let mut new: Option<AVBufferRef> = None;
        let ret = av_buffer_realloc(&mut new, size);
        if ret < 0 {
            return ret;
        }
        let mut new = new.expect("realloc returned a buffer");
        let n = size.min(buf.size);
        new.data_mut_unique()[..n].copy_from_slice(&buf.data()[..n]);

        // buffer_replace(pbuf, &new)
        *pbuf = Some(new);
        return 0;
    }

    // Reuse the allocation. C: tmp = av_realloc(buffer->data, size); on
    // failure the old block is kept. mem::av_realloc consumes its input, so
    // the max_alloc gate is checked first and the vector is grown with
    // try_reserve to preserve the data on failure.
    if size > crate::mem::av_max_alloc_get() {
        return ENOMEM;
    }
    let inner = Arc::get_mut(&mut buf.inner).expect("writable buffer is unique");
    let extra = size.saturating_sub(inner.data.len());
    if inner.data.try_reserve_exact(extra).is_err() {
        return ENOMEM;
    }
    inner.data.resize(size, 0);
    buf.size = size;
    0
}

/// `av_buffer_replace()`: make `pdst` reference `src` (or nothing).
pub fn av_buffer_replace(pdst: &mut Option<AVBufferRef>, src: Option<&AVBufferRef>) -> i32 {
    let Some(src) = src else {
        *pdst = None;
        return 0;
    };

    if let Some(dst) = pdst.as_mut() {
        if Arc::ptr_eq(&dst.inner, &src.inner) {
            // make sure the data pointers match
            dst.data_off = src.data_off;
            dst.size = src.size;
            return 0;
        }
    }

    let Some(tmp) = av_buffer_ref(src) else {
        return ENOMEM;
    };

    *pdst = Some(tmp);
    0
}

// ------------------------------------------------------------------ pool

/// C `AVBufferRef* (*)(size_t size)` for `av_buffer_pool_init`.
pub type AVBufferPoolAlloc = fn(usize) -> Option<AVBufferRef>;

/// C `AVBufferRef* (*)(void *opaque, size_t size)` for
/// `av_buffer_pool_init2`.
pub type AVBufferPoolAlloc2 =
    fn(Option<&mut (dyn Any + Send + Sync)>, usize) -> Option<AVBufferRef>;

/// C `void (*)(void *opaque)` for `av_buffer_pool_init2`.
pub type AVBufferPoolFree = fn(Option<&mut (dyn Any + Send + Sync)>);

struct PoolEntry {
    data: Vec<u8>,
    free: AVBufferFree,
    opaque: Option<AVBufferOpaque>,
}

struct PoolState {
    pool: Vec<PoolEntry>,
}

/// Opaque attached to buffers handed out by a pool (C: `BufferPoolEntry`).
struct PoolRelease {
    pool: Arc<PoolInner>,
    free: AVBufferFree,
    opaque: Option<AVBufferOpaque>,
}

struct PoolInner {
    state: Mutex<PoolState>,
    opaque: Mutex<Option<AVBufferOpaque>>,
    size: usize,
    alloc: Option<AVBufferPoolAlloc>,
    alloc2: Option<AVBufferPoolAlloc2>,
    pool_free: Option<AVBufferPoolFree>,
}

impl Drop for PoolInner {
    /// `buffer_pool_free()`: flush the pool and call `pool_free`.
    fn drop(&mut self) {
        let state = self.state.get_mut().expect("buffer pool mutex");
        for mut entry in state.pool.drain(..) {
            (entry.free)(entry.opaque.as_deref_mut(), std::mem::take(&mut entry.data));
        }
        if let Some(pool_free) = self.pool_free.take() {
            let opaque = self.opaque.get_mut().expect("buffer pool opaque");
            pool_free(opaque.as_deref_mut());
        }
    }
}

/// `AVBufferPool`: pools recycle their data buffers.
pub struct AVBufferPool {
    inner: Arc<PoolInner>,
}

impl std::fmt::Debug for AVBufferPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVBufferPool")
            .field("size", &self.inner.size)
            .finish()
    }
}

/// `av_buffer_pool_init()`: pool of `size`-byte buffers, recycled by the
/// pool. `alloc` defaults to [`av_buffer_alloc`].
pub fn av_buffer_pool_init(size: usize, alloc: Option<AVBufferPoolAlloc>) -> Option<AVBufferPool> {
    // C: av_mallocz(sizeof(AVBufferPool))
    if !alloc_ok(core::mem::size_of::<PoolInner>()) {
        return None;
    }
    Some(AVBufferPool {
        inner: Arc::new(PoolInner {
            state: Mutex::new(PoolState { pool: Vec::new() }),
            opaque: Mutex::new(None),
            size,
            alloc: Some(alloc.unwrap_or(av_buffer_alloc)),
            alloc2: None,
            pool_free: None,
        }),
    })
}

/// `av_buffer_pool_init2()`: pool with a custom allocator and an optional
/// `pool_free` called when the pool is destroyed.
pub fn av_buffer_pool_init2(
    size: usize,
    opaque: Option<AVBufferOpaque>,
    alloc: AVBufferPoolAlloc2,
    pool_free: Option<AVBufferPoolFree>,
) -> Option<AVBufferPool> {
    if !alloc_ok(core::mem::size_of::<PoolInner>()) {
        return None;
    }
    Some(AVBufferPool {
        inner: Arc::new(PoolInner {
            state: Mutex::new(PoolState { pool: Vec::new() }),
            opaque: Mutex::new(opaque),
            size,
            alloc: Some(av_buffer_alloc), // fallback
            alloc2: Some(alloc),
            pool_free,
        }),
    })
}

/// `pool_release_buffer()`: return the data to the pool. The `PoolRelease`
/// (and the pool reference it holds) is dropped by the caller right after
/// this returns, which is C's `atomic_fetch_sub(&pool->refcount)`.
fn pool_release_buffer(opaque: Option<&mut (dyn Any + Send + Sync)>, data: Vec<u8>) {
    let Some(opaque) = opaque else { return };
    let Some(release) = opaque.downcast_mut::<PoolRelease>() else {
        return;
    };
    let mut state = release.pool.state.lock().expect("buffer pool mutex");
    state.pool.push(PoolEntry {
        data,
        free: release.free,
        opaque: release.opaque.take(),
    });
}

/// `pool_alloc_buffer()`: allocate through the pool's allocator and install
/// the pool release callback.
fn pool_alloc_buffer(pool: &Arc<PoolInner>) -> Option<AVBufferRef> {
    let ret = if let Some(alloc2) = pool.alloc2 {
        let mut opaque = pool.opaque.lock().expect("buffer pool opaque");
        alloc2(opaque.as_deref_mut(), pool.size)
    } else if let Some(alloc) = pool.alloc {
        alloc(pool.size)
    } else {
        av_buffer_alloc(pool.size)
    }?;

    let (data, free, opaque) = ret.into_parts();
    let release = PoolRelease {
        pool: Arc::clone(pool),
        free,
        opaque,
    };
    Some(AVBufferRef::from_parts(
        data,
        pool_release_buffer,
        Some(Box::new(release)),
        0,
        BUFFER_FLAG_NO_FREE,
    ))
}

/// `av_buffer_pool_get()`: take a buffer from the pool (reusing a returned
/// one when available).
pub fn av_buffer_pool_get(pool: &AVBufferPool) -> Option<AVBufferRef> {
    let mut state = pool.inner.state.lock().expect("buffer pool mutex");
    if let Some(entry) = state.pool.pop() {
        let PoolEntry { data, free, opaque } = entry;
        drop(state);
        let release = PoolRelease {
            pool: Arc::clone(&pool.inner),
            free,
            opaque,
        };
        Some(AVBufferRef::from_parts(
            data,
            pool_release_buffer,
            Some(Box::new(release)),
            0,
            BUFFER_FLAG_NO_FREE,
        ))
    } else {
        // C holds the pool mutex while calling the allocator; the port
        // releases it first so a re-entrant or failing allocator cannot
        // poison the mutex. Observable behaviour is unchanged for the
        // non-re-entrant allocators the C API allows.
        drop(state);
        pool_alloc_buffer(&pool.inner)
    }
}

/// `av_buffer_pool_uninit()`: stop handing out buffers; the pool itself is
/// freed when the last outstanding buffer has been returned.
pub fn av_buffer_pool_uninit(ppool: &mut Option<AVBufferPool>) {
    let Some(pool) = ppool.take() else { return };

    {
        let mut state = pool.inner.state.lock().expect("buffer pool mutex");
        for mut entry in state.pool.drain(..) {
            (entry.free)(entry.opaque.as_deref_mut(), std::mem::take(&mut entry.data));
        }
    }

    drop(pool); // refcount decrement, frees the pool when it was the last
}

/// `av_buffer_pool_buffer_get_opaque()`: the opaque passed to
/// `av_buffer_pool_init2` for a buffer obtained from that pool.
pub fn av_buffer_pool_buffer_get_opaque(buf: &AVBufferRef) -> Option<&(dyn Any + Send + Sync)> {
    let release = buf.inner.opaque.as_deref()?.downcast_ref::<PoolRelease>()?;
    release.opaque.as_deref()
}
