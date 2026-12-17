//! `libavutil/mem.c` + `mem.h` allocation helpers (safe-Rust subset).
//!
//! The C file is a raw allocator (`av_malloc`/`av_free`/pointer-to-pointer
//! `av_reallocp` ...). This port keeps every *policy* decision bit-exact and
//! models a block as `Option<Vec<u8>>` / `Option<Vec<T>>` instead of a raw
//! pointer:
//!
//! * `av_max_alloc()` and the `max_alloc_size` limit (default `INT_MAX`) are a
//!   process-global atomic, exactly like upstream.
//! * `av_size_mult()` is the overflow-checked multiply (failure is
//!   `AVERROR(EINVAL)`).
//! * `av_memcpy_backptr()` is the overlapping-copy used by LZO-style codecs,
//!   ported branch for branch (`fill16/24/32`, the exponential block copy and
//!   the 8/4/2/1 tail).
//! * `av_fast_realloc`/`av_fast_malloc`/`av_fast_mallocz` keep the
//!   `min_size + min_size/16 + 32`, clamped by `max_alloc_size` and `UINT_MAX`
//!   growth rule.
//! * `av_dynarray_*` keep the `FF_DYNARRAY_ADD` growth rule (reallocate when
//!   the used count is a power of two, cap at `INT_MAX / elt_size`).
//!
//! Documented differences from C (all forced by safe Rust):
//! * Freshly allocated memory is zeroed (`av_malloc` leaves it uninitialized
//!   in C); `av_mallocz`/`av_calloc` are therefore identical to `av_malloc`
//!   here except for documentation.
//! * `av_realloc` consumes the old block: on failure C leaves the old pointer
//!   valid, Rust returns `None`. This matches the C callers that free the old
//!   block on failure (`av_realloc_f`, `av_reallocp`).
//! * `av_dynarray2_add` with `elem_data == None` poisons the new element with
//!   `0x2a` exactly like `FF_MEMORY_POISON`.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::averror;

/// POSIX `EINVAL` (also the MSVC value).
pub const EINVAL: i32 = 22;
/// POSIX `ENOMEM` (also the MSVC value).
pub const ENOMEM: i32 = 12;

/// `static atomic_size_t max_alloc_size = INT_MAX`.
static MAX_ALLOC_SIZE: AtomicUsize = AtomicUsize::new(i32::MAX as usize);

/// `void av_max_alloc(size_t max)`.
pub fn av_max_alloc(max: usize) {
    MAX_ALLOC_SIZE.store(max, Ordering::Relaxed);
}

/// Current `max_alloc_size` (Rust-only accessor; C reads the static directly).
pub fn av_max_alloc_get() -> usize {
    MAX_ALLOC_SIZE.load(Ordering::Relaxed)
}

/// `static int size_mult(size_t a, size_t b, size_t *r)`.
fn size_mult(a: usize, b: usize, r: &mut usize) -> i32 {
    match a.checked_mul(b) {
        Some(t) => {
            *r = t;
            0
        }
        None => averror(EINVAL),
    }
}

/// `int av_size_mult(size_t a, size_t b, size_t *r)`.
///
/// Returns 0 on success, `AVERROR(EINVAL)` on overflow (the C
/// `__builtin_mul_overflow` path).
pub fn av_size_mult(a: usize, b: usize, r: &mut usize) -> i32 {
    size_mult(a, b, r)
}

/// `void *av_malloc(size_t size)`.
///
/// Returns `None` when `size > max_alloc_size` (upstream returns NULL).
/// Contents are zeroed in this safe port.
#[allow(clippy::slow_vector_initialization)] // try_reserve first: OOM must return None, not abort
pub fn av_malloc(size: usize) -> Option<Vec<u8>> {
    if size > MAX_ALLOC_SIZE.load(Ordering::Relaxed) {
        return None;
    }
    let mut v: Vec<u8> = Vec::new();
    // C: allocation failure -> NULL (with a 1-byte retry for size 0).
    match v.try_reserve_exact(size) {
        Ok(()) => {
            v.resize(size, 0);
            Some(v)
        }
        Err(_) => None,
    }
}

/// `void *av_mallocz(size_t size)`.
pub fn av_mallocz(size: usize) -> Option<Vec<u8>> {
    av_malloc(size)
}

/// `void *av_calloc(size_t nmemb, size_t size)`.
pub fn av_calloc(nmemb: usize, size: usize) -> Option<Vec<u8>> {
    let mut result = 0usize;
    if size_mult(nmemb, size, &mut result) < 0 {
        return None;
    }
    av_mallocz(result)
}

/// `void *av_realloc(void *ptr, size_t size)`.
///
/// The returned block has length `size`; the first `min(old, new)` bytes are
/// preserved. `None` on failure (the old block is consumed).
pub fn av_realloc(ptr: Option<Vec<u8>>, size: usize) -> Option<Vec<u8>> {
    if size > MAX_ALLOC_SIZE.load(Ordering::Relaxed) {
        return None;
    }
    let mut v = ptr.unwrap_or_default();
    if size > v.len() {
        if v.try_reserve_exact(size - v.len()).is_err() {
            return None;
        }
        v.resize(size, 0);
    } else {
        v.truncate(size);
    }
    Some(v)
}

/// `void *av_realloc_f(void *ptr, size_t nelem, size_t elsize)`.
pub fn av_realloc_f(ptr: Option<Vec<u8>>, nelem: usize, elsize: usize) -> Option<Vec<u8>> {
    let mut size = 0usize;
    if size_mult(elsize, nelem, &mut size) < 0 {
        // C: av_free(ptr); return NULL;
        return None;
    }
    // C frees ptr if the reallocation fails; consuming it models that.
    av_realloc(ptr, size)
}

/// `int av_reallocp(void *ptr, size_t size)`.
pub fn av_reallocp(ptr: &mut Option<Vec<u8>>, size: usize) -> i32 {
    if size == 0 {
        *ptr = None;
        return 0;
    }
    match av_realloc(ptr.take(), size) {
        Some(val) => {
            *ptr = Some(val);
            0
        }
        None => {
            // C: av_freep(ptr); return AVERROR(ENOMEM);
            *ptr = None;
            averror(ENOMEM)
        }
    }
}

/// `void *av_malloc_array(size_t nmemb, size_t size)`.
pub fn av_malloc_array(nmemb: usize, size: usize) -> Option<Vec<u8>> {
    let mut result = 0usize;
    if size_mult(nmemb, size, &mut result) < 0 {
        return None;
    }
    av_malloc(result)
}

/// `void *av_realloc_array(void *ptr, size_t nmemb, size_t size)`.
pub fn av_realloc_array(ptr: Option<Vec<u8>>, nmemb: usize, size: usize) -> Option<Vec<u8>> {
    let mut result = 0usize;
    if size_mult(nmemb, size, &mut result) < 0 {
        return None;
    }
    av_realloc(ptr, result)
}

/// `int av_reallocp_array(void *ptr, size_t nmemb, size_t size)`.
pub fn av_reallocp_array(ptr: &mut Option<Vec<u8>>, nmemb: usize, size: usize) -> i32 {
    let val = av_realloc_f(ptr.take(), nmemb, size);
    *ptr = val;
    if ptr.is_none() && nmemb != 0 && size != 0 {
        averror(ENOMEM)
    } else {
        0
    }
}

/// `void av_free(void *ptr)`.
pub fn av_free(ptr: Option<Vec<u8>>) {
    drop(ptr);
}

/// `void av_freep(void *arg)`.
pub fn av_freep(ptr: &mut Option<Vec<u8>>) {
    *ptr = None;
}

/// `char *av_strdup(const char *s)`.
pub fn av_strdup(s: Option<&str>) -> Option<String> {
    s.map(ToOwned::to_owned)
}

/// `char *av_strndup(const char *s, size_t len)`.
///
/// Copies at most `len` bytes and stops at the first NUL, like `memchr`.
/// Rust strings must stay UTF-8, so a `len` that splits a code point is
/// clamped down to the previous boundary (C would copy the raw bytes).
pub fn av_strndup(s: Option<&str>, len: usize) -> Option<String> {
    let s = s?;
    let bytes = s.as_bytes();
    let scan = len.min(bytes.len());
    let mut n = bytes[..scan].iter().position(|&b| b == 0).unwrap_or(scan);
    while !s.is_char_boundary(n) {
        n -= 1;
    }
    Some(s[..n].to_owned())
}

/// `void *av_memdup(const void *p, size_t size)`.
pub fn av_memdup(p: Option<&[u8]>) -> Option<Vec<u8>> {
    p.map(<[u8]>::to_vec)
}

// --------------------------------------------------------------- dynarray

/// One `FF_DYNARRAY_ADD` growth step: when the used count is 0 or a power of
/// two, make room for the next power of two (capped at `INT_MAX / elt_size`
/// and by `max_alloc_size`). Returns false on the `av_failure` path.
fn dynarray_grow<T>(tab: &mut Option<Vec<T>>, nb: usize) -> bool {
    if nb & nb.wrapping_sub(1) != 0 {
        return true; // not a power of two: reuse the existing allocation
    }
    let new = if nb == 0 { 1 } else { nb << 1 };
    let elt_size = core::mem::size_of::<T>();
    if new > (i32::MAX as usize) / elt_size {
        return false;
    }
    let target = new * elt_size;
    if target > av_max_alloc_get() {
        return false;
    }
    let v = tab.get_or_insert_with(Vec::new);
    let extra = new.saturating_sub(v.len());
    v.try_reserve_exact(extra).is_ok()
}

/// `int av_dynarray_add_nofree(void *tab_ptr, int *nb_ptr, void *elem)`.
///
/// `*nb_ptr` is modeled by the length of `tab`; on failure nothing changes.
pub fn av_dynarray_add_nofree<T>(tab: &mut Option<Vec<T>>, elem: T) -> i32 {
    let nb = tab.as_ref().map_or(0, Vec::len);
    if !dynarray_grow(tab, nb) {
        return averror(ENOMEM);
    }
    tab.get_or_insert_with(Vec::new).push(elem);
    0
}

/// `void av_dynarray_add(void *tab_ptr, int *nb_ptr, void *elem)`.
///
/// On failure upstream resets `*nb_ptr` and frees the array.
pub fn av_dynarray_add<T>(tab: &mut Option<Vec<T>>, elem: T) {
    if av_dynarray_add_nofree(tab, elem) < 0 {
        *tab = None;
    }
}

/// `void *av_dynarray2_add(void **tab_ptr, int *nb_ptr, size_t elem_size,
///                        const uint8_t *elem_data)`.
///
/// The byte array is modeled as `Vec<u8>`; `nb` is the element count, so the
/// array length is `nb * elem_size`. Returns the byte offset of the new
/// element (C returns its address), or `None` after the failure path
/// (`av_freep(tab_ptr); *nb_ptr = 0`).
pub fn av_dynarray2_add(
    tab: &mut Option<Vec<u8>>,
    nb: &mut i32,
    elem_size: usize,
    elem_data: Option<&[u8]>,
) -> Option<usize> {
    let nbv = *nb as usize;
    let mut new = nbv;
    if nbv & nbv.wrapping_sub(1) == 0 {
        new = if nbv == 0 { 1 } else { nbv << 1 };
        // FF_DYNARRAY_ADD(INT_MAX, elem_size, ...)
        if new > (i32::MAX as usize) / elem_size.max(1) {
            new = 0;
        } else {
            let target = new * elem_size;
            let v = tab.get_or_insert_with(Vec::new);
            let extra = target.saturating_sub(v.len());
            if target > av_max_alloc_get() || v.try_reserve_exact(extra).is_err() {
                new = 0;
            }
        }
    }
    if new == 0 {
        *tab = None;
        *nb = 0;
        return None;
    }
    let offset = nbv * elem_size;
    let v = tab.as_mut().expect("dynarray grew above");
    match elem_data {
        Some(d) => v.extend_from_slice(&d[..elem_size]),
        None => v.extend(std::iter::repeat_n(0x2a, elem_size)),
    }
    *nb += 1;
    Some(offset)
}

// ------------------------------------------------------------ backptr copy

/// Forward byte copy; unlike `copy_from_slice` it is exact for overlapping
/// ranges (the C code uses `memcpy` on overlaps, whose forward behavior is
/// what every FFmpeg build relies on).
fn copy_forward(buf: &mut [u8], src: usize, dst: usize, n: usize) {
    for i in 0..n {
        buf[dst + i] = buf[src + i];
    }
}

/// `static void fill16(uint8_t *dst, int len)`.
fn fill16(buf: &mut [u8], dst: usize, mut len: usize) {
    let v = u32::from(u16::from_ne_bytes([buf[dst - 2], buf[dst - 1]]));
    let v = v | (v << 16);
    let bytes = v.to_ne_bytes();
    let mut pos = dst;
    while len >= 4 {
        buf[pos..pos + 4].copy_from_slice(&bytes);
        pos += 4;
        len -= 4;
    }
    while len > 0 {
        buf[pos] = buf[pos - 2];
        pos += 1;
        len -= 1;
    }
}

/// `static void fill24(uint8_t *dst, int len)`.
fn fill24(buf: &mut [u8], dst: usize, mut len: usize) {
    #[cfg(target_endian = "little")]
    let (a, b, c) = {
        let v = u32::from(buf[dst - 3]) | u32::from(buf[dst - 2]) << 8 | u32::from(buf[dst - 1]) << 16;
        (v | v << 24, v >> 8 | v << 16, v >> 16 | v << 8)
    };
    #[cfg(target_endian = "big")]
    let (a, b, c) = {
        let v = u32::from(buf[dst - 3]) << 16 | u32::from(buf[dst - 2]) << 8 | u32::from(buf[dst - 1]);
        (v << 8 | v >> 16, v << 16 | v >> 8, v << 24 | v)
    };
    let mut pos = dst;
    while len >= 12 {
        buf[pos..pos + 4].copy_from_slice(&a.to_ne_bytes());
        buf[pos + 4..pos + 8].copy_from_slice(&b.to_ne_bytes());
        buf[pos + 8..pos + 12].copy_from_slice(&c.to_ne_bytes());
        pos += 12;
        len -= 12;
    }
    if len >= 4 {
        buf[pos..pos + 4].copy_from_slice(&a.to_ne_bytes());
        pos += 4;
        len -= 4;
    }
    if len >= 4 {
        buf[pos..pos + 4].copy_from_slice(&b.to_ne_bytes());
        pos += 4;
        len -= 4;
    }
    while len > 0 {
        buf[pos] = buf[pos - 3];
        pos += 1;
        len -= 1;
    }
}

/// `static void fill32(uint8_t *dst, int len)`.
fn fill32(buf: &mut [u8], dst: usize, mut len: usize) {
    let v = u32::from_ne_bytes([buf[dst - 4], buf[dst - 3], buf[dst - 2], buf[dst - 1]]);
    let mut pos = dst;
    #[cfg(target_pointer_width = "64")]
    {
        // HAVE_FAST_64BIT path.
        let v2 = u64::from(v) + (u64::from(v) << 32);
        let bytes = v2.to_ne_bytes();
        while len >= 32 {
            for k in 0..4 {
                buf[pos + 8 * k..pos + 8 * k + 8].copy_from_slice(&bytes);
            }
            pos += 32;
            len -= 32;
        }
    }
    let bytes = v.to_ne_bytes();
    while len >= 4 {
        buf[pos..pos + 4].copy_from_slice(&bytes);
        pos += 4;
        len -= 4;
    }
    while len > 0 {
        buf[pos] = buf[pos - 4];
        pos += 1;
        len -= 1;
    }
}

/// `void av_memcpy_backptr(uint8_t *dst, int back, int cnt)`.
///
/// `buf[dst]` is the C `dst` pointer; `back` bytes before it are the source.
/// Panics when the ranges leave `buf` (C would be undefined behavior).
pub fn av_memcpy_backptr(buf: &mut [u8], dst: usize, back: usize, cnt: usize) {
    assert!(back <= dst, "back {back} > dst {dst}");
    assert!(dst + cnt <= buf.len(), "dst+cnt out of bounds");
    if back == 0 {
        return;
    }
    match back {
        1 => {
            let v = buf[dst - 1];
            buf[dst..dst + cnt].fill(v);
        }
        2 => fill16(buf, dst, cnt),
        3 => fill24(buf, dst, cnt),
        4 => fill32(buf, dst, cnt),
        _ => {
            let src = dst - back;
            let mut d = dst;
            let mut c = cnt;
            if c >= 16 {
                let mut blocklen = back;
                while c > blocklen {
                    buf.copy_within(src..src + blocklen, d);
                    d += blocklen;
                    c -= blocklen;
                    blocklen <<= 1;
                }
                buf.copy_within(src..src + c, d);
                return;
            }
            let mut s = src;
            if c >= 8 {
                copy_forward(buf, s, d, 4);
                copy_forward(buf, s + 4, d + 4, 4);
                s += 8;
                d += 8;
                c -= 8;
            }
            if c >= 4 {
                copy_forward(buf, s, d, 4);
                s += 4;
                d += 4;
                c -= 4;
            }
            if c >= 2 {
                copy_forward(buf, s, d, 2);
                s += 2;
                d += 2;
                c -= 2;
            }
            if c > 0 {
                buf[d] = buf[s];
            }
        }
    }
}

// ----------------------------------------------------------- fast buffers

/// `void *av_fast_realloc(void *ptr, unsigned int *size, size_t min_size)`.
pub fn av_fast_realloc(buf: Option<Vec<u8>>, size: &mut u32, min_size: usize) -> Option<Vec<u8>> {
    if min_size <= *size as usize {
        return buf;
    }
    let max_size = av_max_alloc_get().min(u32::MAX as usize);
    if min_size > max_size {
        *size = 0;
        return None;
    }
    let min_size = max_size.min(min_size.wrapping_add(min_size / 16).wrapping_add(32).max(min_size));
    let ptr = av_realloc(buf, min_size);
    if ptr.is_none() {
        *size = 0;
    } else {
        *size = min_size as u32;
    }
    ptr
}

/// `static void fast_malloc(void *ptr, unsigned int *size, size_t min_size,
///                          int zero_realloc)`.
fn fast_malloc(ptr: &mut Option<Vec<u8>>, size: &mut u32, min_size: usize, zero_realloc: bool) {
    if min_size <= *size as usize {
        // av_assert0(val || !min_size);
        assert!(ptr.is_some() || min_size == 0);
        return;
    }
    let max_size = av_max_alloc_get().min(u32::MAX as usize);
    if min_size > max_size {
        *ptr = None;
        *size = 0;
        return;
    }
    let min_size = max_size.min(min_size.wrapping_add(min_size / 16).wrapping_add(32).max(min_size));
    *ptr = None;
    let val = if zero_realloc {
        av_mallocz(min_size)
    } else {
        av_malloc(min_size)
    };
    if val.is_none() {
        *size = 0;
    } else {
        *size = min_size as u32;
    }
    *ptr = val;
}

/// `void av_fast_malloc(void *ptr, unsigned int *size, size_t min_size)`.
pub fn av_fast_malloc(ptr: &mut Option<Vec<u8>>, size: &mut u32, min_size: usize) {
    fast_malloc(ptr, size, min_size, false);
}

/// `void av_fast_mallocz(void *ptr, unsigned int *size, size_t min_size)`.
pub fn av_fast_mallocz(ptr: &mut Option<Vec<u8>>, size: &mut u32, min_size: usize) {
    fast_malloc(ptr, size, min_size, true);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `max_alloc_size` is process-global (like upstream); serialize the tests
    /// that touch it with every test that allocates through it.
    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn lock() -> std::sync::MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn naive_backptr(buf: &mut [u8], dst: usize, back: usize, cnt: usize) {
        if back == 0 {
            return;
        }
        for i in 0..cnt {
            buf[dst + i] = buf[dst + i - back];
        }
    }

    #[test]
    fn size_mult_overflow() {
        let _g = lock();
        let mut r = 0;
        assert_eq!(av_size_mult(6, 7, &mut r), 0);
        assert_eq!(r, 42);
        assert_eq!(av_size_mult(usize::MAX, 2, &mut r), averror(EINVAL));
        assert_eq!(av_size_mult(1 << (usize::BITS / 2), 1 << (usize::BITS / 2), &mut r), averror(EINVAL));
        let half = 1usize << (usize::BITS / 2 - 1);
        assert_eq!(av_size_mult(half, 2, &mut r), 0);
        assert_eq!(r, half * 2);
    }

    #[test]
    fn backptr_matches_period_copy() {
        let _g = lock();
        // every (back, cnt) pair against the naive overlapping copy
        for back in 0..=40 {
            for cnt in 0..=80 {
                let mut a = vec![0u8; back + 200];
                for (i, b) in a.iter_mut().enumerate() {
                    *b = (i as u8).wrapping_mul(37).wrapping_add(11);
                }
                let mut b = a.clone();
                av_memcpy_backptr(&mut a, back + 5, back, cnt);
                naive_backptr(&mut b, back + 5, back, cnt);
                assert_eq!(a, b, "back={back} cnt={cnt}");
            }
        }
    }

    #[test]
    fn strdup_and_strndup() {
        let _g = lock();
        assert_eq!(av_strdup(None), None);
        assert_eq!(av_strdup(Some("abc")), Some("abc".to_string()));
        assert_eq!(av_strndup(None, 3), None);
        assert_eq!(av_strndup(Some("abcdef"), 3), Some("abc".to_string()));
        assert_eq!(av_strndup(Some("abc"), 10), Some("abc".to_string()));
        assert_eq!(av_strndup(Some("ab\0cd"), 10), Some("ab".to_string()));
    }

    #[test]
    fn max_alloc_and_malloc() {
        let _g = lock();
        // The global is process-wide; restore it even if an assert fires.
        let old = av_max_alloc_get();
        av_max_alloc(4);
        assert!(av_malloc(4).is_some());
        assert!(av_malloc(5).is_none());
        assert!(av_malloc_array(3, 2).is_none());
        assert!(av_malloc_array(2, 2).is_some());
        assert!(av_calloc(usize::MAX, 2).is_none());
        av_max_alloc(old);
        assert!(av_malloc(64).is_some());
    }

    #[test]
    fn fast_realloc_growth_policy() {
        let _g = lock();
        let mut size = 0u32;
        let buf = av_fast_realloc(None, &mut size, 10);
        assert!(buf.is_some());
        // min_size + min_size/16 + 32 = 10 + 0 + 32 = 42
        assert_eq!(size, 42);
        assert_eq!(buf.unwrap().len(), 42);
        // already big enough: identical buffer returned, size untouched
        let buf = Some(vec![7u8; 42]);
        let out = av_fast_realloc(buf, &mut size, 42);
        assert_eq!(out, Some(vec![7u8; 42]));
        assert_eq!(size, 42);
        // growth from 42 with min_size 43: 43 + 43/16 + 32 = 77
        let out = av_fast_realloc(out, &mut size, 43);
        assert_eq!(out.unwrap().len(), 77);
        assert_eq!(size, 77);
    }

    #[test]
    fn fast_malloc_growth_policy() {
        let _g = lock();
        let mut size = 0u32;
        let mut buf = None;
        av_fast_malloc(&mut buf, &mut size, 10);
        assert_eq!(size, 42);
        assert_eq!(buf.as_ref().unwrap().len(), 42);
        av_fast_malloc(&mut buf, &mut size, 1);
        assert_eq!(size, 42); // unchanged
        av_fast_mallocz(&mut buf, &mut size, 100);
        assert_eq!(size, 100 + 6 + 32);
        assert!(buf.unwrap().iter().all(|&b| b == 0));
    }

    #[test]
    fn dynarray_growth() {
        let _g = lock();
        let mut tab: Option<Vec<u32>> = None;
        for i in 0..10u32 {
            assert_eq!(av_dynarray_add_nofree(&mut tab, i), 0);
        }
        assert_eq!(tab.as_deref(), Some(&[0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9][..]));
        let mut tab2: Option<Vec<u32>> = None;
        av_dynarray_add(&mut tab2, 5);
        assert_eq!(tab2.as_deref(), Some(&[5u32][..]));
    }

    #[test]
    fn dynarray2_add_bytes() {
        let _g = lock();
        let mut tab: Option<Vec<u8>> = None;
        let mut nb = 0i32;
        assert_eq!(av_dynarray2_add(&mut tab, &mut nb, 3, Some(b"abc")), Some(0));
        assert_eq!(av_dynarray2_add(&mut tab, &mut nb, 3, Some(b"def")), Some(3));
        assert_eq!(av_dynarray2_add(&mut tab, &mut nb, 3, None), Some(6));
        assert_eq!(nb, 3);
        assert_eq!(tab.unwrap(), b"abcdef\x2a\x2a\x2a");
    }

    #[test]
    fn reallocp_semantics() {
        let _g = lock();
        let mut p: Option<Vec<u8>> = None;
        assert_eq!(av_reallocp(&mut p, 0), 0);
        assert!(p.is_none());
        assert_eq!(av_reallocp(&mut p, 8), 0);
        assert_eq!(p.as_ref().unwrap().len(), 8);
        p.as_mut().unwrap()[0] = 9;
        assert_eq!(av_reallocp(&mut p, 16), 0);
        assert_eq!(p.as_ref().unwrap()[0], 9);
        assert_eq!(p.as_ref().unwrap().len(), 16);
        let old = av_max_alloc_get();
        av_max_alloc(4);
        assert_eq!(av_reallocp(&mut p, 8), averror(ENOMEM));
        assert!(p.is_none());
        av_max_alloc(old);
    }
}
