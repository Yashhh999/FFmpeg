//! Container FIFO — literal port of `libavutil/container_fifo.c` (release/9.1,
//! upstream @ 6f15ff6).
//!
//! C uses an `AVFifo` of `void *` slots plus an `AVRefStructPool` of reusable
//! containers, with callbacks that take an `opaque` pointer. In Rust the FIFO
//! is a `VecDeque<Box<T>>`, the pool a `Vec<Box<T>>`, and the callbacks are
//! closures that capture whatever `opaque` pointed at. `container_free` maps to
//! `Drop` of `T` (the pool is dropped at the end, exactly like
//! `av_refstruct_pool_uninit`), while `container_reset` is still invoked when an
//! entry returns to the pool, matching the C reference count release path.

use std::collections::VecDeque;

use crate::error::averror;
use crate::frame::{av_frame_alloc, av_frame_move_ref, av_frame_ref, av_frame_unref, AVFrame};

/// Make a new reference to data in `src` rather than consuming it (the
/// transfer callback must honour it).
pub const AV_CONTAINER_FIFO_FLAG_REF: u32 = 1 << 0;

/// First bit of the caller-owned flag range passed through untouched.
pub const AV_CONTAINER_FIFO_FLAG_USER: u32 = 1 << 16;

type ContainerAlloc<T> = Box<dyn FnMut() -> Option<T>>;
type ContainerReset<T> = Box<dyn FnMut(&mut T)>;
type FifoTransfer<T> = Box<dyn FnMut(&mut T, &mut T, u32) -> i32>;

/// FIFO of reusable "container" objects (e.g. frames or packets).
pub struct AVContainerFifo<T> {
    fifo: VecDeque<Box<T>>,
    pool: Vec<Box<T>>,
    container_alloc: ContainerAlloc<T>,
    container_reset: ContainerReset<T>,
    fifo_transfer: FifoTransfer<T>,
}

impl<T: 'static> AVContainerFifo<T> {
    /// `av_container_fifo_alloc()` with the `opaque` pointer replaced by
    /// closure captures. `flags` is currently unused (as in C).
    pub fn alloc<A, R, Tr>(
        container_alloc: A,
        container_reset: R,
        fifo_transfer: Tr,
        _flags: u32,
    ) -> Self
    where
        A: FnMut() -> Option<T> + 'static,
        R: FnMut(&mut T) + 'static,
        Tr: FnMut(&mut T, &mut T, u32) -> i32 + 'static,
    {
        Self {
            fifo: VecDeque::new(),
            pool: Vec::new(),
            container_alloc: Box::new(container_alloc),
            container_reset: Box::new(container_reset),
            fifo_transfer: Box::new(fifo_transfer),
        }
    }

    /// `av_container_fifo_write()`: transfer `obj` into the FIFO (or make a
    /// reference when `flags` has [`AV_CONTAINER_FIFO_FLAG_REF`]).
    pub fn write(&mut self, obj: &mut T, flags: u32) -> i32 {
        let mut entry = match self.pool.pop() {
            Some(e) => e,
            None => match (self.container_alloc)() {
                Some(t) => Box::new(t),
                None => return averror(12), // AVERROR(ENOMEM)
            },
        };

        let ret = (self.fifo_transfer)(&mut entry, obj, flags);
        if ret < 0 {
            (self.container_reset)(&mut entry);
            self.pool.push(entry);
            return ret;
        }

        self.fifo.push_back(entry);
        0
    }

    /// `av_container_fifo_read()`: transfer the next object into `obj`.
    /// Returns `AVERROR(EINVAL)` when the FIFO is empty (that is what the
    /// underlying `av_fifo_read` returns).
    pub fn read(&mut self, obj: &mut T, flags: u32) -> i32 {
        let mut entry = match self.fifo.pop_front() {
            Some(e) => e,
            None => return averror(22), // AVERROR(EINVAL)
        };

        let ret = (self.fifo_transfer)(obj, &mut entry, flags);
        (self.container_reset)(&mut entry);
        self.pool.push(entry);

        ret
    }

    /// `av_container_fifo_peek()`: inspect without transferring.
    /// `Ok(&T)` on success, `Err(AVERROR(EINVAL))` for an invalid offset.
    pub fn peek(&self, offset: usize) -> Result<&T, i32> {
        self.fifo.get(offset).map(|b| &**b).ok_or(averror(22))
    }

    /// `av_container_fifo_drain()`: discard `nb_elems` entries.
    /// Panics (C `av_assert0`) when `nb_elems > can_read`.
    pub fn drain(&mut self, nb_elems: usize) {
        assert!(
            nb_elems <= self.can_read(),
            "av_container_fifo_drain: nb_elems <= av_fifo_can_read"
        );
        for _ in 0..nb_elems {
            let mut e = self.fifo.pop_front().unwrap();
            (self.container_reset)(&mut e);
            self.pool.push(e);
        }
    }

    /// `av_container_fifo_can_read()`.
    #[must_use]
    pub fn can_read(&self) -> usize {
        self.fifo.len()
    }
}

impl<T> Drop for AVContainerFifo<T> {
    fn drop(&mut self) {
        // av_container_fifo_free(): unref every queued entry (reset), then
        // the pool is uninitialized (containers dropped).
        while let Some(mut e) = self.fifo.pop_front() {
            (self.container_reset)(&mut e);
        }
    }
}

/// `av_container_fifo_free()`: C frees in place (`AVContainerFifo **`).
pub fn av_container_fifo_free<T>(cf: &mut Option<AVContainerFifo<T>>) {
    *cf = None;
}

/// `av_container_fifo_alloc_avframe()`. The C `flags` argument is unused
/// (upstream passes 0 to `av_container_fifo_alloc()`).
#[must_use]
pub fn av_container_fifo_alloc_avframe(_flags: u32) -> AVContainerFifo<AVFrame> {
    AVContainerFifo::alloc(
        || Some(av_frame_alloc()),
        av_frame_unref,
        |dst, src, flags| {
            if flags & AV_CONTAINER_FIFO_FLAG_REF != 0 {
                av_frame_ref(dst, src)
            } else {
                av_frame_move_ref(dst, src);
                0
            }
        },
        0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, Default)]
    struct Item {
        value: i32,
    }

    #[test]
    fn write_read_peek_drain() {
        let mut cf = AVContainerFifo::alloc(
            || Some(Item::default()),
            |it| it.value = -1,
            |dst, src, flags| {
                if flags & AV_CONTAINER_FIFO_FLAG_REF != 0 {
                    dst.value = src.value;
                } else {
                    dst.value = src.value;
                    src.value = 0;
                }
                0
            },
            0,
        );
        let mut a = Item { value: 1 };
        assert_eq!(cf.write(&mut a, 0), 0);
        assert_eq!(a.value, 0); // move semantics reset the source via transfer
        assert_eq!(cf.can_read(), 1);
        assert_eq!(cf.peek(0).unwrap().value, 1);
        assert_eq!(cf.peek(1).unwrap_err(), -22);
        let mut out = Item::default();
        assert_eq!(cf.read(&mut out, 0), 0);
        assert_eq!(out.value, 1);
        assert_eq!(cf.can_read(), 0);
        assert_eq!(cf.read(&mut out, 0), -22);

        let mut b = Item { value: 7 };
        cf.write(&mut b, AV_CONTAINER_FIFO_FLAG_REF);
        assert_eq!(b.value, 7); // ref keeps the source
        cf.drain(1);
        assert_eq!(cf.can_read(), 0);
    }

    #[test]
    fn avframe_specialization() {
        use crate::pixfmt::AV_PIX_FMT_GRAY8;

        let mut cf = av_container_fifo_alloc_avframe(0);
        let mut src = av_frame_alloc();
        src.format = AV_PIX_FMT_GRAY8;
        src.width = 320;
        src.height = 240;
        src.pts = 7;
        assert_eq!(crate::frame::av_frame_get_buffer(&mut src, 0), 0);
        assert_eq!(cf.write(&mut src, 0), 0);
        assert_eq!(src.width, 0); // move_ref reset
        assert_eq!(cf.peek(0).unwrap().width, 320);

        let mut dst = av_frame_alloc();
        assert_eq!(cf.read(&mut dst, 0), 0);
        assert_eq!((dst.width, dst.height, dst.pts), (320, 240, 7));

        src.format = AV_PIX_FMT_GRAY8;
        src.width = 100;
        src.height = 50;
        src.pts = 9;
        assert_eq!(crate::frame::av_frame_get_buffer(&mut src, 0), 0);
        assert_eq!(cf.write(&mut src, AV_CONTAINER_FIFO_FLAG_REF), 0);
        assert_eq!(src.width, 100);
        let mut dst2 = av_frame_alloc();
        assert_eq!(cf.read(&mut dst2, AV_CONTAINER_FIFO_FLAG_REF), 0);
        assert_eq!((dst2.width, dst2.height, dst2.pts), (100, 50, 9));
    }
}
