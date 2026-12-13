//! `AVBuffer`, `AVFrame`, `AVPacket` — zero-copy ownership model.
//!
//! * `AVBuffer` is an `Arc`-shared byte pool with atomic refcounting;
//!   clone = refcount bump, never a data copy.
//! * Mutation (`make_mut`) copies on write when shared (`Arc::make_mut`),
//!   exactly the contract filter stages rely on.
//! * Geometry (linesize/stride math) follows libavutil `imgutils.c` /
//!   pixfmt descriptors; the stride computation here is the canonical
//!   `av_image_get_linesize` semantics for the formats modeled.
//!
//! Pixel/sample format enum values are the upstream `AVPixelFormat` /
//! `AVSampleFormat` integers — see `pixfmt.rs` / `samplefmt.rs` (added with
//! the codec-core wave; the numeric values are fixed by upstream headers
//! and MUST NOT drift).

use crate::error::AV_NOPTS_VALUE;
use crate::rational::AVRational;
use std::sync::Arc;

/// Reference-counted byte buffer pool (`AVBufferRef` analogue).
#[derive(Debug, Clone)]
pub struct AVBuffer {
    inner: Arc<Vec<u8>>,
}

impl AVBuffer {
    /// Allocate a buffer of `size` zeroed bytes.
    #[must_use]
    pub fn new(size: usize) -> Self {
        Self {
            inner: Arc::new(vec![0u8; size]),
        }
    }

    /// Wrap existing bytes (cloned once into the pool — callers with hot
    /// paths should use [`AVBuffer::from_arc`]).
    #[must_use]
    pub fn from_bytes(data: &[u8]) -> Self {
        Self {
            inner: Arc::new(data.to_vec()),
        }
    }

    /// Wrap an existing `Arc<Vec<u8>>` with no copy.
    #[must_use]
    pub fn from_arc(inner: Arc<Vec<u8>>) -> Self {
        Self { inner }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.inner
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        Arc::make_mut(&mut self.inner).as_mut_slice()
    }

    /// Refcount (1 = sole owner). Mirrors `av_buffer_get_ref_count`.
    #[inline]
    pub fn ref_count(&self) -> usize {
        Arc::strong_count(&self.inner)
    }

    /// `av_buffer_is_writable` analogue: sole owner?
    #[inline]
    pub fn is_writable(&self) -> bool {
        Arc::get_mut(&mut self.inner.clone()).is_some() || self.ref_count() == 1
    }

    /// Copy-on-write mutable access (`av_buffer_make_writable` analogue).
    #[inline]
    pub fn make_mut(&mut self) -> &mut [u8] {
        Arc::make_mut(&mut self.inner).as_mut_slice()
    }

    #[inline]
    pub fn data_ptr(&self) -> *const u8 {
        self.inner.as_ptr()
    }
}

impl Default for AVBuffer {
    fn default() -> Self {
        Self::new(0)
    }
}

impl AsRef<[u8]> for AVBuffer {
    fn as_ref(&self) -> &[u8] {
        &self.inner
    }
}

/// Packet flags (`AV_PKT_FLAG_*` in libavcodec/packet.h).
pub mod pkt_flag {
    pub const KEY: i32 = 0x0001;
    pub const CORRUPT: i32 = 0x0002;
    pub const DISCARD: i32 = 0x0004;
    pub const TRUSTED: i32 = 0x0008;
    pub const DISPOSABLE: i32 = 0x0010;
}

/// `AVPacket` — compressed data unit with timestamps.
#[derive(Debug, Clone, Default)]
pub struct AVPacket {
    /// Payload pool (None = empty packet).
    pub buf: Option<AVBuffer>,
    /// Offset of payload within `buf` (prefix bytes before packet data).
    pub offset: usize,
    /// Presentation timestamp (stream time_base), or AV_NOPTS_VALUE.
    pub pts: i64,
    /// Decode timestamp (stream time_base), or AV_NOPTS_VALUE.
    pub dts: i64,
    /// Packet duration in stream time_base ticks (0 = unknown).
    pub duration: i64,
    /// Stream index within the container.
    pub stream_index: i32,
    /// `pkt_flag::*` bitmask.
    pub flags: i32,
    /// Position in the original file (-1 = unknown).
    pub pos: i64,
    /// Time base of pts/dts/duration.
    pub time_base: AVRational,
    /// Side data placeholder: raw (type, bytes) pairs (AVPacketSideData).
    pub side_data: Vec<(i32, Vec<u8>)>,
}

impl AVPacket {
    #[must_use]
    pub fn new(data: &[u8]) -> Self {
        Self {
            buf: Some(AVBuffer::from_bytes(data)),
            offset: 0,
            pts: AV_NOPTS_VALUE,
            dts: AV_NOPTS_VALUE,
            duration: 0,
            stream_index: 0,
            flags: 0,
            pos: -1,
            time_base: AVRational::new(0, 1),
            side_data: Vec::new(),
        }
    }

    #[inline]
    pub fn data(&self) -> &[u8] {
        match &self.buf {
            Some(b) => &b.as_slice()[self.offset..],
            // offset is always 0 when buf is None by construction
            None => &[],
        }
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.data().len()
    }

    #[inline]
    pub fn is_key(&self) -> bool {
        self.flags & pkt_flag::KEY != 0
    }

    /// `av_packet_make_writable` analogue: detach into sole ownership.
    pub fn make_writable(&mut self) -> &mut [u8] {
        let buf = self.buf.get_or_insert_with(|| AVBuffer::new(0));
        let off = self.offset;
        let slice = buf.make_mut();
        &mut slice[off..]
    }

    /// `av_new_packet`-style allocation with capacity (payload bytes).
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Some(AVBuffer::new(cap)),
            offset: 0,
            pts: AV_NOPTS_VALUE,
            dts: AV_NOPTS_VALUE,
            duration: 0,
            stream_index: 0,
            flags: 0,
            pos: -1,
            time_base: AVRational::new(0, 1),
            side_data: Vec::new(),
        }
    }
}

/// `AVFrame` — decoded audio/video frame.
#[derive(Debug, Clone, Default)]
pub struct AVFrame {
    /// Plane buffer pools (up to 8, like upstream `buf[8]`).
    pub buf: [Option<AVBuffer>; 8],
    /// Plane data offsets into `buf[i]` (data pointers relative to pool).
    pub data_offset: [usize; 8],
    /// Strides per plane (`linesize[8]`, negative = bottom-up/flipped).
    pub linesize: [i32; 8],
    /// Video dimensions (0 for audio).
    pub width: i32,
    pub height: i32,
    /// Audio samples per channel (0 for video).
    pub nb_samples: i32,
    /// `AVPixelFormat` (video) or `AVSampleFormat` (audio) integer.
    pub format: i32,
    /// Presentation timestamp (frame time_base), or AV_NOPTS_VALUE.
    pub pts: i64,
    /// Packet duration in time_base ticks.
    pub pkt_duration: i64,
    /// Frame time base.
    pub time_base: AVRational,
    /// Interlacing flags (`AV_FRAME_FLAG_INTERLACED` etc.).
    pub flags: i32,
    /// Channel layout mask (audio; legacy bitmask view).
    pub channel_layout: u64,
    /// Sample rate (audio).
    pub sample_rate: i32,
    /// Number of audio channels (audio).
    pub channels: i32,
}

impl AVFrame {
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Default::default(),
            data_offset: [0; 8],
            linesize: [0; 8],
            width: 0,
            height: 0,
            nb_samples: 0,
            format: -1,
            pts: AV_NOPTS_VALUE,
            pkt_duration: 0,
            time_base: AVRational::new(0, 1),
            flags: 0,
            channel_layout: 0,
            sample_rate: 0,
            channels: 0,
        }
    }

    /// Plane slice view (empty slice if the plane is absent).
    #[inline]
    pub fn plane(&self, i: usize) -> &[u8] {
        match &self.buf[i] {
            Some(b) => &b.as_slice()[self.data_offset[i]..],
            None => &[],
        }
    }

    /// Mutable plane view — copy-on-write if the pool is shared.
    pub fn plane_mut(&mut self, i: usize) -> &mut [u8] {
        let off = self.data_offset[i];
        let buf = self.buf[i]
            .as_mut()
            .expect("plane_mut on absent plane");
        let s = buf.make_mut();
        &mut s[off..]
    }

    /// `av_frame_is_writable` — all present planes solely owned.
    pub fn is_writable(&self) -> bool {
        self.buf
            .iter()
            .flatten()
            .all(|b| b.ref_count() == 1)
    }

    /// `av_frame_make_writable` analogue: detach shared planes (CoW).
    pub fn make_writable(&mut self) {
        for slot in self.buf.iter_mut().flatten() {
            let _ = slot.make_mut();
        }
    }

    /// `av_frame_clone` analogue: cheap refcount clone (shares pools).
    #[must_use]
    pub fn clone_ref(&self) -> Self {
        self.clone()
    }
}

/// Compute one plane's stride the way `av_image_get_linesize` does for
/// packed/single-plane formats: `align_up(width_bytes_per_row)`.
///
/// `align` is a power of two (upstream passes 1/16/32/...). Returns None on
/// overflow or invalid geometry, where C returns a negative AVERROR.
pub fn plane_stride(width_bytes: i64, align: i64) -> Option<i32> {
    if width_bytes < 0 || align <= 0 || align & (align - 1) != 0 {
        return None;
    }
    let s = width_bytes
        .checked_add(align - 1)?
        .checked_div(align)?
        .checked_mul(align)?;
    i32::try_from(s).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_refcount_and_cow() {
        let mut a = AVBuffer::from_bytes(b"hello");
        let b = a.clone();
        assert_eq!(a.ref_count(), 2);
        // mutation detaches (copy-on-write): b keeps the old contents
        a.make_mut()[0] = b'X';
        assert_eq!(a.as_slice(), b"Xello");
        assert_eq!(b.as_slice(), b"hello");
    }

    #[test]
    fn packet_basics() {
        let mut p = AVPacket::new(b"\x00\x01\x02\x03");
        assert_eq!(p.size(), 4);
        assert_eq!(p.data(), b"\x00\x01\x02\x03");
        p.flags = pkt_flag::KEY;
        assert!(p.is_key());
        assert_eq!(p.pts, AV_NOPTS_VALUE);
        let shared = p.clone(); // refcount clone, no copy
        assert_eq!(p.buf.as_ref().unwrap().ref_count(), 2);
        let m = p.make_writable();
        m[0] = 0xFF;
        assert_eq!(p.data()[0], 0xFF);
        assert_eq!(shared.data()[0], 0x00);
    }

    #[test]
    fn frame_plane_cow() {
        let mut f = AVFrame::new();
        f.width = 4;
        f.height = 2;
        f.format = 0; // AV_PIX_FMT_YUV420P
        f.buf[0] = Some(AVBuffer::from_bytes(&[1u8; 8]));
        f.linesize[0] = 4;
        let g = f.clone_ref();
        assert!(!f.is_writable());
        f.plane_mut(0)[0] = 9;
        assert_eq!(f.plane(0)[0], 9);
        assert_eq!(g.plane(0)[0], 1);
        assert!(f.is_writable());
    }

    #[test]
    fn stride_math() {
        assert_eq!(plane_stride(63, 32), Some(64));
        assert_eq!(plane_stride(64, 32), Some(64));
        assert_eq!(plane_stride(65, 1), Some(65));
        assert_eq!(plane_stride(-1, 32), None);
        assert_eq!(plane_stride(10, 3), None); // non-power-of-two align
    }
}
