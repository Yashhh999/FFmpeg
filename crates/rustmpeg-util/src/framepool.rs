//! `libavutil/framepool.c` + `framepool.h` (release/9.1) port: reusable
//! `AVFrame` buffer pools for video and audio.
//!
//! API mapping vs the C header:
//! * C's `AVBufferPool *pools[4]` becomes [`FFFrameBufferPool`], a free list
//!   of this crate's [`AVBuffer`] (the `Arc`-shared frame buffer). A pooled
//!   buffer is recycled when its only remaining reference is the pool's own,
//!   which reproduces the observable reuse (`ff_frame_pool_get` returns the
//!   same data pointer after the previous frame is unref'd) and keeps
//!   `ff_frame_pool_uninit` semantics (outstanding frames stay valid).
//! * The C union `{ pix_fmt; sample_fmt; }` is the single `format` field,
//!   distinguished by `type` exactly like upstream.
//! * `av_image_check_size2()` lives in `imgutils.c`, which is tracked by
//!   another registry entry; the private helper here is its literal port for
//!   the `max_pixels = INT64_MAX` call used by framepool (plus the
//!   `max_pixels` branch for completeness), including the upstream log
//!   messages.
//! * `avpriv_set_systematic_pal2()` (also `imgutils.c`) is ported locally for
//!   the palette formats framepool can reach.
//!
//! Documented limits:
//! * `AVBuffer` has no release callback, so the pool keeps one reference per
//!   allocated buffer. A frame obtained from the pool therefore reports
//!   `ref_count() == 2` (`AVFrame::is_writable` is false) where C reports 1;
//!   `av_frame_make_writable` still works, it just copies once.
//! * Like the C model, buffer base addresses are assumed 64-byte aligned
//!   ([`AVBUFFER_BASE_ALIGN`]) when computing `FFALIGN(data, align)` offsets.
//! * Out-of-memory for the pool allocations is a Rust allocation failure
//!   (the C code returns `AVERROR(ENOMEM)`).

use std::sync::Mutex;

use crate::error::averror;
use crate::frame::{av_frame_alloc, AVBuffer, AVFrame, AV_NUM_DATA_POINTERS};
use crate::imgutils::{av_image_fill_linesizes, av_image_fill_plane_sizes, av_image_get_linesize};
use crate::log::{av_log, AV_LOG_ERROR};
use crate::pixdesc_data::av_pix_fmt_desc_get;
use crate::pixfmt::{AV_PIX_FMT_FLAG_PALETTE, AV_PIX_FMT_GRAY8, AV_PIX_FMT_PAL8};

// AVPixelFormat values (pixfmt.h) not exported by `crate::pixfmt` yet.
const AV_PIX_FMT_BGR8: i32 = 17;
const AV_PIX_FMT_BGR4_BYTE: i32 = 19;
const AV_PIX_FMT_RGB8: i32 = 20;
const AV_PIX_FMT_RGB4_BYTE: i32 = 22;
use crate::samplefmt::{av_sample_fmt_is_planar, av_samples_get_buffer_size};

/// `AVMEDIA_TYPE_VIDEO`.
pub const AVMEDIA_TYPE_VIDEO: i32 = 0;
/// `AVMEDIA_TYPE_AUDIO`.
pub const AVMEDIA_TYPE_AUDIO: i32 = 1;

/// Alignment guaranteed by the modeled allocator (`av_malloc` on x86-64),
/// from the frame module.
const AVBUFFER_BASE_ALIGN: usize = crate::frame::AVBUFFER_BASE_ALIGN;

const EINVAL: i32 = 22;

/// `FFALIGN(x, a)` on C `int` (wrapping, like the C macro's arithmetic when
/// it overflows; `a == 0` yields 0 exactly like upstream).
#[inline]
fn ffalign(x: i32, a: i32) -> i32 {
    x.wrapping_add(a).wrapping_sub(1) & !a.wrapping_sub(1)
}

/// Offset of `off` once aligned to `align`, relative to a buffer whose base
/// is [`AVBUFFER_BASE_ALIGN`]-aligned: `FFALIGN(base + off, align) - base`.
#[inline]
fn align_offset(off: usize, align: i32) -> usize {
    if align <= 0 {
        return off;
    }
    let align = align as usize;
    let base = AVBUFFER_BASE_ALIGN;
    let abs = off.saturating_add(base);
    let aligned = abs.div_ceil(align).saturating_mul(align);
    aligned.saturating_sub(base)
}

/// `av_image_check_size2()` (`imgutils.c`): validate dimensions against the
/// pixel-format line size and an optional pixel budget.
fn av_image_check_size2(w: u32, h: u32, max_pixels: i64, pix_fmt: i32) -> i32 {
    let mut stride: i64 = match av_image_get_linesize(pix_fmt, w as i32, 0) {
        Ok(s) => i64::from(s),
        Err(_) => 0,
    };
    if stride <= 0 {
        stride = 8 * i64::from(w);
    }
    stride += 128 * 8;

    if w == 0
        || h == 0
        || w > i32::MAX as u32
        || h > i32::MAX as u32
        || stride >= i64::from(i32::MAX)
        || stride * (i64::from(h) + 128) >= i64::from(i32::MAX)
    {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Picture size {w}x{h} is invalid\n"),
        );
        return averror(EINVAL);
    }

    if max_pixels < i64::MAX && i64::from(w) * i64::from(h) > max_pixels {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Picture size {w}x{h} exceeds specified max pixel count {max_pixels}, \
                 see the documentation if you wish to increase it\n"
            ),
        );
        return averror(EINVAL);
    }

    0
}

/// `avpriv_set_systematic_pal2()` (`imgutils.c`) for the formats framepool
/// reaches: fills 256 native-endian RGBA words.
fn avpriv_set_systematic_pal2(pal: &mut [u8], pix_fmt: i32) -> i32 {
    assert!(pal.len() >= 256 * 4);
    for i in 0..256usize {
        let (r, g, b);
        if pix_fmt == AV_PIX_FMT_RGB8 {
            r = (i >> 5) * 36;
            g = ((i >> 2) & 7) * 36;
            b = (i & 3) * 85;
        } else if pix_fmt == AV_PIX_FMT_BGR8 {
            b = (i >> 6) * 85;
            g = ((i >> 3) & 7) * 36;
            r = (i & 7) * 36;
        } else if pix_fmt == AV_PIX_FMT_RGB4_BYTE {
            r = (i >> 3) * 255;
            g = ((i >> 1) & 3) * 85;
            b = (i & 1) * 255;
        } else if pix_fmt == AV_PIX_FMT_BGR4_BYTE {
            b = (i >> 3) * 255;
            g = ((i >> 1) & 3) * 85;
            r = (i & 1) * 255;
        } else if pix_fmt == AV_PIX_FMT_GRAY8 {
            r = i;
            g = i;
            b = i;
        } else {
            return averror(EINVAL);
        }
        let word: u32 = (b as u32) + ((g as u32) << 8) + ((r as u32) << 16) + (0xFFu32 << 24);
        pal[i * 4..i * 4 + 4].copy_from_slice(&word.to_ne_bytes());
    }
    0
}

/// One C `AVBufferPool`: reusable zeroed frame buffers of a fixed size.
///
/// The pool keeps one reference per buffer; a buffer is free when its
/// refcount is 1. `get` hands out a clone, so the frame and the pool share the
/// allocation until the frame is dropped.
#[derive(Debug)]
pub struct FFFrameBufferPool {
    size: usize,
    entries: Mutex<Vec<AVBuffer>>,
}

impl FFFrameBufferPool {
    fn new(size: usize) -> Self {
        Self {
            size,
            entries: Mutex::new(Vec::new()),
        }
    }

    /// `av_buffer_pool_get()`: reuse a free buffer or allocate a zeroed one.
    fn get(&self) -> AVBuffer {
        let mut entries = self.entries.lock().expect("frame buffer pool mutex");
        if let Some(entry) = entries.iter().find(|e| e.ref_count() == 1) {
            return entry.clone();
        }
        let buf = AVBuffer::new(self.size);
        entries.push(buf.clone());
        buf
    }
}

/// `FFFramePool` (`framepool.h`).
///
/// `align` is expected to be positive, like the `av_frame_get_buffer` callers
/// that reach the C pool.
#[derive(Debug)]
pub struct FFFramePool {
    /// `enum AVMediaType type`.
    pub type_: i32,
    /// C union `pix_fmt` / `sample_fmt`.
    pub format: i32,
    /// Video width.
    pub width: i32,
    /// Video height.
    pub height: i32,
    /// Audio planes (channels when planar, else 1).
    pub planes: i32,
    /// Audio channels.
    pub channels: i32,
    /// Audio samples per channel.
    pub nb_samples: i32,
    /// Buffer alignment.
    pub align: i32,
    /// Plane line sizes (`linesize[4]`).
    pub linesize: [i32; 4],
    /// Per-plane buffer pools (`AVBufferPool *pools[4]`; audio uses `[0]`).
    pub pools: [Option<FFFrameBufferPool>; 4],
}

impl Default for FFFramePool {
    /// The state after `ff_frame_pool_uninit()`'s `memset(pool, 0, ...)`:
    /// `type` is 0 (which is `AVMEDIA_TYPE_VIDEO`) and every field is zero.
    fn default() -> Self {
        Self {
            type_: AVMEDIA_TYPE_VIDEO,
            format: 0,
            width: 0,
            height: 0,
            planes: 0,
            channels: 0,
            nb_samples: 0,
            align: 0,
            linesize: [0; 4],
            pools: Default::default(),
        }
    }
}

/// `frame_pool_video_init()`.
fn frame_pool_video_init(
    pool: &mut FFFramePool,
    width: i32,
    height: i32,
    format: i32,
    align: i32,
) -> i32 {
    *pool = FFFramePool {
        type_: AVMEDIA_TYPE_VIDEO,
        width,
        height,
        format,
        align,
        ..FFFramePool::default()
    };

    let ret = av_image_check_size2(width as u32, height as u32, i64::MAX, format);
    if ret < 0 {
        ff_frame_pool_uninit(pool);
        return ret;
    }

    let mut linesizes = match av_image_fill_linesizes(format, ffalign(width, align)) {
        Ok(l) => l,
        Err(e) => {
            ff_frame_pool_uninit(pool);
            return e.0;
        }
    };
    for ls in linesizes.iter_mut() {
        if *ls != 0 {
            *ls = ffalign(*ls, align);
        }
    }
    pool.linesize = linesizes;

    let padded_height = ffalign(height, align);
    let sizes = match av_image_fill_plane_sizes(format, padded_height, &linesizes) {
        Ok(s) => s,
        Err(e) => {
            ff_frame_pool_uninit(pool);
            return e.0;
        }
    };

    for i in 0..4 {
        if sizes[i] == 0 {
            break;
        }
        let size = sizes[i] as u64;
        if size > usize::MAX as u64 - align as u64 {
            ff_frame_pool_uninit(pool);
            return averror(EINVAL);
        }
        pool.pools[i] = Some(FFFrameBufferPool::new(size as usize + align as usize));
    }

    0
}

/// `frame_pool_audio_init()`.
fn frame_pool_audio_init(
    pool: &mut FFFramePool,
    channels: i32,
    nb_samples: i32,
    format: i32,
    align: i32,
) -> i32 {
    let planar = av_sample_fmt_is_planar(format);

    *pool = FFFramePool {
        type_: AVMEDIA_TYPE_AUDIO,
        planes: if planar { channels } else { 1 },
        channels,
        nb_samples,
        format,
        align,
        ..FFFramePool::default()
    };

    let mut linesize = pool.linesize[0];
    if let Err(e) = av_samples_get_buffer_size(&mut linesize, channels, nb_samples, format, 0) {
        ff_frame_pool_uninit(pool);
        return e.0;
    }
    pool.linesize[0] = linesize;

    let limit = usize::MAX.wrapping_sub(align as usize);
    if (pool.linesize[0] as usize) > limit {
        ff_frame_pool_uninit(pool);
        return averror(EINVAL);
    }

    let size = pool.linesize[0].wrapping_add(align) as usize;
    pool.pools[0] = Some(FFFrameBufferPool::new(size));

    0
}

/// `ff_frame_pool_get()`: allocate a frame whose planes come from the pool.
pub fn ff_frame_pool_get(pool: &FFFramePool) -> Option<AVFrame> {
    let mut frame = av_frame_alloc();

    match pool.type_ {
        AVMEDIA_TYPE_VIDEO => {
            let desc = av_pix_fmt_desc_get(pool.format)?;

            frame.width = pool.width;
            frame.height = pool.height;
            frame.format = pool.format;

            for i in 0..4 {
                frame.linesize[i] = pool.linesize[i];
                let Some(p) = &pool.pools[i] else {
                    break;
                };
                let buf = p.get();
                frame.data_offset[i] = align_offset(0, pool.align);
                frame.buf[i] = Some(buf);
            }

            if desc.flags & AV_PIX_FMT_FLAG_PALETTE != 0 {
                let mut format = pool.format;
                if format == AV_PIX_FMT_PAL8 {
                    format = AV_PIX_FMT_BGR8;
                }
                assert!(
                    frame.buf[1].is_some(),
                    "frame data[1] must exist for a palette format"
                );
                let off = frame.data_offset[1];
                let data = frame.buf[1].as_mut().expect("palette buffer").make_mut();
                if avpriv_set_systematic_pal2(&mut data[off..], format) < 0 {
                    return None;
                }
            }
        }
        AVMEDIA_TYPE_AUDIO => {
            frame.nb_samples = pool.nb_samples;
            frame.ch_layout.nb_channels = pool.channels;
            frame.format = pool.format;
            frame.linesize[0] = pool.linesize[0];

            let planes = pool.planes;
            let nb_extended = planes - AV_NUM_DATA_POINTERS as i32;
            let pool0 = pool.pools[0].as_ref().expect("audio frame pool");

            for i in 0..planes.min(AV_NUM_DATA_POINTERS as i32) as usize {
                let buf = pool0.get();
                frame.data_offset[i] = align_offset(0, pool.align);
                frame.buf[i] = Some(buf);
            }
            if nb_extended > 0 {
                // C: frame->extended_data = av_calloc(planes, ...) and
                // frame->extended_buf = av_calloc(nb_extended_buf, ...).
                for _ in 0..nb_extended {
                    frame.extended_buf.push(pool0.get());
                    frame.extended_data_offset.push(align_offset(0, pool.align));
                }
            } else {
                // C: av_assert0(frame->nb_extended_buf == 0);
                assert!(frame.extended_buf.is_empty());
            }
        }
        _ => panic!("only audio and video frame pools exist"),
    }

    Some(frame)
}

/// `ff_frame_pool_uninit()`: drop every pool and zero the struct.
pub fn ff_frame_pool_uninit(pool: &mut FFFramePool) {
    for p in pool.pools.iter_mut() {
        *p = None;
    }
    *pool = FFFramePool::default();
}

/// `ff_frame_pool_video_reinit()`: keep the pool when the aligned geometry,
/// format and alignment match (only the raw width/height are updated),
/// otherwise recreate it.
pub fn ff_frame_pool_video_reinit(
    pool: &mut FFFramePool,
    width: i32,
    height: i32,
    format: i32,
    align: i32,
) -> i32 {
    if pool.type_ == AVMEDIA_TYPE_VIDEO
        && pool.format == format
        && ffalign(pool.width, pool.align) == ffalign(width, align)
        && ffalign(pool.height, pool.align) == ffalign(height, align)
        && pool.align == align
    {
        pool.width = width;
        pool.height = height;
        return 0;
    }

    ff_frame_pool_uninit(pool);
    frame_pool_video_init(pool, width, height, format, align)
}

/// `ff_frame_pool_audio_reinit()`: keep the pool when every configuration
/// field matches, otherwise recreate it.
pub fn ff_frame_pool_audio_reinit(
    pool: &mut FFFramePool,
    channels: i32,
    nb_samples: i32,
    format: i32,
    align: i32,
) -> i32 {
    if pool.type_ == AVMEDIA_TYPE_AUDIO
        && pool.format == format
        && pool.channels == channels
        && pool.nb_samples == nb_samples
        && pool.align == align
    {
        return 0;
    }

    ff_frame_pool_uninit(pool);
    frame_pool_audio_init(pool, channels, nb_samples, format, align)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixfmt::AV_PIX_FMT_YUV420P;
    use crate::samplefmt::AV_SAMPLE_FMT_FLTP;

    #[test]
    fn video_pool_basic() {
        let mut pool = FFFramePool::default();
        assert_eq!(
            ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 16),
            0
        );
        assert_eq!(pool.type_, AVMEDIA_TYPE_VIDEO);
        assert_eq!(pool.linesize, [64, 32, 32, 0]);
        let f = ff_frame_pool_get(&pool).expect("frame");
        assert_eq!((f.width, f.height, f.format), (64, 48, AV_PIX_FMT_YUV420P));
        assert_eq!(f.buf[0].as_ref().unwrap().len(), 64 * 48 + 16);
        assert_eq!(f.buf[1].as_ref().unwrap().len(), 32 * 24 + 16);
        ff_frame_pool_uninit(&mut pool);
        assert_eq!(pool.pools[0].is_none(), true);
    }

    #[test]
    fn audio_pool_extended_planes() {
        let mut pool = FFFramePool::default();
        assert_eq!(
            ff_frame_pool_audio_reinit(&mut pool, 10, 64, AV_SAMPLE_FMT_FLTP, 16),
            0
        );
        let f = ff_frame_pool_get(&pool).expect("frame");
        assert_eq!(f.ch_layout.nb_channels, 10);
        assert_eq!(f.linesize[0], 256);
        assert_eq!(f.extended_buf.len(), 2);
        ff_frame_pool_uninit(&mut pool);
    }
}
