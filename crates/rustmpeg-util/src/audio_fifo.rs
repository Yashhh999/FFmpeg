//! Audio FIFO buffer — literal port of `libavutil/audio_fifo.c` (release/9.1,
//! upstream @ 6f15ff6).
//!
//! The C implementation is a thin layer over one `AVFifo` byte ring buffer per
//! plane (`av_fifo_alloc2(buf_size, 1, 0)`, no auto-grow). This crate has not
//! ported `fifo.c` yet, so the ring buffer lives here as the private
//! [`ByteFifo`] with the exact subset of `AVFifo` semantics audio_fifo uses:
//! capacity is `can_read + can_write`, `grow2` adds capacity, writes fail when
//! full, reads/peeks fail when short.
//!
//! Struct fields are exposed through getters because the upstream test
//! includes `audio_fifo.c` directly and reads `af->nb_samples`,
//! `af->nb_buffers`, `af->sample_size`, ...

use crate::error::{averror, AVERROR_BUG};
use crate::samplefmt::{av_sample_fmt_is_planar, av_samples_get_buffer_size};

/// A byte ring buffer with the AVFifo semantics used by audio_fifo.c.
#[derive(Clone, Debug)]
struct ByteFifo {
    buf: Vec<u8>,
    rpos: usize,
    len: usize,
}

impl ByteFifo {
    fn alloc(capacity: usize) -> Self {
        Self {
            buf: vec![0; capacity],
            rpos: 0,
            len: 0,
        }
    }

    fn capacity(&self) -> usize {
        self.buf.len()
    }

    fn can_write(&self) -> usize {
        self.buf.len() - self.len
    }

    fn write(&mut self, data: &[u8]) -> Result<(), i32> {
        if data.len() > self.can_write() {
            return Err(averror(28)); // AVERROR(ENOSPC)
        }
        let cap = self.buf.len();
        let mut w = (self.rpos + self.len) % cap;
        for &b in data {
            self.buf[w] = b;
            w += 1;
            if w == cap {
                w = 0;
            }
        }
        self.len += data.len();
        Ok(())
    }

    fn peek_at(&self, dst: &mut [u8], offset: usize) -> Result<(), i32> {
        if offset > self.len || dst.len() > self.len - offset {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        let cap = self.buf.len();
        let mut r = (self.rpos + offset) % cap;
        for d in dst.iter_mut() {
            *d = self.buf[r];
            r += 1;
            if r == cap {
                r = 0;
            }
        }
        Ok(())
    }

    fn read(&mut self, dst: &mut [u8]) -> Result<(), i32> {
        self.peek_at(dst, 0)?;
        self.drain(dst.len());
        Ok(())
    }

    fn drain(&mut self, n: usize) {
        assert!(n <= self.len, "av_fifo_drain2: can_read >= size");
        if self.buf.is_empty() {
            self.len -= n;
            return;
        }
        self.rpos = (self.rpos + n) % self.buf.len();
        self.len -= n;
    }

    /// `av_fifo_grow2()`: add `inc` bytes of capacity, preserving contents.
    fn grow(&mut self, inc: usize) {
        let new_cap = self.buf.len() + inc;
        let mut nb = vec![0u8; new_cap];
        let cap = self.buf.len();
        let mut r = self.rpos;
        for dst in nb.iter_mut().take(self.len) {
            *dst = self.buf[r];
            r += 1;
            if r == cap {
                r = 0;
            }
        }
        self.buf = nb;
        self.rpos = 0;
    }

    fn reset(&mut self) {
        self.rpos = 0;
        self.len = 0;
    }
}

/// Context for an Audio FIFO Buffer.
///
/// - Operates at the sample level rather than the byte level.
/// - Supports multiple channels with either planar or packed sample format.
/// - Automatic reallocation when writing to a full buffer.
#[derive(Clone, Debug)]
pub struct AVAudioFifo {
    /// Single buffer for interleaved, per-channel buffers for planar.
    buf: Vec<ByteFifo>,
    nb_buffers: i32,
    nb_samples: i32,
    allocated_samples: i32,

    channels: i32,
    sample_fmt: i32,
    sample_size: i32,
}

impl AVAudioFifo {
    /// `nb_buffers`: 1 for packed formats, `channels` for planar.
    #[must_use]
    pub fn nb_buffers(&self) -> i32 {
        self.nb_buffers
    }

    /// Samples currently stored.
    #[must_use]
    pub fn nb_samples(&self) -> i32 {
        self.nb_samples
    }

    /// Currently allocated size, in samples.
    #[must_use]
    pub fn allocated_samples(&self) -> i32 {
        self.allocated_samples
    }

    /// Number of channels.
    #[must_use]
    pub fn channels(&self) -> i32 {
        self.channels
    }

    /// Sample format (`AVSampleFormat` value).
    #[must_use]
    pub fn sample_fmt(&self) -> i32 {
        self.sample_fmt
    }

    /// Size, in bytes, of one sample in a buffer (all channels).
    #[must_use]
    pub fn sample_size(&self) -> i32 {
        self.sample_size
    }
}

/// `av_audio_fifo_alloc()`: allocate an AVAudioFifo, or `None` on error.
#[must_use]
pub fn av_audio_fifo_alloc(sample_fmt: i32, channels: i32, nb_samples: i32) -> Option<AVAudioFifo> {
    let mut buf_size = 0i32;
    // get channel buffer size (also validates parameters)
    if av_samples_get_buffer_size(&mut buf_size, channels, nb_samples, sample_fmt, 1).is_err() {
        return None;
    }

    let nb_buffers = if av_sample_fmt_is_planar(sample_fmt) {
        channels
    } else {
        1
    };

    let mut buf = Vec::with_capacity(nb_buffers as usize);
    for _ in 0..nb_buffers {
        buf.push(ByteFifo::alloc(buf_size as usize));
    }

    Some(AVAudioFifo {
        buf,
        nb_buffers,
        nb_samples: 0,
        allocated_samples: nb_samples,
        channels,
        sample_fmt,
        sample_size: buf_size / nb_samples,
    })
}

/// `av_audio_fifo_free()`: C frees in place (`AVAudioFifo **`); Rust drops.
pub fn av_audio_fifo_free(af: &mut Option<AVAudioFifo>) {
    *af = None;
}

/// `av_audio_fifo_realloc()`.
pub fn av_audio_fifo_realloc(af: &mut AVAudioFifo, nb_samples: i32) -> i32 {
    // cur_size = av_fifo_can_read + av_fifo_can_write = the fifo capacity
    let cur_size = af.buf[0].capacity();
    let mut buf_size = 0i32;

    let ret = av_samples_get_buffer_size(&mut buf_size, af.channels, nb_samples, af.sample_fmt, 1);
    if let Err(e) = ret {
        return e.0;
    }

    if buf_size as usize > cur_size {
        for b in af.buf.iter_mut() {
            b.grow(buf_size as usize - cur_size);
        }
    }
    af.allocated_samples = nb_samples;
    0
}

/// `av_audio_fifo_write()`: returns the number of samples written or a
/// negative AVERROR.
///
/// Each `data[i]` plane must hold at least `nb_samples * sample_size` bytes
/// (the C code memcpys that many bytes from each plane pointer).
pub fn av_audio_fifo_write(af: &mut AVAudioFifo, data: &[&[u8]], nb_samples: i32) -> i32 {
    // automatically reallocate buffers if needed
    if av_audio_fifo_space(af) < nb_samples {
        let current_size = av_audio_fifo_size(af);
        // check for integer overflow in new size calculation
        if i32::MAX / 2 - current_size < nb_samples {
            return averror(22); // AVERROR(EINVAL)
        }
        // reallocate buffers
        let ret = av_audio_fifo_realloc(af, 2 * (current_size + nb_samples));
        if ret < 0 {
            return ret;
        }
    }

    if nb_samples < 0 {
        // C passes the negative int as size_t to av_fifo_write, which fails,
        // and audio_fifo.c maps that to AVERROR_BUG.
        return AVERROR_BUG;
    }
    let size = (nb_samples as usize) * (af.sample_size as usize);
    for (i, b) in af.buf.iter_mut().enumerate() {
        if b.write(&data[i][..size]).is_err() {
            return AVERROR_BUG;
        }
    }
    af.nb_samples += nb_samples;

    nb_samples
}

/// `av_audio_fifo_peek()`.
pub fn av_audio_fifo_peek(af: &AVAudioFifo, data: &mut [&mut [u8]], nb_samples: i32) -> i32 {
    av_audio_fifo_peek_at(af, data, nb_samples, 0)
}

/// `av_audio_fifo_peek_at()`.
pub fn av_audio_fifo_peek_at(
    af: &AVAudioFifo,
    data: &mut [&mut [u8]],
    nb_samples: i32,
    offset: i32,
) -> i32 {
    if offset < 0 || offset >= af.nb_samples {
        return averror(22); // AVERROR(EINVAL)
    }
    if nb_samples < 0 {
        return averror(22); // AVERROR(EINVAL)
    }
    let nb_samples = nb_samples.min(af.nb_samples);
    if nb_samples == 0 {
        return 0;
    }
    if offset > af.nb_samples - nb_samples {
        return averror(22); // AVERROR(EINVAL)
    }

    let offset = (offset as usize) * (af.sample_size as usize);
    let size = (nb_samples as usize) * (af.sample_size as usize);
    for (i, b) in af.buf.iter().enumerate() {
        if b.peek_at(&mut data[i][..size], offset).is_err() {
            return AVERROR_BUG;
        }
    }

    nb_samples
}

/// `av_audio_fifo_read()`.
pub fn av_audio_fifo_read(af: &mut AVAudioFifo, data: &mut [&mut [u8]], nb_samples: i32) -> i32 {
    if nb_samples < 0 {
        return averror(22); // AVERROR(EINVAL)
    }
    let nb_samples = nb_samples.min(af.nb_samples);
    if nb_samples == 0 {
        return 0;
    }

    let size = (nb_samples as usize) * (af.sample_size as usize);
    for (i, b) in af.buf.iter_mut().enumerate() {
        if b.read(&mut data[i][..size]).is_err() {
            return AVERROR_BUG;
        }
    }
    af.nb_samples -= nb_samples;

    nb_samples
}

/// `av_audio_fifo_drain()`.
pub fn av_audio_fifo_drain(af: &mut AVAudioFifo, nb_samples: i32) -> i32 {
    if nb_samples < 0 {
        return averror(22); // AVERROR(EINVAL)
    }
    let nb_samples = nb_samples.min(af.nb_samples);

    if nb_samples > 0 {
        let size = (nb_samples as usize) * (af.sample_size as usize);
        for b in af.buf.iter_mut() {
            b.drain(size);
        }
        af.nb_samples -= nb_samples;
    }
    0
}

/// `av_audio_fifo_reset()`.
pub fn av_audio_fifo_reset(af: &mut AVAudioFifo) {
    for b in af.buf.iter_mut() {
        b.reset();
    }
    af.nb_samples = 0;
}

/// `av_audio_fifo_size()`.
#[must_use]
pub fn av_audio_fifo_size(af: &AVAudioFifo) -> i32 {
    af.nb_samples
}

/// `av_audio_fifo_space()`.
#[must_use]
pub fn av_audio_fifo_space(af: &AVAudioFifo) -> i32 {
    af.allocated_samples - af.nb_samples
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::samplefmt::{AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_U8};

    #[test]
    fn basic_roundtrip() {
        let mut af = av_audio_fifo_alloc(AV_SAMPLE_FMT_S16, 2, 4).unwrap();
        assert_eq!(af.nb_buffers(), 1);
        assert_eq!(af.sample_size(), 4);
        let src: [u8; 16] = [1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0];
        assert_eq!(av_audio_fifo_write(&mut af, &[&src], 4), 4);
        assert_eq!(av_audio_fifo_size(&af), 4);
        assert_eq!(av_audio_fifo_space(&af), 0);
        // write more than space: realloc doubles
        assert_eq!(av_audio_fifo_write(&mut af, &[&src], 4), 4);
        assert_eq!(av_audio_fifo_size(&af), 8);
        assert!(af.allocated_samples() >= 8);
        let mut out = [0u8; 12];
        assert_eq!(av_audio_fifo_peek(&af, &mut [&mut out[..8]], 2), 2);
        assert_eq!(out[..8], [1, 0, 2, 0, 3, 0, 4, 0]);
        assert_eq!(av_audio_fifo_size(&af), 8);
        let mut out2 = [0u8; 4];
        assert_eq!(av_audio_fifo_peek_at(&af, &mut [&mut out2], 1, 2), 1);
        assert_eq!(out2[..2], [5, 0]);
        assert_eq!(av_audio_fifo_peek_at(&af, &mut [&mut out2], 1, 8), -22);
        assert_eq!(av_audio_fifo_read(&mut af, &mut [&mut out], 3), 3);
        assert_eq!(av_audio_fifo_size(&af), 5);
        assert_eq!(av_audio_fifo_drain(&mut af, 2), 0);
        assert_eq!(av_audio_fifo_size(&af), 3);
        av_audio_fifo_reset(&mut af);
        assert_eq!(av_audio_fifo_size(&af), 0);
        assert_eq!(av_audio_fifo_read(&mut af, &mut [&mut out], 1), 0);
        assert_eq!(av_audio_fifo_write(&mut af, &[&src], -1), AVERROR_BUG);
    }

    #[test]
    fn planar_buffers() {
        let mut af = av_audio_fifo_alloc(AV_SAMPLE_FMT_S16P, 2, 4).unwrap();
        assert_eq!(af.nb_buffers(), 2);
        assert_eq!(af.sample_size(), 2);
        let p0: [u8; 8] = [1, 0, 2, 0, 3, 0, 4, 0];
        let p1: [u8; 8] = [9, 0, 8, 0, 7, 0, 6, 0];
        assert_eq!(av_audio_fifo_write(&mut af, &[&p0, &p1], 4), 4);
        let mut o0 = [0u8; 8];
        let mut o1 = [0u8; 8];
        assert_eq!(av_audio_fifo_read(&mut af, &mut [&mut o0, &mut o1], 4), 4);
        assert_eq!(o0, p0);
        assert_eq!(o1, p1);
    }

    #[test]
    fn invalid_params() {
        assert!(av_audio_fifo_alloc(AV_SAMPLE_FMT_U8, 0, 10).is_none());
        assert!(av_audio_fifo_alloc(AV_SAMPLE_FMT_U8, 2, 0).is_none());
        assert!(av_audio_fifo_alloc(999, 2, 10).is_none());
    }
}
