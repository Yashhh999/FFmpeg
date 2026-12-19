//! VC-2 wavelet synthesis - port of `libavcodec/vc2enc_dwt.c`.
//!
//! The C code keeps a scratch buffer with a pointer offset (`s->buffer +=
//! s->padding`) and deliberately reads rows *before* that pointer while
//! lifting; the padding makes those reads valid. The port keeps the whole
//! allocation plus the offset and resolves every access against it, so an
//! out-of-range access reads zero / is dropped instead of touching memory
//! outside the allocation.
//!
//! All sample arithmetic is 32-bit two's complement. The C code computes on
//! `uint32_t` bit patterns and casts back to `int32_t` before the arithmetic
//! shifts; the port performs the same operations with `wrapping_*` on `i32`,
//! which has identical bit-level results.

/// `dwtcoef` (`int32_t`).
pub type DwtCoef = i32;

/// `enum VC2TransformType` indices.
pub const VC2_TRANSFORM_9_7: usize = 0;
pub const VC2_TRANSFORM_5_3: usize = 1;
pub const VC2_TRANSFORM_13_7: usize = 2;
pub const VC2_TRANSFORM_HAAR: usize = 3;
pub const VC2_TRANSFORM_HAAR_S: usize = 4;
pub const VC2_TRANSFORM_FIDEL: usize = 5;
pub const VC2_TRANSFORM_9_7_I: usize = 6;
pub const VC2_TRANSFORMS_NB: usize = 7;

/// Error returned by [`Vc2TransformContext::subband_dwt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vc2DwtError {
    /// The C table entry is NULL for this transform index.
    UnsupportedTransform,
    /// `width` or `height` is zero.
    InvalidDimensions,
    /// The coefficient slice cannot hold `2*height` rows of `stride` with
    /// `2*width` columns each.
    BufferTooSmall,
}

/// `VC2TransformContext` without the function-pointer table.
pub struct Vc2TransformContext {
    /// The full `av_calloc` allocation.
    buf: Vec<i32>,
    /// `s->padding`: `s->buffer` is `&buf[offset..]` in C.
    offset: usize,
}

impl Vc2TransformContext {
    /// `ff_vc2enc_init_transforms`: allocate
    /// `(p_stride + slice_w) * (p_height + slice_h)` zeroed coefficients and
    /// offset the working pointer by `(slice_h >> 1) * p_stride + (slice_w >> 1)`.
    pub fn init(p_stride: usize, p_height: usize, slice_w: usize, slice_h: usize) -> Self {
        let len = (p_stride + slice_w) * (p_height + slice_h);
        let offset = (slice_h >> 1) * p_stride + (slice_w >> 1);
        Self {
            buf: vec![0; len],
            offset,
        }
    }

    /// `s->padding`.
    pub fn padding(&self) -> usize {
        self.offset
    }

    /// Size of the backing allocation in `dwtcoef` elements.
    pub fn buffer_len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    fn idx(&self, i: isize) -> Option<usize> {
        let j = self.offset as isize + i;
        if j >= 0 && (j as usize) < self.buf.len() {
            Some(j as usize)
        } else {
            None
        }
    }

    /// Read `s->buffer[i]` (0 when outside the allocation - C would be UB).
    #[inline]
    fn get(&self, i: isize) -> DwtCoef {
        self.idx(i).map_or(0, |j| self.buf[j])
    }

    /// Write `s->buffer[i]` (dropped when outside the allocation).
    #[inline]
    fn set(&mut self, i: isize, v: DwtCoef) {
        if let Some(j) = self.idx(i) {
            self.buf[j] = v;
        }
    }

    /// `t->vc2_subband_dwt[transform](t, data, stride, width, height)`.
    pub fn subband_dwt(
        &mut self,
        transform: usize,
        data: &mut [DwtCoef],
        stride: usize,
        width: usize,
        height: usize,
    ) -> Result<(), Vc2DwtError> {
        if width == 0 || height == 0 {
            return Err(Vc2DwtError::InvalidDimensions);
        }
        // The copy stage reads rows 0..2*height and columns 0..2*width;
        // deinterleave writes rows 0..2*height-1 plus 2*width columns.
        let need = (2 * height - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(2 * width))
            .ok_or(Vc2DwtError::BufferTooSmall)?;
        if data.len() < need {
            return Err(Vc2DwtError::BufferTooSmall);
        }
        match transform {
            VC2_TRANSFORM_9_7 => {
                self.dwt_97(data, stride, width, height);
                Ok(())
            }
            VC2_TRANSFORM_5_3 => {
                self.dwt_53(data, stride, width, height);
                Ok(())
            }
            VC2_TRANSFORM_HAAR => {
                self.dwt_haar(data, stride, width, height, 0);
                Ok(())
            }
            VC2_TRANSFORM_HAAR_S => {
                self.dwt_haar(data, stride, width, height, 1);
                Ok(())
            }
            _ => Err(Vc2DwtError::UnsupportedTransform),
        }
    }

    /// `deinterleave` - rearrange interleaved transform output into LL/LH/HL/HH
    /// quadrants inside `data`.
    fn deinterleave(&self, data: &mut [DwtCoef], stride: usize, width: usize, height: usize) {
        let synthw = width << 1;
        let mut linell = 0usize;
        let mut linelh = height * stride;
        let mut linehl = width;
        let mut linehh = linelh + width;
        let mut synth_off = 0usize;
        for _y in 0..height {
            for x in 0..width {
                let sx = synth_off + (x << 1);
                data[linell + x] = self.get(sx as isize);
                data[linehl + x] = self.get((sx + 1) as isize);
                data[linelh + x] = self.get((sx + synthw) as isize);
                data[linehh + x] = self.get((sx + synthw + 1) as isize);
            }
            synth_off += synthw << 1;
            linell += stride;
            linelh += stride;
            linehl += stride;
            linehh += stride;
        }
    }

    /// `vc2_subband_dwt_97`.
    fn dwt_97(&mut self, data: &mut [DwtCoef], stride: usize, width: usize, height: usize) {
        let synth_width = width << 1;
        let synth_height = height << 1;

        // Shift in one bit of precision while copying.
        for y in 0..synth_height {
            for x in 0..synth_width {
                let v = data[y * stride + x];
                self.set((y * synth_width + x) as isize, v.wrapping_mul(2));
            }
        }

        // Horizontal synthesis.
        for y in 0..synth_height {
            let b = (y * synth_width) as isize;
            let sw = synth_width as isize;
            // Lifting stage 2.
            let d = self
                .get(b)
                .wrapping_mul(8)
                .wrapping_add(self.get(b + 2).wrapping_mul(9))
                .wrapping_sub(self.get(b + 4))
                .wrapping_add(8)
                >> 4;
            let v = self.get(b + 1);
            self.set(b + 1, v.wrapping_sub(d));
            for x in 1..width.saturating_sub(2) {
                let x = x as isize;
                let d = self
                    .get(b + 2 * x)
                    .wrapping_mul(9)
                    .wrapping_add(self.get(b + 2 * x + 2).wrapping_mul(9))
                    .wrapping_sub(self.get(b + 2 * x + 4))
                    .wrapping_sub(self.get(b + 2 * x - 2))
                    .wrapping_add(8)
                    >> 4;
                let v = self.get(b + 2 * x + 1);
                self.set(b + 2 * x + 1, v.wrapping_sub(d));
            }
            let d = self
                .get(b + sw - 2)
                .wrapping_mul(17)
                .wrapping_sub(self.get(b + sw - 4))
                .wrapping_add(8)
                >> 4;
            let v = self.get(b + sw - 1);
            self.set(b + sw - 1, v.wrapping_sub(d));
            let d = self
                .get(b + sw - 2)
                .wrapping_mul(8)
                .wrapping_add(self.get(b + sw - 4).wrapping_mul(9))
                .wrapping_sub(self.get(b + sw - 6))
                .wrapping_add(8)
                >> 4;
            let v = self.get(b + sw - 3);
            self.set(b + sw - 3, v.wrapping_sub(d));
            // Lifting stage 1.
            let d = self
                .get(b + 1)
                .wrapping_add(self.get(b + 1))
                .wrapping_add(2)
                >> 2;
            let v = self.get(b);
            self.set(b, v.wrapping_add(d));
            for x in 1..width.saturating_sub(1) {
                let x = x as isize;
                let d = self
                    .get(b + 2 * x - 1)
                    .wrapping_add(self.get(b + 2 * x + 1))
                    .wrapping_add(2)
                    >> 2;
                let v = self.get(b + 2 * x);
                self.set(b + 2 * x, v.wrapping_add(d));
            }
            let d = self
                .get(b + sw - 3)
                .wrapping_add(self.get(b + sw - 1))
                .wrapping_add(2)
                >> 2;
            let v = self.get(b + sw - 2);
            self.set(b + sw - 2, v.wrapping_add(d));
        }

        let sw = synth_width as isize;

        // Vertical synthesis: lifting stage 2.
        for x in 0..synth_width {
            let i = sw + x as isize;
            let d = self
                .get(i - sw)
                .wrapping_mul(8)
                .wrapping_add(self.get(i + sw).wrapping_mul(9))
                .wrapping_sub(self.get(i + 3 * sw))
                .wrapping_add(8)
                >> 4;
            let v = self.get(i);
            self.set(i, v.wrapping_sub(d));
        }

        for y in 1..height.saturating_sub(2) {
            let row = ((y * 2) as isize) * sw;
            for x in 0..synth_width {
                let i = row + x as isize;
                let d = self
                    .get(i)
                    .wrapping_mul(9)
                    .wrapping_add(self.get(i + 2 * sw).wrapping_mul(9))
                    .wrapping_sub(self.get(i - 2 * sw))
                    .wrapping_sub(self.get(i + 4 * sw))
                    .wrapping_add(8)
                    >> 4;
                let v = self.get(i + sw);
                self.set(i + sw, v.wrapping_sub(d));
            }
        }

        {
            let row = ((synth_height - 1) as isize) * sw;
            for x in 0..synth_width {
                let i = row + x as isize;
                let d = self
                    .get(i - sw)
                    .wrapping_mul(17)
                    .wrapping_sub(self.get(i - 3 * sw))
                    .wrapping_add(8)
                    >> 4;
                let v = self.get(i);
                self.set(i, v.wrapping_sub(d));
                let d = self
                    .get(i - 3 * sw)
                    .wrapping_mul(9)
                    .wrapping_add(self.get(i - sw).wrapping_mul(8))
                    .wrapping_sub(self.get(i - 5 * sw))
                    .wrapping_add(8)
                    >> 4;
                let v = self.get(i - 2 * sw);
                self.set(i - 2 * sw, v.wrapping_sub(d));
            }
        }

        // Vertical synthesis: lifting stage 1.
        for x in 0..synth_width {
            let i = x as isize;
            let d = self
                .get(i + sw)
                .wrapping_add(self.get(i + sw))
                .wrapping_add(2)
                >> 2;
            let v = self.get(i);
            self.set(i, v.wrapping_add(d));
        }

        for y in 1..height.saturating_sub(1) {
            let row = ((y * 2) as isize) * sw;
            for x in 0..synth_width {
                let i = row + x as isize;
                let d = self
                    .get(i - sw)
                    .wrapping_add(self.get(i + sw))
                    .wrapping_add(2)
                    >> 2;
                let v = self.get(i);
                self.set(i, v.wrapping_add(d));
            }
        }

        {
            let row = ((synth_height - 2) as isize) * sw;
            for x in 0..synth_width {
                let i = row + x as isize;
                let d = self
                    .get(i - sw)
                    .wrapping_add(self.get(i + sw))
                    .wrapping_add(2)
                    >> 2;
                let v = self.get(i);
                self.set(i, v.wrapping_add(d));
            }
        }

        self.deinterleave(data, stride, width, height);
    }

    /// `vc2_subband_dwt_53`.
    fn dwt_53(&mut self, data: &mut [DwtCoef], stride: usize, width: usize, height: usize) {
        let synth_width = width << 1;
        let synth_height = height << 1;

        for y in 0..synth_height {
            for x in 0..synth_width {
                let v = data[y * stride + x];
                self.set((y * synth_width + x) as isize, v.wrapping_mul(2));
            }
        }

        // Horizontal synthesis.
        for y in 0..synth_height {
            let b = (y * synth_width) as isize;
            let sw = synth_width as isize;
            // Lifting stage 2.
            for x in 0..width.saturating_sub(1) {
                let x = x as isize;
                let d = self
                    .get(b + 2 * x)
                    .wrapping_add(self.get(b + 2 * x + 2))
                    .wrapping_add(1)
                    >> 1;
                let v = self.get(b + 2 * x + 1);
                self.set(b + 2 * x + 1, v.wrapping_sub(d));
            }
            let d = self.get(b + sw - 2).wrapping_mul(2).wrapping_add(1) >> 1;
            let v = self.get(b + sw - 1);
            self.set(b + sw - 1, v.wrapping_sub(d));
            // Lifting stage 1.
            let d = self.get(b + 1).wrapping_mul(2).wrapping_add(2) >> 2;
            let v = self.get(b);
            self.set(b, v.wrapping_add(d));
            for x in 1..width.saturating_sub(1) {
                let x = x as isize;
                let d = self
                    .get(b + 2 * x - 1)
                    .wrapping_add(self.get(b + 2 * x + 1))
                    .wrapping_add(2)
                    >> 2;
                let v = self.get(b + 2 * x);
                self.set(b + 2 * x, v.wrapping_add(d));
            }
            let d = self
                .get(b + sw - 3)
                .wrapping_add(self.get(b + sw - 1))
                .wrapping_add(2)
                >> 2;
            let v = self.get(b + sw - 2);
            self.set(b + sw - 2, v.wrapping_add(d));
        }

        let sw = synth_width as isize;

        // Vertical synthesis: lifting stage 2.
        for x in 0..synth_width {
            let i = sw + x as isize;
            let d = self.get(i - sw).wrapping_add(self.get(i + sw)).wrapping_add(1) >> 1;
            let v = self.get(i);
            self.set(i, v.wrapping_sub(d));
        }

        for y in 1..height.saturating_sub(1) {
            let row = ((y * 2) as isize) * sw;
            for x in 0..synth_width {
                let i = row + x as isize;
                let d = self.get(i).wrapping_add(self.get(i + 2 * sw)).wrapping_add(1) >> 1;
                let v = self.get(i + sw);
                self.set(i + sw, v.wrapping_sub(d));
            }
        }

        {
            let row = ((synth_height - 1) as isize) * sw;
            for x in 0..synth_width {
                let i = row + x as isize;
                let d = self.get(i - sw).wrapping_mul(2).wrapping_add(1) >> 1;
                let v = self.get(i);
                self.set(i, v.wrapping_sub(d));
            }
        }

        // Vertical synthesis: lifting stage 1.
        for x in 0..synth_width {
            let i = x as isize;
            let d = self.get(i + sw).wrapping_mul(2).wrapping_add(2) >> 2;
            let v = self.get(i);
            self.set(i, v.wrapping_add(d));
        }

        for y in 1..height.saturating_sub(1) {
            let row = ((y * 2) as isize) * sw;
            for x in 0..synth_width {
                let i = row + x as isize;
                let d = self.get(i + sw).wrapping_add(self.get(i - sw)).wrapping_add(2) >> 2;
                let v = self.get(i);
                self.set(i, v.wrapping_add(d));
            }
        }

        {
            let row = ((synth_height - 2) as isize) * sw;
            for x in 0..synth_width {
                let i = row + x as isize;
                let d = self.get(i - sw).wrapping_add(self.get(i + sw)).wrapping_add(2) >> 2;
                let v = self.get(i);
                self.set(i, v.wrapping_add(d));
            }
        }

        self.deinterleave(data, stride, width, height);
    }

    /// `dwt_haar` - `s` is the extra shift (`0` or `1`).
    fn dwt_haar(
        &mut self,
        data: &mut [DwtCoef],
        stride: usize,
        width: usize,
        height: usize,
        s: u32,
    ) {
        let synth_width = width << 1;
        let synth_height = height << 1;

        // Horizontal synthesis.
        for y in 0..synth_height {
            let mut x = 0usize;
            while x < synth_width {
                let a = data[y * stride + x];
                let b = data[y * stride + x + 1];
                let hi = b.wrapping_sub(a).wrapping_mul(1 << s);
                self.set((y * synth_width + x + 1) as isize, hi);
                let lo = a.wrapping_mul(1 << s).wrapping_add(hi.wrapping_add(1) >> 1);
                self.set((y * synth_width + x) as isize, lo);
                x += 2;
            }
        }

        // Vertical synthesis.
        for x in 0..synth_width {
            let mut y = 0usize;
            while y < synth_height {
                let i = (y * synth_width + x) as isize;
                let j = ((y + 1) * synth_width + x) as isize;
                let hi = self.get(j).wrapping_sub(self.get(i));
                self.set(j, hi);
                let lo = self.get(i).wrapping_add(hi.wrapping_add(1) >> 1);
                self.set(i, lo);
                y += 2;
            }
        }

        self.deinterleave(data, stride, width, height);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padding_matches_c_formula() {
        for &(ps, ph, sw, sh) in &[(64usize, 32usize, 32usize, 16usize), (13, 9, 8, 4), (5, 3, 2, 2)] {
            let t = Vc2TransformContext::init(ps, ph, sw, sh);
            assert_eq!(t.padding(), (sh >> 1) * ps + (sw >> 1));
            assert_eq!(t.buffer_len(), (ps + sw) * (ph + sh));
        }
    }

    #[test]
    fn truncation_and_bad_dims_never_panic() {
        let mut t = Vc2TransformContext::init(16, 8, 8, 8);
        let mut data = vec![1i32; 15];
        assert_eq!(
            t.subband_dwt(VC2_TRANSFORM_9_7, &mut data, 4, 2, 2),
            Err(Vc2DwtError::BufferTooSmall)
        );
        assert_eq!(
            t.subband_dwt(VC2_TRANSFORM_9_7, &mut data, 4, 0, 2),
            Err(Vc2DwtError::InvalidDimensions)
        );
        let mut data = vec![1i32; 64];
        assert_eq!(
            t.subband_dwt(VC2_TRANSFORM_13_7, &mut data, 4, 2, 2),
            Err(Vc2DwtError::UnsupportedTransform)
        );
        assert_eq!(
            t.subband_dwt(VC2_TRANSFORM_9_7_I, &mut data, 4, 2, 2),
            Err(Vc2DwtError::UnsupportedTransform)
        );
        let mut big = vec![0i32; 4096];
        for tr in [
            VC2_TRANSFORM_9_7,
            VC2_TRANSFORM_5_3,
            VC2_TRANSFORM_HAAR,
            VC2_TRANSFORM_HAAR_S,
        ] {
            for h in 1..=4 {
                for w in 1..=4 {
                    let _ = t.subband_dwt(tr, &mut big, 16, w, h);
                }
            }
        }
    }
}
