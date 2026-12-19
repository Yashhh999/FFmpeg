//! MQ-coder encoder - literal port of `libavcodec/mqcenc.c`.
//!
//! The C encoder walks raw byte pointers (`bp`, `bpstart`). The safe Rust
//! port keeps the identical byte arithmetic and carry propagation but stores
//! the output in a growable buffer: index 0 is the byte before the output
//! start (C reads `bp[-1]` in `ff_mqc_initenc`), the encoded bytes follow.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::mqc::{MqcState, FF_MQC_NLPS, FF_MQC_NMPS, FF_MQC_QE};

/// MQ encoder state (`MqcState` + output buffer).
#[derive(Clone, Debug)]
pub struct MqcEncoder {
    pub mqc: MqcState,
    buf: Vec<u8>,
    bp: usize,
    bpstart: usize,
}

impl MqcEncoder {
    /// `ff_mqc_initenc()` with `pre_byte` standing in for `bp[-1]`.
    ///
    /// JPEG 2000's `j2kenc.c` passes `cblk->data + 1` with `cblk->data[0] = 0`,
    /// i.e. `pre_byte == 0`.
    #[must_use]
    pub fn new(pre_byte: u8) -> Self {
        let mut enc = Self {
            mqc: MqcState::new(),
            buf: vec![pre_byte],
            bp: 0,
            bpstart: 1,
        };
        enc.mqc.init_contexts();
        enc.mqc.a = 0x8000;
        enc.mqc.c = 0;
        enc.mqc.ct = 12 + u32::from(pre_byte == 0xff);
        enc
    }

    fn ensure(&mut self, idx: usize) {
        if idx >= self.buf.len() {
            self.buf.resize(idx + 1, 0);
        }
    }

    /// Number of coded bytes written so far (C: `mqc->bp - mqc->bpstart`).
    #[must_use]
    pub fn coded_len(&self) -> i32 {
        self.bp as i32 - self.bpstart as i32
    }

    /// The coded bytes written so far (C: the range
    /// `mqc->bpstart .. mqc->bp` of the output buffer; `bp` is one past the
    /// last byte once the coder has produced output).
    #[must_use]
    pub fn coded_data(&self) -> &[u8] {
        if self.bp >= self.bpstart {
            &self.buf[self.bpstart..self.bp]
        } else {
            &[]
        }
    }

    /// `byteout()`: output a byte, propagating the carry.
    fn byteout(&mut self) {
        loop {
            if self.buf[self.bp] == 0xff {
                self.bp += 1;
                self.ensure(self.bp);
                self.buf[self.bp] = (self.mqc.c >> 20) as u8;
                self.mqc.c &= 0xfffff;
                self.mqc.ct = 7;
                return;
            } else if self.mqc.c & 0x8000000 != 0 {
                self.buf[self.bp] = self.buf[self.bp].wrapping_add(1);
                self.mqc.c &= 0x7ffffff;
                // goto retry
            } else {
                self.bp += 1;
                self.ensure(self.bp);
                self.buf[self.bp] = (self.mqc.c >> 19) as u8;
                self.mqc.c &= 0x7ffff;
                self.mqc.ct = 8;
                return;
            }
        }
    }

    /// `renorme()`.
    fn renorme(&mut self) {
        loop {
            self.mqc.a = self.mqc.a.wrapping_add(self.mqc.a);
            self.mqc.c = self.mqc.c.wrapping_add(self.mqc.c);
            self.mqc.ct -= 1;
            if self.mqc.ct == 0 {
                self.byteout();
            }
            if self.mqc.a & 0x8000 != 0 {
                break;
            }
        }
    }

    /// `setbits()`.
    fn setbits(&mut self) {
        let tmp = self.mqc.c.wrapping_add(self.mqc.a);
        self.mqc.c |= 0xffff;
        if self.mqc.c >= tmp {
            self.mqc.c -= 0x8000;
        }
    }

    /// `ff_mqc_encode()`: code bit `d` with context `cx` (index into
    /// `cx_states`, C: `cx_states + cx`). An out-of-range context is a C
    /// out-of-bounds read; the safe port ignores the call instead of panicking.
    pub fn encode(&mut self, cx: usize, d: i32) {
        let Some(&cxstate) = self.mqc.cx_states.get(cx) else {
            return;
        };
        let qe = u32::from(FF_MQC_QE[cxstate as usize]);
        self.mqc.a = self.mqc.a.wrapping_sub(qe);
        if i32::from(cxstate & 1) == d {
            if self.mqc.a & 0x8000 == 0 {
                if self.mqc.a < qe {
                    self.mqc.a = qe;
                } else {
                    self.mqc.c = self.mqc.c.wrapping_add(qe);
                }
                self.mqc.cx_states[cx] = FF_MQC_NMPS[cxstate as usize];
                self.renorme();
            } else {
                self.mqc.c = self.mqc.c.wrapping_add(qe);
            }
        } else {
            if self.mqc.a < qe {
                self.mqc.c = self.mqc.c.wrapping_add(qe);
            } else {
                self.mqc.a = qe;
            }
            self.mqc.cx_states[cx] = FF_MQC_NLPS[cxstate as usize];
            self.renorme();
        }
    }

    /// `mqc_flush()` (static in C): returns the number of bytes encoded.
    fn flush(&mut self) -> i32 {
        self.setbits();
        self.mqc.c <<= self.mqc.ct;
        self.byteout();
        self.mqc.c <<= self.mqc.ct;
        self.byteout();
        if self.buf[self.bp] != 0xff {
            self.bp += 1;
        }
        self.bp as i32 - self.bpstart as i32
    }

    /// `ff_mqc_flush_to()`: flush into `dst`.
    ///
    /// Returns `(rate, dst_len)` exactly like the C function (which returns
    /// the rate and stores the length through `dst_len`). Bytes that do not
    /// fit in `dst` are dropped rather than written out of bounds; callers
    /// size `dst` like the C callers do.
    pub fn flush_to(&mut self, dst: &mut [u8]) -> (i32, i32) {
        let mut mqc2 = self.clone();
        mqc2.bpstart = 0;
        mqc2.bp = 0;
        let cap = dst.len().max(1);
        mqc2.buf = vec![0u8; cap];
        mqc2.buf[0] = self.buf[self.bp];
        mqc2.flush();
        let dst_len = mqc2.bp as i32;
        let n = (dst_len as usize).min(dst.len());
        dst[..n].copy_from_slice(&mqc2.buf[..n]);

        if self.bp < self.bpstart {
            // av_assert1(mqc->bpstart - mqc->bp == 1);
            // av_assert1(*dst_len > 0);
            // av_assert1(mqc->bp[0] == 0 && dst[0] == 0);
            let dl = dst_len - 1;
            if (dl as usize) < dst.len() {
                dst.copy_within(1..=dl as usize, 0);
            }
            return ((self.bp as i32 - self.bpstart as i32) + 1 + dl, dl);
        }
        ((self.bp as i32 - self.bpstart as i32) + dst_len, dst_len)
    }
}
