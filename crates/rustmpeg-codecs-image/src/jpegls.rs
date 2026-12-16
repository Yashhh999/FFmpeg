//! JPEG-LS encoder - port of `libavcodec/jpeglsenc.c` (plus the shared
//! `jpegls.c`/`jpegls.h` state machine): SOF55/SOS markers, optional LSE,
//! LOCO-I predictor with run mode and Golomb-Rice coding, and the 0xFF
//! escape pass of the entropy-coded segment.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_JPEGLS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::char::{av_clip, av_log2};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `AVERROR(ERANGE)`.
const AVERROR_ERANGE: i32 = -34;
/// `FF_INPUT_BUFFER_MIN_SIZE` (deprecated alias of `AV_INPUT_BUFFER_MIN_SIZE`).
const FF_INPUT_BUFFER_MIN_SIZE: usize = 16384;

/// Native-endian `AV_PIX_FMT_GRAY16` alias, as the C encoder compares against.
const AV_PIX_FMT_GRAY16: i32 = if cfg!(target_endian = "big") {
    AV_PIX_FMT_GRAY16BE
} else {
    AV_PIX_FMT_GRAY16LE
};

/// `ff_log2_run[41]` (`libavcodec/mathtables.c`).
const FF_LOG2_RUN: [u8; 41] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13,
    14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
];

// JPEG-LS markers (`libavcodec/mjpeg.h`).
const SOI: u8 = 0xD8;
const SOF55: u8 = 0xF7;
const SOS: u8 = 0xDA;
const LSE: u8 = 0xF4;
const EOI: u8 = 0xD9;

/// `iso_clip` (`libavcodec/jpegls.c`): out-of-range maps to `vmin`.
#[inline]
fn iso_clip(v: i32, vmin: i32, vmax: i32) -> i32 {
    if v > vmax || v < vmin { vmin } else { v }
}

/// `mid_pred(a, b, c)` (`libavcodec/mathops.h`).
#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    if a > b {
        if c > b {
            if c > a { a } else { c }
        } else {
            b
        }
    } else if b > c {
        if c > a { c } else { a }
    } else {
        b
    }
}

/// `JLSState` (`libavcodec/jpegls.h`).
#[derive(Clone)]
struct JlsState {
    t1: i32,
    t2: i32,
    t3: i32,
    a: [i32; 367],
    b: [i32; 367],
    c: [i32; 365],
    n: [i32; 367],
    limit: i32,
    reset: i32,
    bpp: i32,
    qbpp: i32,
    maxval: i32,
    range: i32,
    near: i32,
    twonear: i32,
    run_index: [i32; 4],
}

impl Default for JlsState {
    fn default() -> Self {
        Self {
            t1: 0,
            t2: 0,
            t3: 0,
            a: [0; 367],
            b: [0; 367],
            c: [0; 365],
            n: [0; 367],
            limit: 0,
            reset: 0,
            bpp: 0,
            qbpp: 0,
            maxval: 0,
            range: 0,
            near: 0,
            twonear: 0,
            run_index: [0; 4],
        }
    }
}

impl JlsState {
    /// `ff_jpegls_reset_coding_parameters`.
    fn reset_coding_parameters(&mut self, reset_all: bool) {
        const BASIC_T1: i32 = 3;
        const BASIC_T2: i32 = 7;
        const BASIC_T3: i32 = 21;

        if self.maxval == 0 || reset_all {
            self.maxval = (1 << self.bpp) - 1;
        }

        if self.maxval >= 128 {
            let factor = (self.maxval.min(4095) + 128) >> 8;
            if self.t1 == 0 || reset_all {
                self.t1 = iso_clip(
                    factor * (BASIC_T1 - 2) + 2 + 3 * self.near,
                    self.near + 1,
                    self.maxval,
                );
            }
            if self.t2 == 0 || reset_all {
                self.t2 = iso_clip(
                    factor * (BASIC_T2 - 3) + 3 + 5 * self.near,
                    self.t1,
                    self.maxval,
                );
            }
            if self.t3 == 0 || reset_all {
                self.t3 = iso_clip(
                    factor * (BASIC_T3 - 4) + 4 + 7 * self.near,
                    self.t2,
                    self.maxval,
                );
            }
        } else {
            let factor = 256 / (self.maxval + 1);
            if self.t1 == 0 || reset_all {
                self.t1 = iso_clip(
                    (BASIC_T1 / factor + 3 * self.near).max(2),
                    self.near + 1,
                    self.maxval,
                );
            }
            if self.t2 == 0 || reset_all {
                self.t2 = iso_clip(
                    (BASIC_T2 / factor + 5 * self.near).max(3),
                    self.t1,
                    self.maxval,
                );
            }
            if self.t3 == 0 || reset_all {
                self.t3 = iso_clip(
                    (BASIC_T3 / factor + 7 * self.near).max(4),
                    self.t2,
                    self.maxval,
                );
            }
        }

        if self.reset == 0 || reset_all {
            self.reset = 64;
        }
    }

    /// `ff_jpegls_init_state`.
    fn init(&mut self) {
        self.twonear = self.near * 2 + 1;
        self.range = (self.maxval + self.twonear - 1) / self.twonear + 1;

        // QBPP = ceil(log2(RANGE))
        self.qbpp = 0;
        while (1 << self.qbpp) < self.range {
            self.qbpp += 1;
        }

        self.bpp = (av_log2(self.maxval as u32) + 1).max(2);
        self.limit = 2 * (self.bpp + self.bpp.max(8)) - self.qbpp;

        for i in 0..367 {
            self.a[i] = ((self.range + 32) >> 6).max(2);
            self.n[i] = 1;
        }

        self.b = [0; 367];
        self.c = [0; 365];
        self.run_index = [0; 4];
    }

    /// `ff_jpegls_quantize`.
    fn quantize(&self, v: i32) -> i32 {
        if v == 0 {
            return 0;
        }
        if v < 0 {
            if v <= -self.t3 {
                return -4;
            }
            if v <= -self.t2 {
                return -3;
            }
            if v <= -self.t1 {
                return -2;
            }
            if v < -self.near {
                return -1;
            }
            0
        } else {
            if v <= self.near {
                return 0;
            }
            if v < self.t1 {
                return 1;
            }
            if v < self.t2 {
                return 2;
            }
            if v < self.t3 {
                return 3;
            }
            4
        }
    }

    /// `ff_jpegls_downscale_state`.
    fn downscale(&mut self, q: usize) {
        if self.n[q] == self.reset {
            self.a[q] >>= 1;
            self.b[q] >>= 1;
            self.n[q] >>= 1;
        }
        self.n[q] += 1;
    }

    /// `ff_jpegls_update_state_regular` (its `-0x10000` return is ignored
    /// by the encoder, exactly as in C).
    fn update_state_regular(&mut self, q: i32, err: i32) -> i32 {
        let q = q as usize;
        if err.abs() > 0xFFFF || err.abs() > i32::MAX - self.a[q] {
            return -0x10000;
        }
        self.a[q] += err.abs();
        let err = err * self.twonear;
        self.b[q] += err;

        self.downscale(q);

        if self.b[q] <= -self.n[q] {
            self.b[q] = (self.b[q] + self.n[q]).max(1 - self.n[q]);
            if self.c[q] > -128 {
                self.c[q] -= 1;
            }
        } else if self.b[q] > 0 {
            self.b[q] = (self.b[q] - self.n[q]).min(0);
            if self.c[q] < 127 {
                self.c[q] += 1;
            }
        }

        err
    }
}

/// `set_ur_golomb_jpegls` (`libavcodec/put_golomb.h`).
fn set_ur_golomb_jpegls(pb: &mut PutBitContext, i: i32, k: i32, limit_in: i32, esc_len: i32) {
    let mut limit = limit_in;
    let mut e = (i >> k) + 1;
    if e < limit {
        while e > 31 {
            pb.put_bits(31, 0);
            e -= 31;
        }
        pb.put_bits(e, 1);
        if k != 0 {
            pb.put_bits(k, (i as u32 & ((1u32 << k) - 1)) as u64);
        }
    } else {
        while limit > 31 {
            pb.put_bits(31, 0);
            limit -= 31;
        }
        pb.put_bits(limit, 1);
        pb.put_bits(esc_len, (i - 1) as u32 as u64);
    }
}

/// `ls_encode_regular` - encode error from regular symbol.
fn ls_encode_regular(state: &mut JlsState, pb: &mut PutBitContext, q: i32, err_in: i32) {
    let qi = q as usize;
    let mut k = 0;
    while (state.n[qi] << k) < state.a[qi] {
        k += 1;
    }

    let map = i32::from(state.near == 0 && k == 0 && 2 * state.b[qi] <= -state.n[qi]);

    let mut err = err_in;
    if err < 0 {
        err += state.range;
    }
    let val = if err >= (state.range + 1) >> 1 {
        err -= state.range;
        2 * err.abs() - 1 - map
    } else {
        2 * err + map
    };

    set_ur_golomb_jpegls(pb, val, k, state.limit, state.qbpp);

    state.update_state_regular(q, err);
}

/// `ls_encode_runterm` - encode error from run termination.
fn ls_encode_runterm(
    state: &mut JlsState,
    pb: &mut PutBitContext,
    ritype: i32,
    err_in: i32,
    limit_add: i32,
) {
    let err = err_in;
    let q = (365 + ritype) as usize;
    let mut temp = state.a[q];
    if ritype != 0 {
        temp += state.n[q] >> 1;
    }
    let mut k = 0;
    while (state.n[q] << k) < temp {
        k += 1;
    }
    let mut map = 0;
    if k == 0 && err != 0 && 2 * state.b[q] < state.n[q] {
        map = 1;
    }

    let val = if err < 0 {
        -(2 * err) - 1 - ritype + map
    } else {
        2 * err - ritype - map
    };
    set_ur_golomb_jpegls(pb, val, k, state.limit - limit_add - 1, state.qbpp);

    if err < 0 {
        state.b[q] += 1;
    }
    state.a[q] += (val + 1 - ritype) >> 1;

    state.downscale(q);
}

/// `ls_encode_run` - encode run value as specified by JPEG-LS.
fn ls_encode_run(state: &mut JlsState, pb: &mut PutBitContext, run_in: i32, comp: usize, trail: i32) {
    let mut run = run_in;
    while run >= (1 << FF_LOG2_RUN[state.run_index[comp] as usize]) {
        pb.put_bits(1, 1);
        run -= 1 << FF_LOG2_RUN[state.run_index[comp] as usize];
        if state.run_index[comp] < 31 {
            state.run_index[comp] += 1;
        }
    }
    // if hit EOL, encode another full run, else encode aborted run
    if trail == 0 && run != 0 {
        pb.put_bits(1, 1);
    } else if trail != 0 {
        pb.put_bits(1, 0);
        let l = i32::from(FF_LOG2_RUN[state.run_index[comp] as usize]);
        if l != 0 {
            pb.put_bits(l, run as u64);
        }
    }
}

/// Sample storage of the reconstructed `last` line: `uint8_t`/`uint16_t` in C.
trait Sample: Copy {
    fn from_int(v: i32) -> Self;
    fn to_int(self) -> i32;
}

impl Sample for u8 {
    #[inline]
    fn from_int(v: i32) -> Self {
        v as u8
    }
    #[inline]
    fn to_int(self) -> i32 {
        i32::from(self)
    }
}

impl Sample for u16 {
    #[inline]
    fn from_int(v: i32) -> Self {
        v as u16
    }
    #[inline]
    fn to_int(self) -> i32 {
        i32::from(self)
    }
}

/// `R(in, x)` for the input frame: 8-bit bytes or native-endian 16-bit words.
#[inline]
fn read_input(input: &[u8], off: usize, x: i32, bits: i32) -> i32 {
    if bits == 8 {
        i32::from(input[off + x as usize])
    } else {
        let o = off + 2 * x as usize;
        i32::from(u16::from_ne_bytes([input[o], input[o + 1]]))
    }
}

/// `ls_encode_line` - encode one line of image.
#[allow(clippy::too_many_arguments)]
fn ls_encode_line<T: Sample>(
    state: &mut JlsState,
    pb: &mut PutBitContext,
    tmp: &mut [T],
    input: &[u8],
    in_off: usize,
    last2: i32,
    w: i32,
    stride: i32,
    comp: usize,
    bits: i32,
) {
    let mut x = 0;
    let mut ra = tmp[0].to_int();
    let mut rb;
    let mut rc = last2;
    let mut rd;

    while x < w {
        // compute gradients
        rb = tmp[x as usize].to_int();
        rd = if x >= w - stride {
            tmp[x as usize].to_int()
        } else {
            tmp[(x + stride) as usize].to_int()
        };
        let d0 = rd - rb;
        let d1 = rb - rc;
        let d2 = rc - ra;

        // run mode
        if d0.abs() <= state.near && d1.abs() <= state.near && d2.abs() <= state.near {
            let mut run = 0;
            let runval = ra;
            while x < w && (read_input(input, in_off, x, bits) - runval).abs() <= state.near {
                run += 1;
                tmp[x as usize] = T::from_int(ra);
                x += stride;
            }
            ls_encode_run(state, pb, run, comp, i32::from(x < w));
            if x >= w {
                return;
            }
            rb = tmp[x as usize].to_int();
            let ritype = i32::from((ra - rb).abs() <= state.near);
            let pred = if ritype != 0 { ra } else { rb };
            let mut err = read_input(input, in_off, x, bits) - pred;

            if ritype == 0 && ra > rb {
                err = -err;
            }

            if state.near != 0 {
                err = if err > 0 {
                    (state.near + err) / state.twonear
                } else {
                    -(state.near - err) / state.twonear
                };

                if ritype != 0 || rb >= ra {
                    ra = av_clip(pred + err * state.twonear, 0, state.maxval);
                } else {
                    ra = av_clip(pred - err * state.twonear, 0, state.maxval);
                }
            } else {
                ra = read_input(input, in_off, x, bits);
            }
            tmp[x as usize] = T::from_int(ra);

            if err < 0 {
                err += state.range;
            }
            if err >= (state.range + 1) >> 1 {
                err -= state.range;
            }

            let limit_add = i32::from(FF_LOG2_RUN[state.run_index[comp] as usize]);
            ls_encode_runterm(state, pb, ritype, err, limit_add);

            if state.run_index[comp] > 0 {
                state.run_index[comp] -= 1;
            }
        } else {
            // regular mode
            let mut context = state.quantize(d0) * 81
                + state.quantize(d1) * 9
                + state.quantize(d2);
            let mut pred = mid_pred(ra, ra + rb - rc, rb);

            let mut err;
            let sign;
            if context < 0 {
                context = -context;
                sign = 1;
                pred = av_clip(pred - state.c[context as usize], 0, state.maxval);
                err = pred - read_input(input, in_off, x, bits);
            } else {
                sign = 0;
                pred = av_clip(pred + state.c[context as usize], 0, state.maxval);
                err = read_input(input, in_off, x, bits) - pred;
            }

            if state.near != 0 {
                err = if err > 0 {
                    (state.near + err) / state.twonear
                } else {
                    -(state.near - err) / state.twonear
                };
                if sign == 0 {
                    ra = av_clip(pred + err * state.twonear, 0, state.maxval);
                } else {
                    ra = av_clip(pred - err * state.twonear, 0, state.maxval);
                }
            } else {
                ra = read_input(input, in_off, x, bits);
            }
            tmp[x as usize] = T::from_int(ra);

            ls_encode_regular(state, pb, context, err);
        }
        rc = rb;
        x += stride;
    }
}

/// `ls_store_lse` - write LSE type 1 unless the parameters are the defaults.
fn ls_store_lse(state: &JlsState, out: &mut Vec<u8>) {
    let mut state2 = JlsState::default();
    state2.bpp = state.bpp;
    state2.near = state.near;
    state2.reset_coding_parameters(true);
    if state.t1 == state2.t1
        && state.t2 == state2.t2
        && state.t3 == state2.t3
        && state.reset == state2.reset
    {
        return;
    }
    // store LSE type 1
    out.extend_from_slice(&[0xFF, LSE]);
    out.extend_from_slice(&13u16.to_be_bytes());
    out.push(1);
    out.extend_from_slice(&(state.maxval as u16).to_be_bytes());
    out.extend_from_slice(&(state.t1 as u16).to_be_bytes());
    out.extend_from_slice(&(state.t2 as u16).to_be_bytes());
    out.extend_from_slice(&(state.t3 as u16).to_be_bytes());
    out.extend_from_slice(&(state.reset as u16).to_be_bytes());
}

/// JPEG-LS encoder (`libavcodec/jpeglsenc.c`).
#[derive(Debug)]
pub struct JpeglsEncoder {
    /// `pred` AVOption (0 = left, 1 = plane, 2 = median); the encoder uses
    /// it as the near-lossless parameter `near`.
    pub pred: i32,
    comps: i32,
    width: i32,
    height: i32,
    pix_fmt: i32,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for JpeglsEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl JpeglsEncoder {
    /// Encoder with the upstream defaults (`pred` 0 = lossless).
    #[must_use]
    pub fn new() -> Self {
        Self {
            pred: 0,
            comps: 0,
            width: 0,
            height: 0,
            pix_fmt: -1,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `pred` AVOption setter (validated 0..=2 like the AVOption range).
    pub fn set_pred(&mut self, pred: i32) -> Result<(), i32> {
        if !(0..=2).contains(&pred) {
            return Err(AVERROR_EINVAL);
        }
        self.pred = pred;
        Ok(())
    }

    /// Pixel formats registered by `ff_jpegls_encoder`.
    fn accepted_pix_fmt(fmt: i32) -> bool {
        fmt == AV_PIX_FMT_BGR24
            || fmt == AV_PIX_FMT_RGB24
            || fmt == AV_PIX_FMT_GRAY8
            || fmt == AV_PIX_FMT_GRAY16
    }

    fn is_gray(fmt: i32) -> bool {
        fmt == AV_PIX_FMT_GRAY8 || fmt == AV_PIX_FMT_GRAY16
    }

    /// `encode_picture_ls`.
    fn encode_picture_ls(&self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let w = self.width;
        let h = self.height;
        let comps = self.comps;
        let pix_fmt = self.pix_fmt;
        let linesize = frame.linesize[0] as usize;
        let plane = frame.plane(0);

        let mut pb2 = PutBitContext::new();
        let mut state = JlsState::default();
        state.near = self.pred;
        state.bpp = if pix_fmt == AV_PIX_FMT_GRAY16 { 16 } else { 8 };
        state.reset_coding_parameters(false);
        state.init();

        if pix_fmt == AV_PIX_FMT_GRAY8 {
            let mut last = vec![0u8; linesize];
            let mut t = 0;
            for i in 0..h as usize {
                let last0 = i32::from(last[0]);
                let row = &plane[i * linesize..];
                ls_encode_line(&mut state, &mut pb2, &mut last, row, 0, t, w, 1, 0, 8);
                t = last0;
            }
        } else if pix_fmt == AV_PIX_FMT_GRAY16 {
            let mut last = vec![0u16; linesize / 2];
            let mut t = 0;
            for i in 0..h as usize {
                let last0 = i32::from(last[0]);
                let row = &plane[i * linesize..];
                ls_encode_line(&mut state, &mut pb2, &mut last, row, 0, t, w, 1, 0, 16);
                t = last0;
            }
        } else if pix_fmt == AV_PIX_FMT_RGB24 || pix_fmt == AV_PIX_FMT_BGR24 {
            let mut last = vec![0u8; linesize];
            let mut rc = [0i32; 3];
            let width = w * 3;
            let order: [usize; 3] = if pix_fmt == AV_PIX_FMT_RGB24 {
                [0, 1, 2]
            } else {
                [2, 1, 0]
            };
            for i in 0..h as usize {
                let row = &plane[i * linesize..];
                for &j in &order {
                    let last0 = i32::from(last[j]);
                    ls_encode_line(
                        &mut state,
                        &mut pb2,
                        &mut last[j..],
                        row,
                        j,
                        rc[j],
                        width,
                        3,
                        j,
                        8,
                    );
                    rc[j] = last0;
                }
            }
        }

        // Now the actual image data has been written, which enables us to
        // estimate the needed packet size (see jpeglsenc.c): for every 15
        // input bits an escape bit might be added; append 7 optional zero
        // bits so the 0xff escaping never needs a special case.
        pb2.put_bits(7, 0);

        let size_in_bits = pb2.put_bits_count();
        pb2.flush_put_bits();

        let mut size = ((size_in_bits as u32) * 2 / 15) as usize;
        size += 2 + 2 + 2 + 1 + 2 + 2 + 1 + comps as usize * (1 + 1 + 1) + 2 + 2 + 1
            + comps as usize * (1 + 1)
            + 1
            + 1
            + 1; // Header
        size += 2 + 2 + 1 + 2 + 2 + 2 + 2 + 2; // LSE
        size += 2; // EOI

        let mut out: Vec<u8> = Vec::with_capacity(size);

        // write our own JPEG header, can't use mjpeg_picture_header
        out.extend_from_slice(&[0xFF, SOI]);
        out.extend_from_slice(&[0xFF, SOF55]);
        out.extend_from_slice(&((8 + comps * 3) as u16).to_be_bytes()); // header size depends on components
        out.push(if pix_fmt == AV_PIX_FMT_GRAY16 { 16 } else { 8 }); // bpp
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.push(comps as u8); // components
        for i in 1..=comps {
            out.push(i as u8); // component ID
            out.push(0x11); // subsampling: none
            out.push(0); // Tiq, used by JPEG-LS ext
        }

        out.extend_from_slice(&[0xFF, SOS]);
        out.extend_from_slice(&((6 + comps * 2) as u16).to_be_bytes());
        out.push(comps as u8);
        for i in 1..=comps {
            out.push(i as u8); // component ID
            out.push(0); // mapping index: none
        }
        out.push(self.pred as u8);
        out.push(u8::from(comps > 1)); // interleaving: 0 - plane, 1 - line
        out.push(0); // point transform: none

        ls_store_lse(&state, &mut out);

        // do escape coding
        let mut gb = GetBitContext::init_get_bits(pb2.output());
        let size_in_bits = size_in_bits - 7;
        while gb.get_bits_count() < size_in_bits {
            let v = gb.get_bits(8) as u8;
            out.push(v);
            if v == 0xFF {
                out.push(gb.get_bits(7) as u8);
            }
        }

        // End of image
        out.extend_from_slice(&[0xFF, EOI]);

        debug_assert!(out.len() <= size);
        Ok(out)
    }
}

impl Encoder for JpeglsEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 || !Self::accepted_pix_fmt(par.format) {
            return Err(AVERROR_EINVAL);
        }
        if (par.width | par.height) > i32::from(u16::MAX) {
            return Err(AVERROR_EINVAL);
        }
        let comps = if Self::is_gray(par.format) { 1 } else { 3 };
        // INT_MAX due to PutBit-API.
        let pixels = i64::from(par.width) * i64::from(par.height);
        let size = FF_INPUT_BUFFER_MIN_SIZE as i64;
        if pixels > (i64::from(i32::MAX) - size) / 4 / i64::from(comps) {
            return Err(AVERROR_ERANGE);
        }
        self.comps = comps;
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if f.format != self.pix_fmt || f.width != self.width || f.height != self.height {
                    return Err(AVERROR_EINVAL);
                }
                let data = self.encode_picture_ls(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_JPEGLS
    }

    fn name(&self) -> &'static str {
        "jpegls"
    }
}
