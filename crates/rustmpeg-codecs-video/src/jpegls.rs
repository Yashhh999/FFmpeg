//! JPEG-LS decoder (SOF55) - port of libavcodec/jpeglsdec.c (`ls_decode_line`,
//! `ls_get_code_regular`, `ls_get_code_runterm`, `ff_jpegls_decode_picture`)
//! and libavcodec/jpegls.c (`ff_jpegls_init_state`,
//! `ff_jpegls_reset_coding_parameters`, `ff_jpegls_quantize`,
//! `ff_jpegls_downscale_state`, `ff_jpegls_update_state_regular`), plus the
//! JPEG-LS SOS unescaping from `ff_mjpeg_unescape_sos` (mjpegdec.c) and the
//! `get_ur_golomb_jpegls` bitstream conventions from golomb.h / get_bits.h.
//!
//! Supported:
//! - precision <= 8 bits, 1 component (GRAY8) or 3 components (RGB24),
//! - ILV=0 (separate component scans, including several SOS per frame) and
//!   ILV=1 (line interleaved),
//! - LSE type 1 coding parameters (MAXVAL/T1/T2/T3/RESET),
//! - NEAR (near-lossless), point transform (Al) and restart intervals
//!   (DRI + RSTn).
//!
//! Unsupported (documented limits):
//! - ILV=2 sample interleaving and unknown ILV values (upstream returns
//!   AVERROR_PATCHWELCOME as well),
//! - precision > 8 (upstream supports 16-bit gray; we reject all > 8-bit),
//! - 2- or 4-component frames (upstream rejects those for JPEG-LS too),
//! - LSE palette types 2/3 (upstream maps them to PAL8 output),
//! - XFORM colour transforms from the Adobe marker.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_JPEGLS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{pixfmt::*, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use std::collections::VecDeque;

/// `ff_log2_run[41]` (libavcodec/mathtables.c), the JPEG-LS run-length J table.
const LOG2_RUN: [u8; 41] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    21, 22, 23, 24,
];

/// Cap on the decoded picture buffer (bytes); keeps malformed SOF headers from
/// requesting huge allocations. 256 MiB covers 8K RGB comfortably.
const MAX_PICTURE_BYTES: usize = 1 << 28;

#[derive(Debug, Clone)]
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

impl JlsState {
    fn new() -> Self {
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

    /// `ff_jpegls_init_state` (jpegls.c).
    fn init_state(&mut self) {
        self.twonear = self.near * 2 + 1;
        self.range = (self.maxval + self.twonear - 1) / self.twonear + 1;
        // QBPP = ceil(log2(RANGE))
        self.qbpp = 0;
        while (1 << self.qbpp) < self.range {
            self.qbpp += 1;
        }
        self.bpp = (av_log2(self.maxval as u32) + 1).max(2);
        self.limit = 2 * (self.bpp + self.bpp.max(8)) - self.qbpp;
        let a_init = ((self.range + 32) >> 6).max(2);
        for i in 0..367 {
            self.a[i] = a_init;
            self.n[i] = 1;
        }
        self.b = [0; 367];
        self.c = [0; 365];
        self.run_index = [0; 4];
    }

    /// `ff_jpegls_reset_coding_parameters` (jpegls.c).
    fn reset_coding_parameters(&mut self, reset_all: bool) {
        const BASIC_T1: i32 = 3;
        const BASIC_T2: i32 = 7;
        const BASIC_T3: i32 = 21;

        fn iso_clip(v: i32, vmin: i32, vmax: i32) -> i32 {
            if v > vmax || v < vmin { vmin } else { v }
        }

        if self.maxval == 0 || reset_all {
            self.maxval = (1 << self.bpp) - 1;
        }

        if self.maxval >= 128 {
            let factor = (self.maxval.min(4095) + 128) >> 8;
            if self.t1 == 0 || reset_all {
                self.t1 = iso_clip(factor * (BASIC_T1 - 2) + 2 + 3 * self.near, self.near + 1, self.maxval);
            }
            if self.t2 == 0 || reset_all {
                self.t2 = iso_clip(factor * (BASIC_T2 - 3) + 3 + 5 * self.near, self.t1, self.maxval);
            }
            if self.t3 == 0 || reset_all {
                self.t3 = iso_clip(factor * (BASIC_T3 - 4) + 4 + 7 * self.near, self.t2, self.maxval);
            }
        } else {
            let factor = 256 / (self.maxval + 1);
            if self.t1 == 0 || reset_all {
                self.t1 = iso_clip((BASIC_T1 / factor + 3 * self.near).max(2), self.near + 1, self.maxval);
            }
            if self.t2 == 0 || reset_all {
                self.t2 = iso_clip((BASIC_T2 / factor + 5 * self.near).max(3), self.t1, self.maxval);
            }
            if self.t3 == 0 || reset_all {
                self.t3 = iso_clip((BASIC_T3 / factor + 7 * self.near).max(4), self.t2, self.maxval);
            }
        }

        if self.reset == 0 || reset_all {
            self.reset = 64;
        }
    }

    /// `ff_jpegls_quantize` (jpegls.h).
    fn quantize(&self, v: i32) -> i32 {
        if v == 0 {
            return 0;
        }
        if v < 0 {
            if v <= -self.t3 {
                -4
            } else if v <= -self.t2 {
                -3
            } else if v <= -self.t1 {
                -2
            } else if v < -self.near {
                -1
            } else {
                0
            }
        } else if v <= self.near {
            0
        } else if v < self.t1 {
            1
        } else if v < self.t2 {
            2
        } else if v < self.t3 {
            3
        } else {
            4
        }
    }

    /// `ff_jpegls_downscale_state` (jpegls.h).
    fn downscale(&mut self, q: usize) {
        if self.n[q] == self.reset {
            self.a[q] >>= 1;
            self.b[q] >>= 1;
            self.n[q] >>= 1;
        }
        self.n[q] += 1;
    }

    /// `ff_jpegls_update_state_regular` (jpegls.h).
    fn update_regular(&mut self, q: usize, err: i32) -> i32 {
        let aerr = err.unsigned_abs();
        if aerr > 0xFFFF || aerr > (i32::MAX - self.a[q]) as u32 {
            return -0x10000;
        }
        self.a[q] += aerr as i32;
        let err = err.wrapping_mul(self.twonear);
        self.b[q] = self.b[q].wrapping_add(err);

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

/// `av_log2` for unsigned values: av_log2(0) == 0.
#[inline]
fn av_log2(v: u32) -> i32 {
    if v == 0 { 0 } else { 31 - v.leading_zeros() as i32 }
}

#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let mn = a.min(b).min(c);
    let mx = a.max(b).max(c);
    a + b + c - mn - mx
}

/// `av_clip` (libavutil/common.h).
#[inline]
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// One unescaped restart segment of a scan.
#[derive(Debug, Clone, Copy)]
struct Segment {
    start: usize,
    end: usize,
}

/// Unescaped scan data plus its restart-segment boundaries.
#[derive(Debug, Default)]
struct ScanData {
    buf: Vec<u8>,
    segments: Vec<Segment>,
}

/// MSB-first bit writer used by the JPEG-LS unescaping.
#[derive(Default)]
struct BitWriter {
    buf: Vec<u8>,
    bitpos: usize,
}

impl BitWriter {
    fn put_bits(&mut self, n: u32, val: u32) {
        for i in (0..n).rev() {
            let bit = ((val >> i) & 1) as u8;
            let byte = self.bitpos >> 3;
            if byte >= self.buf.len() {
                self.buf.push(0);
            }
            self.buf[byte] |= bit << (7 - (self.bitpos & 7));
            self.bitpos += 1;
        }
    }

    fn put_bytes(&mut self, data: &[u8]) {
        for &b in data {
            self.put_bits(8, b as u32);
        }
    }

    fn align(&mut self) {
        self.bitpos = (self.bitpos + 7) & !7;
    }

    fn byte_len(&self) -> usize {
        (self.bitpos + 7) >> 3
    }
}

/// Port of the JPEG-LS branch of `ff_mjpeg_unescape_sos` (mjpegdec.c).
///
/// Returns the unescaped segments and the number of input bytes consumed. When
/// the scan ends at a non-restart marker, the marker itself is not consumed
/// (its position is returned so the caller can parse it).
fn unescape_sos(data: &[u8]) -> (ScanData, usize) {
    let mut bw = BitWriter::default();
    let mut segments: Vec<Segment> = Vec::new();
    let mut seg_start = 0usize;
    let mut src = 0usize;
    let mut i = 0usize;

    loop {
        // memchr(ptr, 0xff, buf_end - ptr)
        let ff = match data[i..].iter().position(|&b| b == 0xFF) {
            Some(off) => i + off,
            None => break,
        };
        i = ff;
        // Copy verbatim data before the 0xFF.
        bw.put_bytes(&data[src..i]);

        let mut j = i + 1;
        while j < data.len() && data[j] == 0xFF {
            j += 1;
        }
        if j >= data.len() {
            // Trailing 0xFF fill without a marker code: upstream leaves these
            // bytes to the final verbatim copy.
            break;
        }
        let x = data[j];
        if x < 0x80 {
            // Stuffed bit(s): 0xFF byte followed by an encoded bit.
            bw.put_bits(15, 0x7f80 | x as u32);
            i = j + 1;
            src = i;
        } else if (0xD0..=0xD7).contains(&x) {
            // Restart marker: flush the segment and start a new one.
            bw.align();
            let end = bw.byte_len();
            segments.push(Segment { start: seg_start, end });
            seg_start = end;
            i = j + 1;
            src = i;
        } else {
            // Non-restart marker: stop before it (upstream `ptr -= 2`).
            let marker_pos = j - 1;
            bw.align();
            segments.push(Segment { start: seg_start, end: bw.byte_len() });
            return (ScanData { buf: bw.buf, segments }, marker_pos);
        }
    }

    // Copy remaining verbatim data (includes any trailing 0xFF fill).
    bw.put_bytes(&data[src..]);
    segments.push(Segment { start: seg_start, end: bw.byte_len() });
    let consumed = data.len();
    (ScanData { buf: bw.buf, segments }, consumed)
}

/// MSB-first reader over one restart segment, mirroring `GetBitContext` in
/// checked (`CONFIG_SAFE_BITSTREAM_READER`) mode: bits past the end read as
/// zero padding and the index clamps at `size_in_bits_plus8`.
struct JlsBitReader<'a> {
    data: &'a [u8],
    seg: Segment,
    index: i32,
}

impl<'a> JlsBitReader<'a> {
    fn new(data: &'a [u8], seg: Segment) -> Self {
        Self { data, seg, index: 0 }
    }

    fn set_segment(&mut self, seg: Segment) {
        self.seg = seg;
        self.index = 0;
    }

    fn size_plus8(&self) -> i32 {
        ((self.seg.end - self.seg.start) as i32) * 8 + 8
    }

    /// `get_bits_left`: may go negative by up to 8.
    fn bits_left(&self) -> i32 {
        ((self.seg.end - self.seg.start) as i32) * 8 - self.index
    }

    /// `UPDATE_CACHE` for the big-endian reader. Always provides 32 valid
    /// bits (like the cached bitstream reader's 64-bit cache): the fast
    /// Golomb path below relies on a full window.
    fn cache(&self) -> u32 {
        let byte = self.seg.start + (self.index as usize >> 3);
        let mut word = 0u64;
        for k in 0..5 {
            let p = byte + k;
            let b = if p < self.seg.end { self.data[p] } else { 0 };
            word = (word << 8) | b as u64;
        }
        let s = (self.index & 7) as u32;
        ((word >> (8 - s)) & 0xFFFF_FFFF) as u32
    }

    fn get_bits(&mut self, n: i32) -> u32 {
        if n <= 0 {
            return 0;
        }
        let cache = self.cache();
        let val = if n >= 32 { cache } else { cache >> (32 - n) };
        self.index = (self.index + n).min(self.size_plus8());
        val
    }

    fn get_bits1(&mut self) -> u32 {
        let cache = self.cache();
        let val = cache >> 31;
        self.index = (self.index + 1).min(self.size_plus8());
        val
    }

    fn skip_bits(&mut self, n: i32) {
        self.index = (self.index + n).min(self.size_plus8());
    }
}

/// `get_ur_golomb_jpegls` (golomb.h) for the big-endian, non-cached reader.
fn get_ur_golomb_jpegls(br: &mut JlsBitReader, k: i32, limit: i32, esc_len: i32) -> i32 {
    let buf = br.cache();
    let log = av_log2(buf);

    if log - k >= 1 && 32 - log < limit {
        let v = (buf >> (log - k)).wrapping_add(((30 - log) as u32) << k);
        br.skip_bits(32 + k - log);
        return v as i32;
    }

    let mut i = 0i32;
    while i < limit {
        if br.get_bits1() != 0 {
            break;
        }
        if br.bits_left() <= 0 {
            break;
        }
        i += 1;
    }

    if i < limit - 1 {
        let v = br.get_bits(k);
        ((i << k) as u32).wrapping_add(v) as i32
    } else if esc_len != 0 && i == limit - 1 {
        br.get_bits(esc_len) as i32 + 1
    } else {
        -1
    }
}

/// `ls_get_code_regular` (jpeglsdec.c).
fn ls_get_code_regular(br: &mut JlsBitReader, state: &mut JlsState, q: usize) -> i32 {
    let mut k = 0i32;
    // k is bounded by the state magnitudes; the u64 compare avoids overflow.
    while k < 31 && ((state.n[q] as u64) << k) < state.a[q] as u64 {
        k += 1;
    }

    let mut ret = get_ur_golomb_jpegls(br, k, state.limit, state.qbpp);

    // decode mapped error
    if ret & 1 != 0 {
        ret = -((ret + 1) >> 1);
    } else {
        ret >>= 1;
    }

    // for NEAR=0, k=0 and 2*B[Q] <= -N[Q] the mapping is reversed
    if state.near == 0 && k == 0 && 2 * state.b[q] <= -state.n[q] {
        ret = -(ret + 1);
    }

    state.update_regular(q, ret)
}

/// `ls_get_code_runterm` (jpeglsdec.c).
fn ls_get_code_runterm(br: &mut JlsBitReader, state: &mut JlsState, ritype: i32, limit_add: i32) -> i32 {
    let q = 365 + ritype as usize;

    let mut temp = state.a[q];
    if ritype != 0 {
        temp += state.n[q] >> 1;
    }

    let mut k = 0i32;
    while k < 31 && ((state.n[q] as u64) << k) < temp as u64 {
        k += 1;
    }

    let mut ret = get_ur_golomb_jpegls(br, k, state.limit - limit_add - 1, state.qbpp);
    if ret < 0 {
        return -0x10000;
    }

    // decode mapped error
    let mut map = 0i32;
    if k == 0 && (ritype != 0 || ret != 0) && 2 * state.b[q] < state.n[q] {
        map = 1;
    }

    ret += ritype + map;
    if ret & 1 != 0 {
        ret = map - ((ret + 1) >> 1);
        state.b[q] += 1;
    } else {
        ret >>= 1;
    }

    if ret.unsigned_abs() > 0xFFFF {
        return -0x10000;
    }
    // update state
    state.a[q] += ret.unsigned_abs() as i32 - ritype;
    ret = ret.wrapping_mul(state.twonear);
    state.downscale(q);

    ret
}

/// `ls_decode_line` (jpeglsdec.c) for 8-bit samples.
///
/// `last` is the previous line (offsets are absolute, `comp` selects the
/// component), `dst` is the current line, `w` the packed line width in samples,
/// `stride` the interleave stride and `comp` the component offset.
#[allow(clippy::too_many_arguments)]
fn ls_decode_line(
    state: &mut JlsState,
    br: &mut JlsBitReader,
    last: &[u8],
    dst: &mut [u8],
    last2: i32,
    w: usize,
    stride: usize,
    comp: usize,
) -> Result<(), i32> {
    let mut x = 0usize;

    while x < w {
        if br.bits_left() <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        // compute gradients
        let ra = if x > 0 { dst[comp + x - stride] as i32 } else { last[comp + x] as i32 };
        let rb = last[comp + x] as i32;
        let rc = if x > 0 { last[comp + x - stride] as i32 } else { last2 };
        let rd = if x >= w - stride { last[comp + x] as i32 } else { last[comp + x + stride] as i32 };
        let d0 = rd - rb;
        let d1 = rb - rc;
        let d2 = rc - ra;

        let mut pred: i32;

        if d0.abs() <= state.near && d1.abs() <= state.near && d2.abs() <= state.near {
            // run mode
            while br.get_bits1() != 0 {
                let letri = LOG2_RUN[state.run_index[comp] as usize] as usize;
                let mut r = 1usize << letri;
                if x + r * stride > w {
                    r = (w - x) / stride;
                }
                for _ in 0..r {
                    dst[comp + x] = ra as u8;
                    x += stride;
                }
                // if EOL reached, stop decoding
                if r != 1usize << letri {
                    return Ok(());
                }
                if state.run_index[comp] < 31 {
                    state.run_index[comp] += 1;
                }
                if x + stride > w {
                    return Ok(());
                }
            }

            // decode aborted run
            let rbits = LOG2_RUN[state.run_index[comp] as usize] as i32;
            let mut r = if rbits > 0 { br.get_bits(rbits) as usize } else { 0 };
            if x + r * stride > w {
                r = (w - x) / stride;
            }
            for _ in 0..r {
                dst[comp + x] = ra as u8;
                x += stride;
            }

            if x >= w {
                return Err(AVERROR_INVALIDDATA);
            }

            // decode run termination value
            let rb = last[comp + x] as i32;
            let ritype = if (ra - rb).abs() <= state.near { 1 } else { 0 };
            let err = ls_get_code_runterm(br, state, ritype, LOG2_RUN[state.run_index[comp] as usize] as i32);
            if state.run_index[comp] > 0 {
                state.run_index[comp] -= 1;
            }

            if state.near != 0 && ritype != 0 {
                pred = ra + err;
            } else if rb < ra {
                pred = rb - err;
            } else {
                pred = rb + err;
            }
        } else {
            // regular mode
            let context_raw =
                state.quantize(d0) * 81 + state.quantize(d1) * 9 + state.quantize(d2);
            pred = mid_pred(ra, ra + rb - rc, rb);

            let (context, sign) = if context_raw < 0 {
                (-context_raw as usize, true)
            } else {
                (context_raw as usize, false)
            };

            let err;
            if sign {
                pred = av_clip(pred - state.c[context], 0, state.maxval);
                err = -ls_get_code_regular(br, state, context);
            } else {
                pred = av_clip(pred + state.c[context], 0, state.maxval);
                err = ls_get_code_regular(br, state, context);
            }

            // we have to do something more for near-lossless coding
            pred = pred.wrapping_add(err);
        }

        if state.near != 0 {
            if pred < -state.near {
                pred += state.range * state.twonear;
            } else if pred > state.maxval + state.near {
                pred -= state.range * state.twonear;
            }
            pred = av_clip(pred, 0, state.maxval);
        }

        pred &= state.maxval;
        dst[comp + x] = pred as u8;
        x += stride;
    }

    Ok(())
}

/// `ff_mjpeg_should_restart` (mjpegdec.h).
fn should_restart(restart_count: &mut i32, restart_interval: i32) -> bool {
    let mut restart = false;
    if restart_interval != 0 {
        if *restart_count <= 0 {
            *restart_count = restart_interval;
            restart = true;
        }
        *restart_count -= 1;
    } else if *restart_count < 0 {
        *restart_count = 0;
        restart = true;
    }
    restart
}

#[derive(Debug, Clone)]
struct CompInfo {
    id: u8,
}

/// Per-scan SOS parameters.
#[derive(Debug, Clone)]
struct ScanHeader {
    near: i32,
    ilv: i32,
    point_transform: i32,
}

/// JPEG-LS coding parameters from LSE type 1 (or their defaults). They live in
/// the decoder context upstream, so LSE may appear before or after SOF.
#[derive(Debug, Clone, Default)]
struct JlsParams {
    maxval: i32,
    t1: i32,
    t2: i32,
    t3: i32,
    reset: i32,
}

/// `ff_jpegls_decode_lse` type 1 (coding parameters). Palette types 2/3
/// require PAL8 output and are rejected; type 4 ("oversize image") is not
/// implemented upstream either.
fn parse_lse(seg: &[u8], params: &mut JlsParams) -> Result<(), i32> {
    let id = *seg.first().ok_or(AVERROR_INVALIDDATA)?;
    match id {
        1 => {
            // Upstream: len (including the 2-byte length field) < 13.
            if seg.len() < 11 {
                return Err(AVERROR_INVALIDDATA);
            }
            params.maxval = u16::from_be_bytes([seg[1], seg[2]]) as i32;
            params.t1 = u16::from_be_bytes([seg[3], seg[4]]) as i32;
            params.t2 = u16::from_be_bytes([seg[5], seg[6]]) as i32;
            params.t3 = u16::from_be_bytes([seg[7], seg[8]]) as i32;
            params.reset = u16::from_be_bytes([seg[9], seg[10]]) as i32;
            Ok(())
        }
        2 | 3 => Err(AVERROR_PATCHWELCOME),
        4 => Err(AVERROR_PATCHWELCOME),
        _ => Err(AVERROR_INVALIDDATA),
    }
}

struct JlsFrame {
    width: usize,
    height: usize,
    bits: i32,
    comps: Vec<CompInfo>,
    picture: Vec<u8>,
    linesize: usize,
    cur_scan: i32,
    got_scan: bool,
    total_decoded_height: i64,
}

impl JlsFrame {
    fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            bits: 0,
            comps: Vec::new(),
            picture: Vec::new(),
            linesize: 0,
            cur_scan: 0,
            got_scan: false,
            total_decoded_height: 0,
        }
    }

    /// `ff_mjpeg_decode_sof` for SOF55 (JPEG-LS subset).
    fn parse_sof(&mut self, seg: &[u8]) -> Result<(), i32> {
        if seg.len() < 6 {
            return Err(AVERROR_INVALIDDATA);
        }
        let bits = seg[0] as i32;
        if !(1..=16).contains(&bits) {
            return Err(AVERROR_INVALIDDATA);
        }
        let height = u16::from_be_bytes([seg[1], seg[2]]) as i32;
        let width = u16::from_be_bytes([seg[3], seg[4]]) as i32;
        let nb_components = seg[5] as usize;
        if nb_components == 0 || nb_components > 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        // Upstream supports <=8 bits for multi-component and 16-bit gray.
        if bits > 8 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if seg.len() != 6 + 3 * nb_components {
            return Err(AVERROR_INVALIDDATA);
        }
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut comps = Vec::with_capacity(nb_components);
        let mut h_max = 1usize;
        let mut v_max = 1usize;
        for i in 0..nb_components {
            let b = 6 + i * 3;
            let id = seg[b];
            let h = (seg[b + 1] >> 4) as usize;
            let v = (seg[b + 1] & 0x0F) as usize;
            if h == 0 || v == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            h_max = h_max.max(h);
            v_max = v_max.max(v);
            comps.push(CompInfo { id });
        }
        if h_max > 1 || v_max > 1 {
            // "Subsampling in JPEG-LS"
            return Err(AVERROR_PATCHWELCOME);
        }
        if nb_components != 1 && nb_components != 3 {
            // Upstream: only 1 (GRAY8/PAL8/GRAY16) and 3 (RGB24) for JPEG-LS.
            return Err(AVERROR_PATCHWELCOME);
        }

        let stride = if nb_components > 1 { 3 } else { 1 };
        let linesize = (width as usize)
            .checked_mul(stride)
            .ok_or(AVERROR_INVALIDDATA)?;
        let total = linesize
            .checked_mul(height as usize)
            .filter(|&t| t <= MAX_PICTURE_BYTES)
            .ok_or(AVERROR_INVALIDDATA)?;

        self.width = width as usize;
        self.height = height as usize;
        self.bits = bits;
        self.comps = comps;
        self.linesize = linesize;
        self.picture = vec![0u8; total];
        self.cur_scan = 0;
        self.got_scan = false;
        self.total_decoded_height = 0;
        Ok(())
    }

    /// SOS header parsing (`ff_mjpeg_decode_sos` for JPEG-LS).
    fn parse_sos(&self, seg: &[u8]) -> Result<ScanHeader, i32> {
        if seg.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let ns = seg[0] as usize;
        if ns == 0 || ns > 4 {
            return Err(AVERROR_PATCHWELCOME);
        }
        // mjpeg_parse_len returns the length minus the 2 length bytes; the
        // JPEG-LS SOS layout adds the 3 NEAR/ILV/AhAl bytes.
        if seg.len() != 4 + 2 * ns {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..ns {
            let id = seg[1 + i * 2];
            let td = seg[2 + i * 2] >> 4;
            let ta = seg[2 + i * 2] & 0x0F;
            if td >= 4 || ta >= 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            // The scan component must exist in the frame. Like upstream's
            // JPEG-LS path, the ILV=0 plane is chosen from the scan counter,
            // not from this id.
            if !self.comps.iter().any(|c| c.id == id) {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        let tail = 1 + ns * 2;
        let near = seg[tail] as i32;
        let ilv = seg[tail + 1] as i32;
        let point_transform = (seg[tail + 2] & 0x0F) as i32;
        Ok(ScanHeader { near, ilv, point_transform })
    }

    /// `ff_jpegls_decode_picture` for one SOS scan.
    fn decode_scan(
        &mut self,
        hdr: &ScanHeader,
        scan: &ScanData,
        restart_interval: i32,
        params: &JlsParams,
    ) -> Result<(), i32> {
        let bits = self.bits;
        let nb_components = self.comps.len();
        let stride = if nb_components > 1 { 3 } else { 1 };

        self.cur_scan += 1;

        let off;
        match hdr.ilv {
            0 => {
                if self.cur_scan > nb_components as i32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                off = (self.cur_scan - 1).clamp(0, stride as i32 - 1) as usize;
            }
            1 => off = 0,
            2 => {
                // "Sample interleaved images"
                return Err(AVERROR_PATCHWELCOME);
            }
            _ => {
                // "Unknown interleaved images"
                return Err(AVERROR_PATCHWELCOME);
            }
        }

        // Bound the total JPEG-LS work per packet like upstream does.
        if self.total_decoded_height > self.height as i64 * 2 * 4 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut state = JlsState::new();
        // initialize JPEG-LS state from JPEG parameters
        state.near = hdr.near;
        state.bpp = if bits < 2 { 2 } else { bits };
        state.maxval = params.maxval;
        state.t1 = params.t1;
        state.t2 = params.t2;
        state.t3 = params.t3;
        state.reset = params.reset;
        state.reset_coding_parameters(false);

        // Testing parameters here, we cannot test in LSE or SOF because
        // these interdepend and are allowed in either order.
        if state.maxval >= (1 << state.bpp)
            || state.t1 > state.t2
            || state.t2 > state.t3
            || state.t3 > state.maxval
            || state.reset > 255.max(state.maxval)
        {
            return Err(AVERROR_INVALIDDATA);
        }

        let shift = hdr.point_transform + if bits <= 8 { 8 - bits } else { 16 - bits };
        if shift >= 16 {
            return Err(AVERROR_INVALIDDATA);
        }

        let seg0 = *scan.segments.first().unwrap_or(&Segment { start: 0, end: 0 });
        let mut br = JlsBitReader::new(&scan.buf, seg0);
        let zero = vec![0u8; self.linesize];
        let mut last = zero.clone();
        let mut t = 0i32;
        let mut rc = [0i32; 3];
        let mut restart_count = -1i32;
        let mut seg_idx = 0usize;
        let mut restart_events = 0usize;

        for y in 0..self.height {
            if should_restart(&mut restart_count, restart_interval) {
                if restart_events > 0 {
                    if seg_idx + 1 < scan.segments.len() {
                        seg_idx += 1;
                    }
                    br.set_segment(scan.segments[seg_idx]);
                }
                restart_events += 1;
                state.init_state();
                last = zero.clone();
                t = 0;
                rc = [0; 3];
            }

            let row = y * self.linesize;
            if hdr.ilv == 0 {
                ls_decode_line(
                    &mut state,
                    &mut br,
                    &last,
                    &mut self.picture[row..row + self.linesize],
                    t,
                    self.linesize,
                    stride,
                    off,
                )?;
                t = last[off] as i32;
            } else {
                for j in 0..stride {
                    ls_decode_line(
                        &mut state,
                        &mut br,
                        &last,
                        &mut self.picture[row..row + self.linesize],
                        rc[j],
                        self.linesize,
                        stride,
                        j,
                    )?;
                    rc[j] = last[j] as i32;
                }
            }
            last.copy_from_slice(&self.picture[row..row + self.linesize]);
        }

        self.total_decoded_height += self.height as i64;
        self.got_scan = true;

        if shift != 0 {
            // point transform / normalization, as in ff_jpegls_decode_picture
            for y in 0..self.height {
                let row = &mut self.picture[y * self.linesize..(y + 1) * self.linesize];
                let mut x = off;
                while x < self.linesize {
                    row[x] = (row[x] as u32).wrapping_shl(shift as u32) as u8;
                    x += stride;
                }
            }
        }

        Ok(())
    }

    fn into_avframe(self) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.width = self.width as i32;
        frame.height = self.height as i32;
        if self.comps.len() == 1 {
            frame.format = AV_PIX_FMT_GRAY8;
        } else {
            frame.format = AV_PIX_FMT_RGB24;
        }
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.picture));
        frame.linesize[0] = self.linesize as i32;
        frame
    }
}

pub struct JpegLsDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
}

impl Default for JpegLsDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl JpegLsDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self { queue: VecDeque::new(), flushed: false, par: None }
    }

    fn decode_frame(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut frame: Option<JlsFrame> = None;
        let mut params = JlsParams::default();
        let mut restart_interval = 0i32;
        let mut pos = 2usize;

        while pos + 1 < data.len() {
            // find next marker
            if data[pos] != 0xFF {
                match data[pos..].iter().position(|&b| b == 0xFF) {
                    Some(off) => pos += off,
                    None => break,
                }
                continue;
            }
            let mut m = pos + 1;
            while m < data.len() && data[m] == 0xFF {
                m += 1;
            }
            if m >= data.len() {
                break;
            }
            let marker = data[m];
            pos = m + 1;

            match marker {
                0x00 | 0x01 | 0xD0..=0xD7 | 0xD8 => continue,
                0xD9 => break, // EOI
                _ => {}
            }

            if pos + 2 > data.len() {
                break;
            }
            let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
            if len < 2 {
                break;
            }
            let seg_end = (pos + len).min(data.len());
            let seg = &data[pos + 2..seg_end];

            match marker {
                0xF7 => {
                    // SOF55
                    let f = frame.get_or_insert_with(JlsFrame::new);
                    f.parse_sof(seg)?;
                }
                0xF8 => {
                    // LSE (coding parameters live in the decoder context and
                    // may appear before or after SOF)
                    parse_lse(seg, &mut params)?;
                }
                0xDD => {
                    // DRI
                    if len != 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as i32;
                }
                0xDA => {
                    // SOS
                    let f = frame.as_mut().ok_or(AVERROR_INVALIDDATA)?;
                    let hdr = f.parse_sos(seg)?;
                    let scan_start = seg_end;
                    let (scan, scan_end) = unescape_sos(&data[scan_start..]);
                    f.decode_scan(&hdr, &scan, restart_interval, &params)?;
                    pos = scan_start + scan_end;
                    continue;
                }
                _ => {}
            }
            pos = seg_end;
        }

        let f = frame.ok_or(AVERROR_INVALIDDATA)?;
        if !f.got_scan {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(f.into_avframe())
    }
}

impl Decoder for JpegLsDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let f = self.decode_frame(pkt.data())?;
                self.queue.push_back(f);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_JPEGLS
    }

    fn name(&self) -> &'static str {
        "jpegls"
    }
}
