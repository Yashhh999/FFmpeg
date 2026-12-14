//! Baseline JPEG (MJPEG) encoder - Annex K standard tables, 4:2:0.
//!
//! Mirror image of `mjpeg.rs` (the decoder): same `jpeg_tables`
//! quantisation/Huffman constants, same zigzag order
//! (`ZIGZAG[k]` maps scan position `k` to the natural raster index),
//! same 4:2:0 MCU interleave (Y blocks top-left, top-right,
//! bottom-left, bottom-right, then Cb, then Cr), and a direct-float
//! separable FDCT that is the exact transpose of the decoder's
//! float IDCT. Pixel-exact agreement with FFmpeg's integer FDCT is
//! not attempted; the output is a valid baseline JPEG stream that
//! any conforming decoder (FFmpeg, `MjpegDecoder`) reads back.
//!
//! Quantisation-table scaling choice: the libjpeg/IJG Annex K
//! `jpeg_quality_scaling` mapping (quality 1..=100, 50 = the
//! unscaled Annex K base tables, scaled entry =
//! `(base*scale + 50)/100` clamped to 1..=255), *not* FFmpeg
//! mjpegenc's qscale-to-quantiser mapping. The IJG mapping gives
//! the public `quality` knob the semantics users expect from
//! JPEG libraries and is a pure function of quality alone.
//!
//! Input is `yuvj420p` (full range, samples used as-is) or
//! `yuv420p` (limited range, converted to full range first:
//! Y `(v-16)*255/219`, chroma `128 + (v-128)*255/224`, rounded and
//! clamped - the usual limited-to-full-range level shift).

use crate::jpeg_tables::*;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::*;
use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// Quantisation tables (IJG Annex K scaling)
// ---------------------------------------------------------------------------

/// libjpeg `jpeg_quality_scaling`: percent scale for a quality in 1..=100.
fn quality_scale(quality: u8) -> i32 {
    let q = i32::from(quality.clamp(1, 100));
    if q < 50 {
        5000 / q
    } else {
        200 - q * 2
    }
}

/// Scale a base table: `(base*scale + 50)/100` clamped to 1..=255.
fn scale_quant_table(base: &[u16; 64], quality: u8) -> [u16; 64] {
    let scale = quality_scale(quality);
    let mut out = [0u16; 64];
    for (i, &b) in base.iter().enumerate() {
        let v = (i32::from(b) * scale + 50) / 100;
        out[i] = v.clamp(1, 255) as u16;
    }
    out
}

// ---------------------------------------------------------------------------
// Huffman encoding tables (canonical codes built from the Annex K BITS/VAL
// arrays in `jpeg_tables`, exactly as the decoder interprets them)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct HuffEnc {
    code: [u32; 256],
    len: [u8; 256],
}

impl Default for HuffEnc {
    fn default() -> Self {
        Self {
            code: [0; 256],
            len: [0; 256],
        }
    }
}

impl HuffEnc {
    fn build(bits: &[u8], vals: &[u8]) -> Self {
        let mut t = HuffEnc::default();
        let mut code: u32 = 0;
        let mut val_idx = 0usize;
        // In `jpeg_tables` the BITS arrays are indexed by length+1:
        // bits[len + 1] is the number of codes of `len` bits (indices
        // 0..=1 are padding; e.g. DC_LUM_BITS[3] = 1 is the single
        // 2-bit code). This matches the Annex K DHT segment counts
        // for lengths 1..=16, which are bits[2..18].
        for len in 1..=16usize {
            let count = if len + 1 < bits.len() {
                bits[len + 1] as usize
            } else {
                0
            };
            for _ in 0..count {
                if val_idx < vals.len() {
                    let sym = vals[val_idx] as usize;
                    t.code[sym] = code;
                    t.len[sym] = len as u8;
                }
                val_idx += 1;
                code += 1;
            }
            code <<= 1;
        }
        t
    }

    #[inline]
    fn emit(&self, w: &mut BitWriter, sym: u8) {
        let l = self.len[sym as usize];
        if l > 0 {
            w.put_bits(self.code[sym as usize], u32::from(l));
        }
    }
}

// ---------------------------------------------------------------------------
// Entropy bit writer (MSB-first, 0xFF00 stuffing, 1-bit padding)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct BitWriter {
    out: Vec<u8>,
    buf: u32,
    nbits: u32,
}

impl BitWriter {
    fn push_byte(&mut self, b: u8) {
        self.out.push(b);
        if b == 0xFF {
            self.out.push(0x00);
        }
    }

    fn put_bits(&mut self, val: u32, n: u32) {
        if n == 0 {
            return;
        }
        debug_assert!(n <= 16);
        self.buf = (self.buf << n) | (val & ((1u32 << n) - 1));
        self.nbits += n;
        while self.nbits >= 8 {
            self.nbits -= 8;
            let byte = ((self.buf >> self.nbits) & 0xFF) as u8;
            self.push_byte(byte);
            if self.nbits == 0 {
                self.buf = 0;
            } else {
                self.buf &= (1u32 << self.nbits) - 1;
            }
        }
    }

    /// Pad to a byte boundary with 1 bits (JPEG pad convention).
    fn flush(&mut self) {
        if self.nbits > 0 {
            let pad = 8 - self.nbits;
            let byte = (((self.buf << pad) | ((1u32 << pad) - 1)) & 0xFF) as u8;
            self.push_byte(byte);
            self.buf = 0;
            self.nbits = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// FDCT (direct float, transpose of the decoder's IDCT) + quantisation
// ---------------------------------------------------------------------------

fn fdct_quantize(centered: &[i32; 64], quant_nat: &[u16; 64]) -> [i32; 64] {
    // cos_table[spatial][freq] = cos((2*spatial+1)*freq*pi/16)
    let mut cos_table = [[0f32; 8]; 8];
    for s in 0..8 {
        for f in 0..8 {
            cos_table[s][f] = (((2 * s + 1) as f32 * f as f32 * std::f32::consts::PI) / 16.0).cos();
        }
    }
    let cu = |f: usize| {
        if f == 0 {
            std::f32::consts::FRAC_1_SQRT_2
        } else {
            1.0f32
        }
    };

    // Vertical pass: tmp[v][x] = 0.5 * sum_y Cv * a[y][x] * cos((2y+1)v*pi/16)
    let mut tmp = [0f32; 64];
    for v in 0..8 {
        for x in 0..8 {
            let mut s = 0f32;
            for y in 0..8 {
                s += cu(v) * centered[y * 8 + x] as f32 * cos_table[y][v];
            }
            tmp[v * 8 + x] = s * 0.5;
        }
    }
    // Horizontal pass + quantise: F[v][u] = 0.5 * sum_x Cu * tmp[v][x] * cos(...)
    let mut out = [0i32; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut s = 0f32;
            for x in 0..8 {
                s += cu(u) * tmp[v * 8 + x] * cos_table[x][u];
            }
            let coeff = (s * 0.5).round();
            let idx = v * 8 + u;
            let q = f32::from(quant_nat[idx]);
            let mut vq = (coeff / q) as i32;
            // Keep magnitudes inside the standard Huffman symbol sets:
            // DC categories reach 11 (diff of two <=1024..1023 values),
            // AC sizes reach 10 (|value| <= 1023).
            if idx == 0 {
                vq = vq.clamp(-1024, 1023);
            } else {
                vq = vq.clamp(-1023, 1023);
            }
            out[idx] = vq;
        }
    }
    out
}

/// Number of bits needed for `abs(v)` (JPEG SSSS category); 0 for v == 0.
#[inline]
fn category(v: i32) -> u32 {
    let a = v.unsigned_abs();
    if a == 0 {
        0
    } else {
        32 - a.leading_zeros()
    }
}

/// Magnitude bits for a JPEG EXTEND-coded value of `size` bits.
#[inline]
fn magnitude_bits(v: i32, size: u32) -> u32 {
    if size == 0 {
        0
    } else if v >= 0 {
        v as u32
    } else {
        (v + ((1i32 << size) - 1)) as u32
    }
}

fn encode_block(
    w: &mut BitWriter,
    dc_pred: &mut i32,
    quant_nat: [i32; 64],
    dc_tab: &HuffEnc,
    ac_tab: &HuffEnc,
) {
    // DC, in zigzag scan position 0 (identical to natural index 0).
    let dc = quant_nat[0];
    let diff = dc - *dc_pred;
    *dc_pred = dc;
    let size = category(diff);
    dc_tab.emit(w, size as u8);
    if size > 0 {
        w.put_bits(magnitude_bits(diff, size), size);
    }

    // AC in zigzag order.
    let mut run: usize = 0;
    for k in 1..64usize {
        let val = quant_nat[ZIGZAG[k]];
        if val == 0 {
            run += 1;
            continue;
        }
        while run >= 16 {
            ac_tab.emit(w, 0xF0); // ZRL
            run -= 16;
        }
        let ssize = category(val);
        let rs = ((run << 4) | ssize as usize) as u8;
        ac_tab.emit(w, rs);
        w.put_bits(magnitude_bits(val, ssize), ssize);
        run = 0;
    }
    if run > 0 {
        ac_tab.emit(w, 0x00); // EOB
    }
}

// ---------------------------------------------------------------------------
// Level shift / sample access
// ---------------------------------------------------------------------------

fn div_round(num: i32, den: i32) -> i32 {
    if num >= 0 {
        (num + den / 2) / den
    } else {
        -((-num + den / 2) / den)
    }
}

/// Sample converted to the full-range 0..=255 sample JPEG stores.
/// `limited` = yuv420p input; otherwise yuvj420p samples pass through.
#[inline]
fn to_full_sample(v: u8, is_chroma: bool, limited: bool) -> i32 {
    if !limited {
        i32::from(v)
    } else if is_chroma {
        (128 + div_round((i32::from(v) - 128) * 255, 224)).clamp(0, 255)
    } else {
        div_round((i32::from(v) - 16) * 255, 219).clamp(0, 255)
    }
}

struct PlaneView<'a> {
    data: &'a [u8],
    stride: usize,
    width: i32,
    height: i32,
}

/// Fetch an 8x8 block of centred samples with edge replication.
fn gather_block(plane: &PlaneView, bx: i32, by: i32, is_chroma: bool, limited: bool) -> [i32; 64] {
    let mut block = [0i32; 64];
    for y in 0..8 {
        let sy = (by + y as i32).clamp(0, (plane.height.max(1) - 1).max(0));
        for x in 0..8 {
            let sx = (bx + x as i32).clamp(0, (plane.width.max(1) - 1).max(0));
            let off = sy as usize * plane.stride + sx as usize;
            let v = if off < plane.data.len() {
                plane.data[off]
            } else {
                128
            };
            block[y as usize * 8 + x as usize] = to_full_sample(v, is_chroma, limited) - 128;
        }
    }
    block
}

// ---------------------------------------------------------------------------
// Segment writers
// ---------------------------------------------------------------------------

fn write_segment(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
    out.push(0xFF);
    out.push(marker);
    let len = (payload.len() + 2) as u16;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(payload);
}

fn write_dqt(out: &mut Vec<u8>, lum: &[u16; 64], chr: &[u16; 64]) {
    let mut payload = Vec::with_capacity(130);
    for (tq, tab) in [(0u8, lum), (1u8, chr)] {
        payload.push(tq);
        // DQT stores quantisers in zigzag order (what the decoder
        // consumes as qtab[k] for scan position k).
        for k in 0..64 {
            payload.push(tab[ZIGZAG[k]] as u8);
        }
    }
    write_segment(out, 0xDB, &payload);
}

fn write_dht(out: &mut Vec<u8>, class_id: u8, bits: &[u8], vals: &[u8]) {
    let mut payload = Vec::with_capacity(1 + 16 + vals.len());
    payload.push(class_id);
    // DHT stores counts for code lengths 1..=16; in `jpeg_tables`
    // those live at bits[len + 1] (see HuffEnc::build).
    for len in 1..=16usize {
        payload.push(if len + 1 < bits.len() {
            bits[len + 1]
        } else {
            0
        });
    }
    payload.extend_from_slice(vals);
    write_segment(out, 0xC4, &payload);
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

/// Baseline JPEG encoder (MJPEG still pictures, 4:2:0 only).
///
/// `encode(frame)` returns one complete JPEG stream
/// (SOI .. EOI) for a `yuvj420p`/`yuv420p` [`AVFrame`], or an empty
/// vector for an unsupported/invalid frame; see
/// [`JpegEncoder::try_encode`] for the checked variant. The
/// [`Encoder`] trait adapter queues packets sharing pts with the
/// source frame.
#[derive(Debug)]
pub struct JpegEncoder {
    /// IJG quality in 1..=100 (values are clamped).
    pub quality: u8,
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
}

/// Alias matching the codec name used by [`crate::MjpegDecoder`].
pub type MjpegEncoder = JpegEncoder;

impl Default for JpegEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl JpegEncoder {
    /// Encoder at the default quality of 90.
    #[must_use]
    pub fn new() -> Self {
        Self::with_quality(90)
    }

    /// Encoder at the given IJG quality (1..=100; clamped).
    #[must_use]
    pub fn with_quality(quality: u8) -> Self {
        Self {
            quality: quality.clamp(1, 100),
            par: None,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    /// Alias for [`JpegEncoder::with_quality`].
    #[must_use]
    pub fn new_with_quality(quality: u8) -> Self {
        Self::with_quality(quality)
    }

    /// Set the IJG quality (clamped to 1..=100).
    pub fn set_quality(&mut self, quality: u8) {
        self.quality = quality.clamp(1, 100);
    }

    /// Encode one frame; empty vector on invalid/unsupported input.
    #[must_use]
    pub fn encode(&self, frame: &AVFrame) -> Vec<u8> {
        self.try_encode(frame).unwrap_or_default()
    }

    /// Checked variant of [`JpegEncoder::encode`].
    pub fn try_encode(&self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let w = frame.width;
        let h = frame.height;
        if w <= 0 || h <= 0 || w > 0xFFFF || h > 0xFFFF {
            return Err(AVERROR_INVALIDDATA);
        }
        // yuvj420p = full range; yuv420p = limited range (level shift).
        // Any other/unspecified format with planes present is treated
        // as full range so minimally-initialised frames still encode.
        let limited = frame.format == AV_PIX_FMT_YUV420P;
        let cw = (w + 1) / 2;
        let ch = (h + 1) / 2;
        let plane_dims = [(w, h), (cw, ch), (cw, ch)];
        let mut planes: Vec<PlaneView> = Vec::with_capacity(3);
        for (i, &(pw, ph)) in plane_dims.iter().enumerate() {
            let data = frame.plane(i);
            if data.is_empty() {
                return Err(AVERROR_INVALIDDATA);
            }
            let ls = frame.linesize[i].unsigned_abs() as usize;
            let stride = if ls >= pw as usize && ls > 0 {
                ls
            } else {
                pw as usize
            };
            planes.push(PlaneView {
                data,
                stride,
                width: pw,
                height: ph,
            });
        }

        let quality = self.quality.clamp(1, 100);
        let lum_q = scale_quant_table(&STD_LUM_Q, quality);
        let chr_q = scale_quant_table(&STD_CHR_Q, quality);

        let dc_lum = HuffEnc::build(DC_LUM_BITS, DC_VAL);
        let dc_chr = HuffEnc::build(DC_CHR_BITS, DC_VAL);
        let ac_lum = HuffEnc::build(AC_LUM_BITS, AC_LUM_VAL);
        let ac_chr = HuffEnc::build(AC_CHR_BITS, AC_CHR_VAL);

        let mut out: Vec<u8> = Vec::new();
        // SOI
        out.extend_from_slice(&[0xFF, 0xD8]);
        // APP0 JFIF
        write_segment(
            &mut out,
            0xE0,
            &[b'J', b'F', b'I', b'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0],
        );
        // DQT
        write_dqt(&mut out, &lum_q, &chr_q);
        // SOF0 (baseline)
        {
            let mut p = Vec::with_capacity(15);
            p.push(8); // sample precision
            p.extend_from_slice(&(h as u16).to_be_bytes());
            p.extend_from_slice(&(w as u16).to_be_bytes());
            p.push(3); // components
            p.extend_from_slice(&[1, 0x22, 0]); // Y  2x2, tq 0
            p.extend_from_slice(&[2, 0x11, 1]); // Cb 1x1, tq 1
            p.extend_from_slice(&[3, 0x11, 1]); // Cr 1x1, tq 1
            write_segment(&mut out, 0xC0, &p);
        }
        // DHT (standard Annex K tables)
        write_dht(&mut out, 0x00, DC_LUM_BITS, DC_VAL);
        write_dht(&mut out, 0x01, DC_CHR_BITS, DC_VAL);
        write_dht(&mut out, 0x10, AC_LUM_BITS, AC_LUM_VAL);
        write_dht(&mut out, 0x11, AC_CHR_BITS, AC_CHR_VAL);
        // SOS
        {
            let mut p = Vec::with_capacity(10);
            p.push(3);
            p.extend_from_slice(&[1, 0x00]); // Y:  DC0/AC0
            p.extend_from_slice(&[2, 0x11]); // Cb: DC1/AC1
            p.extend_from_slice(&[3, 0x11]); // Cr: DC1/AC1
            p.extend_from_slice(&[0, 63, 0]); // Ss, Se, Ah/Al
            write_segment(&mut out, 0xDA, &p);
        }

        // Entropy-coded scan, MCU interleave matching the decoder.
        let mut bw = BitWriter::default();
        let mut dc_pred = [0i32; 3];
        let mcus_x = (w + 15) / 16;
        let mcus_y = (h + 15) / 16;
        for my in 0..mcus_y {
            for mx in 0..mcus_x {
                // Y: four blocks, (vy, hx) row-major.
                for vy in 0..2 {
                    for hx in 0..2 {
                        let bx = mx * 16 + hx * 8;
                        let by = my * 16 + vy * 8;
                        let block = gather_block(&planes[0], bx, by, false, limited);
                        let q = fdct_quantize(&block, &lum_q);
                        encode_block(&mut bw, &mut dc_pred[0], q, &dc_lum, &ac_lum);
                    }
                }
                // Cb, Cr: one block each.
                for ci in 1..3usize {
                    let bx = mx * 8;
                    let by = my * 8;
                    let block = gather_block(&planes[ci], bx, by, true, limited);
                    let q = fdct_quantize(&block, &chr_q);
                    encode_block(&mut bw, &mut dc_pred[ci], q, &dc_chr, &ac_chr);
                }
            }
        }
        bw.flush();
        out.extend_from_slice(&bw.out);
        // EOI
        out.extend_from_slice(&[0xFF, 0xD9]);
        Ok(out)
    }
}

impl Encoder for JpegEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                let data = self.try_encode(f)?;
                if data.is_empty() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = pkt_flag::KEY;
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
        AV_CODEC_ID_MJPEG
    }

    fn name(&self) -> &'static str {
        "mjpeg"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mjpeg::MjpegDecoder;
    use rustmpeg_codec_core::traits::Decoder as _;

    fn gradient_frame(w: i32, h: i32, format: i32) -> AVFrame {
        let (wu, hu) = (((w + 1) / 2) as usize, ((h + 1) / 2) as usize);
        let mut y = vec![0u8; (w * h) as usize];
        for row in 0..h as usize {
            for col in 0..w as usize {
                y[row * w as usize + col] =
                    (32 + col * 160 / w.max(1) as usize + row * 40 / h.max(1) as usize) as u8;
            }
        }
        let mut u = vec![0u8; wu * hu];
        let mut v = vec![0u8; wu * hu];
        for row in 0..hu {
            for col in 0..wu {
                u[row * wu + col] = (100 + col) as u8;
                v[row * wu + col] = (170 - row) as u8;
            }
        }
        let mut f = AVFrame::new();
        f.width = w;
        f.height = h;
        f.format = format;
        f.linesize[0] = w;
        f.linesize[1] = wu as i32;
        f.linesize[2] = wu as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&y));
        f.buf[1] = Some(AVBuffer::from_bytes(&u));
        f.buf[2] = Some(AVBuffer::from_bytes(&v));
        f
    }

    fn decode_ours(data: &[u8]) -> AVFrame {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MJPEG);
        par.width = 32;
        par.height = 24;
        let mut dec = MjpegDecoder::new();
        dec.open(&par).unwrap();
        let pkt = AVPacket::new(data);
        dec.send_packet(Some(&pkt)).unwrap();
        dec.receive_frame().unwrap()
    }

    #[test]
    fn quality_scale_anchor_points() {
        // q50 is the identity; q100 collapses to 1; q1 saturates at 255.
        assert_eq!(scale_quant_table(&STD_LUM_Q, 50), STD_LUM_Q);
        assert_eq!(scale_quant_table(&STD_LUM_Q, 100), [1u16; 64]);
        assert!(scale_quant_table(&STD_LUM_Q, 1)
            .iter()
            .all(|&v| (1..=255).contains(&v)));
    }

    #[test]
    fn fdct_constant_block() {
        let centered = [0i32; 64];
        let q = fdct_quantize(&centered, &STD_LUM_Q);
        assert!(q.iter().all(|&v| v == 0));
        let centered = [127i32; 64];
        let q = fdct_quantize(&centered, &[1u16; 64]);
        assert_eq!(q[0], 1016);
        assert!(q[1..].iter().all(|&v| v == 0));
    }

    #[test]
    fn headers_and_roundtrip() {
        let frame = gradient_frame(64, 48, AV_PIX_FMT_YUVJ420P);
        let enc = JpegEncoder::with_quality(90);
        let data = enc.encode(&frame);
        assert_eq!(&data[..2], &[0xFF, 0xD8]);
        assert_eq!(&data[data.len() - 2..], &[0xFF, 0xD9]);
        let dec = decode_ours(&data);
        assert_eq!((dec.width, dec.height), (64, 48));
        let (y0, y1) = (frame.plane(0), dec.plane(0));
        let mad: f64 = y0
            .iter()
            .zip(y1.iter())
            .map(|(&a, &b)| f64::from((i32::from(a) - i32::from(b)).abs()))
            .sum::<f64>()
            / y0.len() as f64;
        assert!(mad < 8.0, "Y MAD {mad}");
    }

    #[test]
    fn odd_dims_roundtrip() {
        let frame = gradient_frame(13, 11, AV_PIX_FMT_YUVJ420P);
        let data = JpegEncoder::with_quality(90).encode(&frame);
        let dec = decode_ours(&data);
        assert_eq!((dec.width, dec.height), (13, 11));
        let (y0, y1) = (frame.plane(0), dec.plane(0));
        let mad: f64 = y0
            .iter()
            .zip(y1.iter())
            .map(|(&a, &b)| f64::from((i32::from(a) - i32::from(b)).abs()))
            .sum::<f64>()
            / y0.len() as f64;
        assert!(mad < 8.0, "Y MAD {mad}");
    }

    #[test]
    fn limited_range_accepted() {
        let frame = gradient_frame(32, 24, AV_PIX_FMT_YUV420P);
        let data = JpegEncoder::with_quality(90).encode(&frame);
        assert_eq!(&data[..2], &[0xFF, 0xD8]);
        let dec = decode_ours(&data);
        assert_eq!((dec.width, dec.height), (32, 24));
    }

    #[test]
    fn encoder_trait_roundtrip() {
        use rustmpeg_codec_core::traits::Encoder as _;
        let mut enc = JpegEncoder::with_quality(85);
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MJPEG);
        par.width = 32;
        par.height = 24;
        par.format = AV_PIX_FMT_YUVJ420P;
        enc.open(&par).unwrap();
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
        let mut frame = gradient_frame(32, 24, AV_PIX_FMT_YUVJ420P);
        frame.pts = 7;
        enc.send_frame(Some(&frame)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(pkt.pts, 7);
        assert_eq!(&pkt.data()[..2], &[0xFF, 0xD8]);
        enc.send_frame(None).unwrap();
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
    }
}
