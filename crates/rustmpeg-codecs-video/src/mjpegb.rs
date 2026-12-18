//! Apple MJPEG-B / Media 100 decoder - port of `libavcodec/mjpegbdec.c`.
//!
//! An MJPEG-B packet is a container of JPEG segments addressed by 32-bit
//! big-endian offsets rather than a linear marker stream:
//!
//! ```text
//! u32 reserved (zero) | u32 'mjpg' | u32 field_size | u32 padded_field_size
//! u32 second_field_offset | u32 dqt_offs | u32 dht_offs | u32 sof_offs
//! u32 sos_offs | u32 sod_offs
//! ```
//!
//! Each offset is relative to the start of the field and points at the
//! *payload* of the corresponding JPEG segment (the 16-bit segment length is
//! included, the `0xFFxx` marker is not).  A packet may hold two fields; the
//! second starts at `second_field_offset`.
//!
//! Unlike a normal JPEG stream the entropy data is stored *unescaped*
//! (`ff_mjpeg_unescape_sos`: "The image data buffer is already unescaped" for
//! MJPEGB/MEDIA100/THP), so the scan reader consumes raw bytes with no
//! `0xFF 0x00` unstuffing.
//!
//! The scan decoder is the baseline sequential DCT path of
//! `libavcodec/mjpegdec.c` (`decode_block` + `mjpeg_decode_scan`) and the
//! IDCT is `ff_simple_idct_put_int16_8bit` from
//! `libavcodec/simple_idct_template.c` (the oracle convention
//! `-idct simple`).  Interlaced pictures decode each field into alternate
//! rows of the output frame.

#![allow(clippy::all)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MJPEGB;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

// ------------------------------------------------------------- bit reader

/// MSB-first reader over the raw (already unescaped) scan bytes.  Reads past
/// the end yield zero bits, matching `GetBitContext` in checked mode.
struct ScanBr<'a> {
    data: &'a [u8],
    pos: usize, // bit position
}

impl<'a> ScanBr<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn get_bit(&mut self) -> u32 {
        let byte = self.pos >> 3;
        let bit = 7 - (self.pos & 7);
        self.pos += 1;
        u32::from((self.data.get(byte).copied().unwrap_or(0) >> bit) & 1)
    }

    fn get_bits(&mut self, n: i32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n.max(0) {
            v = (v << 1) | self.get_bit();
        }
        v
    }

    /// `get_xbits`: sign-extended `n`-bit value.
    fn get_xbits(&mut self, n: i32) -> i32 {
        if n == 0 {
            return 0;
        }
        let v = self.get_bits(n) as i32;
        if v < (1 << (n - 1)) {
            v - ((1 << n) - 1)
        } else {
            v
        }
    }
}

// -------------------------------------------------------------- huffman

/// One JPEG DHT table with canonical code assignment.
#[derive(Clone, Default)]
struct Huff {
    count: [u8; 17],
    first: [u32; 17],
    ptr: [u32; 17],
    vals: Vec<u8>,
}

impl Huff {
    fn new(bits: &[u8; 16], vals: &[u8]) -> Self {
        let mut h = Huff::default();
        h.count[1..17].copy_from_slice(&bits[..16]);
        h.vals = vals.to_vec();
        let mut code = 0u32;
        let mut k = 0u32;
        for len in 1..=16usize {
            h.first[len] = code;
            h.ptr[len] = k;
            code += u32::from(h.count[len]);
            k += u32::from(h.count[len]);
            code <<= 1;
        }
        h
    }

    /// `get_vlc2` for a canonical JPEG table; -1 when the code is invalid.
    fn decode(&self, br: &mut ScanBr) -> i32 {
        let mut code = 0u32;
        for len in 1..=16usize {
            code = (code << 1) | br.get_bit();
            let n = u32::from(self.count[len]);
            if n != 0 && code < self.first[len] + n {
                let idx = (self.ptr[len] + code - self.first[len]) as usize;
                return i32::from(self.vals.get(idx).copied().unwrap_or(0));
            }
        }
        -1
    }
}

// ---------------------------------------------------------------- simple IDCT

const W1: i64 = 22725;
const W2: i64 = 21407;
const W3: i64 = 19266;
const W4: i64 = 16383;
const W5: i64 = 12873;
const W6: i64 = 8867;
const W7: i64 = 4520;
const ROW_SHIFT: i32 = 11;
const COL_SHIFT: i32 = 20;
const DC_SHIFT: i32 = 3;

#[inline]
fn mul16(a: i64, b: i64) -> u32 {
    (a.wrapping_mul(b)) as u32
}

/// `idctRowCondDC` for 16-bit input depth (8-bit output).
fn idct_row_cond_dc(row: &mut [i16; 8]) {
    // Fast DC-only path: `((AV_RN64A(row) & ~ROW0_MASK) | AV_RN64A(row+4)) == 0`
    if row[1..8].iter().all(|&v| v == 0) {
        let temp = ((i32::from(row[0]) << DC_SHIFT) & 0xffff) as i16;
        row.fill(temp);
        return;
    }

    let mut a0 = ((W4 * i64::from(row[0])) as u32).wrapping_add(1 << (ROW_SHIFT - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add((W2 * i64::from(row[2])) as u32);
    a1 = a1.wrapping_add((W6 * i64::from(row[2])) as u32);
    a2 = a2.wrapping_sub((W6 * i64::from(row[2])) as u32);
    a3 = a3.wrapping_sub((W2 * i64::from(row[2])) as u32);

    let mut b0 = mul16(W1, i64::from(row[1]));
    b0 = b0.wrapping_add(mul16(W3, i64::from(row[3])));
    let mut b1 = mul16(W3, i64::from(row[1]));
    b1 = b1.wrapping_sub(mul16(W7, i64::from(row[3])));
    let mut b2 = mul16(W5, i64::from(row[1]));
    b2 = b2.wrapping_sub(mul16(W1, i64::from(row[3])));
    let mut b3 = mul16(W7, i64::from(row[1]));
    b3 = b3.wrapping_sub(mul16(W5, i64::from(row[3])));

    if row[4] | row[5] | row[6] | row[7] != 0 {
        a0 = a0
            .wrapping_add((W4 * i64::from(row[4])) as u32)
            .wrapping_add((W6 * i64::from(row[6])) as u32);
        a1 = a1
            .wrapping_sub((W4 * i64::from(row[4])) as u32)
            .wrapping_sub((W2 * i64::from(row[6])) as u32);
        a2 = a2
            .wrapping_sub((W4 * i64::from(row[4])) as u32)
            .wrapping_add((W2 * i64::from(row[6])) as u32);
        a3 = a3
            .wrapping_add((W4 * i64::from(row[4])) as u32)
            .wrapping_sub((W6 * i64::from(row[6])) as u32);

        b0 = b0.wrapping_add(mul16(W5, i64::from(row[5])));
        b0 = b0.wrapping_add(mul16(W7, i64::from(row[7])));
        b1 = b1.wrapping_sub(mul16(W1, i64::from(row[5])));
        b1 = b1.wrapping_sub(mul16(W5, i64::from(row[7])));
        b2 = b2.wrapping_add(mul16(W7, i64::from(row[5])));
        b2 = b2.wrapping_add(mul16(W3, i64::from(row[7])));
        b3 = b3.wrapping_add(mul16(W3, i64::from(row[5])));
        b3 = b3.wrapping_sub(mul16(W1, i64::from(row[7])));
    }

    row[0] = ((a0.wrapping_add(b0)) as i32 >> ROW_SHIFT) as i16;
    row[7] = ((a0.wrapping_sub(b0)) as i32 >> ROW_SHIFT) as i16;
    row[1] = ((a1.wrapping_add(b1)) as i32 >> ROW_SHIFT) as i16;
    row[6] = ((a1.wrapping_sub(b1)) as i32 >> ROW_SHIFT) as i16;
    row[2] = ((a2.wrapping_add(b2)) as i32 >> ROW_SHIFT) as i16;
    row[5] = ((a2.wrapping_sub(b2)) as i32 >> ROW_SHIFT) as i16;
    row[3] = ((a3.wrapping_add(b3)) as i32 >> ROW_SHIFT) as i16;
    row[4] = ((a3.wrapping_sub(b3)) as i32 >> ROW_SHIFT) as i16;
}

/// `idctSparseColPut` (8-bit output).
fn idct_sparse_col_put(dst: &mut [u8], base: isize, stride: isize, col: &[i16]) {
    let mut a0 = ((W4 * i64::from(col[0])) as u32).wrapping_add(((1u32 << (COL_SHIFT - 1)) / W4 as u32) * W4 as u32);
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add((W2 * i64::from(col[16])) as u32);
    a1 = a1.wrapping_add((W6 * i64::from(col[16])) as u32);
    a2 = a2.wrapping_sub((W6 * i64::from(col[16])) as u32);
    a3 = a3.wrapping_sub((W2 * i64::from(col[16])) as u32);

    let mut b0 = mul16(W1, i64::from(col[8]));
    let mut b1 = mul16(W3, i64::from(col[8]));
    let mut b2 = mul16(W5, i64::from(col[8]));
    let mut b3 = mul16(W7, i64::from(col[8]));

    b0 = b0.wrapping_add(mul16(W3, i64::from(col[24])));
    b1 = b1.wrapping_sub(mul16(W7, i64::from(col[24])));
    b2 = b2.wrapping_sub(mul16(W1, i64::from(col[24])));
    b3 = b3.wrapping_sub(mul16(W5, i64::from(col[24])));

    if col[32] != 0 {
        a0 = a0.wrapping_add((W4 * i64::from(col[32])) as u32);
        a1 = a1.wrapping_sub((W4 * i64::from(col[32])) as u32);
        a2 = a2.wrapping_sub((W4 * i64::from(col[32])) as u32);
        a3 = a3.wrapping_add((W4 * i64::from(col[32])) as u32);
    }
    if col[40] != 0 {
        b0 = b0.wrapping_add(mul16(W5, i64::from(col[40])));
        b1 = b1.wrapping_sub(mul16(W1, i64::from(col[40])));
        b2 = b2.wrapping_add(mul16(W7, i64::from(col[40])));
        b3 = b3.wrapping_add(mul16(W3, i64::from(col[40])));
    }
    if col[48] != 0 {
        a0 = a0.wrapping_add((W6 * i64::from(col[48])) as u32);
        a1 = a1.wrapping_sub((W2 * i64::from(col[48])) as u32);
        a2 = a2.wrapping_add((W2 * i64::from(col[48])) as u32);
        a3 = a3.wrapping_sub((W6 * i64::from(col[48])) as u32);
    }
    if col[56] != 0 {
        b0 = b0.wrapping_add(mul16(W7, i64::from(col[56])));
        b1 = b1.wrapping_sub(mul16(W5, i64::from(col[56])));
        b2 = b2.wrapping_add(mul16(W3, i64::from(col[56])));
        b3 = b3.wrapping_sub(mul16(W1, i64::from(col[56])));
    }

    let vals = [
        ((a0.wrapping_add(b0)) as i32 >> COL_SHIFT),
        ((a1.wrapping_add(b1)) as i32 >> COL_SHIFT),
        ((a2.wrapping_add(b2)) as i32 >> COL_SHIFT),
        ((a3.wrapping_add(b3)) as i32 >> COL_SHIFT),
        ((a3.wrapping_sub(b3)) as i32 >> COL_SHIFT),
        ((a2.wrapping_sub(b2)) as i32 >> COL_SHIFT),
        ((a1.wrapping_sub(b1)) as i32 >> COL_SHIFT),
        ((a0.wrapping_sub(b0)) as i32 >> COL_SHIFT),
    ];
    for (i, &v) in vals.iter().enumerate() {
        let idx = base + i as isize * stride;
        if idx >= 0 {
            if let Some(p) = dst.get_mut(idx as usize) {
                *p = v.clamp(0, 255) as u8;
            }
        }
    }
}

/// `ff_simple_idct_put_int16_8bit`.
fn simple_idct_put(dst: &mut [u8], base: isize, stride: isize, block: &mut [i16; 64]) {
    for i in 0..8 {
        let mut row = [0i16; 8];
        row.copy_from_slice(&block[i * 8..i * 8 + 8]);
        idct_row_cond_dc(&mut row);
        block[i * 8..i * 8 + 8].copy_from_slice(&row);
    }
    for i in 0..8 {
        let mut col = [0i16; 64];
        for j in 0..8 {
            col[j * 8] = block[j * 8 + i];
        }
        idct_sparse_col_put(dst, base + i as isize, stride, &col);
    }
}

// -------------------------------------------------------------- JPEG parse

#[derive(Clone, Copy, Default)]
struct Component {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    dc_table: usize,
    ac_table: usize,
}

struct JpegState {
    quant: Vec<[u16; 64]>,
    huff_dc: Vec<Huff>,
    huff_ac: Vec<Huff>,
    comps: Vec<Component>,
    width: i32,
    height: i32,
}

#[derive(Debug, Clone, Copy, Default)]
struct FieldHeader {
    field_size: u32,
    second_field: u32,
    dqt: u32,
    dht: u32,
    sof: u32,
    sos: u32,
    sod: u32,
}

fn be32(data: &[u8], off: usize) -> u32 {
    let mut v = 0u32;
    for i in 0..4 {
        v = (v << 8) | u32::from(data.get(off.wrapping_add(i)).copied().unwrap_or(0));
    }
    v
}

fn be16(data: &[u8], off: usize) -> u32 {
    let mut v = 0u32;
    for i in 0..2 {
        v = (v << 8) | u32::from(data.get(off.wrapping_add(i)).copied().unwrap_or(0));
    }
    v
}

fn read_offs(data: &[u8], off: usize) -> u32 {
    let offs = be32(data, off);
    if offs as usize >= data.len() {
        0
    } else {
        offs
    }
}

fn parse_field_header(data: &[u8], base: usize) -> Result<FieldHeader, i32> {
    let slice = data.get(base..).unwrap_or(&[]);
    if be32(slice, 4) != u32::from_be_bytes(*b"mjpg") {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(FieldHeader {
        field_size: be32(slice, 8),
        second_field: read_offs(slice, 16),
        dqt: read_offs(slice, 20),
        dht: read_offs(slice, 24),
        sof: read_offs(slice, 28),
        sos: read_offs(slice, 32),
        sod: read_offs(slice, 36),
    })
}

impl JpegState {
    fn parse_dqt(&mut self, field: &[u8], off: usize) {
        let len = be16(field, off) as usize;
        let mut p = off + 2;
        let end = off + len;
        while p < end {
            let pq = field.get(p).copied().unwrap_or(0) >> 4;
            let tq = (field.get(p).copied().unwrap_or(0) & 0x0F) as usize;
            p += 1;
            if tq >= 4 {
                break;
            }
            while self.quant.len() <= tq {
                self.quant.push([16; 64]);
            }
            for j in 0..64 {
                if pq == 0 {
                    self.quant[tq][j] = u16::from(field.get(p + j).copied().unwrap_or(0));
                } else {
                    self.quant[tq][j] = be16(field, p + 2 * j) as u16;
                }
            }
            p += if pq == 0 { 64 } else { 128 };
        }
    }

    fn parse_dht(&mut self, field: &[u8], off: usize) {
        let len = be16(field, off) as usize;
        let mut p = off + 2;
        let end = off + len;
        while p + 17 <= end {
            let class = field[p] >> 4;
            let id = (field[p] & 0x0F) as usize;
            let mut bits = [0u8; 16];
            bits.copy_from_slice(&field[p + 1..p + 17]);
            let total: usize = bits.iter().map(|&b| usize::from(b)).sum();
            p += 17;
            let vals = field.get(p..p + total).unwrap_or(&[]).to_vec();
            p += total;
            let table = Huff::new(&bits, &vals);
            if id >= 4 {
                continue;
            }
            if class == 0 {
                while self.huff_dc.len() <= id {
                    self.huff_dc.push(Huff::default());
                }
                self.huff_dc[id] = table;
            } else {
                while self.huff_ac.len() <= id {
                    self.huff_ac.push(Huff::default());
                }
                self.huff_ac[id] = table;
            }
        }
    }

    fn parse_sof(&mut self, field: &[u8], off: usize) {
        let len = be16(field, off) as usize;
        let _ = len;
        let h = be16(field, off + 3) as i32;
        let w = be16(field, off + 5) as i32;
        let ncomp = field.get(off + 7).copied().unwrap_or(0) as usize;
        self.width = w;
        self.height = h;
        self.comps.clear();
        for i in 0..ncomp {
            let base = off + 8 + i * 3;
            let id = field.get(base).copied().unwrap_or(0);
            let hv = field.get(base + 1).copied().unwrap_or(0);
            let tq = field.get(base + 2).copied().unwrap_or(0) as usize;
            self.comps.push(Component {
                id,
                h: usize::from(hv >> 4).max(1),
                v: usize::from(hv & 0x0F).max(1),
                tq,
                dc_table: 0,
                ac_table: 0,
            });
        }
    }
}

// ------------------------------------------------------------------ decoder

#[derive(Clone)]
struct FieldFrame {
    planes: [Vec<u8>; 4],
    linesize: [usize; 4],
    width: i32,
    height: i32,
    comp_w: [usize; 4],
    comp_h: [usize; 4],
    ncomp: usize,
    maxh: usize,
    maxv: usize,
}

impl FieldFrame {
    fn new(js: &JpegState) -> Self {
        let mut maxh = 1;
        let mut maxv = 1;
        for c in &js.comps {
            maxh = maxh.max(c.h);
            maxv = maxv.max(c.v);
        }
        let mb_h = ((js.height as usize) + maxv * 8 - 1) / (maxv * 8) * maxv * 8;
        let mut planes: [Vec<u8>; 4] = Default::default();
        let mut linesize = [0usize; 4];
        let mut comp_w = [0usize; 4];
        let mut comp_h = [0usize; 4];
        for (i, c) in js.comps.iter().enumerate().take(4) {
            let w = (js.width as usize * c.h).div_ceil(maxh);
            let h = (js.height as usize * c.v).div_ceil(maxv);
            let alloc_h = ((h + 7) / 8 * 8).max(mb_h * c.v / maxv);
            comp_w[i] = w;
            comp_h[i] = h;
            linesize[i] = w;
            planes[i] = vec![0u8; w * alloc_h];
        }
        Self {
            planes,
            linesize,
            width: js.width,
            height: js.height,
            comp_w,
            comp_h,
            ncomp: js.comps.len(),
            maxh,
            maxv,
        }
    }
}

/// Apple MJPEG-B decoder (`AV_CODEC_ID_MJPEGB`) and Media 100 variant.
#[derive(Debug, Default)]
pub struct MjpegBDecoder {
    queue: VecDeque<AVFrame>,
    par: Option<AVCodecParameters>,
    flushed: bool,
}

impl MjpegBDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Decode one field of an MJPEG-B packet into a field frame.
    fn decode_field(&self, data: &[u8], base: usize, hdr: &FieldHeader) -> Result<FieldFrame, i32> {
        let field = data.get(base..).unwrap_or(&[]);
        let mut js = JpegState {
            quant: Vec::new(),
            huff_dc: Vec::new(),
            huff_ac: Vec::new(),
            comps: Vec::new(),
            width: 0,
            height: 0,
        };
        if hdr.dqt != 0 {
            js.parse_dqt(field, hdr.dqt as usize);
        }
        if hdr.dht != 0 {
            js.parse_dht(field, hdr.dht as usize);
        }
        if hdr.sof == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        js.parse_sof(field, hdr.sof as usize);
        if js.width <= 0 || js.height <= 0 || js.comps.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        // Resource guard (upstream `av_image_check_size` rejects dimensions
        // that cannot be allocated; this port additionally caps the pixel
        // count so malformed headers cannot exhaust memory).
        if js.width > 16384
            || js.height > 16384
            || js.comps.len() > 4
            || (js.width as u64 * js.height as u64) > 64_000_000
        {
            return Err(AVERROR_INVALIDDATA);
        }
        if hdr.sos == 0 {
            return Ok(FieldFrame::new(&js));
        }

        // SOS segment
        let sos = hdr.sos as usize;
        let sos_len = be16(field, sos) as usize;
        let ns = field.get(sos + 2).copied().unwrap_or(0) as usize;
        let mut comp_index = Vec::with_capacity(ns);
        for i in 0..ns {
            let base_i = sos + 3 + i * 2;
            let id = field.get(base_i).copied().unwrap_or(0);
            let tt = field.get(base_i + 1).copied().unwrap_or(0);
            let ci = js.comps.iter().position(|c| c.id == id);
            if let Some(ci) = ci {
                js.comps[ci].dc_table = usize::from(tt >> 4);
                js.comps[ci].ac_table = usize::from(tt & 0x0F);
                comp_index.push(ci);
            } else {
                comp_index.push(0);
            }
        }
        let ss = field.get(sos + 3 + ns * 2).copied().unwrap_or(0);
        let se = field.get(sos + 4 + ns * 2).copied().unwrap_or(63);
        let _ = (sos_len, ss, se);

        let scan_start = (hdr.sod as usize).min(field.len());
        let scan_end = (sos + hdr.field_size as usize).min(field.len());
        if scan_start >= scan_end {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut br = ScanBr::new(&field[scan_start..scan_end]);

        let mut ff = FieldFrame::new(&js);
        let maxh = ff.maxh;
        let maxv = ff.maxv;
        let mb_w = (js.width as usize + maxh * 8 - 1) / (maxh * 8);
        let mb_h = (js.height as usize + maxv * 8 - 1) / (maxv * 8);
        let mut last_dc = [1024i32; 4];

        for mb_y in 0..mb_h {
            for mb_x in 0..mb_w {
                for (scan_i, &ci) in comp_index.iter().enumerate() {
                    let comp = js.comps[ci];
                    let h = comp.h;
                    let v = comp.v;
                    let n = (comp.h * comp.v) as i32;
                    let mut x = 0usize;
                    let mut y = 0usize;
                    for _j in 0..n {
                        let mut block = [0i16; 64];
                        decode_block(&mut br, &mut block, &js, ci, scan_i, &mut last_dc)?;
                        let in_bounds = 8 * (h * mb_x + x) < ff.comp_w[ci]
                            && 8 * (v * mb_y + y) < ff.comp_h[ci];
                        if in_bounds {
                            let off = ff.linesize[ci] * (v * mb_y + y) * 8
                                + (h * mb_x + x) * 8;
                            let stride = ff.linesize[ci] as isize;
                            simple_idct_put(&mut ff.planes[ci], off as isize, stride, &mut block);
                        }
                        x += 1;
                        if x == h {
                            x = 0;
                            y += 1;
                        }
                    }
                }
            }
        }
        Ok(ff)
    }

    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        let orig_height = self.par.as_ref().map_or(0, |p| p.height);
        let hdr0 = parse_field_header(data, 0)?;
        let field0 = self.decode_field(data, 0, &hdr0)?;

        let interlaced = hdr0.second_field != 0
            && orig_height > 0
            && field0.height > 0
            && field0.height < (orig_height * 3) / 4;

        if !interlaced {
            return Ok(Some(field_to_avframe(&field0, field0.height as usize)));
        }

        let base = hdr0.second_field as usize;
        if base >= data.len() {
            return Ok(Some(field_to_avframe(&field0, field0.height as usize)));
        }
        let hdr1 = parse_field_header(data, base)?;
        let field1 = self.decode_field(data, base, &hdr1)?;

        // `ff_mjpeg_decode_init`: bottom field first for the MJPG tag.
        let bottom_first = self
            .par
            .as_ref()
            .is_some_and(|p| p.codec_tag == u32::from_le_bytes(*b"MJPG"));
        Ok(Some(weave(&field0, &field1, bottom_first)))
    }
}

fn decode_block(
    br: &mut ScanBr,
    block: &mut [i16; 64],
    js: &JpegState,
    ci: usize,
    component: usize,
    last_dc: &mut [i32; 4],
) -> Result<(), i32> {
    let comp = js.comps[ci];
    let quant = js
        .quant
        .get(comp.tq)
        .copied()
        .unwrap_or([16u16; 64]);

    // DC coefficient (`mjpeg_decode_dc` + `decode_block`).
    let dc_table = js.huff_dc.get(comp.dc_table).cloned().unwrap_or_default();
    let code = dc_table.decode(br);
    if !(0..=16).contains(&code) {
        return Err(AVERROR_INVALIDDATA);
    }
    let d = if code != 0 { br.get_xbits(code) } else { 0 };
    let cidx = component.min(3);
    let val = d.wrapping_mul(i32::from(quant[0])).wrapping_add(last_dc[cidx]);
    last_dc[cidx] = val;
    block[0] = val.clamp(-32768, 32767) as i16;

    // AC coefficients.  Upstream's AC VLC symbols are `val + 16` (EOB is
    // mapped to 4096), so `i += code >> 4` advances past the run *and* the
    // coefficient itself; the loop ends when `i >= 63` (EOB adds 256).
    let ac_table = js.huff_ac.get(comp.ac_table).cloned().unwrap_or_default();
    let mut i = 0usize;
    let mut guard = 0u32;
    loop {
        guard += 1;
        if guard > 1024 {
            // Defensive: a crafted AC table could otherwise keep the loop
            // spinning forever on zero-filled input (i never advances).
            return Err(AVERROR_INVALIDDATA);
        }
        let raw = ac_table.decode(br);
        if raw < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let code = if raw == 0 { 4096usize } else { raw as usize + 16 };
        i += code >> 4;
        let sz = code & 0x0F;
        if sz != 0 {
            let level = br.get_xbits(sz as i32);
            if i > 63 {
                return Err(AVERROR_INVALIDDATA);
            }
            let j = crate::jpeg_tables::ZIGZAG[i];
            block[j] = (level.wrapping_mul(i32::from(quant[i]))) as i16;
        }
        if i >= 63 {
            break;
        }
    }
    Ok(())
}

fn field_to_avframe(f: &FieldFrame, visible_h: usize) -> AVFrame {
    let _ = visible_h;
    let mut out = AVFrame::new();
    out.width = f.width;
    out.height = f.height;
    out.format = pix_fmt_for(f.maxh, f.maxv);
    for p in 0..f.ncomp.min(4) {
        let w = f.comp_w[p];
        let h = f.comp_h[p];
        let mut plane = Vec::with_capacity(w * h);
        for y in 0..h {
            let row = y * f.linesize[p];
            match f.planes[p].get(row..row + w) {
                Some(r) => plane.extend_from_slice(r),
                None => plane.extend(std::iter::repeat_n(0u8, w)),
            }
        }
        out.buf[p] = Some(AVBuffer::from_bytes(&plane));
        out.linesize[p] = w as i32;
    }
    out
}

fn weave(a: &FieldFrame, b: &FieldFrame, bottom_first: bool) -> AVFrame {
    let mut out = AVFrame::new();
    out.width = a.width;
    out.height = a.height * 2;
    out.format = pix_fmt_for(a.maxh, a.maxv);
    for p in 0..a.ncomp.min(4) {
        let stride = a.linesize[p];
        let rows = a.planes[p].len() / stride.max(1);
        let mut plane = vec![0u8; 2 * rows * stride];
        for y in 0..rows {
            let even_src = if bottom_first { b } else { a };
            let odd_src = if bottom_first { a } else { b };
            let er = even_src.planes[p].get(y * stride..(y + 1) * stride);
            let or = odd_src.planes[p].get(y * stride..(y + 1) * stride);
            if let Some(r) = er {
                plane[(2 * y) * stride..(2 * y + 1) * stride].copy_from_slice(r);
            }
            if let Some(r) = or {
                plane[(2 * y + 1) * stride..(2 * y + 2) * stride].copy_from_slice(r);
            }
        }
        out.buf[p] = Some(AVBuffer::from_bytes(&plane));
        out.linesize[p] = stride as i32;
    }
    out
}

fn pix_fmt_for(maxh: usize, maxv: usize) -> i32 {
    match (maxh, maxv) {
        (2, 1) => av_pix_fmt_from_name("yuvj422p").unwrap_or(AV_PIX_FMT_YUVJ420P),
        (1, 1) => AV_PIX_FMT_YUVJ444P,
        (1, 2) => av_pix_fmt_from_name("yuvj440p").unwrap_or(AV_PIX_FMT_YUVJ420P),
        _ => AV_PIX_FMT_YUVJ420P,
    }
}

impl Decoder for MjpegBDecoder {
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
                if let Some(frame) = self.decode(pkt.data())? {
                    self.queue.push_back(frame);
                }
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
        AV_CODEC_ID_MJPEGB
    }

    fn name(&self) -> &'static str {
        "mjpegb"
    }
}







    #[test]
    fn stride_consistency() {
        let mut state = 0x9876_5432u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for _ in 0..20 {
            let mut block = [0i16; 64];
            for v in block.iter_mut() {
                *v = (next() % 511) as i16 - 255;
            }
            let mut b1 = block;
            let mut b2 = block;
            let mut d8 = [0u8; 64];
            simple_idct_put(&mut d8, 0, 8, &mut b1);
            let mut d160 = vec![0u8; 8 * 160];
            simple_idct_put(&mut d160, 0, 160, &mut b2);
            for y in 0..8 {
                for x in 0..8 {
                    assert_eq!(d8[y * 8 + x], d160[y * 160 + x], "y={y} x={x}");
                }
            }
        }
    }

#[cfg(test)]
mod tests {
    use super::*;

    /// The IDCT must produce identical values regardless of destination
    /// stride (the decoder uses the plane stride, the reference harness 8).
    #[test]
    fn idct_stride_consistency() {
        let mut state = 0x9876_5432u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for _ in 0..20 {
            let mut block = [0i16; 64];
            for v in block.iter_mut() {
                *v = (next() % 511) as i16 - 255;
            }
            let mut b1 = block;
            let mut b2 = block;
            let mut d8 = [0u8; 64];
            simple_idct_put(&mut d8, 0, 8, &mut b1);
            let mut d160 = vec![0u8; 8 * 160];
            simple_idct_put(&mut d160, 0, 160, &mut b2);
            for y in 0..8 {
                for x in 0..8 {
                    assert_eq!(d8[y * 8 + x], d160[y * 160 + x], "y={y} x={x}");
                }
            }
        }
    }
}
