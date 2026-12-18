//! Panasonic RW2 raw image decoder - literal port of `libavcodec/rw2dec.c`
//! (RawFormat 8: S1II, S5II, GH6), bit-exact with LibRaw's `pana8.cpp`.
//!
//! The decoder parses the Panasonic-private IFD0 tags (sizes, stripe table,
//! Huffman code table, gamma pairs, initial predictors), then decodes each
//! stripe as 2x2 blocks of predictive deltas over a 16-bit Bayer plane.
//!
//! Frame metadata side data (EXIF, display matrix, raw colour parameters) is
//! not represented; the crop rectangle is exported on the frame.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RW2;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVBuffer, AVFrame, AVPacket};
use std::collections::VecDeque;

const RW2_MAX_STRIPES: usize = 5;
const RW2_MAX_IFD0_ENTRIES: usize = 512;
const RW2_JOINT_CATS: i32 = 13;
// The C root table is 11 bits wide; the trie decoder does not need the width.
#[allow(dead_code)]
const RW2_VLC_BITS: i32 = 11;
const RW2_JOINT_BITS: i32 = 16;
const RW2_SYM_DELTA: i32 = 0x2000;
const RW2_SYM_ESC: i32 = 0x4000;

// TIFF field types (libavcodec/tiff.h).
const AV_TIFF_BYTE: u32 = 1;
const AV_TIFF_SHORT: u32 = 3;
const AV_TIFF_LONG: u32 = 4;
const AV_TIFF_UNDEFINED: u32 = 7;

/// `type_sizes[]` (tiff_common.c).
const TYPE_SIZES: [u32; 14] = [0, 1, 100, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4];

// AV_PIX_FMT_BAYER_*16LE (libavutil/pixfmt.h).
const AV_PIX_FMT_BAYER_BGGR16LE: i32 = 143;
const AV_PIX_FMT_BAYER_RGGB16LE: i32 = 145;
const AV_PIX_FMT_BAYER_GBRG16LE: i32 = 147;
const AV_PIX_FMT_BAYER_GRBG16LE: i32 = 149;

/// `STRIDE_ALIGN` of the oracle build.
const STRIDE_ALIGN: usize = 64;

/// Minimal big/little-endian byte reader with bytestream2 clamping.
struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn tell(&self) -> usize {
        self.pos
    }

    fn seek(&mut self, pos: usize) {
        self.pos = pos.min(self.buf.len());
    }

    fn left(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn get_byte(&mut self) -> u8 {
        if self.left() < 1 {
            return 0;
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        b
    }

    fn get_le16(&mut self) -> u16 {
        if self.left() < 2 {
            return 0;
        }
        let v = u16::from_le_bytes(self.buf[self.pos..self.pos + 2].try_into().unwrap());
        self.pos += 2;
        v
    }

    fn get_le32(&mut self) -> u32 {
        if self.left() < 4 {
            return 0;
        }
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }
}

/// `RW2Stripe` (rw2.h).
#[derive(Clone, Copy, Default)]
struct Rw2Stripe {
    offset: u32,
    size_bits: u32,
    left: u32,
    width: u32,
    height: u32,
}

/// `RW2Coding` (rw2.h).
struct Rw2Coding {
    gamma_shift: [u32; 6],
    gamma_point: [u16; 6],
    datamax: i32,
    initial: [i32; 4],
    code_len: [u8; 17],
    code_val: [u16; 17],
    code_shift: [u8; 17],
}

impl Default for Rw2Coding {
    fn default() -> Self {
        Self {
            gamma_shift: [0; 6],
            gamma_point: [0; 6],
            datamax: 0,
            initial: [0; 4],
            code_len: [0; 17],
            code_val: [0; 17],
            code_shift: [0; 17],
        }
    }
}

/// `RW2Header` (rw2.h) without the EXIF gathering fields.
struct Rw2Header {
    raw_width: i32,
    raw_height: i32,
    border: [i32; 4],
    cfa: i32,
    bpp: i32,
    raw_format: i32,
    orientation: i32,
    c: Rw2Coding,
    nb_stripes: i32,
    stripes: [Rw2Stripe; RW2_MAX_STRIPES],
}

impl Default for Rw2Header {
    fn default() -> Self {
        Self {
            raw_width: 0,
            raw_height: 0,
            border: [0; 4],
            cfa: 0,
            bpp: 0,
            raw_format: 0,
            orientation: 0,
            c: Rw2Coding::default(),
            nb_stripes: 0,
            stripes: [Rw2Stripe::default(); RW2_MAX_STRIPES],
        }
    }
}

/// `ff_tis_ifd()`.
fn is_ifd(tag: u32) -> bool {
    tag == 0x8769 || tag == 0x8825 || tag == 0xA005
}

/// `ff_tget()`.
fn tget(gb: &mut ByteReader<'_>, type_: u32) -> u32 {
    match type_ {
        AV_TIFF_BYTE => u32::from(gb.get_byte()),
        AV_TIFF_SHORT => u32::from(gb.get_le16()),
        AV_TIFF_LONG => gb.get_le32(),
        _ => u32::MAX,
    }
}

/// `read_array_count()`.
fn read_array_count(gb: &mut ByteReader<'_>, type_: u32, count: u32, expected: u32, max: i32) -> i32 {
    if type_ != AV_TIFF_UNDEFINED || count != expected {
        return 0;
    }
    let n = gb.get_le16();
    (n as i32).min(max)
}

/// `parse_header()` (the raw-parameter subset; EXIF bookkeeping is omitted).
fn parse_header(h: &mut Rw2Header, data: &[u8], size: usize) -> i32 {
    *h = Rw2Header::default();
    let c = &mut h.c;

    // MKTAG('I','I','U','\0') == 0x00554949.
    let mut gb = ByteReader::new(data);
    if gb.get_le32() != 0x0055_4949 {
        return AVERROR_INVALIDDATA;
    }
    let ifd0 = gb.get_le32() as u64;
    if ifd0 < 8 || ifd0 + 2 > size as u64 {
        return AVERROR_INVALIDDATA;
    }
    gb.seek(ifd0 as usize);

    let nb_entries = gb.get_le16() as usize;
    if nb_entries > RW2_MAX_IFD0_ENTRIES || gb.left() < nb_entries * 12 {
        return AVERROR_INVALIDDATA;
    }

    for _ in 0..nb_entries {
        let tag = gb.get_le16() as u32;
        let type_ = gb.get_le16() as u32;
        let count = gb.get_le32();
        let next = gb.tell() + 4;

        let valid_type = type_ != 0 && (type_ as usize) < TYPE_SIZES.len();
        if !valid_type {
            gb.seek(next);
            continue;
        }

        // ff_tread_tag(): seek to the offset when the value does not fit in
        // the 4-byte field (or for IFD tags).
        if is_ifd(tag)
            || count > 4
            || !(TYPE_SIZES[type_ as usize].wrapping_mul(count) <= 4 || type_ == 2)
        {
            let off = gb.get_le32();
            gb.seek(off as usize);
        }

        match tag {
            0x02 => h.raw_width = tget(&mut gb, type_) as i32,
            0x03 => h.raw_height = tget(&mut gb, type_) as i32,
            0x04..=0x07 => h.border[(tag - 0x04) as usize] = tget(&mut gb, type_) as i32,
            0x09 => h.cfa = tget(&mut gb, type_) as i32,
            0x0A => h.bpp = tget(&mut gb, type_) as i32,
            0x112 => h.orientation = tget(&mut gb, type_) as i32,
            0x2D => h.raw_format = tget(&mut gb, type_) as i32,
            0x39 => {
                let n = read_array_count(&mut gb, type_, count, 26, 6);
                for j in 0..n as usize {
                    c.gamma_shift[j] = gb.get_le32();
                }
            }
            0x3A => {
                let n = read_array_count(&mut gb, type_, count, 26, 6);
                for j in 0..n as usize {
                    gb.seek(gb.tell() + 2);
                    c.gamma_point[j] = gb.get_le16();
                }
            }
            0x3B => c.datamax = (tget(&mut gb, type_) & 0xFFFF) as i32,
            0x3C..=0x3F => c.initial[(tag - 0x3C) as usize] = (tget(&mut gb, type_) & 0xFFFF) as i32,
            0x40 => {
                let n = read_array_count(&mut gb, type_, count, 70, 17);
                for k in 0..n as usize {
                    let mut v = u32::from(gb.get_le16());
                    let mut len = v.min(16) as i32;
                    v = u32::from(gb.get_le16());
                    let code = (v.min(0xFFF) & ((1u32 << len) - 1)) as u16;

                    // LibRaw takes the first match, drop codes never reached.
                    let mut j = 0;
                    while j < k && len != 0 {
                        let plen = c.code_len[j] as i32;
                        if plen != 0
                            && plen <= len
                            && (u32::from(code) >> (len - plen)) == u32::from(c.code_val[j])
                        {
                            len = 0;
                        }
                        j += 1;
                    }
                    c.code_len[k] = len as u8;
                    c.code_val[k] = code;
                }
            }
            0x41 => {
                let n = read_array_count(&mut gb, type_, count, 36, 17);
                for j in 0..n as usize {
                    let v = u32::from(gb.get_le16());
                    c.code_shift[j] = (v.min(64) & 0x1F) as u8;
                }
            }
            0x42 => {
                let v = tget(&mut gb, type_);
                h.nb_stripes = v.min(RW2_MAX_STRIPES as u32) as i32;
            }
            0x44..=0x46 => {
                let n = read_array_count(&mut gb, type_, count, 50, RW2_MAX_STRIPES as i32);
                for j in 0..n as usize {
                    let v = gb.get_le32();
                    if tag == 0x44 {
                        h.stripes[j].offset = v;
                    } else if tag == 0x45 {
                        h.stripes[j].left = v;
                    } else {
                        h.stripes[j].size_bits = v;
                    }
                }
            }
            0x47 | 0x48 => {
                let n = read_array_count(&mut gb, type_, count, 26, RW2_MAX_STRIPES as i32);
                for j in 0..n as usize {
                    let v = u32::from(gb.get_le16());
                    if tag == 0x47 {
                        h.stripes[j].width = v;
                    } else {
                        h.stripes[j].height = v;
                    }
                }
            }
            _ => {}
        }

        gb.seek(next);
    }

    0
}

/// `check_stripes()`.
fn check_stripes(h: &Rw2Header, payload_size: usize) -> i32 {
    let mut left: u32 = 0;

    if h.nb_stripes < 1 {
        return AVERROR_INVALIDDATA;
    }

    for i in 0..h.nb_stripes as usize {
        let st = &h.stripes[i];
        if st.left != left
            || st.height != h.raw_height as u32
            || st.width == 0
            || (st.width & 1) != 0
            || st.width > (h.raw_width as u32).wrapping_sub(left)
            || st.size_bits == 0
            || st.size_bits > i32::MAX as u32 - 7
            || st.offset as usize > payload_size
            || ((st.size_bits + 7) >> 3) as usize > payload_size - st.offset as usize
        {
            return AVERROR_INVALIDDATA;
        }
        left += st.width;
    }

    if left != h.raw_width as u32 {
        return AVERROR_INVALIDDATA;
    }

    0
}

fn reverse8(x: u8) -> u8 {
    x.reverse_bits()
}

/// FFmpeg's cached LE bit reader: the first stream bit is the LSB of the
/// returned value; reads past the end return zero bits.
struct BitReaderLe<'a> {
    data: &'a [u8],
    bit_pos: usize,
    size_bits: usize,
}

impl<'a> BitReaderLe<'a> {
    fn new(data: &'a [u8], size_bits: usize) -> Self {
        Self {
            data,
            bit_pos: 0,
            size_bits,
        }
    }

    fn bits_left(&self) -> i64 {
        self.size_bits as i64 - self.bit_pos as i64
    }

    fn bit(&self, pos: usize) -> u32 {
        if pos < self.size_bits {
            u32::from((self.data[pos >> 3] >> (pos & 7)) & 1)
        } else {
            0
        }
    }

    fn peek(&self, n: u32) -> u32 {
        let mut v = 0u32;
        for i in 0..n {
            v |= self.bit(self.bit_pos + i as usize) << i;
        }
        v
    }

    fn read(&mut self, n: u32) -> u32 {
        let v = self.peek(n);
        self.bit_pos += n as usize;
        v
    }
}

/// Sparse Huffman table with `VLC_INIT_OUTPUT_LE` semantics: the decoder
/// matches the stream bits MSB-first against each code (first stream bit =
/// code's MSB), which is exactly what the reversed LE lookup table does.
struct Rw2Vlc {
    maps: Vec<std::collections::HashMap<u32, i32>>,
    max_len: u32,
}

impl Rw2Vlc {
    fn build(codes: &[(u8, u16, i32)]) -> Result<Self, i32> {
        let mut maps: Vec<std::collections::HashMap<u32, i32>> = vec![Default::default(); 33];
        let mut max_len = 0u32;
        for &(len, code, sym) in codes {
            if len == 0 {
                continue;
            }
            let len = u32::from(len);
            if maps[len as usize].insert(u32::from(code), sym).is_some() {
                return Err(1); // "incorrect codes"
            }
            max_len = max_len.max(len);
        }
        Ok(Self { maps, max_len })
    }

    /// `get_vlc2()`: returns the symbol or -1 when no code matches.
    fn decode(&self, br: &mut BitReaderLe<'_>) -> i32 {
        let mut code = 0u32;
        for len in 1..=self.max_len as usize {
            code = (code << 1) | br.read(1);
            if let Some(&sym) = self.maps[len].get(&code) {
                return sym;
            }
        }
        -1
    }
}

/// `gamma_curve()`.
fn gamma_curve(c: &Rw2Coding, mut v: u32) -> i32 {
    let mut seg = 0usize;
    while seg < 5 && v >= u32::from(c.gamma_point[seg + 1]) {
        seg += 1;
    }

    let sh = c.gamma_shift[seg];
    let mut r = v.wrapping_sub(u32::from(c.gamma_point[seg]));
    if (sh & 0x1F) == 31 {
        r = if seg == 5 { 0xFFFF } else { 0 };
    } else if sh & 0x10 != 0 {
        r <<= sh & 0xF;
    } else if (sh & 0x1F) == 15 {
        r = 0;
    } else if sh & 0x1F != 0 {
        r = (r + (1 << ((sh & 0x1F) - 1))) >> (sh & 0x1F);
    }
    v = r;

    v.min(c.datamax as u32) as i32
}

/// `get_delta()`.
fn get_delta(c: &Rw2Coding, vlc: &Rw2Vlc, br: &mut BitReaderLe<'_>, delta: &mut i32) -> i32 {
    let sym = vlc.decode(br);
    if sym < RW2_SYM_ESC {
        if sym < 0 {
            return AVERROR_INVALIDDATA;
        }
        *delta = sym - RW2_SYM_DELTA;
        return 0;
    }

    let k = (sym - RW2_SYM_ESC) as usize;
    let shift = i32::from(c.code_shift[k]);
    let extra = k as i32 - shift;
    let mut d: i32 = 0;
    if extra > 0 {
        let v = br.read(extra as u32);
        let m = ((u32::from(reverse8((v & 0xFF) as u8)) << 8)
            | u32::from(reverse8(((v >> 8) & 0xFF) as u8)))
            >> (16 - extra);
        d = ((m << shift) & 0xFFFF) as i32;
        if v & 1 == 0 {
            d += (!shift).wrapping_sub(1 << k);
        }
    } else if k != 0 && br.peek(1) == 0 {
        d = (!shift).wrapping_sub(1 << k);
    }

    *delta = d + if shift != 0 { 1 << (shift - 1) } else { 0 };
    0
}

/// `decode_stripe()`.
fn decode_stripe(
    h: &Rw2Header,
    vlc: &Rw2Vlc,
    gamma: Option<&[i32]>,
    payload: &[u8],
    dst: &mut [u8],
    stride: usize,
    stripe: usize,
) -> i32 {
    let st = &h.stripes[stripe];
    let datamax = h.c.datamax;

    if st.offset as usize > payload.len() {
        return AVERROR_INVALIDDATA;
    }
    let data = &payload[st.offset as usize..];
    let mut bc = BitReaderLe::new(data, st.size_bits as usize);

    let mut line_base = h.c.initial;

    let mut y = 0u32;
    while y < st.height {
        let row0 = (y as usize) * stride;
        let row1 = row0 + stride;
        let mut cur = line_base;
        let mut x = 0u32;
        while x < st.width {
            const SLOT: [usize; 4] = [0, 2, 1, 3];
            for &j in SLOT.iter() {
                let mut delta = 0;
                let ret = get_delta(&h.c, vlc, &mut bc, &mut delta);
                if ret < 0 {
                    return ret;
                }
                cur[j] = (cur[j] + delta).clamp(0, datamax);
            }

            let w = st.width as usize;
            let l = st.left as usize;
            let px = (x as usize + l) * 2;
            if px + 4 > stride || row1 + stride > dst.len() {
                return AVERROR_INVALIDDATA;
            }
            let mut put = |idx: usize, v: i32| {
                let v = if let Some(g) = gamma {
                    *g.get(v as usize).unwrap_or(&v)
                } else {
                    v
                };
                dst[idx..idx + 2].copy_from_slice(&(v as u16).to_le_bytes());
            };
            put(row0 + px, cur[0]);
            put(row0 + px + 2, cur[1]);
            put(row1 + px, cur[2]);
            put(row1 + px + 2, cur[3]);

            if x == 0 {
                line_base = cur;
            }
            x += 2;
            let _ = w;
        }

        if bc.bits_left() < 0 {
            return AVERROR_INVALIDDATA;
        }
        y += 2;
    }

    0
}

/// `Panasonic RW2` decoder.
pub struct Rw2Decoder {
    h: Rw2Header,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for Rw2Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Rw2Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            h: Rw2Header::default(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `build_tables()`: sparse VLC + gamma LUT.
    fn build_tables(&self) -> Result<(Rw2Vlc, Option<Vec<i32>>), i32> {
        let c = &self.h.c;
        let mut codes: Vec<(u8, u16, i32)> = Vec::new();
        for k in 0..17i32 {
            let len = i32::from(c.code_len[k as usize]);
            let code = u32::from(c.code_val[k as usize]);
            if len == 0 {
                continue;
            }
            if c.code_shift[k as usize] != 0 || k >= RW2_JOINT_CATS || len + k > RW2_JOINT_BITS {
                codes.push((len as u8, code as u16, RW2_SYM_ESC + k));
                continue;
            }
            for m in 0..(1u32 << k) {
                let d = if k != 0 && (m >> (k - 1)) == 0 {
                    m as i32 + 1 - (1 << k)
                } else {
                    m as i32
                };
                codes.push((
                    (len + k) as u8,
                    ((code << k) | m) as u16,
                    RW2_SYM_DELTA + d,
                ));
            }
        }
        let vlc = Rw2Vlc::build(&codes).map_err(|_| AVERROR_INVALIDDATA)?;

        let mut gamma = vec![0i32; c.datamax.max(0) as usize + 1];
        let mut use_gamma = false;
        for (i, g) in gamma.iter_mut().enumerate() {
            *g = gamma_curve(c, i as u32);
            use_gamma |= *g != i as i32;
        }

        Ok((vlc, if use_gamma { Some(gamma) } else { None }))
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let ret = parse_header(&mut self.h, data, data.len());
        if ret < 0 {
            return Err(ret);
        }

        let h = &self.h;
        if h.raw_format != 8 {
            if h.raw_format == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            return Err(AVERROR_PATCHWELCOME);
        }
        if !(1..=4).contains(&h.cfa)
            || !(8..=16).contains(&h.bpp)
            || (h.raw_width & 1) != 0
            || (h.raw_height & 1) != 0
        {
            return Err(AVERROR_INVALIDDATA);
        }

        let w = h.raw_width;
        let hh = h.raw_height;
        if w <= 0 || hh <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if w > (1 << 16) || hh > (1 << 16) || (w as i64) * (hh as i64) > (1 << 28) {
            return Err(AVERROR_INVALIDDATA);
        }

        let ret = check_stripes(h, data.len());
        if ret < 0 {
            return Err(ret);
        }

        let pix_fmt = match h.cfa {
            1 => AV_PIX_FMT_BAYER_RGGB16LE,
            2 => AV_PIX_FMT_BAYER_GRBG16LE,
            3 => AV_PIX_FMT_BAYER_GBRG16LE,
            _ => AV_PIX_FMT_BAYER_BGGR16LE,
        };

        let (vlc, gamma) = self.build_tables()?;

        let stride = ((w as usize * 2) + STRIDE_ALIGN - 1) & !(STRIDE_ALIGN - 1);
        let mut plane = vec![0u8; stride * hh as usize];

        for i in 0..h.nb_stripes as usize {
            let ret = decode_stripe(h, &vlc, gamma.as_deref(), data, &mut plane, stride, i);
            if ret < 0 {
                return Err(ret);
            }
        }

        let mut f = AVFrame::new();
        f.format = pix_fmt;
        f.width = w;
        f.height = hh;
        f.linesize[0] = stride as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&plane));
        f.pict_type = rustmpeg_util::frame::picture_type::I;

        // Crop rectangle (export_metadata): even crops keep the CFA phase.
        let b = h.border;
        if b[0] >= 0
            && b[1] >= 0
            && b[0] < b[2]
            && b[2] <= h.raw_height
            && b[1] < b[3]
            && b[3] <= h.raw_width
        {
            f.crop_top = (b[0] & !1) as usize;
            f.crop_left = (b[1] & !1) as usize;
            f.crop_bottom = ((h.raw_height - b[2]) & !1) as usize;
            f.crop_right = ((h.raw_width - b[3]) & !1) as usize;
        }

        Ok(f)
    }
}

impl Decoder for Rw2Decoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let f = self.decode_packet(pkt.data())?;
                self.queue.push_back(f);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_RW2
    }

    fn name(&self) -> &'static str {
        "rw2"
    }
}
