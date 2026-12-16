//! Lossless JPEG encoder — port of `libavcodec/ljpegenc.c` together with the
//! shared pieces it uses from `mjpegenc_common.c`, `mjpeg.h` and
//! `jpegtabs.h` (release/9.1).

use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_LJPEG;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{av_reduce, AVFrame, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `FF_INPUT_BUFFER_MIN_SIZE`.
const FF_INPUT_BUFFER_MIN_SIZE: u64 = 16384;
/// `FF_COMPLIANCE_UNOFFICIAL`.
const FF_COMPLIANCE_UNOFFICIAL: i32 = -1;
const AVCOL_RANGE_MPEG: i32 = 1;
const AVCOL_RANGE_JPEG: i32 = 2;
/// `LIBAVCODEC_IDENT` for the oracle build (libavcodec 63.24.100).
const LIBAVCODEC_IDENT: &str = "Lavc63.24.100";

// Pixel formats not exported as constants by rustmpeg-util::pixfmt.
const AV_PIX_FMT_YUVJ422P: i32 = 13;
const AV_PIX_FMT_BGR0: i32 = 121;

// JPEG markers (mjpeg.h).
const SOF3: u8 = 0xc3;
const DHT: u8 = 0xc4;
const SOI: u8 = 0xd8;
const EOI: u8 = 0xd9;
const SOS: u8 = 0xda;
const APP0: u8 = 0xe0;
const COM: u8 = 0xfe;

// jpegtabs.h
const BITS_DC_LUMINANCE: [u8; 17] = [0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const VAL_DC: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const BITS_DC_CHROMINANCE: [u8; 17] = [0, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const BITS_AC_LUMINANCE: [u8; 17] = [0, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
const VAL_AC_LUMINANCE: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];
const BITS_AC_CHROMINANCE: [u8; 17] = [0, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
const VAL_AC_CHROMINANCE: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

fn put_marker(pb: &mut PutBitContext, marker: u8) {
    pb.put_bits(8, 0xff);
    pb.put_bits(8, marker as u64);
}

/// `ff_put_string(pb, s, 1)`: the string plus its terminating zero.
fn put_cstring(pb: &mut PutBitContext, s: &str) {
    for b in s.bytes() {
        pb.put_bits(8, b as u64);
    }
    pb.put_bits(8, 0);
}

/// `PREDICT()` from mjpeg.h (int arithmetic, wrapping like C).
fn predict(predictor: i32, topleft: i32, top: i32, left: i32) -> i32 {
    match predictor {
        0 => 0,
        1 => left,
        2 => top,
        3 => topleft,
        4 => left.wrapping_add(top).wrapping_sub(topleft),
        5 => left.wrapping_add(top.wrapping_sub(topleft) >> 1),
        6 => top.wrapping_add(left.wrapping_sub(topleft) >> 1),
        _ => left.wrapping_add(top) >> 1,
    }
}

/// `ff_mjpeg_build_huffman_codes`.
fn build_huffman_codes(size: &mut [u8; 12], code: &mut [u16; 12], bits: &[u8; 17], val: &[u8]) {
    let mut k = 0usize;
    let mut c: u32 = 0;
    for i in 1..=16usize {
        for _ in 0..bits[i] {
            let sym = val[k] as usize;
            k += 1;
            size[sym] = i as u8;
            code[sym] = c as u16;
            c += 1;
        }
        c <<= 1;
    }
}

/// `ff_mjpeg_encode_dc`.
fn encode_dc(pb: &mut PutBitContext, val: i32, huff_size: &[u8; 12], huff_code: &[u16; 12]) {
    if val == 0 {
        pb.put_bits(huff_size[0] as i32, huff_code[0] as u64);
    } else {
        let mut mant = val;
        let mut v = val;
        if v < 0 {
            v = -v;
            mant -= 1;
        }
        let nbits = 32 - (v as u32).leading_zeros();
        pb.put_bits(
            huff_size[nbits as usize] as i32,
            huff_code[nbits as usize] as u64,
        );
        pb.put_bits(nbits as i32, (mant as u32 as u64) & ((1u64 << nbits) - 1));
    }
}

/// `put_bytes_left(pb, 0)` against a buffer of `buf_end` bytes.
fn put_bytes_left(pb: &PutBitContext, buf_end: usize) -> i32 {
    let x = buf_end as i32 - pb.put_bits_ptr() as i32;
    let bit_left_derived = 8 * x - pb.put_bits_left(buf_end);
    x - (bit_left_derived >> 3)
}

fn plane_byte(plane: &[u8], off: isize) -> Result<u8, i32> {
    if off < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    plane.get(off as usize).copied().ok_or(AVERROR_INVALIDDATA)
}

fn chroma_sub_sample(fmt: i32) -> (i32, i32) {
    if fmt == AV_PIX_FMT_YUV420P || fmt == AV_PIX_FMT_YUVJ420P {
        (1, 1)
    } else if fmt == AV_PIX_FMT_YUV422P || fmt == AV_PIX_FMT_YUVJ422P {
        (1, 0)
    } else {
        (0, 0)
    }
}

/// Lossless JPEG encoder (`libavcodec/ljpegenc.c`, `AV_CODEC_ID_LJPEG`).
#[derive(Debug)]
pub struct LjpegEncoder {
    pred: i32,
    strict_std_compliance: i32,
    width: i32,
    height: i32,
    pix_fmt: i32,
    color_range: i32,
    sar: AVRational,
    hsample: [i32; 4],
    vsample: [i32; 4],
    huff_size_dc_luminance: [u8; 12],
    huff_code_dc_luminance: [u16; 12],
    huff_size_dc_chrominance: [u8; 12],
    huff_code_dc_chrominance: [u16; 12],
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for LjpegEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl LjpegEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pred: 1,
            strict_std_compliance: 0,
            width: 0,
            height: 0,
            pix_fmt: -1,
            color_range: 0,
            sar: AVRational::new(0, 1),
            hsample: [0; 4],
            vsample: [0; 4],
            huff_size_dc_luminance: [0; 12],
            huff_code_dc_luminance: [0; 12],
            huff_size_dc_chrominance: [0; 12],
            huff_code_dc_chrominance: [0; 12],
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `pred` option (1=left, 2=plane, 3=median; default 1).
    pub fn set_pred(&mut self, pred: i32) -> Result<(), i32> {
        if !(1..=3).contains(&pred) {
            return Err(AVERROR_EINVAL);
        }
        self.pred = pred;
        Ok(())
    }

    /// `strict_std_compliance` context field (default 0 = normal).
    pub fn set_strict_std_compliance(&mut self, v: i32) {
        self.strict_std_compliance = v;
    }

    fn accepted_pix_fmt(fmt: i32) -> bool {
        fmt == AV_PIX_FMT_BGR24
            || fmt == AV_PIX_FMT_BGRA
            || fmt == AV_PIX_FMT_BGR0
            || fmt == AV_PIX_FMT_YUVJ420P
            || fmt == AV_PIX_FMT_YUVJ444P
            || fmt == AV_PIX_FMT_YUVJ422P
            || fmt == AV_PIX_FMT_YUV420P
            || fmt == AV_PIX_FMT_YUV444P
            || fmt == AV_PIX_FMT_YUV422P
    }

    fn is_bgr(fmt: i32) -> bool {
        fmt == AV_PIX_FMT_BGR0 || fmt == AV_PIX_FMT_BGRA || fmt == AV_PIX_FMT_BGR24
    }

    /// `ff_mjpeg_init_hvsample`.
    fn init_hvsample(&mut self) {
        let pf = self.pix_fmt;
        if pf == AV_PIX_FMT_BGR0 || pf == AV_PIX_FMT_BGRA || pf == AV_PIX_FMT_BGR24 {
            self.hsample = [1; 4];
            self.vsample = [1; 4];
        } else if pf == AV_PIX_FMT_YUV444P || pf == AV_PIX_FMT_YUVJ444P {
            self.vsample = [2, 2, 2, 0];
            self.hsample = [1, 1, 1, 0];
        } else {
            let (chroma_h_shift, chroma_v_shift) = chroma_sub_sample(pf);
            self.vsample = [2, 2 >> chroma_v_shift, 2 >> chroma_v_shift, 0];
            self.hsample = [2, 2 >> chroma_h_shift, 2 >> chroma_h_shift, 0];
        }
    }

    /// `ff_mjpeg_encode_check_pix_fmt`.
    fn check_pix_fmt(&self) -> Result<(), i32> {
        let pf = self.pix_fmt;
        if self.strict_std_compliance > FF_COMPLIANCE_UNOFFICIAL
            && self.color_range != AVCOL_RANGE_JPEG
            && (pf == AV_PIX_FMT_YUV420P
                || pf == AV_PIX_FMT_YUV422P
                || pf == AV_PIX_FMT_YUV444P
                || self.color_range == AVCOL_RANGE_MPEG)
        {
            return Err(AVERROR_EINVAL);
        }
        Ok(())
    }

    fn put_huffman_table(
        pb: &mut PutBitContext,
        table_class: u32,
        table_id: u32,
        bits_table: &[u8; 17],
        value_table: &[u8],
    ) -> usize {
        pb.put_bits(4, table_class as u64);
        pb.put_bits(4, table_id as u64);
        let mut n = 0usize;
        for i in 1..=16 {
            n += bits_table[i] as usize;
            pb.put_bits(8, bits_table[i] as u64);
        }
        for i in 0..n {
            pb.put_bits(8, value_table[i] as u64);
        }
        n + 17
    }

    /// `jpeg_table_header` for the lossless encoder (`m == NULL`,
    /// `use_slices == 0`): DHT with the four default tables.
    fn put_table_header(pb: &mut PutBitContext) {
        put_marker(pb, DHT);
        let size = 2
            + (17 + VAL_DC.len())
            + (17 + VAL_DC.len())
            + (17 + VAL_AC_LUMINANCE.len())
            + (17 + VAL_AC_CHROMINANCE.len());
        pb.put_bits(16, size as u64);
        Self::put_huffman_table(pb, 0, 0, &BITS_DC_LUMINANCE, &VAL_DC);
        Self::put_huffman_table(pb, 0, 1, &BITS_DC_CHROMINANCE, &VAL_DC);
        Self::put_huffman_table(pb, 1, 0, &BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE);
        Self::put_huffman_table(pb, 1, 1, &BITS_AC_CHROMINANCE, &VAL_AC_CHROMINANCE);
    }

    /// `jpeg_put_comments` (no ICC/gain-map frame side data in this model).
    fn put_comments(&self, pb: &mut PutBitContext) {
        if self.sar.num > 0 && self.sar.den > 0 {
            let mut sar = self.sar;
            if sar.num > 65535 || sar.den > 65535 {
                let (n, d, _exact) = av_reduce(sar.num as i64, sar.den as i64, 65535);
                sar = AVRational::new(n, d);
            }
            put_marker(pb, APP0);
            pb.put_bits(16, 16);
            put_cstring(pb, "JFIF");
            pb.put_bits(16, 0x0102);
            pb.put_bits(8, 0);
            pb.put_bits(16, sar.num as u16 as u64);
            pb.put_bits(16, sar.den as u16 as u64);
            pb.put_bits(8, 0);
            pb.put_bits(8, 0);
        }

        put_marker(pb, COM);
        pb.put_bits(16, (LIBAVCODEC_IDENT.len() + 3) as u64);
        put_cstring(pb, LIBAVCODEC_IDENT);

        if (((self.pix_fmt == AV_PIX_FMT_YUV420P
            || self.pix_fmt == AV_PIX_FMT_YUV422P
            || self.pix_fmt == AV_PIX_FMT_YUV444P)
            && self.color_range != AVCOL_RANGE_JPEG)
            || self.color_range == AVCOL_RANGE_MPEG)
        {
            put_marker(pb, COM);
            pb.put_bits(16, ("CS=ITU601".len() + 3) as u64);
            put_cstring(pb, "CS=ITU601");
        }
    }

    /// `ff_mjpeg_encode_picture_header` for LJPEG.
    fn put_picture_header(&self, pb: &mut PutBitContext) {
        let components = 3 + i32::from(self.pix_fmt == AV_PIX_FMT_BGRA);
        let hsample = self.hsample;
        let vsample = self.vsample;

        put_marker(pb, SOI);
        self.put_comments(pb);
        Self::put_table_header(pb);

        put_marker(pb, SOF3);
        pb.put_bits(16, (8 + 3 * components) as u64);
        if Self::is_bgr(self.pix_fmt) {
            pb.put_bits(8, 9); // 9 bits/component RCT
        } else {
            pb.put_bits(8, 8); // 8 bits/component
        }
        pb.put_bits(16, self.height as u16 as u64);
        pb.put_bits(16, self.width as u16 as u64);
        pb.put_bits(8, components as u64);

        // Y
        pb.put_bits(8, 1);
        pb.put_bits(4, hsample[0] as u64);
        pb.put_bits(4, vsample[0] as u64);
        pb.put_bits(8, 0);
        // Cb
        pb.put_bits(8, 2);
        pb.put_bits(4, hsample[1] as u64);
        pb.put_bits(4, vsample[1] as u64);
        pb.put_bits(8, 0);
        // Cr
        pb.put_bits(8, 3);
        pb.put_bits(4, hsample[2] as u64);
        pb.put_bits(4, vsample[2] as u64);
        pb.put_bits(8, 0);
        if components == 4 {
            pb.put_bits(8, 4);
            pb.put_bits(4, hsample[3] as u64);
            pb.put_bits(4, vsample[3] as u64);
            pb.put_bits(8, 0);
        }

        // scan header
        put_marker(pb, SOS);
        pb.put_bits(16, (6 + 2 * components) as u64);
        pb.put_bits(8, components as u64);
        // Y
        pb.put_bits(8, 1);
        pb.put_bits(4, 0);
        pb.put_bits(4, 0);
        // Cb
        pb.put_bits(8, 2);
        pb.put_bits(4, 1);
        pb.put_bits(4, 0);
        // Cr
        pb.put_bits(8, 3);
        pb.put_bits(4, 1);
        pb.put_bits(4, 0);
        if components == 4 {
            pb.put_bits(8, 4);
            pb.put_bits(4, 0);
            pb.put_bits(4, 0);
        }
        pb.put_bits(8, self.pred as u64);
        pb.put_bits(8, 0); // Se
        pb.put_bits(8, 0); // Ah/Al
    }

    /// `ljpeg_encode_bgr`.
    fn encode_bgr(
        &self,
        pb: &mut PutBitContext,
        frame: &AVFrame,
        buf_end: usize,
    ) -> Result<(), i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        let linesize = frame.linesize[0];
        if linesize < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let is_bgra = self.pix_fmt == AV_PIX_FMT_BGRA;
        let is_bgr24 = self.pix_fmt == AV_PIX_FMT_BGR24;
        let bytes_pp = if is_bgr24 { 3 } else { 4 };
        let mut buffer = vec![[0u16; 4]; width + 1];
        for i in 0..4 {
            buffer[0][i] = 1 << (9 - 1);
        }
        let plane = frame.plane(0);
        for y in 0..height {
            let modified_predictor = if y != 0 { self.pred } else { 1 };
            if put_bytes_left(pb, buf_end) < (width * 4 * 4) as i32 {
                return Err(-1);
            }
            let row_off = y
                .checked_mul(linesize as usize)
                .ok_or(AVERROR_INVALIDDATA)?;
            let row_end = row_off
                .checked_add(width * bytes_pp)
                .ok_or(AVERROR_INVALIDDATA)?;
            let row = plane.get(row_off..row_end).ok_or(AVERROR_INVALIDDATA)?;

            let mut left = [0i32; 4];
            let mut top = [0i32; 4];
            let mut topleft = [0i32; 4];
            for i in 0..4 {
                top[i] = buffer[0][i] as i32;
                left[i] = buffer[0][i] as i32;
                topleft[i] = buffer[0][i] as i32;
            }

            for x in 0..width {
                if is_bgr24 {
                    buffer[x][1] = (row[3 * x] as i32 - row[3 * x + 1] as i32 + 0x100) as u16;
                    buffer[x][2] = (row[3 * x + 2] as i32 - row[3 * x + 1] as i32 + 0x100) as u16;
                    buffer[x][0] =
                        ((row[3 * x] as i32 + 2 * row[3 * x + 1] as i32 + row[3 * x + 2] as i32)
                            >> 2) as u16;
                } else {
                    buffer[x][1] = (row[4 * x] as i32 - row[4 * x + 1] as i32 + 0x100) as u16;
                    buffer[x][2] = (row[4 * x + 2] as i32 - row[4 * x + 1] as i32 + 0x100) as u16;
                    buffer[x][0] =
                        ((row[4 * x] as i32 + 2 * row[4 * x + 1] as i32 + row[4 * x + 2] as i32)
                            >> 2) as u16;
                    if is_bgra {
                        buffer[x][3] = row[4 * x + 3] as u16;
                    }
                }

                for i in 0..3 + usize::from(is_bgra) {
                    let pred = predict(modified_predictor, topleft[i], top[i], left[i]);
                    topleft[i] = top[i];
                    top[i] = buffer[x + 1][i] as i32;
                    left[i] = buffer[x][i] as i32;
                    let diff = ((left[i] - pred + 0x100) & 0x1ff) - 0x100;
                    if i == 0 || i == 3 {
                        encode_dc(
                            pb,
                            diff,
                            &self.huff_size_dc_luminance,
                            &self.huff_code_dc_luminance,
                        );
                    } else {
                        encode_dc(
                            pb,
                            diff,
                            &self.huff_size_dc_chrominance,
                            &self.huff_code_dc_chrominance,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// `ljpeg_encode_yuv_mb`.
    fn encode_yuv_mb(
        &self,
        pb: &mut PutBitContext,
        frame: &AVFrame,
        predictor: i32,
        mb_x: i32,
        mb_y: i32,
    ) -> Result<(), i32> {
        for i in 0..3usize {
            let h = self.hsample[i];
            let v = self.vsample[i];
            let linesize = frame.linesize[i];
            if linesize < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let plane = frame.plane(i);
            for y in 0..v {
                for x in 0..h {
                    let row = (v * mb_y + y) as isize;
                    let col = (h * mb_x + x) as isize;
                    let off = row * linesize as isize + col;
                    let ptr = plane_byte(plane, off)? as i32;
                    let pred;
                    if mb_x == 0 || mb_y == 0 {
                        if y == 0 && mb_y == 0 {
                            if x == 0 && mb_x == 0 {
                                pred = 128;
                            } else {
                                pred = plane_byte(plane, off - 1)? as i32;
                            }
                        } else if x == 0 && mb_x == 0 {
                            pred = plane_byte(plane, off - linesize as isize)? as i32;
                        } else {
                            pred = predict(
                                predictor,
                                plane_byte(plane, off - linesize as isize - 1)? as i32,
                                plane_byte(plane, off - linesize as isize)? as i32,
                                plane_byte(plane, off - 1)? as i32,
                            );
                        }
                    } else {
                        pred = predict(
                            predictor,
                            plane_byte(plane, off - linesize as isize - 1)? as i32,
                            plane_byte(plane, off - linesize as isize)? as i32,
                            plane_byte(plane, off - 1)? as i32,
                        );
                    }
                    let val = ptr - pred;
                    if i == 0 {
                        encode_dc(
                            pb,
                            val,
                            &self.huff_size_dc_luminance,
                            &self.huff_code_dc_luminance,
                        );
                    } else {
                        encode_dc(
                            pb,
                            val,
                            &self.huff_size_dc_chrominance,
                            &self.huff_code_dc_chrominance,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// `ljpeg_encode_yuv`.
    fn encode_yuv(
        &self,
        pb: &mut PutBitContext,
        frame: &AVFrame,
        buf_end: usize,
    ) -> Result<(), i32> {
        let mb_width = (self.width + self.hsample[0] - 1) / self.hsample[0];
        let mb_height = (self.height + self.vsample[0] - 1) / self.vsample[0];
        for mb_y in 0..mb_height {
            if put_bytes_left(pb, buf_end) < mb_width * 4 * 3 * self.hsample[0] * self.vsample[0] {
                return Err(-1);
            }
            for mb_x in 0..mb_width {
                self.encode_yuv_mb(pb, frame, self.pred, mb_x, mb_y)?;
            }
        }
        Ok(())
    }

    /// `ljpeg_encode_frame`.
    fn encode_frame(&mut self, pict: &AVFrame) -> Result<Vec<u8>, i32> {
        let width = self.width;
        let height = self.height;
        let mb_width = (width + self.hsample[0] - 1) / self.hsample[0];
        let mb_height = (height + self.vsample[0] - 1) / self.vsample[0];

        let mut max_pkt_size: u64 = FF_INPUT_BUFFER_MIN_SIZE;
        if self.pix_fmt == AV_PIX_FMT_BGR0 || self.pix_fmt == AV_PIX_FMT_BGR24 {
            max_pkt_size += width as u64 * height as u64 * 3 * 4;
        } else if self.pix_fmt == AV_PIX_FMT_BGRA {
            max_pkt_size += width as u64 * height as u64 * 4 * 4;
        } else {
            max_pkt_size += mb_width as u64
                * mb_height as u64
                * 3
                * 4
                * self.hsample[0] as u64
                * self.vsample[0] as u64;
        }
        // ff_mjpeg_add_icc_profile_size(): no ICC side data in this model.
        if max_pkt_size > i32::MAX as u64 {
            return Err(AVERROR_EINVAL);
        }
        let max = max_pkt_size as usize;

        let mut pb = PutBitContext::with_capacity(max);
        self.put_picture_header(&mut pb);
        let header_bits = pb.put_bits_count();
        if Self::is_bgr(self.pix_fmt) {
            self.encode_bgr(&mut pb, pict, max)?;
        } else {
            self.encode_yuv(&mut pb, pict, max)?;
        }
        let mut out = escape_ff(&mut pb, (header_bits >> 3) as usize, max)?;
        // ff_mjpeg_encode_picture_trailer
        out.push(0xff);
        out.push(EOI);
        Ok(out)
    }
}

/// `ff_mjpeg_escape_FF` followed by the EOI marker write (done by caller).
fn escape_ff(pb: &mut PutBitContext, start: usize, buf_end: usize) -> Result<Vec<u8>, i32> {
    let pad = (-pb.put_bits_count()) & 7;
    if pad != 0 {
        pb.put_bits(pad, (1u64 << pad) - 1);
    }
    pb.flush_put_bits();
    let mut data = pb.output().to_vec();
    let size = data.len().checked_sub(start).ok_or(AVERROR_INVALIDDATA)?;
    let mut ff_count = 0usize;
    for &b in &data[start..start + size] {
        if b == 0xff {
            ff_count += 1;
        }
    }
    if ff_count == 0 {
        return Ok(data);
    }
    if data.len() + ff_count > buf_end {
        return Err(AVERROR_INVALIDDATA);
    }
    data.resize(data.len() + ff_count, 0);
    let mut ff = ff_count;
    let mut i = size as isize - 1;
    while ff > 0 {
        let idx = start + i as usize;
        let v = data[idx];
        if v == 0xff {
            data[idx + ff] = 0;
            ff -= 1;
        }
        data[idx + ff] = v;
        i -= 1;
    }
    Ok(data)
}

impl Encoder for LjpegEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 || !Self::accepted_pix_fmt(par.format) {
            return Err(AVERROR_EINVAL);
        }
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
        self.color_range = par.color_range;
        self.sar = par.sample_aspect_ratio;
        if let Err(e) = self.check_pix_fmt() {
            return Err(e);
        }
        self.init_hvsample();
        build_huffman_codes(
            &mut self.huff_size_dc_luminance,
            &mut self.huff_code_dc_luminance,
            &BITS_DC_LUMINANCE,
            &VAL_DC,
        );
        build_huffman_codes(
            &mut self.huff_size_dc_chrominance,
            &mut self.huff_code_dc_chrominance,
            &BITS_DC_CHROMINANCE,
            &VAL_DC,
        );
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
                let data = self.encode_frame(f)?;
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
        AV_CODEC_ID_LJPEG
    }

    fn name(&self) -> &'static str {
        "ljpeg"
    }
}
