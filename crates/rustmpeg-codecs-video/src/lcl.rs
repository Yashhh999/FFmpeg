//! LCL (LossLess Codec Library) MSZH/ZLIB decoder — port of
//! `libavcodec/lcldec.c` (mszh_decomp LZ, zlib_decomp via our inflate,
//! PNG-filter undo, bottom-up colorspace conversion for all imgtypes).

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MSZH, AV_CODEC_ID_ZLIB};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const IMGTYPE_YUV111: i32 = 0;
const IMGTYPE_YUV422: i32 = 1;
const IMGTYPE_RGB24: i32 = 2;
const IMGTYPE_YUV411: i32 = 3;
const IMGTYPE_YUV211: i32 = 4;
const IMGTYPE_YUV420: i32 = 5;

const COMP_MSZH: i32 = 0;
const COMP_MSZH_NOCOMP: i32 = 1;
const COMP_ZLIB_NORMAL: i32 = -1;

const FLAG_MULTITHREAD: u8 = 1;
const FLAG_PNGFILTER: u8 = 4;

fn ffalign(x: i64, a: i64) -> i64 {
    ((x + a - 1) / a) * a
}

/// MSZH LZ decompression (literal port of mszh_decomp).
fn mszh_decomp(src: &[u8], dest: &mut [u8]) -> usize {
    let destsize = dest.len();
    let mut srcptr = 0usize;
    let mut destptr = 0usize;
    if src.is_empty() {
        return 0;
    }
    let mut mask = src[srcptr] as u32;
    srcptr += 1;
    let mut maskbit: u32 = 0x80;
    while srcptr < src.len() && destptr < destsize {
        if mask & maskbit == 0 {
            let n = 4.min(src.len() - srcptr).min(destsize - destptr);
            dest[destptr..destptr + n].copy_from_slice(&src[srcptr..srcptr + n]);
            destptr += 4;
            srcptr += 4;
        } else {
            let ofsfull = u16::from_le_bytes([src[srcptr], src[srcptr + 1]]) as usize;
            srcptr += 2;
            let mut cnt = (ofsfull >> 11) + 1;
            let mut ofs = ofsfull & 0x7ff;
            ofs = ofs.min(destptr);
            cnt *= 4;
            cnt = cnt.min(destsize - destptr);
            if ofs > 0 {
                for i in 0..cnt {
                    let v = dest[destptr - ofs + (i % ofs)];
                    dest[destptr + i] = v;
                }
            } else {
                for b in &mut dest[destptr..destptr + cnt] {
                    *b = 0;
                }
            }
            destptr += cnt;
        }
        maskbit >>= 1;
        if maskbit == 0 {
            if srcptr >= src.len() {
                break;
            }
            mask = src[srcptr] as u32;
            srcptr += 1;
            while mask == 0 {
                if destsize - destptr < 32 || src.len() - srcptr < 32 {
                    break;
                }
                dest[destptr..destptr + 32].copy_from_slice(&src[srcptr..srcptr + 32]);
                destptr += 32;
                srcptr += 32;
                if srcptr >= src.len() {
                    mask = 0x80; // upstream reads padding; stop spuriously
                    break;
                }
                mask = src[srcptr] as u32;
                srcptr += 1;
            }
            maskbit = 0x80;
        }
    }
    if destptr < destsize {
        for b in &mut dest[destptr..] {
            *b = 0;
        }
    }
    destptr
}

/// LCL decoder.
#[derive(Debug)]
pub struct LclDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    codec_id: i32,
    width: i32,
    height: i32,
    imgtype: i32,
    compression: i32,
    flags: u8,
    decomp_size: usize,
    decomp_buf: Vec<u8>,
}

impl Default for LclDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            codec_id: 0,
            width: 0,
            height: 0,
            imgtype: 0,
            compression: 0,
            flags: 0,
            decomp_size: 0,
            decomp_buf: Vec::new(),
        }
    }
}

impl LclDecoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        let mut d = Self::default();
        d.codec_id = codec_id;
        d
    }

    fn pix_fmt(&self) -> i32 {
        match self.imgtype {
            IMGTYPE_YUV111 => AV_PIX_FMT_YUV444P,
            IMGTYPE_YUV422 => AV_PIX_FMT_YUV422P,
            IMGTYPE_RGB24 => AV_PIX_FMT_BGR24,
            IMGTYPE_YUV411 => AV_PIX_FMT_YUV411P,
            IMGTYPE_YUV211 => AV_PIX_FMT_YUV422P,
            IMGTYPE_YUV420 => AV_PIX_FMT_YUV420P,
            _ => -1,
        }
    }

    fn dims(&self, plane: usize) -> (usize, usize) {
        let (w, h) = (self.width as usize, self.height as usize);
        match (self.imgtype, plane) {
            (IMGTYPE_YUV422, 1) | (IMGTYPE_YUV422, 2) => (w / 2, h),
            (IMGTYPE_YUV411, 1) | (IMGTYPE_YUV411, 2) => (w / 4, h),
            (IMGTYPE_YUV211, 1) | (IMGTYPE_YUV211, 2) => (w / 2, h),
            (IMGTYPE_YUV420, 1) | (IMGTYPE_YUV420, 2) => (w / 2, h / 2),
            _ => (w, h),
        }
    }

    fn zlib_decomp(&self, src: &[u8], offset: usize, expected: usize) -> Result<usize, i32> {
        let out = rustmpeg_bitstream::inflate::inflate_zlib(src)
            .map_err(|_| AVERROR_INVALIDDATA)?;
        if expected != out.len() {
            if expected > out.len() {
                return Ok(out.len());
            }
            return Err(AVERROR_INVALIDDATA);
        }
        let _ = offset;
        Ok(out.len())
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        let mut encoded_owned: Vec<u8>;
        let mut encoded: &[u8] = data;
        let mut len = data.len();

        // ---- decompress ----
        match self.codec_id {
            AV_CODEC_ID_MSZH => match self.compression {
                COMP_MSZH => {
                    if (self.imgtype == IMGTYPE_RGB24
                        && len == ffalign(width as i64 * 3, 4) as usize * height)
                        || (self.imgtype == IMGTYPE_YUV111 && len == width * height * 3)
                    {
                        // stored uncompressed; encoded stays = data
                    } else if self.flags & FLAG_MULTITHREAD != 0 {
                        if len < 8 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let mthread_inlen =
                            u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
                        let mthread_outlen =
                            u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
                        if len - 8 < mthread_inlen {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let mthread_outlen = mthread_outlen.min(self.decomp_size);
                        let mut buf = vec![0u8; self.decomp_size];
                        let d1 = mszh_decomp(&data[8..8 + mthread_inlen], &mut buf[..]);
                        if mthread_outlen != d1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let d2 = mszh_decomp(
                            &data[8 + mthread_inlen..],
                            &mut buf[mthread_outlen..],
                        );
                        if mthread_outlen != d2 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        encoded_owned = buf;
                        encoded = &encoded_owned;
                        len = self.decomp_size;
                    } else {
                        let mut buf = vec![0u8; self.decomp_size];
                        let dlen = mszh_decomp(data, &mut buf[..]);
                        if self.decomp_size != dlen && self.decomp_size != dlen + 2 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        encoded_owned = buf;
                        encoded = &encoded_owned;
                        len = dlen;
                    }
                }
                COMP_MSZH_NOCOMP => {
                    let (bppx2, aligned_width) = match self.imgtype {
                        IMGTYPE_YUV111 | IMGTYPE_RGB24 => (6usize, width),
                        IMGTYPE_YUV422 => (4usize, width & !3),
                        IMGTYPE_YUV211 => (4usize, width),
                        IMGTYPE_YUV411 => (3usize, width & !3),
                        IMGTYPE_YUV420 => (3usize, width),
                        _ => (0usize, width),
                    };
                    if len < (aligned_width * height * bppx2) >> 1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                _ => return Err(AVERROR_INVALIDDATA),
            },
            AV_CODEC_ID_ZLIB => {
                if self.compression == COMP_ZLIB_NORMAL
                    && self.imgtype == IMGTYPE_RGB24
                    && len == width * height * 3
                {
                    if self.flags & FLAG_PNGFILTER != 0 {
                        encoded_owned = data.to_vec();
                        encoded = &encoded_owned;
                    } else {
                        return self.make_frame(&[], len, width, height);
                    }
                } else if self.flags & FLAG_MULTITHREAD != 0 {
                    if len < 8 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut mthread_inlen =
                        u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
                    mthread_inlen = mthread_inlen.min(len - 8);
                    let mthread_outlen =
                        (u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize)
                            .min(self.decomp_size);
                    let mut buf = vec![0u8; self.decomp_size];
                    let r1 = self.zlib_decomp(&data[8..8 + mthread_inlen], 0, mthread_outlen)?;
                    buf[..r1].copy_from_slice(
                        &rustmpeg_bitstream::inflate::inflate_zlib(&data[8..8 + mthread_inlen])
                            .map_err(|_| AVERROR_INVALIDDATA)?[..r1],
                    );
                    let src2 = &data[8 + mthread_inlen..];
                    let r2 = self.zlib_decomp(src2, mthread_outlen, mthread_outlen)?;
                    let out2 = rustmpeg_bitstream::inflate::inflate_zlib(src2)
                        .map_err(|_| AVERROR_INVALIDDATA)?;
                    buf[mthread_outlen..mthread_outlen + r2]
                        .copy_from_slice(&out2[..r2]);
                    encoded_owned = buf;
                    encoded = &encoded_owned;
                    len = self.decomp_size;
                } else {
                    let out = rustmpeg_bitstream::inflate::inflate_zlib(data)
                        .map_err(|_| AVERROR_INVALIDDATA)?;
                    if out.len() != self.decomp_size && out.len() < self.decomp_size {
                        // upstream zero-pads and continues when short
                        let mut buf = vec![0u8; self.decomp_size];
                        buf[..out.len()].copy_from_slice(&out);
                        encoded_owned = buf;
                        encoded = &encoded_owned;
                        len = out.len();
                    } else if out.len() != self.decomp_size {
                        return Err(AVERROR_INVALIDDATA);
                    } else {
                        encoded_owned = out;
                        encoded = &encoded_owned;
                        len = encoded_owned.len();
                    }
                }
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }

        // ---- PNG filter undo (ZLIB only) ----
        let mut owned: Vec<u8>;
        if self.codec_id == AV_CODEC_ID_ZLIB && self.flags & FLAG_PNGFILTER != 0 {
            owned = encoded.to_vec();
            png_filter_undo(&mut owned, self.imgtype, width, height);
            encoded = &owned;
        }

        self.make_frame(encoded, len, width, height)
    }

    fn make_frame(&self, encoded: &[u8], len: usize, width: usize, height: usize) -> Result<AVFrame, i32> {
        let pix_fmt = self.pix_fmt();
        let bpp = if pix_fmt == AV_PIX_FMT_BGR24 { 3 } else { 1 };
        let mut planes: Vec<Vec<u8>> = Vec::new();
        let mut strides: Vec<i32> = Vec::new();
        let nplanes = if pix_fmt == AV_PIX_FMT_BGR24 { 1 } else { 3 };
        for p in 0..nplanes {
            let (pw, ph) = self.dims(p);
            planes.push(vec![0u8; pw * ph * bpp]);
            strides.push((pw * bpp) as i32);
        }
        let mut src = 0usize;
        match self.imgtype {
            IMGTYPE_YUV111 => {
                for row in 0..height {
                    let ydst = (height - 1 - row) * width;
                    let udst = (height - 1 - row) * width;
                    let vdst = (height - 1 - row) * width;
                    for col in 0..width {
                        planes[0][ydst + col] = encoded[src];
                        planes[1][udst + col] = encoded[src + 1].wrapping_add(128);
                        planes[2][vdst + col] = encoded[src + 2].wrapping_add(128);
                        src += 3;
                    }
                }
            }
            IMGTYPE_YUV422 => {
                for row in 0..height {
                    let ybase = (height - 1 - row) * width;
                    let ubase = (height - 1 - row) * (width / 2);
                    let vbase = ubase;
                    let mut col = 0usize;
                    while col + 4 <= width {
                        planes[0][ybase + col..ybase + col + 4].copy_from_slice(&encoded[src..src + 4]);
                        src += 4;
                        planes[1][ubase + col / 2] = encoded[src].wrapping_add(128);
                        planes[1][ubase + col / 2 + 1] = encoded[src + 1].wrapping_add(128);
                        planes[2][vbase + col / 2] = encoded[src + 2].wrapping_add(128);
                        planes[2][vbase + col / 2 + 1] = encoded[src + 3].wrapping_add(128);
                        src += 4;
                        col += 4;
                    }
                    if col > 0 && col < width {
                        planes[1][ubase + col / 2] = planes[1][ubase + col / 2 - 1];
                        planes[2][vbase + col / 2] = planes[2][vbase + col / 2 - 1];
                    }
                }
            }
            IMGTYPE_RGB24 => {
                let linesize = if len < ffalign(3 * width as i64, 4) as usize * height {
                    3 * width
                } else {
                    ffalign(3 * width as i64, 4) as usize
                };
                for row in (0..height).rev() {
                    planes[0][row * width * 3..row * width * 3 + 3 * width]
                        .copy_from_slice(&encoded[src..src + 3 * width]);
                    src += linesize;
                }
            }
            IMGTYPE_YUV411 => {
                for row in 0..height {
                    let ybase = (height - 1 - row) * width;
                    let ubase = (height - 1 - row) * (width / 4);
                    let vbase = ubase;
                    let mut col = 0usize;
                    while col + 4 <= width {
                        planes[0][ybase + col..ybase + col + 4].copy_from_slice(&encoded[src..src + 4]);
                        src += 4;
                        planes[1][ubase + col / 4] = encoded[src].wrapping_add(128);
                        planes[2][vbase + col / 4] = encoded[src + 1].wrapping_add(128);
                        src += 2;
                        col += 4;
                    }
                    if col > 0 && col < width {
                        planes[1][ubase + col / 4] = planes[1][ubase + col / 4 - 1];
                        planes[2][vbase + col / 4] = planes[2][vbase + col / 4 - 1];
                    }
                }
            }
            IMGTYPE_YUV211 => {
                for row in 0..height {
                    let ybase = (height - 1 - row) * width;
                    let ubase = (height - 1 - row) * (width / 2);
                    let vbase = ubase;
                    let mut col = 0usize;
                    while col + 2 <= width {
                        planes[0][ybase + col..ybase + col + 2].copy_from_slice(&encoded[src..src + 2]);
                        src += 2;
                        planes[1][ubase + col / 2] = encoded[src].wrapping_add(128);
                        planes[2][vbase + col / 2] = encoded[src + 1].wrapping_add(128);
                        src += 2;
                        col += 2;
                    }
                }
            }
            IMGTYPE_YUV420 => {
                let uheight = height / 2;
                for row in (0..height).step_by(2) {
                    let y1 = height - 1 - row;
                    let y2 = height - 2 - row;
                    let ubase = (uheight - 1 - row / 2) * (width / 2);
                    let vbase = ubase;
                    let mut col = 0usize;
                    while col + 2 <= width {
                        planes[0][y1 * width + col..y1 * width + col + 2]
                            .copy_from_slice(&encoded[src..src + 2]);
                        src += 2;
                        planes[0][y2 * width + col..y2 * width + col + 2]
                            .copy_from_slice(&encoded[src..src + 2]);
                        src += 2;
                        planes[1][ubase + col / 2] = encoded[src].wrapping_add(128);
                        planes[2][vbase + col / 2] = encoded[src + 1].wrapping_add(128);
                        src += 2;
                        col += 2;
                    }
                }
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = self.width;
        frame.height = self.height;
        for p in 0..nplanes {
            frame.linesize[p] = strides[p];
            frame.buf[p] = Some(AVBuffer::from_bytes(&planes[p]));
        }
        Ok(frame)
    }
}

fn png_filter_undo(enc: &mut [u8], imgtype: i32, width: usize, height: usize) {
    match imgtype {
        IMGTYPE_YUV111 | IMGTYPE_RGB24 => {
            for row in 0..height {
                let mut pp = row * width * 3;
                let mut yq = enc[pp];
                pp += 1;
                let mut uqvq = u16::from_le_bytes([enc[pp], enc[pp + 1]]);
                pp += 2;
                for _col in 1..width {
                    yq = yq.wrapping_sub(enc[pp]);
                    enc[pp] = yq;
                    uqvq = uqvq.wrapping_sub(u16::from_le_bytes([enc[pp + 1], enc[pp + 2]]));
                    enc[pp + 1..pp + 3].copy_from_slice(&uqvq.to_le_bytes());
                    pp += 3;
                }
            }
        }
        IMGTYPE_YUV422 => {
            let mut pp = 0usize;
            for _row in 0..height {
                let (mut yq, mut uq, mut vq) = (0u8, 0u8, 0u8);
                for _col in 0..width / 4 {
                    for k in 0..4 {
                        yq = yq.wrapping_sub(enc[pp + k]);
                        enc[pp + k] = yq;
                    }
                    for k in 0..2 {
                        uq = uq.wrapping_sub(enc[pp + 4 + k]);
                        enc[pp + 4 + k] = uq;
                    }
                    for k in 0..2 {
                        vq = vq.wrapping_sub(enc[pp + 6 + k]);
                        enc[pp + 6 + k] = vq;
                    }
                    pp += 8;
                }
            }
        }
        IMGTYPE_YUV411 => {
            let mut pp = 0usize;
            for _row in 0..height {
                let (mut yq, mut uq, mut vq) = (0u8, 0u8, 0u8);
                for _col in 0..width / 4 {
                    for k in 0..4 {
                        yq = yq.wrapping_sub(enc[pp + k]);
                        enc[pp + k] = yq;
                    }
                    uq = uq.wrapping_sub(enc[pp + 4]);
                    enc[pp + 4] = uq;
                    vq = vq.wrapping_sub(enc[pp + 5]);
                    enc[pp + 5] = vq;
                    pp += 6;
                }
            }
        }
        IMGTYPE_YUV211 => {
            for row in 0..height {
                let mut pp = row * width * 2;
                let (mut yq, mut uq, mut vq) = (0u8, 0u8, 0u8);
                for _col in 0..width / 2 {
                    yq = yq.wrapping_sub(enc[pp]);
                    enc[pp] = yq;
                    yq = yq.wrapping_sub(enc[pp + 1]);
                    enc[pp + 1] = yq;
                    uq = uq.wrapping_sub(enc[pp + 2]);
                    enc[pp + 2] = uq;
                    vq = vq.wrapping_sub(enc[pp + 3]);
                    enc[pp + 3] = vq;
                    pp += 4;
                }
            }
        }
        IMGTYPE_YUV420 => {
            for row in 0..height / 2 {
                let mut pp = row * width * 3;
                let (mut yq, mut y1q, mut uq, mut vq) = (0u8, 0u8, 0u8, 0u8);
                for _col in 0..width / 2 {
                    yq = yq.wrapping_sub(enc[pp]);
                    enc[pp] = yq;
                    yq = yq.wrapping_sub(enc[pp + 1]);
                    enc[pp + 1] = yq;
                    y1q = y1q.wrapping_sub(enc[pp + 2]);
                    enc[pp + 2] = y1q;
                    y1q = y1q.wrapping_sub(enc[pp + 3]);
                    enc[pp + 3] = y1q;
                    uq = uq.wrapping_sub(enc[pp + 4]);
                    enc[pp + 4] = uq;
                    vq = vq.wrapping_sub(enc[pp + 5]);
                    enc[pp + 5] = vq;
                    pp += 6;
                }
            }
        }
        _ => {}
    }
}

impl Decoder for LclDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ed = &par.extradata;
        if ed.len() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        let width = par.width as i64;
        let height = par.height as i64;
        let basesize = width * height;
        let max_basesize = ffalign(width, 4) * ffalign(height, 4);
        self.imgtype = ed[4] as i32;
        let max_decomp_size;
        match self.imgtype {
            IMGTYPE_YUV111 => {
                self.decomp_size = (basesize * 3) as usize;
                max_decomp_size = (max_basesize * 3) as usize;
            }
            IMGTYPE_YUV422 => {
                self.decomp_size = ((width & !3) * height * 2) as usize;
                max_decomp_size = (max_basesize * 2) as usize;
            }
            IMGTYPE_RGB24 => {
                self.decomp_size = (ffalign(width * 3, 4) * height) as usize;
                max_decomp_size = (max_basesize * 3) as usize;
            }
            IMGTYPE_YUV411 => {
                self.decomp_size = ((width & !3) * height / 2 * 3) as usize;
                max_decomp_size = (max_basesize / 2 * 3) as usize;
            }
            IMGTYPE_YUV211 => {
                self.decomp_size = (basesize * 2) as usize;
                max_decomp_size = (max_basesize * 2) as usize;
            }
            IMGTYPE_YUV420 => {
                self.decomp_size = (basesize / 2 * 3) as usize;
                max_decomp_size = (max_basesize / 2 * 3) as usize;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        // dimension validation (partial_h_supported for 422/411)
        let (sub_h, sub_v) = match self.imgtype {
            IMGTYPE_YUV422 | IMGTYPE_YUV211 => (1, 0),
            IMGTYPE_YUV420 => (1, 1),
            IMGTYPE_YUV411 => (2, 0),
            _ => (0, 0),
        };
        let partial_h = matches!(self.imgtype, IMGTYPE_YUV422 | IMGTYPE_YUV411);
        if ((par.width % (1 << sub_h) != 0 && !partial_h) || par.height % (1 << sub_v) != 0) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.compression = ed[5] as i8 as i32;
        match self.codec_id {
            AV_CODEC_ID_MSZH => match self.compression {
                COMP_MSZH => {}
                COMP_MSZH_NOCOMP => self.decomp_size = 0,
                _ => return Err(AVERROR_INVALIDDATA),
            },
            AV_CODEC_ID_ZLIB => {
                if self.compression != COMP_ZLIB_NORMAL
                    && !(1..=9).contains(&self.compression)
                    && self.compression >= 0
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                if self.compression < -1 && self.compression > -128 {
                    // negative values other than -1 are invalid per upstream range check
                    if !(-1..=9).contains(&self.compression) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        if self.decomp_size > 0 {
            self.decomp_buf = vec![0u8; max_decomp_size];
        }
        self.flags = ed[6];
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
                let frame = self.decode_frame_inner(pkt.data())?;
                self.queue.push_back(frame);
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
        self.codec_id
    }

    fn name(&self) -> &'static str {
        if self.codec_id == AV_CODEC_ID_ZLIB { "zlib" } else { "mszh" }
    }
}
