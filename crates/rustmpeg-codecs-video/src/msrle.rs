//! Microsoft RLE decoder — port of `libavcodec/msrle.c` +
//! `libavcodec/msrledec.c` (pal4 and 8/16/24/32 paths) plus the
//! uncompressed-frame fast path.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSRLE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_BGR24, AV_PIX_FMT_PAL8};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

pub(crate) struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> ByteReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    pub(crate) fn left(&self) -> i64 {
        self.data.len() as i64 - self.pos as i64
    }
    pub(crate) fn get_u8(&mut self) -> u8 {
        let v = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    pub(crate) fn get_le16(&mut self) -> u16 {
        let v = u16::from_le_bytes([
            self.data.get(self.pos).copied().unwrap_or(0),
            self.data.get(self.pos + 1).copied().unwrap_or(0),
        ]);
        self.pos += 2;
        v
    }
    pub(crate) fn get_le32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        for i in 0..4 {
            b[i] = self.data.get(self.pos + i).copied().unwrap_or(0);
        }
        self.pos += 4;
        u32::from_le_bytes(b)
    }
    pub(crate) fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.data.len());
    }
}

/// Microsoft RLE decoder.
#[derive(Debug)]
pub struct MsrleDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    depth: i32,
    pal: [u32; 256],
    /// Persistent pixel buffer: upstream decodes into a reused frame
    /// (ff_reget_buffer) and never clears it between packets.
    plane: Vec<u8>,
}

impl Default for MsrleDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            depth: 0,
            pal: [0; 256],
            plane: Vec::new(),
        }
    }
}

impl MsrleDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn pix_fmt(&self) -> i32 {
        match self.depth {
            1 => 9, // AV_PIX_FMT_MONOWHITE
            4 | 8 => AV_PIX_FMT_PAL8,
            24 => AV_PIX_FMT_BGR24,
            _ => -1,
        }
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let depth = self.depth;
        let bpp = match depth {
            4 | 8 => 1,
            24 => 3,
            1 => 1,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let stride = w * bpp;

        let mut frame = AVFrame::new();
        frame.format = self.pix_fmt();
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = stride as i32;
        if self.plane.len() != stride * h {
            self.plane = vec![0u8; stride * h];
        }
        let mut plane = std::mem::take(&mut self.plane);

        let istride = ((w as i64 * depth as i64 + 31) / 32 * 32 / 8) as usize;
        if h * istride == data.len() {
            // uncompressed frame, bottom-up rows
            let mut buf_off = (h - 1) * istride;
            let mut out_off = 0usize;
            for _ in 0..h {
                let src = &data[buf_off..buf_off + istride];
                if depth == 4 {
                    let mut j = 0usize;
                    while j + 1 < w {
                        plane[out_off + j] = src[j >> 1] >> 4;
                        plane[out_off + j + 1] = src[j >> 1] & 0xF;
                        j += 2;
                    }
                    if w & 1 == 1 {
                        plane[out_off + j] = src[j >> 1] >> 4;
                    }
                } else {
                    plane[out_off..out_off + w * bpp].copy_from_slice(&src[..w * bpp]);
                }
                buf_off = buf_off.saturating_sub(istride);
                out_off += stride;
            }
        } else {
            let mut gb = ByteReader::new(data);
            // upstream ignores the return of ff_msrle_decode here
            let _ = self.decode_rle(&mut plane, stride, depth, &mut gb, w, h);
        }

        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        self.plane = plane;
        if depth > 1 && depth <= 8 {
            // palette plane: LE32 words 0xFFRRGGBB
            let mut pal = vec![0u8; 1024];
            for (i, v) in self.pal.iter().enumerate() {
                pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        }
        Ok(frame)
    }

    fn decode_rle(
        &self,
        plane: &mut [u8],
        stride: usize,
        depth: i32,
        gb: &mut ByteReader,
        width: usize,
        height: usize,
    ) -> Result<(), i32> {
        match depth {
            4 => self.decode_pal4(plane, stride, gb, width, height),
            8 | 16 | 24 | 32 => self.decode_8_16_24_32(plane, stride, depth, gb, width, height),
            _ => Err(AVERROR_INVALIDDATA),
        }
    }

    fn decode_pal4(
        &self,
        plane: &mut [u8],
        stride: usize,
        gb: &mut ByteReader,
        width: usize,
        height: usize,
    ) -> Result<(), i32> {
        let mut pixel_ptr: i64 = 0;
        let mut line: i64 = height as i64 - 1;
        while line >= 0 && pixel_ptr <= width as i64 {
            if gb.left() <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let rle_code = gb.get_u8();
            if rle_code == 0 {
                let stream_byte = gb.get_u8();
                if stream_byte == 0 {
                    line -= 1;
                    pixel_ptr = 0;
                } else if stream_byte == 1 {
                    return Ok(());
                } else if stream_byte == 2 {
                    pixel_ptr += gb.get_u8() as i64;
                    line -= gb.get_u8() as i64;
                } else {
                    let odd_pixel = stream_byte & 1;
                    let rle_code2 = ((stream_byte as i64) + 1) / 2;
                    let extra_byte = (rle_code2 & 1) as u8;
                    if pixel_ptr + 2 * rle_code2 - odd_pixel as i64 > width as i64
                        || gb.left() < rle_code2
                    {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for i in 0..rle_code2 {
                        if pixel_ptr >= width as i64 {
                            break;
                        }
                        let sb = gb.get_u8();
                        plane[line as usize * stride + pixel_ptr as usize] = sb >> 4;
                        pixel_ptr += 1;
                        if i + 1 == rle_code2 && odd_pixel != 0 {
                            break;
                        }
                        if pixel_ptr >= width as i64 {
                            break;
                        }
                        plane[line as usize * stride + pixel_ptr as usize] = sb & 0x0F;
                        pixel_ptr += 1;
                    }
                    if extra_byte != 0 {
                        gb.skip(1);
                    }
                }
            } else {
                let rc = rle_code as i64;
                if pixel_ptr + rc > width as i64 + 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let stream_byte = gb.get_u8();
                for i in 0..rc {
                    if pixel_ptr >= width as i64 {
                        break;
                    }
                    let v = if i & 1 == 0 { stream_byte >> 4 } else { stream_byte & 0x0F };
                    plane[line as usize * stride + pixel_ptr as usize] = v;
                    pixel_ptr += 1;
                }
            }
        }
        if gb.left() != 0 {
            // upstream pal4 logs but still returns error; note the loop
            // may also exit via EOP return above. Match: error.
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn decode_8_16_24_32(
        &self,
        plane: &mut [u8],
        stride: usize,
        depth: i32,
        gb: &mut ByteReader,
        width: usize,
        height: usize,
    ) -> Result<(), i32> {
        decode_msrle_8_16_24_32(plane, stride, depth, gb, width, height)
    }
}

pub(crate) fn decode_msrle_8_16_24_32(
    plane: &mut [u8],
    stride: usize,
    depth: i32,
    gb: &mut ByteReader,
    width: usize,
    height: usize,
) -> Result<(), i32> {
        let bppx = (depth >> 3) as usize;
        let mut line: i64 = height as i64 - 1;
        let mut out = (height - 1) * stride; // byte offset of current output
        let mut pos: i64 = 0;
        let width_px = width as i64;
        while gb.left() > 0 {
            let p1 = gb.get_u8();
            if p1 == 0 {
                let p2 = gb.get_u8();
                if p2 == 0 {
                    line -= 1;
                    if line < 0 {
                        if gb.get_le16() == 1 {
                            return Ok(());
                        }
                        return Err(AVERROR_INVALIDDATA);
                    }
                    out = line as usize * stride;
                    pos = 0;
                    continue;
                } else if p2 == 1 {
                    return Ok(());
                } else if p2 == 2 {
                    let dx = gb.get_u8() as i64;
                    let dy = gb.get_u8() as i64;
                    line -= dy;
                    pos += dx;
                    if line < 0 || pos >= width_px {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    out = line as usize * stride + pos as usize * bppx;
                    continue;
                }
                // copy p2 pixels
                let line_end = (line as usize + 1) * stride;
                if out + p2 as usize * bppx > line_end {
                    gb.skip(2 * bppx);
                    continue;
                }
                if gb.left() < p2 as i64 * bppx as i64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let nbytes = p2 as usize * bppx;
                if depth == 8 || depth == 24 {
                    // stream order == memory order for LE host copy
                    plane[out..out + nbytes].copy_from_slice(&gb.data[gb.pos..gb.pos + nbytes]);
                    gb.pos += nbytes;
                    out += nbytes;
                    if depth == 8 && p2 & 1 != 0 {
                        gb.skip(1);
                    }
                } else if depth == 16 {
                    for _ in 0..p2 {
                        let v = gb.get_le16();
                        plane[out..out + 2].copy_from_slice(&v.to_le_bytes());
                        out += 2;
                    }
                } else {
                    for _ in 0..p2 {
                        let v = gb.get_le32();
                        plane[out..out + 4].copy_from_slice(&v.to_le_bytes());
                        out += 4;
                    }
                }
                pos += p2 as i64;
            } else {
                let line_end = (line as usize + 1) * stride;
                if out + p1 as usize * bppx > line_end {
                    continue;
                }
                match depth {
                    8 => {
                        let v = gb.get_u8();
                        for _ in 0..p1 {
                            plane[out] = v;
                            out += 1;
                        }
                    }
                    16 => {
                        let pix16 = gb.get_le16();
                        for _ in 0..p1 {
                            plane[out..out + 2].copy_from_slice(&pix16.to_le_bytes());
                            out += 2;
                        }
                    }
                    24 => {
                        let b0 = gb.get_u8();
                        let b1 = gb.get_u8();
                        let b2 = gb.get_u8();
                        for _ in 0..p1 {
                            plane[out] = b0;
                            plane[out + 1] = b1;
                            plane[out + 2] = b2;
                            out += 3;
                        }
                    }
                    32 => {
                        let pix32 = gb.get_le32();
                        for _ in 0..p1 {
                            plane[out..out + 4].copy_from_slice(&pix32.to_le_bytes());
                            out += 4;
                        }
                    }
                    _ => unreachable!(),
                }
                pos += p1 as i64;
            }
        }
        Ok(())
}

impl Decoder for MsrleDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.depth = par.bits_per_coded_sample;
        match self.depth {
            1 | 4 | 8 | 24 => {}
            _ => return Err(AVERROR_INVALIDDATA),
        }
        let ed = &par.extradata;
        if ed.len() >= 4 {
            let n = (ed.len() / 4).min(256);
            for i in 0..n {
                let v = u32::from_le_bytes(ed[i * 4..i * 4 + 4].try_into().unwrap());
                self.pal[i] = 0xFF00_0000 | v;
            }
        }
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
        AV_CODEC_ID_MSRLE
    }

    fn name(&self) -> &'static str {
        "msrle"
    }
}
