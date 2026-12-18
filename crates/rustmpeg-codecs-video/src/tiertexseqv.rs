//! Tiertex Limited SEQ video decoder - port of `tiertexseqv.c`.
//!
//! Literal port of `libavcodec/tiertexseqv.c` (release/9.1). The stream is a
//! 256x128 PAL8 video: one flags byte, an optional 256-entry palette
//! (`flags & 1`) and an optional 128-byte 2-bit op map (`flags & 2`) that
//! selects how each 8x8 block is coded (op 0 = leave untouched, 1 = RLE /
//! colour-table, 2 = raw, 3 = single pixels). All bit reads use the
//! little-endian bitstream reader (`BITSTREAM_READER_LE`).
//!
//! Like upstream (`ff_reget_buffer`), the frame buffer and palette persist
//! across packets, so inter frames only patch the previous picture.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TIERTEXSEQVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const W: usize = 256;
const H: usize = 128;

/// `ff_log2_tab[n]` = floor(log2(n)), with index 0 mapping to 0.
fn ff_log2(n: u8) -> u32 {
    if n == 0 {
        0
    } else {
        31 - (n as u32).leading_zeros()
    }
}

fn unpack_rle(
    src: &[u8],
    mut p: usize,
    dst: &mut [u8],
    mut d: usize,
    mut dst_size: usize,
) -> Option<usize> {
    let mut gb = GetBitContext::init_get_bits(&src[p..]);
    let mut code_table = [0i32; 64];
    let mut sz = 0i32;
    let mut i = 0;
    while i < 64 && sz < dst_size as i32 {
        if gb.bits_left() < 4 {
            return None;
        }
        code_table[i] = gb.get_sbits_le(4);
        sz += code_table[i].abs();
        i += 1;
    }
    p += ((gb.get_bits_count() + 7) / 8) as usize;

    let mut i = 0;
    while i < 64 && dst_size > 0 {
        let mut len = code_table[i];
        if len < 0 {
            len = -len;
            if p >= src.len() {
                return None;
            }
            let fill = src[p];
            p += 1;
            let n = (len as usize).min(dst_size);
            dst[d..d + n].fill(fill);
            len = n as i32;
        } else {
            let len_us = len as usize;
            if src.len() - p < len_us {
                return None;
            }
            let n = len_us.min(dst_size);
            dst[d..d + n].copy_from_slice(&src[p..p + n]);
            p += len_us;
            len = n as i32;
        }
        d += len as usize;
        dst_size -= len as usize;
        i += 1;
    }
    if dst_size > 0 {
        None
    } else {
        Some(p)
    }
}

fn decode_op1(src: &[u8], mut p: usize, dst: &mut [u8], mut d: usize) -> Option<usize> {
    if p >= src.len() {
        return None;
    }
    let len = src[p] as i32;
    p += 1;
    if len & 0x80 != 0 {
        match len & 3 {
            1 => {
                let mut block = [0u8; 64];
                p = unpack_rle(src, p, &mut block, 0, 64)?;
                for b in 0..8 {
                    dst[d..d + 8].copy_from_slice(&block[b * 8..b * 8 + 8]);
                    d += W;
                }
            }
            2 => {
                let mut block = [0u8; 64];
                p = unpack_rle(src, p, &mut block, 0, 64)?;
                for i in 0..8 {
                    for b in 0..8 {
                        dst[d + b * W] = block[i * 8 + b];
                    }
                    d += 1;
                }
            }
            _ => {}
        }
    } else {
        if len <= 0 {
            return None;
        }
        let len_us = len as usize;
        let bits = ff_log2(len as u8 - 1) as i32 + 1;
        if src.len() - p < len_us + (8 * bits as usize) {
            return None;
        }
        // C reads `color_table[idx]` where idx may exceed `len`; the table
        // points into the packet, so a literal read of the following bytes
        // stays inside the buffer (the size check above guarantees it).
        let color_off = p;
        p += len_us;
        let mut gb = GetBitContext::init_get_bits(&src[p..]);
        p += 8 * bits as usize;
        for _b in 0..8 {
            for i in 0..8 {
                let idx = gb.get_bits_le(bits) as usize;
                dst[d + i] = src.get(color_off + idx).copied().unwrap_or(0);
            }
            d += W;
        }
    }
    Some(p)
}

fn decode_op2(src: &[u8], mut p: usize, dst: &mut [u8], mut d: usize) -> Option<usize> {
    if src.len() - p < 8 * 8 {
        return None;
    }
    for _i in 0..8 {
        dst[d..d + 8].copy_from_slice(&src[p..p + 8]);
        p += 8;
        d += W;
    }
    Some(p)
}

fn decode_op3(src: &[u8], mut p: usize, dst: &mut [u8], d: usize) -> Option<usize> {
    loop {
        if src.len() - p < 2 {
            return None;
        }
        let pos = src[p] as usize;
        p += 1;
        let offset = ((pos >> 3) & 7) * W + (pos & 7);
        dst[d + offset] = src[p];
        p += 1;
        if pos & 0x80 != 0 {
            break;
        }
    }
    Some(p)
}

/// Tiertex SEQ video decoder.
#[derive(Debug)]
pub struct TiertexSeqVideoDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    frame: Vec<u8>,
    palette: [u8; 1024],
}

impl Default for TiertexSeqVideoDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            frame: vec![0u8; W * H],
            palette: [0u8; 1024],
        }
    }
}

impl TiertexSeqVideoDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_inner(&mut self, data: &[u8]) -> Result<(), i32> {
        if data.is_empty() {
            // The C decoder reads the flags byte unconditionally; refusing an
            // empty packet is the safe equivalent of that out-of-bounds read.
            return Err(AVERROR_INVALIDDATA);
        }
        let flags = data[0];
        let mut p = 1usize;
        if flags & 1 != 0 {
            if data.len() - p < 256 * 3 {
                return Err(AVERROR_INVALIDDATA);
            }
            for i in 0..256 {
                let mut c = [0u8; 3];
                for cj in c.iter_mut() {
                    let d = data[p];
                    p += 1;
                    *cj = ((d as u32) << 2 | (d as u32) >> 4) as u8;
                }
                // palette[i] = 0xFF << 24 | AV_RB24(c), native-endian bytes.
                self.palette[i * 4] = c[2];
                self.palette[i * 4 + 1] = c[1];
                self.palette[i * 4 + 2] = c[0];
                self.palette[i * 4 + 3] = 0xFF;
            }
        }
        if flags & 2 != 0 {
            if data.len() - p < 128 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut gb = GetBitContext::init_get_bits(&data[p..p + 128]);
            p += 128;
            for y in (0..H).step_by(8) {
                for x in (0..W).step_by(8) {
                    let d = y * W + x;
                    match gb.get_bits_le(2) {
                        0 => {}
                        1 => {
                            p = decode_op1(data, p, &mut self.frame, d)
                                .ok_or(AVERROR_INVALIDDATA)?;
                        }
                        2 => {
                            p = decode_op2(data, p, &mut self.frame, d)
                                .ok_or(AVERROR_INVALIDDATA)?;
                        }
                        _ => {
                            p = decode_op3(data, p, &mut self.frame, d)
                                .ok_or(AVERROR_INVALIDDATA)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl Decoder for TiertexSeqVideoDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        // seqvideo_decode_init: ff_set_dimensions(avctx, 256, 128).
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
                self.decode_inner(pkt.data())?;
                let mut frame = AVFrame::new();
                frame.width = W as i32;
                frame.height = H as i32;
                frame.format = AV_PIX_FMT_PAL8;
                frame.linesize[0] = W as i32;
                frame.linesize[1] = 1024;
                frame.buf[0] = Some(AVBuffer::from_bytes(&self.frame));
                frame.buf[1] = Some(AVBuffer::from_bytes(&self.palette));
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
        AV_CODEC_ID_TIERTEXSEQVIDEO
    }

    fn name(&self) -> &'static str {
        "tiertexseqvideo"
    }
}
