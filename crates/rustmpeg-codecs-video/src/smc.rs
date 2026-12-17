//! QuickTime Graphics (SMC) decoder - port of `libavcodec/smc.c`
//! (release/9.1).  `PAL8` output; the pixel plane persists across packets
//! (`ff_reget_buffer` upstream), so skipped blocks keep earlier pixels.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SMC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const COLORS_PER_TABLE: usize = 256;

/// Bounds-checked byte reader: past-the-end reads return 0, matching the
/// zeroed `AV_INPUT_BUFFER_PADDING_SIZE` tail upstream reads through.
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn get_u8(&mut self) -> u8 {
        let v = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    fn get_be16(&mut self) -> u16 {
        u16::from_be_bytes([self.get_u8(), self.get_u8()])
    }
    fn get_be24(&mut self) -> u32 {
        ((self.get_u8() as u32) << 16) | ((self.get_u8() as u32) << 8) | self.get_u8() as u32
    }
    fn get_be32(&mut self) -> u32 {
        ((self.get_u8() as u32) << 24)
            | ((self.get_u8() as u32) << 16)
            | ((self.get_u8() as u32) << 8)
            | self.get_u8() as u32
    }
}

#[derive(Debug)]
pub struct SmcDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: usize,
    height: usize,
    stride: usize,
    /// Persistent pixel plane (upstream decodes into a reused frame).
    plane: Vec<u8>,
    color_pairs: [u8; COLORS_PER_TABLE * 2],
    color_quads: [u8; COLORS_PER_TABLE * 4],
    color_octets: [u8; COLORS_PER_TABLE * 8],
    color_pair_index: usize,
    color_quad_index: usize,
    color_octet_index: usize,
    pal: [u32; 256],
}

impl Default for SmcDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            stride: 0,
            plane: Vec::new(),
            color_pairs: [0; COLORS_PER_TABLE * 2],
            color_quads: [0; COLORS_PER_TABLE * 4],
            color_octets: [0; COLORS_PER_TABLE * 8],
            color_pair_index: 0,
            color_quad_index: 0,
            color_octet_index: 0,
            pal: [0; 256],
        }
    }
}

impl SmcDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Bounds-checked store (upstream can address outside the plane on
    /// corrupt input; the safe layer clamps instead).
    fn put(&mut self, idx: isize, val: u8) {
        if idx >= 0 {
            if let Some(p) = self.plane.get_mut(idx as usize) {
                *p = val;
            }
        }
    }

    /// Bounds-checked load (negative / past-the-end reads yield 0).
    fn get(&self, idx: isize) -> u8 {
        if idx >= 0 {
            self.plane.get(idx as usize).copied().unwrap_or(0)
        } else {
            0
        }
    }

    fn decode_stream(&mut self, gb: &mut ByteReader) -> Result<(), i32> {
        let width = self.width;
        let height = self.height;
        let stride = self.stride;
        let image_size = height * stride;
        let mut row_ptr = 0usize;
        let mut pixel_ptr = 0usize;
        let row_inc = stride as isize - 4;
        let mut total_blocks = (width.div_ceil(4) * height.div_ceil(4)) as i64;
        // Upstream: color_pair_index / quad / octet are locals reset per frame
        // (the color tables themselves persist in the context).
        self.color_pair_index = 0;
        self.color_quad_index = 0;
        self.color_octet_index = 0;

        let _ = gb.get_u8();
        let _chunk_size = gb.get_be24();

        while total_blocks > 0 {
            if row_ptr >= image_size {
                return Err(AVERROR_INVALIDDATA);
            }
            if gb.left() < 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            let opcode = gb.get_u8();
            let mut n_blocks: i64;
            let get_block_count = |opcode: u8, gb: &mut ByteReader| -> i64 {
                if opcode & 0x10 != 0 {
                    1 + gb.get_u8() as i64
                } else {
                    1 + (opcode & 0x0F) as i64
                }
            };
            match opcode & 0xF0 {
                0x00 | 0x10 => {
                    n_blocks = get_block_count(opcode, gb);
                    while n_blocks > 0 {
                        n_blocks -= 1;
                        Self::advance(
                            &mut pixel_ptr,
                            &mut row_ptr,
                            stride,
                            width,
                            &mut total_blocks,
                            n_blocks,
                        )?;
                    }
                }
                0x20 | 0x30 => {
                    n_blocks = get_block_count(opcode, gb);
                    if row_ptr == 0 && pixel_ptr == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let prev1: isize = if pixel_ptr == 0 {
                        row_ptr as isize - (width * 4) as isize + width as isize - 4
                    } else {
                        (row_ptr + pixel_ptr) as isize - 4
                    };
                    while n_blocks > 0 {
                        n_blocks -= 1;
                        let mut block_ptr = (row_ptr + pixel_ptr) as isize;
                        let mut prev_ptr = prev1;
                        for _ in 0..4 {
                            for _ in 0..4 {
                                let v = self.get(prev_ptr);
                                self.put(block_ptr, v);
                                block_ptr += 1;
                                prev_ptr += 1;
                            }
                            block_ptr += row_inc;
                            prev_ptr += row_inc;
                        }
                        Self::advance(
                            &mut pixel_ptr,
                            &mut row_ptr,
                            stride,
                            width,
                            &mut total_blocks,
                            n_blocks,
                        )?;
                    }
                }
                0x40 | 0x50 => {
                    n_blocks = get_block_count(opcode, gb) * 2;
                    if row_ptr == 0 && pixel_ptr < 2 * 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let prev1: isize = if pixel_ptr == 0 {
                        row_ptr as isize - (width * 4) as isize + width as isize - 4 * 2
                    } else if pixel_ptr == 4 {
                        row_ptr as isize - (width * 4) as isize + row_inc
                    } else {
                        (row_ptr + pixel_ptr) as isize - 4 * 2
                    };
                    let prev2: isize = if pixel_ptr == 0 {
                        row_ptr as isize - (width * 4) as isize + row_inc
                    } else {
                        (row_ptr + pixel_ptr) as isize - 4
                    };
                    let mut prev_block_flag = false;
                    while n_blocks > 0 {
                        n_blocks -= 1;
                        let mut block_ptr = (row_ptr + pixel_ptr) as isize;
                        let mut prev_ptr = if prev_block_flag { prev2 } else { prev1 };
                        prev_block_flag = !prev_block_flag;
                        for _ in 0..4 {
                            for _ in 0..4 {
                                let v = self.get(prev_ptr);
                                self.put(block_ptr, v);
                                block_ptr += 1;
                                prev_ptr += 1;
                            }
                            block_ptr += row_inc;
                            prev_ptr += row_inc;
                        }
                        Self::advance(
                            &mut pixel_ptr,
                            &mut row_ptr,
                            stride,
                            width,
                            &mut total_blocks,
                            n_blocks,
                        )?;
                    }
                }
                0x60 | 0x70 => {
                    n_blocks = get_block_count(opcode, gb);
                    let pixel = gb.get_u8();
                    while n_blocks > 0 {
                        n_blocks -= 1;
                        let mut block_ptr = (row_ptr + pixel_ptr) as isize;
                        for _ in 0..4 {
                            for _ in 0..4 {
                                self.put(block_ptr, pixel);
                                block_ptr += 1;
                            }
                            block_ptr += row_inc;
                        }
                        Self::advance(
                            &mut pixel_ptr,
                            &mut row_ptr,
                            stride,
                            width,
                            &mut total_blocks,
                            n_blocks,
                        )?;
                    }
                }
                0x80 | 0x90 => {
                    n_blocks = (opcode & 0x0F) as i64 + 1;
                    let color_table_index = if opcode & 0xF0 == 0x80 {
                        for i in 0..2 {
                            let pixel = gb.get_u8();
                            self.color_pairs[2 * self.color_pair_index + i] = pixel;
                        }
                        let base = 2 * self.color_pair_index;
                        self.color_pair_index = (self.color_pair_index + 1) % COLORS_PER_TABLE;
                        base
                    } else {
                        2 * gb.get_u8() as usize
                    };
                    while n_blocks > 0 {
                        n_blocks -= 1;
                        let color_flags = gb.get_be16();
                        let mut flag_mask = 0x8000u16;
                        let mut block_ptr = (row_ptr + pixel_ptr) as isize;
                        for _ in 0..4 {
                            for _ in 0..4 {
                                let pixel = if color_flags & flag_mask != 0 {
                                    color_table_index + 1
                                } else {
                                    color_table_index
                                };
                                flag_mask >>= 1;
                                let v = self.color_pairs[pixel];
                                self.put(block_ptr, v);
                                block_ptr += 1;
                            }
                            block_ptr += row_inc;
                        }
                        Self::advance(
                            &mut pixel_ptr,
                            &mut row_ptr,
                            stride,
                            width,
                            &mut total_blocks,
                            n_blocks,
                        )?;
                    }
                }
                0xA0 | 0xB0 => {
                    n_blocks = (opcode & 0x0F) as i64 + 1;
                    let color_table_index = if opcode & 0xF0 == 0xA0 {
                        let base = 4 * self.color_quad_index;
                        for i in 0..4 {
                            self.color_quads[base + i] = gb.get_u8();
                        }
                        self.color_quad_index = (self.color_quad_index + 1) % COLORS_PER_TABLE;
                        base
                    } else {
                        4 * gb.get_u8() as usize
                    };
                    while n_blocks > 0 {
                        n_blocks -= 1;
                        let color_flags = gb.get_be32();
                        let mut flag_mask = 30i32;
                        let mut block_ptr = (row_ptr + pixel_ptr) as isize;
                        for _ in 0..4 {
                            for _ in 0..4 {
                                let pixel =
                                    color_table_index + ((color_flags >> flag_mask) & 0x03) as usize;
                                flag_mask -= 2;
                                let v = self.color_quads[pixel];
                                self.put(block_ptr, v);
                                block_ptr += 1;
                            }
                            block_ptr += row_inc;
                        }
                        Self::advance(
                            &mut pixel_ptr,
                            &mut row_ptr,
                            stride,
                            width,
                            &mut total_blocks,
                            n_blocks,
                        )?;
                    }
                }
                0xC0 | 0xD0 => {
                    n_blocks = (opcode & 0x0F) as i64 + 1;
                    let color_table_index = if opcode & 0xF0 == 0xC0 {
                        let base = 8 * self.color_octet_index;
                        for i in 0..8 {
                            self.color_octets[base + i] = gb.get_u8();
                        }
                        self.color_octet_index = (self.color_octet_index + 1) % COLORS_PER_TABLE;
                        base
                    } else {
                        8 * gb.get_u8() as usize
                    };
                    while n_blocks > 0 {
                        n_blocks -= 1;
                        let val1 = gb.get_be16() as u32;
                        let val2 = gb.get_be16() as u32;
                        let val3 = gb.get_be16() as u32;
                        let flags_a = ((val1 & 0xFFF0) << 8) | (val2 >> 4);
                        let flags_b = ((val3 & 0xFFF0) << 8)
                            | ((val1 & 0x0F) << 8)
                            | ((val2 & 0x0F) << 4)
                            | (val3 & 0x0F);
                        let mut color_flags = flags_a;
                        let mut flag_mask = 21i32;
                        let mut block_ptr = (row_ptr + pixel_ptr) as isize;
                        for pixel_y in 0..4 {
                            if pixel_y == 2 {
                                color_flags = flags_b;
                                flag_mask = 21;
                            }
                            for _ in 0..4 {
                                let pixel =
                                    color_table_index + ((color_flags >> flag_mask) & 0x07) as usize;
                                flag_mask -= 3;
                                let v = self.color_octets[pixel];
                                self.put(block_ptr, v);
                                block_ptr += 1;
                            }
                            block_ptr += row_inc;
                        }
                        Self::advance(
                            &mut pixel_ptr,
                            &mut row_ptr,
                            stride,
                            width,
                            &mut total_blocks,
                            n_blocks,
                        )?;
                    }
                }
                _ => {
                    // 0xE0 / 0xF0: raw 16-pixel blocks
                    n_blocks = (opcode & 0x0F) as i64 + 1;
                    while n_blocks > 0 {
                        n_blocks -= 1;
                        let mut block_ptr = (row_ptr + pixel_ptr) as isize;
                        for _ in 0..4 {
                            for _ in 0..4 {
                                let v = gb.get_u8();
                                self.put(block_ptr, v);
                                block_ptr += 1;
                            }
                            block_ptr += row_inc;
                        }
                        Self::advance(
                            &mut pixel_ptr,
                            &mut row_ptr,
                            stride,
                            width,
                            &mut total_blocks,
                            n_blocks,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    fn advance(
        pixel_ptr: &mut usize,
        row_ptr: &mut usize,
        stride: usize,
        width: usize,
        total_blocks: &mut i64,
        n_blocks: i64,
    ) -> Result<(), i32> {
        *pixel_ptr += 4;
        if *pixel_ptr >= width {
            *pixel_ptr = 0;
            *row_ptr += stride * 4;
        }
        *total_blocks -= 1;
        if *total_blocks < i64::from(n_blocks != 0) {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn decode_frame_inner(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        // ff_copy_palette: only exact-size AV_PKT_DATA_PALETTE (5) side data.
        for (ty, bytes) in &pkt.side_data {
            if *ty == 5 && bytes.len() == 1024 {
                for i in 0..256 {
                    self.pal[i] = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                }
            }
        }
        let data = pkt.data();
        let total_blocks = self.width.div_ceil(4) * self.height.div_ceil(4);
        if total_blocks / 1024 > data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = ByteReader::new(data);
        self.decode_stream(&mut gb)?;
        let mut frame = AVFrame::new();
        frame.width = self.width as i32;
        frame.height = self.height as i32;
        frame.format = AV_PIX_FMT_PAL8;
        frame.linesize[0] = self.stride as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        let mut pal = Vec::with_capacity(1024);
        for v in self.pal {
            pal.extend_from_slice(&v.to_le_bytes());
        }
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        Ok(frame)
    }
}

impl Decoder for SmcDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width as usize;
        self.height = par.height as usize;
        self.stride = self.width;
        self.plane = vec![0u8; self.stride * self.height];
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
                let f = self.decode_frame_inner(pkt)?;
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

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SMC
    }

    fn name(&self) -> &'static str {
        "smc"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn par(w: i32, h: i32) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(0, AV_CODEC_ID_SMC);
        p.width = w;
        p.height = h;
        p
    }

    fn decode(d: &mut SmcDecoder, pkt: &[u8]) -> Result<AVFrame, i32> {
        d.send_packet(Some(&AVPacket::new(pkt)))?;
        d.receive_frame()
    }

    #[test]
    fn open_rejects_zero_dimensions() {
        let mut d = SmcDecoder::new();
        assert!(d.open(&par(0, 8)).is_err());
        assert!(d.open(&par(8, 0)).is_err());
    }

    #[test]
    fn empty_packet_errors() {
        let mut d = SmcDecoder::new();
        d.open(&par(8, 8)).unwrap();
        assert_eq!(decode(&mut d, &[]).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn fill_opcode_paints_blocks() {
        let mut d = SmcDecoder::new();
        d.open(&par(8, 8)).unwrap();
        // header (4 bytes) + 0x63: one-color, 4 blocks, color 0x42
        let f = decode(&mut d, &[0, 0, 0, 0, 0x63, 0x42]).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8);
        assert_eq!((f.width, f.height), (8, 8));
        assert!(f.plane(0).iter().all(|&v| v == 0x42), "{:?}", &f.plane(0)[..8]);
    }

    #[test]
    fn skip_then_fill_leaves_leading_blocks() {
        let mut d = SmcDecoder::new();
        d.open(&par(8, 8)).unwrap();
        // skip 2 blocks, then fill 2 blocks
        let f = decode(&mut d, &[0, 0, 0, 0, 0x01, 0x61, 0x77]).unwrap();
        let y = f.plane(0);
        // row 0: blocks 0 and 1 were skipped
        assert_eq!(&y[0..8], &[0; 8]);
        // block row 1 (y 4..8) is fully filled
        assert_eq!(&y[32..40], &[0x77; 8]);
    }

    #[test]
    fn too_many_blocks_is_invalid() {
        let mut d = SmcDecoder::new();
        d.open(&par(8, 8)).unwrap();
        // 0x6F = fill 16 blocks on a 4-block frame
        assert_eq!(
            decode(&mut d, &[0, 0, 0, 0, 0x6F, 0x11]).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn every_prefix_never_panics() {
        let pkt: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(37)).collect();
        let mut d = SmcDecoder::new();
        d.open(&par(16, 16)).unwrap();
        for cut in 0..=pkt.len() {
            let _ = d.send_packet(Some(&AVPacket::new(&pkt[..cut])));
            let _ = d.receive_frame();
        }
    }
}
