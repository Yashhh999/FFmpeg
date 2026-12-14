//! Interplay C93 decoder — port of `libavcodec/c93.c`
//! (320x192 PAL8, block-type stream, dual frame buffers).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_C93;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const W: usize = 320;
const H: usize = 192;

fn copy_block(dst: &mut [u8], from: Option<&[u8]>, offset: usize, height: usize, stride: usize) -> Result<(), i32> {
    let Some(from) = from else { return Ok(()) };
    let width = height;
    let from_x = offset % W;
    let from_y = offset / W;
    if from_y + height > H {
        return Err(AVERROR_INVALIDDATA);
    }
    let overflow = (from_x + width).saturating_sub(W);
    let copy_w = width - overflow.min(width);
    for i in 0..height {
        dst[i * stride..i * stride + copy_w]
            .copy_from_slice(&from[(from_y + i) * stride + from_x..(from_y + i) * stride + from_x + copy_w]);
        if overflow > 0 {
            let n = overflow.min(width).min(stride);
            dst[i * stride + copy_w..i * stride + copy_w + n]
                .copy_from_slice(&from[(from_y + i) * stride..(from_y + i) * stride + n]);
        }
    }
    Ok(())
}

fn draw_n_color(out: &mut [u8], stride: usize, width: usize, height: usize, bpp: usize, cols: &mut [u8; 4], grps: Option<&[u8; 4]>, mut col: u32) {
    for y in 0..height {
        if let Some(g) = grps {
            cols[0] = g[3 * (y >> 1)];
        }
        for x in 0..width {
            if let Some(g) = grps {
                cols[1] = g[(x >> 1) + 1];
            }
            let mask = ((1u32 << bpp) - 1) as usize;
            out[x + y * stride] = cols[(col as usize) & mask];
            col >>= bpp;
        }
    }
}

/// C93 decoder.
#[derive(Debug)]
pub struct C93Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    pics: [Vec<u8>; 2],
    pals: [Vec<u8>; 2],
    current: usize,
    have_old: [bool; 2],
}

impl Default for C93Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            pics: [Vec::new(), Vec::new()],
            pals: [Vec::new(), Vec::new()],
            current: 0,
            have_old: [false, false],
        }
    }
}

impl C93Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        self.current ^= 1;
        let cur = self.current;
        let old = cur ^ 1;
        if self.pics[cur].len() != W * H {
            self.pics[cur] = vec![0u8; W * H];
            self.have_old[cur] = self.pics[old].len() == W * H;
        }
        let mut pos = 0usize;
        let flags = data[pos];
        pos += 1;
        let mut bt: u32 = 0;
        let read_u8 = |data: &[u8], pos: &mut usize| -> u8 {
            let v = data.get(*pos).copied().unwrap_or(0);
            *pos += 1;
            v
        };
        let read_le16 = |data: &[u8], pos: &mut usize| -> u16 {
            let v = u16::from_le_bytes([read_u8(data, pos), read_u8(data, pos)]);
            v
        };
        for y in (0..H).step_by(8) {
            for x in (0..W).step_by(8) {
                let out_off = y * W + x;
                if bt == 0 {
                    bt = read_u8(data, &mut pos) as u32;
                }
                let block_type = bt & 0x0F;
                match block_type {
                    0x02 => {
                        let offset = read_le16(data, &mut pos) as usize;
                        let from = if self.have_old[old] { Some(self.pics[old].clone()) } else { None };
                        let mut dst = vec![0u8; 8 * W];
                        // copy into temp then splice (borrow rules)
                        copy_block(&mut dst, from.as_deref(), offset, 8, W)?;
                        for r in 0..8 {
                            self.pics[cur][(y + r) * W + x..(y + r) * W + x + 8]
                                .copy_from_slice(&dst[r * W..r * W + 8]);
                        }
                    }
                    0x06 | 0x07 => {
                        let from_curr = block_type == 0x07;
                        for j in (0..8).step_by(4) {
                            for i in (0..8).step_by(4) {
                                let offset = read_le16(data, &mut pos) as usize;
                                let from_x = offset % W;
                                let from_y = offset / W;
                                if from_curr && from_y == y + j && ((from_x as i64 - (x + i) as i64).abs() < 4 || (from_x as i64 - (x + i) as i64).abs() > (W - 4) as i64) {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                let src = if from_curr { self.pics[cur].clone() } else if self.have_old[old] { self.pics[old].clone() } else { vec![] };
                                let mut dst = vec![0u8; 4 * W];
                                copy_block(&mut dst, if src.is_empty() { None } else { Some(&src) }, offset, 4, W)?;
                                for r in 0..4 {
                                    self.pics[cur][(y + j + r) * W + x + i..(y + j + r) * W + x + i + 4]
                                        .copy_from_slice(&dst[r * W..r * W + 4]);
                                }
                            }
                        }
                    }
                    0x08 => {
                        let mut cols = [0u8; 4];
                        cols[0] = read_u8(data, &mut pos);
                        cols[1] = read_u8(data, &mut pos);
                        for i in 0..8 {
                            let colbits = read_u8(data, &mut pos) as u32;
                            let mut tmp = vec![0u8; W * 8];
                            draw_n_color(&mut tmp, W, 8, 1, 1, &mut cols, None, colbits);
                            self.pics[cur][out_off + i * W..out_off + i * W + 8]
                                .copy_from_slice(&tmp[..8]);
                        }
                    }
                    0x0A | 0x0B | 0x0D => {
                        for j in (0..8).step_by(4) {
                            for i in (0..8).step_by(4) {
                                let mut cols = [0u8; 4];
                                let mut tmp = vec![0u8; W * 4];
                                if block_type == 0x0A {
                                    cols[0] = read_u8(data, &mut pos);
                                    cols[1] = read_u8(data, &mut pos);
                                    let cb = read_le16(data, &mut pos) as u32;
                                    draw_n_color(&mut tmp, W, 4, 4, 1, &mut cols, None, cb);
                                } else if block_type == 0x0D {
                                    for k in 0..4 {
                                        cols[k] = read_u8(data, &mut pos);
                                    }
                                    let cb = u32::from_le_bytes([
                                        read_u8(data, &mut pos),
                                        read_u8(data, &mut pos),
                                        read_u8(data, &mut pos),
                                        read_u8(data, &mut pos),
                                    ]);
                                    draw_n_color(&mut tmp, W, 4, 4, 2, &mut cols, None, cb);
                                } else {
                                    let mut grps = [0u8; 4];
                                    for k in 0..4 {
                                        grps[k] = read_u8(data, &mut pos);
                                    }
                                    let cb = read_le16(data, &mut pos) as u32;
                                    draw_n_color(&mut tmp, W, 4, 4, 1, &mut cols, Some(&grps), cb);
                                }
                                for r in 0..4 {
                                    self.pics[cur][(y + j + r) * W + x + i..(y + j + r) * W + x + i + 4]
                                        .copy_from_slice(&tmp[r * W..r * W + 4]);
                                }
                            }
                        }
                    }
                    0x0E => {}
                    0x0F => {
                        for j in 0..8 {
                            let n = 8.min(data.len() - pos.min(data.len()));
                            self.pics[cur][out_off + j * W..out_off + j * W + n]
                                .copy_from_slice(&data[pos..pos + n]);
                            pos += 8;
                        }
                    }
                    _ => return Err(AVERROR_INVALIDDATA),
                }
                bt >>= 4;
            }
        }
        if flags & 0x01 != 0 {
            let mut pal = vec![0u8; 1024];
            for i in 0..256 {
                let r = read_u8(data, &mut pos) as u32;
                let g = read_u8(data, &mut pos) as u32;
                let b = read_u8(data, &mut pos) as u32;
                let v = 0xFF00_0000 | (r << 16) | (g << 8) | b;
                pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            self.pals[cur] = pal;
        } else if self.pals[old].len() == 1024 {
            self.pals[cur] = self.pals[old].clone();
        } else if self.pals[cur].len() != 1024 {
            self.pals[cur] = vec![0u8; 1024];
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = W as i32;
        frame.height = H as i32;
        if flags & 0x02 != 0 {
            frame.flags |= 1;
        }
        frame.linesize[0] = W as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.pics[cur]));
        frame.buf[1] = Some(AVBuffer::from_bytes(&self.pals[cur]));
        Ok(frame)
    }
}

impl Decoder for C93Decoder {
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
        self.pics = [Vec::new(), Vec::new()];
        self.current = 0;
        self.have_old = [false, false];
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_C93
    }

    fn name(&self) -> &'static str {
        "c93"
    }
}
