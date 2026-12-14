//! Interplay MVE video decoder - port of interplayvideo.c (release/9.1).

use crate::msrle::ByteReader;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_INTERPLAY_VIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

type Pix = u16;

struct Ctx<'a> {
    width: i32,
    height: i32,
    is16: bool,
    stride: usize,
    line_inc: usize,
    pixel: usize,
    upper: i64,
    stream: ByteReader<'a>,
    mv: ByteReader<'a>,
    last: Vec<Pix>,
    second_last: Vec<Pix>,
    cur_dec: Vec<Pix>,
    prev_dec: Vec<Pix>,
    frame_num: i64,
}

fn copy_from(
    ctx: &mut Ctx,
    dst: &mut [Pix],
    src: &[Pix],
    delta_x: i32,
    delta_y: i32,
) -> Result<(), i32> {
    let width = ctx.width;
    let stride = ctx.stride as i32;
    let cur = ctx.pixel as i32;
    let x = (cur % stride) / (1 + ctx.is16 as i32);
    let y = cur / stride;
    let dx = delta_x + x - (((delta_x + x >= width) as i32 - (delta_x + x < 0) as i32) * width);
    let dy = delta_y + y + ((delta_x + x >= width) as i32 - (delta_x + x < 0) as i32);
    let motion_offset = dy * stride + dx * (1 + ctx.is16 as i32);
    if motion_offset < 0 || (motion_offset as i64) > ctx.upper {
        return Err(AVERROR_INVALIDDATA);
    }
    if src.is_empty() {
        return Err(-22);
    }
    let so = motion_offset as usize;
    let cols = 8usize;
    for r in 0..8 {
        for c in 0..cols {
            let v = src[so + r * stride as usize + c];
            dst[ctx.pixel + r * stride as usize + c] = v;
        }
    }
    Ok(())
}

fn put8_block(ctx: &mut Ctx, dst: &mut [Pix], opcode: u8, frame_is_dst: bool) -> Result<(), i32> {
    let _ = frame_is_dst;
    match opcode {
        0x0 => copy_from(ctx, dst, &ctx.last.clone(), 0, 0),
        0x1 => copy_from(ctx, dst, &ctx.second_last.clone(), 0, 0),
        0x2 => {
            let b = if ctx.is16 { ctx.mv.get_u8() as i32 } else { ctx.stream.get_u8() as i32 };
            let (x, y) = if b < 56 {
                (8 + (b % 7), b / 7)
            } else {
                (-14 + ((b - 56) % 29), 8 + ((b - 56) / 29))
            };
            copy_from(ctx, dst, &ctx.second_last.clone(), x, y)
        }
        0x3 => {
            let b = if ctx.is16 { ctx.mv.get_u8() as i32 } else { ctx.stream.get_u8() as i32 };
            let (x, y) = if b < 56 {
                (-(8 + (b % 7)), -(b / 7))
            } else {
                (-(-14 + ((b - 56) % 29)), -(8 + ((b - 56) / 29)))
            };
            let src = dst.to_vec();
            copy_from(ctx, dst, &src, x, y)
        }
        0x4 => {
            let b = if ctx.is16 { ctx.mv.get_u8() as i32 } else { ctx.stream.get_u8() as i32 };
            let x = -8 + (b & 0x0F);
            let y = -8 + ((b >> 4) & 0x0F);
            copy_from(ctx, dst, &ctx.last.clone(), x, y)
        }
        0x5 => {
            let x = ctx.stream.get_u8() as i8 as i32;
            let y = ctx.stream.get_u8() as i8 as i32;
            copy_from(ctx, dst, &ctx.last.clone(), x, y)
        }
        0x6 => Ok(()),
        0x7 => op7(ctx, dst),
        0x8 => op8(ctx, dst),
        0x9 => op9(ctx, dst),
        0xA => op10(ctx, dst),
        0xB => {
            for r in 0..8 {
                for c in 0..8 {
                    dst[ctx.pixel + r * ctx.stride + c] = ctx.stream.get_u8() as Pix;
                }
            }
            Ok(())
        }
        0xC => {
            for r in (0..8).step_by(2) {
                for c in (0..8).step_by(2) {
                    let v = ctx.stream.get_u8() as Pix;
                    for dr in 0..2 {
                        for dc in 0..2 {
                            dst[ctx.pixel + (r + dr) * ctx.stride + c + dc] = v;
                        }
                    }
                }
            }
            Ok(())
        }
        0xD => {
            if ctx.stream.left() < 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut p = [0u8; 2];
            for r in 0..8 {
                if r & 3 == 0 {
                    p[0] = ctx.stream.get_u8();
                    p[1] = ctx.stream.get_u8();
                }
                for c in 0..8 {
                    dst[ctx.pixel + r * ctx.stride + c] = p[c >> 2] as Pix;
                }
            }
            Ok(())
        }
        0xE => {
            let v = ctx.stream.get_u8() as Pix;
            for r in 0..8 {
                for c in 0..8 {
                    dst[ctx.pixel + r * ctx.stride + c] = v;
                }
            }
            Ok(())
        }
        0xF => {
            let s0 = ctx.stream.get_u8() as Pix;
            let s1 = ctx.stream.get_u8() as Pix;
            for r in 0..8 {
                for c in (0..8).step_by(2) {
                    dst[ctx.pixel + r * ctx.stride + c] = if r & 1 == 0 { s0 } else { s1 };
                    dst[ctx.pixel + r * ctx.stride + c + 1] = if r & 1 == 0 { s1 } else { s0 };
                }
            }
            Ok(())
        }
        _ => Err(AVERROR_INVALIDDATA),
    }
}

fn op7(ctx: &mut Ctx, dst: &mut [Pix]) -> Result<(), i32> {
    if ctx.stream.left() < 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    let p0 = ctx.stream.get_u8() as Pix;
    let p1 = ctx.stream.get_u8() as Pix;
    if p0 <= p1 {
        for r in 0..8 {
            let mut flags = ctx.stream.get_u8() as u32 | 0x100;
            let mut c = 0usize;
            while flags != 1 {
                dst[ctx.pixel + r * ctx.stride + c] = if flags & 1 == 1 { p1 } else { p0 };
                c += 1;
                flags >>= 1;
            }
        }
    } else {
        let mut flags = (ctx.stream.get_u8() as u32) | ((ctx.stream.get_u8() as u32) << 8);
        for r in (0..8).step_by(2) {
            for c in (0..8).step_by(2) {
                let v = if flags & 1 == 1 { p1 } else { p0 };
                for dr in 0..2 {
                    for dc in 0..2 {
                        dst[ctx.pixel + (r + dr) * ctx.stride + c + dc] = v;
                    }
                }
                flags >>= 1;
            }
        }
    }
    Ok(())
}

fn op8(ctx: &mut Ctx, dst: &mut [Pix]) -> Result<(), i32> {
    if ctx.stream.left() < 12 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut p = [0 as Pix; 4];
    p[0] = ctx.stream.get_u8() as Pix;
    p[1] = ctx.stream.get_u8() as Pix;
    if p[0] <= p[1] {
        let mut flags: u32 = 0;
        for y in 0..16 {
            if y & 3 == 0 {
                if y != 0 {
                    p[0] = ctx.stream.get_u8() as Pix;
                    p[1] = ctx.stream.get_u8() as Pix;
                }
                flags = ctx.stream.get_u8() as u32 | ((ctx.stream.get_u8() as u32) << 8);
            }
            let row = y / 8 * 8 + (y % 4);
            let col_base = (y / 4 % 2) * 4;
            for x in 0..4 {
                dst[ctx.pixel + row * ctx.stride + col_base + x] = if flags & 1 == 1 { p[1] } else { p[0] };
                flags >>= 1;
            }
        }
    } else {
        let mut flags = ctx.stream.get_u8() as u32
            | ((ctx.stream.get_u8() as u32) << 8)
            | ((ctx.stream.get_u8() as u32) << 16)
            | ((ctx.stream.get_u8() as u32) << 24);
        p[2] = ctx.stream.get_u8() as Pix;
        p[3] = ctx.stream.get_u8() as Pix;
        if p[2] <= p[3] {
            for y in 0..16 {
                let row = y / 8 * 8 + (y % 4);
                let col_base = (y / 4 % 2) * 4;
                for x in 0..4 {
                    dst[ctx.pixel + row * ctx.stride + col_base + x] = if flags & 1 == 1 { p[1] } else { p[0] };
                    flags >>= 1;
                }
                if y == 7 {
                    p[0] = p[2];
                    p[1] = p[3];
                    flags = ctx.stream.get_u8() as u32
                        | ((ctx.stream.get_u8() as u32) << 8)
                        | ((ctx.stream.get_u8() as u32) << 16)
                        | ((ctx.stream.get_u8() as u32) << 24);
                }
            }
        } else {
            for y in 0..8 {
                if y == 4 {
                    p[0] = p[2];
                    p[1] = p[3];
                    flags = ctx.stream.get_u8() as u32
                        | ((ctx.stream.get_u8() as u32) << 8)
                        | ((ctx.stream.get_u8() as u32) << 16)
                        | ((ctx.stream.get_u8() as u32) << 24);
                }
                for x in 0..8 {
                    dst[ctx.pixel + y * ctx.stride + x] = if flags & 1 == 1 { p[1] } else { p[0] };
                    flags >>= 1;
                }
            }
        }
    }
    Ok(())
}

fn op9(ctx: &mut Ctx, dst: &mut [Pix]) -> Result<(), i32> {
    if ctx.stream.left() < 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut p = [0 as Pix; 4];
    for i in 0..4 {
        p[i] = ctx.stream.get_u8() as Pix;
    }
    if p[0] <= p[1] {
        if p[2] <= p[3] {
            for r in 0..8 {
                let mut flags = ctx.stream.get_u8() as u32 | ((ctx.stream.get_u8() as u32) << 8);
                for c in 0..8 {
                    dst[ctx.pixel + r * ctx.stride + c] = p[(flags & 3) as usize];
                    flags >>= 2;
                }
            }
        } else {
            let mut flags = ctx.stream.get_u8() as u32
                | ((ctx.stream.get_u8() as u32) << 8)
                | ((ctx.stream.get_u8() as u32) << 16)
                | ((ctx.stream.get_u8() as u32) << 24);
            for r in (0..8).step_by(2) {
                for c in (0..8).step_by(2) {
                    let v = p[(flags & 3) as usize];
                    for dr in 0..2 {
                        for dc in 0..2 {
                            dst[ctx.pixel + (r + dr) * ctx.stride + c + dc] = v;
                        }
                    }
                    flags >>= 2;
                }
            }
        }
    } else {
        let mut flags: u64 = 0;
        for i in 0..8 {
            flags |= (ctx.stream.get_u8() as u64) << (8 * i);
        }
        if p[2] <= p[3] {
            for r in 0..8 {
                for c in (0..8).step_by(2) {
                    let v = p[(flags & 3) as usize];
                    dst[ctx.pixel + r * ctx.stride + c] = v;
                    dst[ctx.pixel + r * ctx.stride + c + 1] = v;
                    flags >>= 2;
                }
            }
        } else {
            for r in (0..8).step_by(2) {
                for c in 0..8 {
                    let v = p[(flags & 3) as usize];
                    dst[ctx.pixel + r * ctx.stride + c] = v;
                    dst[ctx.pixel + (r + 1) * ctx.stride + c] = v;
                    flags >>= 2;
                }
            }
        }
    }
    Ok(())
}

fn op10(ctx: &mut Ctx, dst: &mut [Pix]) -> Result<(), i32> {
    if ctx.stream.left() < 16 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut p = [0 as Pix; 8];
    for i in 0..4 {
        p[i] = ctx.stream.get_u8() as Pix;
    }
    if p[0] <= p[1] {
        let mut flags: u32 = 0;
        for y in 0..16 {
            if y & 3 == 0 {
                if y != 0 {
                    for i in 0..4 {
                        p[i] = ctx.stream.get_u8() as Pix;
                    }
                }
                flags = ctx.stream.get_u8() as u32
                    | ((ctx.stream.get_u8() as u32) << 8)
                    | ((ctx.stream.get_u8() as u32) << 16)
                    | ((ctx.stream.get_u8() as u32) << 24);
            }
            let row = y / 8 * 8 + (y % 4);
            let col_base = (y / 4 % 2) * 4;
            for x in 0..4 {
                dst[ctx.pixel + row * ctx.stride + col_base + x] = p[(flags & 3) as usize];
                flags >>= 2;
            }
        }
    } else {
        let mut flags: u64 = 0;
        for i in 0..8 {
            flags |= (ctx.stream.get_u8() as u64) << (8 * i);
        }
        for i in 0..4 {
            p[4 + i] = ctx.stream.get_u8() as Pix;
        }
        let vert = p[4] <= p[5];
        for y in 0..16 {
            let row = y / 8 * 8 + (y % 4);
            let col_base = (y / 4 % 2) * 4;
            for x in 0..4 {
                dst[ctx.pixel + row * ctx.stride + col_base + x] = p[(flags & 3) as usize];
                flags >>= 2;
            }
            if y == 7 {
                let tmp = [p[4],p[5],p[6],p[7]];
                p[..4].copy_from_slice(&tmp);
                flags = 0;
                for i in 0..8 {
                    flags |= (ctx.stream.get_u8() as u64) << (8 * i);
                }
            }
            let _ = vert;
        }
    }
    Ok(())
}

#[derive(Debug)]
pub struct InterplayDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    is16: bool,
    last: Vec<Pix>,
    second_last: Vec<Pix>,
    cur_dec: Vec<Pix>,
    prev_dec: Vec<Pix>,
    pal: [u32; 256],
    frame_num: i64,
}

impl Default for InterplayDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            is16: false,
            last: Vec::new(),
            second_last: Vec::new(),
            cur_dec: Vec::new(),
            prev_dec: Vec::new(),
            pal: [0; 256],
            frame_num: 0,
        }
    }
}

impl InterplayDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn make_ctx<'a>(&self, stream: &'a [u8], width: i32) -> Ctx<'a> {
        let stride = width as usize;
        Ctx {
            width,
            height: self.height,
            is16: self.is16,
            stride,
            line_inc: stride - 8,
            pixel: 0,
            upper: ((self.height - 8) * width + (width - 8) * (1 + self.is16 as i32)) as i64,
            stream: ByteReader::new(stream),
            mv: ByteReader::new(&[]),
            last: self.last.clone(),
            second_last: self.second_last.clone(),
            cur_dec: self.cur_dec.clone(),
            prev_dec: self.prev_dec.clone(),
            frame_num: self.frame_num,
        }
    }

    fn sync_back(&mut self, ctx: &Ctx) {
        self.last = ctx.last.clone();
        self.second_last = ctx.second_last.clone();
        self.cur_dec = ctx.cur_dec.clone();
        self.prev_dec = ctx.prev_dec.clone();
    }

    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let width = self.width;
        let height = self.height;
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let npx = (width * height) as usize;
        let stride = width as usize;
        if self.last.len() != npx {
            self.last = vec![0; npx];
            self.second_last = vec![0; npx];
            self.cur_dec = vec![0; npx];
            self.prev_dec = vec![0; npx];
        }
        let frame_format = data[0];
        let send_buffer = data[1];
        let video_data_size = u16::from_le_bytes([data[2], data[3]]) as usize;
        let decoding_map_size_in = u16::from_le_bytes([data[4], data[5]]) as usize;
        let skip_map_size = u16::from_le_bytes([data[6], data[7]]) as usize;
        let mut out = vec![0 as Pix; npx];
        let mut decoding_map: Vec<u8> = Vec::new();
        let mut decoding_map_size = decoding_map_size_in;
        let mut video_data_size = video_data_size;
        let mut stream_slice: &[u8] = &[];
        match frame_format {
            0x06 => {
                if decoding_map_size_in != 0 || skip_map_size != 0 || self.is16 {
                    return Err(AVERROR_INVALIDDATA);
                }
                decoding_map_size = ((width / 8) * (height / 8)) as usize * 2;
                if decoding_map_size == 0 || data.len() < 8 + decoding_map_size + 14 {
                    return Err(AVERROR_INVALIDDATA);
                }
                decoding_map = data[8 + 14..8 + 14 + decoding_map_size].to_vec();
                video_data_size = video_data_size.saturating_sub(decoding_map_size + 14);
                if video_data_size == 0 || data.len() < 8 + decoding_map_size + 14 + video_data_size {
                    return Err(AVERROR_INVALIDDATA);
                }
                stream_slice = &data[8 + decoding_map_size + 14..8 + decoding_map_size + 14 + video_data_size];
            }
            0x10 => {
                if decoding_map_size_in == 0 || skip_map_size == 0 || self.is16 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if data.len() < 8 + video_data_size + decoding_map_size_in + skip_map_size {
                    return Err(AVERROR_INVALIDDATA);
                }
                decoding_map_size = decoding_map_size_in;
                decoding_map = data[8 + video_data_size..8 + video_data_size + decoding_map_size].to_vec();
                stream_slice = &data[8..8 + video_data_size];
            }
            0x11 => {
                if decoding_map_size_in == 0 || skip_map_size != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if data.len() < 8 + video_data_size + decoding_map_size_in {
                    return Err(AVERROR_INVALIDDATA);
                }
                decoding_map_size = decoding_map_size_in;
                decoding_map = data[8 + video_data_size..8 + video_data_size + decoding_map_size].to_vec();
                stream_slice = &data[8..8 + video_data_size];
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        if frame_format != 0x06 && data.len() < 8 + decoding_map_size + video_data_size + skip_map_size {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut mv_owned: Vec<u8> = Vec::new();
        let mut ctx = self.make_ctx(stream_slice, width);
        ctx.stride = stride;
        match frame_format {
            0x06 => {
                for pass in 0..2 {
                    let mut mp = 0usize;
                    for y in (0..height).step_by(8) {
                        for x in (0..width).step_by(8) {
                            if mp + 1 >= decoding_map.len() {
                                break;
                            }
                            let opcode = i16::from_le_bytes([decoding_map[mp], decoding_map[mp + 1]]);
                            mp += 2;
                            ctx.pixel = (y as usize) * stride + x as usize;
                            if pass == 0 {
                                if opcode == 0 {
                                    for r in 0..8 {
                                        for c in 0..8 {
                                            out[ctx.pixel + r * stride + c] = ctx.stream.get_u8() as Pix;
                                        }
                                    }
                                } else if self.frame_num > 2 {
                                    let src = ctx.second_last.clone();
                                    let _ = copy_from(&mut ctx, &mut out, &src, 0, 0);
                                }
                            } else if opcode < 0 {
                                let v = (opcode as u16).wrapping_sub(0xC000) as i32;
                                let ox = v % width;
                                let oy = v / width;
                                let src = ctx.last.clone();
                                let _ = copy_from(&mut ctx, &mut out, &src, ox, oy);
                            } else if opcode > 0 {
                                let v = (opcode as u16).wrapping_sub(0x4000) as i32;
                                let ox = v % width;
                                let oy = v / width;
                                let src = out.clone();
                                let _ = copy_from(&mut ctx, &mut out, &src, ox, oy);
                            }
                        }
                    }
                }
            }
            0x11 => {
                ctx.stream.skip(14);
                if self.is16 {
                    let mvoff = ctx.stream.get_le16() as usize;
                    let base = 14 + mvoff;
                    mv_owned = if base < stream_slice.len() { stream_slice[base..].to_vec() } else { Vec::new() };
                    ctx.mv = ByteReader::new(&mv_owned);
                } else {
                    mv_owned = Vec::new();
                    ctx.mv = ByteReader::new(&mv_owned);
                }
                let mut gb = GetBitContext::init_get_bits(&decoding_map);
                for y in (0..height).step_by(8) {
                    for x in (0..width).step_by(8) {
                        if gb.bits_left() < 4 {
                            return Ok(None);
                        }
                        let opcode = gb.get_bits(4) as u8;
                        ctx.pixel = (y as usize) * stride + x as usize;
                        let _ = put8_block(&mut ctx, &mut out, opcode, false);
                    }
                }
            }
            0x10 => {
                return Err(AVERROR_INVALIDDATA);
            }
            _ => {}
        }
        self.sync_back(&ctx);
        self.second_last = std::mem::replace(&mut self.last, out.clone());
        self.frame_num += 1;
        if send_buffer == 0 {
            return Ok(None);
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = if self.is16 { 5 } else { 11 };
        let bytes: Vec<u8> = if self.is16 {
            out.iter().flat_map(|p| p.to_le_bytes()).collect()
        } else {
            out.iter().map(|p| *p as u8).collect()
        };
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = if self.is16 { width * 2 } else { width };
        if !self.is16 {
            let mut pal = vec![0u8; 1024];
            for (i, v) in self.pal.iter().enumerate() {
                pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
            frame.linesize[1] = 1024;
        }
        Ok(Some(frame))
    }
}

impl Decoder for InterplayDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.is16 = par.bits_per_coded_sample == 16;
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
                if let Some(f) = self.decode(pkt.data())? {
                    self.queue.push_back(f);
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
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_INTERPLAY_VIDEO
    }
    fn name(&self) -> &'static str {
        "interplayvideo"
    }
}
