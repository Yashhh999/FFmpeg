//! Cryo HNM4 video decoder — port of `libavcodec/hnm4video.c`
//! (release/9.1), PAL8 with version-dependent interframe paths.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HNM4_VIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn le16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

struct Gbc<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> Gbc<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn get_u8(&mut self) -> u8 {
        let v = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    fn peek_u8(&self) -> u8 {
        self.buf.get(self.pos).copied().unwrap_or(0)
    }
    fn get_le16(&mut self) -> u16 {
        let v = if self.pos + 2 <= self.buf.len() { le16(self.buf, self.pos) } else { 0 };
        self.pos += 2;
        v
    }
    fn skip(&mut self, n: usize) {
        self.pos += n;
    }
}

fn getbit(gb: &mut Gbc, bitbuf: &mut u32, bits: &mut i32) -> u32 {
    if *bits == 0 {
        *bitbuf = if gb.pos + 4 <= gb.buf.len() {
            u32::from_le_bytes(gb.buf[gb.pos..gb.pos + 4].try_into().unwrap())
        } else {
            let mut t = [0u8; 4];
            for i in 0..4 {
                t[i] = gb.buf.get(gb.pos + i).copied().unwrap_or(0);
            }
            u32::from_le_bytes(t)
        };
        gb.pos += 4;
        *bits = 32;
    }
    let ret = *bitbuf >> 31;
    *bitbuf <<= 1;
    *bits -= 1;
    ret
}

#[derive(Debug)]
pub struct Hnm4Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    version: u8,
    current: Vec<u8>,
    previous: Vec<u8>,
    processed: Vec<u8>,
    palette: [u32; 256],
}

impl Default for Hnm4Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            version: 0,
            current: Vec::new(),
            previous: Vec::new(),
            processed: Vec::new(),
            palette: [0; 256],
        }
    }
}

impl Hnm4Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn unpack_intraframe(&mut self, src: &[u8]) {
        let total = self.width as usize * self.height as usize;
        let mut gb = Gbc::new(src);
        let (mut bitbuf, mut bits) = (0u32, 0i32);
        let mut writeoffset = 0usize;
        while gb.pos < src.len() {
            if getbit(&mut gb, &mut bitbuf, &mut bits) != 0 {
                if writeoffset >= total {
                    break;
                }
                self.current[writeoffset] = gb.get_u8();
                writeoffset += 1;
            } else {
                let (count0, offset0): (i64, i64);
                if getbit(&mut gb, &mut bitbuf, &mut bits) != 0 {
                    let word = gb.get_le16() as i64;
                    let mut count = word & 0x07;
                    let offset = (word >> 3) - 0x2000;
                    if count == 0 {
                        count = gb.get_u8() as i64;
                    }
                    if count == 0 {
                        return;
                    }
                    count0 = count;
                    offset0 = offset;
                } else {
                    let mut count = getbit(&mut gb, &mut bitbuf, &mut bits) as i64 * 2;
                    count += getbit(&mut gb, &mut bitbuf, &mut bits) as i64;
                    let offset = gb.get_u8() as i64 - 0x100;
                    count0 = count;
                    offset0 = offset;
                }
                let count = count0 + 2;
                let offset = offset0 + writeoffset as i64;
                if offset < 0 || offset + count >= total as i64 {
                    break;
                } else if writeoffset as i64 + count >= total as i64 {
                    break;
                }
                let mut o = offset as usize;
                let mut c = count;
                while c > 0 {
                    self.current[writeoffset] = self.current[o];
                    writeoffset += 1;
                    o += 1;
                    c -= 1;
                }
                let _ = (count0, offset0);
            }
        }
    }

    fn postprocess(&mut self) {
        let w = self.width as usize;
        let h = self.height as usize;
        for y in 0..h {
            let src_y = y - (y % 2);
            let base = src_y * w + (y % 2);
            for x in 0..w {
                self.processed[y * w + x] = self.current[base + x * 2];
            }
        }
    }

    fn decode_interframe_v4(&mut self, src: &[u8]) -> Result<(), i32> {
        let total = self.width as usize * self.height as usize;
        let w = self.width as usize;
        let mut gb = Gbc::new(src);
        let mut writeoffset = 0usize;
        while gb.pos < src.len() {
            let count0 = (gb.peek_u8() & 0x1F) as i32;
            if count0 == 0 {
                let tag = (gb.get_u8() & 0xE0) >> 5;
                match tag {
                    0 => {
                        if writeoffset + 2 > total {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        self.current[writeoffset] = gb.get_u8();
                        writeoffset += 1;
                        self.current[writeoffset] = gb.get_u8();
                        writeoffset += 1;
                    }
                    1 => {
                        writeoffset += gb.get_u8() as usize * 2;
                    }
                    2 => {
                        let c = gb.get_le16() as usize * 2;
                        writeoffset += c;
                    }
                    3 => {
                        let mut count = gb.get_u8() as i32 * 2;
                        if writeoffset as i32 + count > total as i32 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        while count > 0 {
                            self.current[writeoffset] = gb.peek_u8();
                            writeoffset += 1;
                            count -= 1;
                        }
                        gb.skip(1);
                    }
                    _ => break,
                }
                if writeoffset > total {
                    return Err(AVERROR_INVALIDDATA);
                }
            } else {
                let pb = gb.peek_u8();
                let previous = pb & 0x20 != 0;
                let backline = pb & 0x40 != 0;
                let backward = pb & 0x80 != 0;
                gb.skip(1);
                let swap_flag = gb.peek_u8() & 0x01 != 0;
                let off_raw = gb.get_le16() as usize;
                let mut offset = (writeoffset as i64) + (((off_raw >> 1) & 0x7FFF) as i64 * 2) - 0x8000;
                let mut left = count0;
                if !backward && offset + 2 * count0 as i64 > total as i64 {
                    return Err(AVERROR_INVALIDDATA);
                } else if backward && offset + 1 >= total as i64 {
                    return Err(AVERROR_INVALIDDATA);
                } else if writeoffset as i64 + 2 * count0 as i64 > total as i64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if backward {
                    if offset < (backline as i64) * (2 * w as i64 - 1) + 2 * (left as i64 - 1) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                } else if offset < (backline as i64) * (2 * w as i64 - 1) {
                    return Err(AVERROR_INVALIDDATA);
                }
                if previous {
                    while left > 0 {
                        if backline {
                            self.current[writeoffset] = self.previous[(offset as usize) - 2 * w + 1];
                            writeoffset += 1;
                            self.current[writeoffset] = self.previous[offset as usize];
                            writeoffset += 1;
                            offset += 1;
                        } else {
                            self.current[writeoffset] = self.previous[offset as usize];
                            writeoffset += 1;
                            offset += 1;
                            self.current[writeoffset] = self.previous[offset as usize];
                            writeoffset += 1;
                            offset += 1;
                        }
                        if backward {
                            offset -= 4;
                        }
                        left -= 1;
                    }
                } else {
                    while left > 0 {
                        if backline {
                            self.current[writeoffset] = self.current[(offset as usize) - 2 * w + 1];
                            writeoffset += 1;
                            self.current[writeoffset] = self.current[offset as usize];
                            writeoffset += 1;
                            offset += 1;
                        } else {
                            self.current[writeoffset] = self.current[offset as usize];
                            writeoffset += 1;
                            offset += 1;
                            self.current[writeoffset] = self.current[offset as usize];
                            writeoffset += 1;
                            offset += 1;
                        }
                        if backward {
                            offset -= 4;
                        }
                        left -= 1;
                    }
                }
                if swap_flag {
                    let mut l = count0;
                    writeoffset -= count0 as usize * 2;
                    while l > 0 {
                        self.current.swap(writeoffset, writeoffset + 1);
                        l -= 1;
                        writeoffset += 2;
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_interframe_v4a(&mut self, src: &[u8]) {
        let w = self.width as usize;
        let total = self.width as usize * self.height as usize;
        let mut gb = Gbc::new(src);
        let mut writeoffset = 0usize;
        while gb.pos < src.len() {
            let count0 = (gb.peek_u8() & 0x3F) as usize;
            if count0 == 0 {
                let tag = (gb.get_u8() & 0xC0) >> 6;
                match tag {
                    0 => {
                        writeoffset += gb.get_u8() as usize;
                    }
                    1 => {
                        if writeoffset + w >= total {
                            break;
                        }
                        self.current[writeoffset] = gb.get_u8();
                        self.current[writeoffset + w] = gb.get_u8();
                        writeoffset += 1;
                    }
                    2 => {
                        writeoffset += w;
                    }
                    _ => break,
                }
                if writeoffset > total {
                    break;
                }
            } else {
                let pb = gb.peek_u8();
                let delta = pb & 0x80 != 0;
                let previous = pb & 0x40 != 0;
                gb.skip(1);
                let mut offset = writeoffset as i64 + gb.get_le16() as i64;
                if delta {
                    if offset < 0x10000 {
                        break;
                    }
                    offset -= 0x10000;
                }
                if offset as usize + w + count0 >= total {
                    break;
                } else if writeoffset + w + count0 >= total {
                    break;
                }
                let mut count = count0;
                let mut off = offset as usize;
                if previous {
                    while count > 0 {
                        self.current[writeoffset] = self.previous[off];
                        self.current[writeoffset + w] = self.previous[off + w];
                        writeoffset += 1;
                        off += 1;
                        count -= 1;
                    }
                } else {
                    while count > 0 {
                        self.current[writeoffset] = self.current[off];
                        self.current[writeoffset + w] = self.current[off + w];
                        writeoffset += 1;
                        off += 1;
                        count -= 1;
                    }
                }
            }
        }
    }

    fn update_palette(&mut self, src: &[u8]) {
        let size = src.len();
        let eight = src[7] & 0x80 != 0 && self.version == 0x4A;
        let mut pos = 8usize;
        while pos < size {
            if pos + 1 >= size {
                break;
            }
            let start = src[pos] as usize;
            let mut count = src[pos + 1] as usize;
            pos += 2;
            if start == 255 && count == 255 {
                break;
            }
            if count == 0 {
                count = 256;
            }
            let mut wo = start;
            while count > 0 {
                if pos + 2 >= size {
                    break;
                }
                let mut v = ((src[pos] as u32) << 16) | ((src[pos + 1] as u32) << 8) | src[pos + 2] as u32;
                pos += 3;
                if !eight {
                    v <<= 2;
                }
                v |= 0xFF00_0000;
                if wo < 256 {
                    self.palette[wo] = v;
                }
                count -= 1;
                wo = (wo + 1) & 0xFF;
            }
        }
    }

    fn make_frame(&mut self, key: bool) -> AVFrame {
        let w = self.width as usize;
        let h = self.height as usize;
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = 11;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.processed[..w * h]));
        frame.linesize[0] = w as i32;
        let mut pal = vec![0u8; 1024];
        for (i, v) in self.palette.iter().enumerate() {
            pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        if key {
            frame.flags |= 4; // KEY (pkt_flag-like; frame flag bit0 value differs upstream, kept internal)
        }
        frame
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let chunk_id = le16(data, 4);
        const PL: u16 = 19536;
        const IZ: u16 = 23113;
        const IU: u16 = 21833;
        match chunk_id {
            PL => {
                self.update_palette(data);
                Ok(None)
            }
            IZ => {
                if data.len() < 12 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.unpack_intraframe(&data[12..]);
                self.previous.copy_from_slice(&self.current[..self.current.len()]);
                if self.version == 0x4A {
                    self.processed.copy_from_slice(&self.current[..self.current.len()]);
                } else {
                    self.postprocess();
                }
                Ok(Some(self.make_frame(true)))
            }
            IU => {
                if self.version == 0x4A {
                    self.decode_interframe_v4a(&data[8..]);
                    self.processed.copy_from_slice(&self.current[..self.current.len()]);
                } else {
                    self.decode_interframe_v4(&data[8..])?;
                    self.postprocess();
                }
                let f = self.make_frame(false);
                std::mem::swap(&mut self.current, &mut self.previous);
                Ok(Some(f))
            }
            _ => Err(AVERROR_INVALIDDATA),
        }
    }
}

impl Decoder for Hnm4Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.extradata.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.height & 1 != 0 {
            return Err(-22);
        }
        self.width = par.width;
        self.height = par.height;
        self.version = par.extradata[0];
        let n = (par.width as usize) * (par.height as usize);
        self.current = vec![0u8; n];
        self.previous = vec![0u8; n];
        self.processed = vec![0u8; n];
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
                if let Some(f) = self.decode_frame_inner(pkt.data())? {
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
        AV_CODEC_ID_HNM4_VIDEO
    }
    fn name(&self) -> &'static str {
        "hnm4video"
    }
}
