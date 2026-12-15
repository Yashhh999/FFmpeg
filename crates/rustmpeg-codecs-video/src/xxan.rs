//! Wing Commander IV / Xxan decoder (xxan.c), clean-room port.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XAN_WC4;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        ByteReader { buf, pos: 0 }
    }
    fn left(&self) -> i64 {
        self.buf.len() as i64 - self.pos as i64
    }
    fn size(&self) -> i64 {
        self.buf.len() as i64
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
        let v = u16::from_le_bytes([self.get_u8(), self.get_u8()]);
        v
    }
    fn get_be16(&mut self) -> u16 {
        ((self.get_u8() as u16) << 8) | self.get_u8() as u16
    }
    fn get_le32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        for i in 0..4 {
            b[i] = self.get_u8();
        }
        u32::from_le_bytes(b)
    }
    fn seek(&mut self, pos: usize) {
        self.pos = pos;
    }
    fn tell(&self) -> usize {
        self.pos
    }
    fn skip(&mut self, n: usize) {
        self.pos += n;
    }
}

pub struct XxanDecoder {
    width: usize,
    height: usize,
    y_buffer: Vec<u8>,
    scratch_buffer: Vec<u8>,
    buffer_size: usize,
    // persistent pic planes (YUV420P), chroma planes persist across frames like C's pic
    pic_y: Vec<u8>,
    pic_u: Vec<u8>,
    pic_v: Vec<u8>,
    opened: bool,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl Default for XxanDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl XxanDecoder {
    pub fn new() -> Self {
        XxanDecoder {
            width: 0,
            height: 0,
            y_buffer: Vec::new(),
            scratch_buffer: Vec::new(),
            buffer_size: 0,
            pic_y: Vec::new(),
            pic_u: Vec::new(),
            pic_v: Vec::new(),
            opened: false,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    fn unpack_luma(&self, gb: &mut ByteReader, dst: &mut [u8], dst_size: usize) -> Result<(), i32> {
        let start_off = gb.tell();
        let tree_size = gb.get_u8() as usize;
        let eof = gb.get_u8() as usize;
        let tree_root = eof + tree_size;
        gb.skip(tree_size * 2);
        let mut node = tree_root;
        let mut bits = gb.get_u8();
        let mut mask: u16 = 0x80;
        let mut out_pos = 0usize;
        loop {
            let bit = if bits & (mask as u8) != 0 { 1usize } else { 0usize };
            mask >>= 1;
            let seek_pos = start_off as i64 + node as i64 * 2 + bit as i64 - (eof as i64) * 2;
            if seek_pos < 0 || seek_pos as usize >= gb.buf.len() {
                break;
            }
            let saved = gb.tell();
            gb.seek(seek_pos as usize);
            node = gb.get_u8() as usize;
            gb.seek(saved);
            if node == eof {
                break;
            }
            if node < eof {
                if out_pos >= dst.len() {
                    break;
                }
                dst[out_pos] = node as u8;
                out_pos += 1;
                if out_pos > dst_size {
                    break;
                }
                node = tree_root;
            }
            if mask == 0 {
                if gb.left() <= 0 {
                    break;
                }
                bits = gb.get_u8();
                mask = 0x80;
            }
        }
        let _ = dst_size;
        if out_pos != dst_size {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn unpack(&self, gb: &mut ByteReader, dest: &mut [u8], dest_len: usize) -> Result<usize, i32> {
        let orig_len = dest_len;
        let mut dpos = 0usize;
        while dpos < dest_len {
            if gb.left() <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let opcode = gb.get_u8();
            if opcode < 0xE0 {
                let (size, back, size2);
                if opcode & 0x80 == 0 {
                    size = (opcode & 3) as usize;
                    back = (((opcode & 0x60) as usize) << 3) + gb.get_u8() as usize + 1;
                    size2 = (((opcode & 0x1C) >> 2) as usize) + 3;
                } else if opcode & 0x40 == 0 {
                    size = (gb.peek_u8() >> 6) as usize;
                    back = (gb.get_be16() as usize & 0x3FFF) + 1;
                    size2 = (opcode & 0x3F) as usize + 4;
                } else {
                    size = (opcode & 3) as usize;
                    back = (((opcode & 0x10) as usize) << 12) + gb.get_be16() as usize + 1;
                    size2 = (((opcode & 0x0C) as usize) << 6) + gb.get_u8() as usize + 5;
                    if size + size2 > dest_end(dest_len, dpos) {
                        break;
                    }
                }
                if dpos + size + size2 > dest_len || dpos + size < back {
                    return Err(AVERROR_INVALIDDATA);
                }
                for i in 0..size {
                    dest[dpos + i] = gb.get_u8();
                }
                dpos += size;
                // av_memcpy_backptr: forward overlapping copy
                for i in 0..size2 {
                    let v = dest[dpos + i - back];
                    dest[dpos + i] = v;
                }
                dpos += size2;
            } else {
                let finish = opcode >= 0xFC;
                let size = if finish {
                    (opcode & 3) as usize
                } else {
                    (((opcode & 0x1F) as usize) << 2) + 4
                };
                if dest_len - dpos < size {
                    return Err(AVERROR_INVALIDDATA);
                }
                for i in 0..size {
                    dest[dpos + i] = gb.get_u8();
                }
                dpos += size;
                if finish {
                    break;
                }
            }
        }
        let _ = orig_len;
        Ok(dpos)
    }

    fn decode_chroma(&mut self, gb: &mut ByteReader, chroma_off: usize) -> Result<(), i32> {
        if chroma_off == 0 {
            return Ok(());
        }
        if chroma_off + 4 >= gb.left() as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.seek(chroma_off + 4);
        let mode = gb.get_le16() as usize;
        let table_pos = gb.tell();
        let table_size_raw = gb.get_le16() as usize;
        let offset = table_size_raw * 2;
        let table_size = table_size_raw + 1;
        if offset >= gb.left() as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip(offset);
        for v in self.scratch_buffer.iter_mut() {
            *v = 0;
        }
        let mut scratch = std::mem::take(&mut self.scratch_buffer);
        let dec_size = self.unpack(gb, &mut scratch, self.buffer_size);
        self.scratch_buffer = scratch;
        let dec_size = match dec_size {
            Ok(n) => n,
            Err(e) => return Err(e),
        };
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let ch = h / 2;
        let ls_c = cw;
        if mode != 0 {
            let mut src = 0usize;
            for j in 0..ch {
                for i in 0..cw {
                    if src >= dec_size {
                        return Ok(());
                    }
                    let val = self.scratch_buffer[src] as usize;
                    src += 1;
                    if val != 0 {
                        if val >= table_size {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let tv = u16::from_le_bytes([
                            gb.buf[table_pos + (val << 1)],
                            gb.buf[table_pos + (val << 1) + 1],
                        ]);
                        let uval = ((tv >> 3) & 0xF8) as u8;
                        let vval = ((tv >> 8) & 0xF8) as u8;
                        self.pic_u[j * ls_c + i] = uval | (uval >> 5);
                        self.pic_v[j * ls_c + i] = vval | (vval >> 5);
                    }
                }
            }
            if h & 1 != 0 {
                let last = (ch - 1) * ls_c;
                self.pic_u.copy_within(last..last + cw, ch * ls_c);
                self.pic_v.copy_within(last..last + cw, ch * ls_c);
            }
        } else {
            let mut src = 0usize;
            for j in 0..(h >> 2) {
                for i in (0..cw).step_by(2) {
                    if src >= dec_size {
                        return Ok(());
                    }
                    let val = self.scratch_buffer[src] as usize;
                    src += 1;
                    if val != 0 {
                        if val >= table_size {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let tv = u16::from_le_bytes([
                            gb.buf[table_pos + (val << 1)],
                            gb.buf[table_pos + (val << 1) + 1],
                        ]);
                        let uval = ((tv >> 3) & 0xF8) as u8;
                        let vval = ((tv >> 8) & 0xF8) as u8;
                        let uu = uval | (uval >> 5);
                        let vv = vval | (vval >> 5);
                        for (yy, xx) in [(j * 2, i), (j * 2, i + 1), (j * 2 + 1, i), (j * 2 + 1, i + 1)] {
                            self.pic_u[yy * ls_c + xx] = uu;
                            self.pic_v[yy * ls_c + xx] = vv;
                        }
                    }
                }
            }
            if h & 3 != 0 {
                let lines = ((h + 1) >> 1) - (h >> 2) * 2;
                let src_line = (ch - lines) * ls_c;
                let dst_line = ch * ls_c;
                self.pic_u.copy_within(src_line..src_line + lines * ls_c, dst_line);
                self.pic_v.copy_within(src_line..src_line + lines * ls_c, dst_line);
            }
        }
        Ok(())
    }

    fn decode_frame_type0(&mut self, gb: &mut ByteReader) -> Result<(), i32> {
        let w = self.width;
        let h = self.height;
        let chroma_off = gb.get_le32() as usize;
        let mut corr_off = gb.get_le32() as usize;
        self.decode_chroma(gb, chroma_off)?;
        if corr_off >= gb.size() as usize {
            corr_off = 0;
        }
        gb.seek(12);
        let mut scratch = std::mem::take(&mut self.scratch_buffer);
        let r = self.unpack_luma(gb, &mut scratch, self.buffer_size >> 1);
        self.scratch_buffer = scratch;
        r?;
        // luma reconstruction into y_buffer (persistent)
        let mut src = 0usize;
        let mut last: i32;
        self.y_buffer[0] = {
            last = self.scratch_buffer[src] as i32;
            src += 1;
            (last << 1) as u8
        };
        for j in (1..w - 1).step_by(2) {
            let cur = (last + self.scratch_buffer[src] as i32) & 0x1F;
            src += 1;
            self.y_buffer[j] = (last + cur) as u8;
            self.y_buffer[j + 1] = (cur << 1) as u8;
            last = cur;
        }
        self.y_buffer[w - 1] = (last << 1) as u8;
        for i in 1..h {
            let row = i * w;
            let prev = (i - 1) * w;
            last = ((self.y_buffer[prev] as i32 >> 1) + self.scratch_buffer[src] as i32) & 0x1F;
            src += 1;
            self.y_buffer[row] = (last << 1) as u8;
            for j in (1..w - 1).step_by(2) {
                let cur = ((self.y_buffer[prev + j + 1] as i32 >> 1) + self.scratch_buffer[src] as i32) & 0x1F;
                src += 1;
                self.y_buffer[row + j] = (last + cur) as u8;
                self.y_buffer[row + j + 1] = (cur << 1) as u8;
                last = cur;
            }
            self.y_buffer[row + w - 1] = (last << 1) as u8;
        }
        if corr_off != 0 {
            gb.seek(8 + corr_off);
            let mut scratch2 = std::mem::take(&mut self.scratch_buffer);
            let dec = self.unpack(gb, &mut scratch2, self.buffer_size / 2);
            self.scratch_buffer = scratch2;
            let dec_size = match dec {
                Ok(n) => n.min(self.buffer_size / 2 - 1),
                Err(_) => 0,
            };
            for i in 0..dec_size {
                let idx = i * 2 + 1;
                self.y_buffer[idx] = (self.y_buffer[idx] as u16).wrapping_add((self.scratch_buffer[i] as u16) << 1) as u8 & 0x3F;
            }
        }
        for i in 0..self.buffer_size {
            let v = self.y_buffer[i];
            self.pic_y[i] = (v << 2) | (v >> 3);
        }
        Ok(())
    }

    fn decode_frame_type1(&mut self, gb: &mut ByteReader) -> Result<(), i32> {
        let w = self.width;
        let h = self.height;
        let chroma_off = gb.get_le32() as usize;
        self.decode_chroma(gb, chroma_off)?;
        gb.seek(16);
        let mut scratch = std::mem::take(&mut self.scratch_buffer);
        let r = self.unpack_luma(gb, &mut scratch, self.buffer_size >> 1);
        self.scratch_buffer = scratch;
        r?;
        let mut src = 0usize;
        for i in 0..h {
            let row = i * w;
            let mut last = (self.y_buffer[row] as i32 + ((self.scratch_buffer[src] as i32) << 1)) & 0x3F;
            src += 1;
            self.y_buffer[row] = last as u8;
            for j in (1..w - 1).step_by(2) {
                let cur = (self.y_buffer[row + j + 1] as i32 + ((self.scratch_buffer[src] as i32) << 1)) & 0x3F;
                src += 1;
                self.y_buffer[row + j] = ((last + cur) >> 1) as u8;
                self.y_buffer[row + j + 1] = cur as u8;
                last = cur;
            }
            self.y_buffer[row + w - 1] = last as u8;
        }
        for i in 0..self.buffer_size {
            let v = self.y_buffer[i];
            self.pic_y[i] = (v << 2) | (v >> 3);
        }
        Ok(())
    }

    fn decode(&mut self, data: &[u8]) -> Result<(), i32> {
        let mut gb = ByteReader::new(data);
        let ftype = gb.get_le32();
        match ftype {
            0 => self.decode_frame_type0(&mut gb)?,
            1 => self.decode_frame_type1(&mut gb)?,
            _ => return Err(AVERROR_INVALIDDATA),
        }
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::AV_PIX_FMT_YUV420P;
        frame.width = self.width as i32;
        frame.height = self.height as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.pic_y));
        frame.linesize[0] = self.width as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&self.pic_u));
        frame.linesize[1] = (self.width / 2) as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&self.pic_v));
        frame.linesize[2] = (self.width / 2) as i32;
        self.queue.push_back(frame);
        Ok(())
    }
}

fn dest_end(dest_len: usize, dpos: usize) -> usize {
    dest_len - dpos
}

impl Decoder for XxanDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.height < 8 || (par.width & 1) != 0 || par.width <= 0 {
            return Err(-22);
        }
        self.width = par.width as usize;
        self.height = par.height as usize;
        self.buffer_size = self.width * self.height;
        self.y_buffer = vec![0u8; self.buffer_size];
        self.scratch_buffer = vec![0u8; self.buffer_size + 130];
        self.pic_y = vec![0u8; self.buffer_size];
        self.pic_u = vec![0u8; self.buffer_size / 4];
        self.pic_v = vec![0u8; self.buffer_size / 4];
        // C pic planes start zeroed (av_frame_alloc + reget retains chroma across frames;
        // first frame chroma written only where val!=0; zero-init matches calloc'd frame)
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
                let data = pkt.data().to_vec();
                self.decode(&data)
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            return Ok(f);
        }
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_XAN_WC4
    }

    fn name(&self) -> &'static str {
        "xan_wc4"
    }
}
