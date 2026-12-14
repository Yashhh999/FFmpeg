//! Sierra VMD video decoder — port of `libavcodec/vmdvideo.c`
//! (release/9.1), PAL8 with LZ/RLE unpacking and interframe copies.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VMDVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn le16(b: &[u8], o: usize) -> i32 {
    (b[o] as i32) | ((b[o + 1] as i32) << 8)
}
fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

struct Gbc<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> Gbc<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn left(&self) -> i64 {
        self.buf.len() as i64 - self.pos as i64
    }
    fn get_u8(&mut self) -> u8 {
        let v = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    fn peek_u8(&self) -> u8 {
        self.buf.get(self.pos).copied().unwrap_or(0)
    }
    fn get_le32(&mut self) -> u32 {
        let v = if self.pos + 4 <= self.buf.len() {
            le32(self.buf, self.pos)
        } else {
            let mut t = [0u8; 4];
            for i in 0..4 {
                t[i] = self.buf.get(self.pos + i).copied().unwrap_or(0);
            }
            u32::from_le_bytes(t)
        };
        self.pos += 4;
        v
    }
    fn peek_le32(&self) -> u32 {
        if self.pos + 4 <= self.buf.len() {
            le32(self.buf, self.pos)
        } else {
            0
        }
    }
    fn skip(&mut self, n: usize) {
        self.pos += n;
    }
    fn tell(&self) -> usize {
        self.pos
    }
}

fn lz_unpack(src: &[u8], dest: &mut [u8]) -> Result<usize, i32> {
    let mut gb = Gbc::new(src);
    if gb.left() < 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut dataleft = gb.get_le32();
    let mut queue = [0x20u8; 0x1000];
    let (mut qpos, speclen): (usize, u32);
    if gb.left() >= 4 && gb.peek_le32() == 0x5678_1234 {
        gb.skip(4);
        qpos = 0x111;
        speclen = 0xF + 3;
    } else {
        qpos = 0xFEE;
        speclen = 100;
    }
    let mut d = 0usize;
    while dataleft > 0 && gb.left() > 0 {
        let mut tag = gb.get_u8();
        if tag == 0xFF && dataleft > 8 {
            if dest.len() - d < 8 || gb.left() < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            for _ in 0..8 {
                let v = gb.get_u8();
                queue[qpos] = v;
                qpos = (qpos + 1) & 0xFFF;
                dest[d] = v;
                d += 1;
            }
            dataleft -= 8;
        } else {
            for _ in 0..8 {
                if dataleft == 0 {
                    break;
                }
                if tag & 0x01 != 0 {
                    if d >= dest.len() || gb.left() < 1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let v = gb.get_u8();
                    queue[qpos] = v;
                    qpos = (qpos + 1) & 0xFFF;
                    dest[d] = v;
                    d += 1;
                    dataleft -= 1;
                } else {
                    let mut chainofs = gb.get_u8() as u32;
                    chainofs |= ((gb.peek_u8() as u32 & 0xF0) << 4);
                    let mut chainlen = (gb.get_u8() as u32 & 0x0F) + 3;
                    if chainlen == speclen {
                        chainlen = gb.get_u8() as u32 + 0xF + 3;
                    }
                    if dest.len() - d < chainlen as usize {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for _ in 0..chainlen {
                        let v = queue[(chainofs as usize) & 0xFFF];
                        chainofs += 1;
                        dest[d] = v;
                        queue[qpos] = v;
                        qpos = (qpos + 1) & 0xFFF;
                        d += 1;
                    }
                    dataleft -= chainlen;
                }
                tag >>= 1;
            }
        }
    }
    Ok(d)
}

fn rle_unpack(src: &[u8], dest: &mut [u8], src_count: i64) -> usize {
    let mut gb = Gbc::new(src);
    let mut pd = 0usize;
    let mut used: i64 = 0;
    if src_count & 1 != 0 {
        if gb.left() < 1 {
            return 0;
        }
        dest[pd] = gb.get_u8();
        pd += 1;
        used += 1;
    }
    loop {
        if gb.left() < 1 {
            break;
        }
        let l = gb.get_u8() as i64;
        if l & 0x80 != 0 {
            let n = (l & 0x7F) * 2;
            if ((dest.len() - pd) as i64) < n || gb.left() < n {
                return gb.tell();
            }
            for i in 0..n as usize {
                dest[pd + i] = gb.get_u8();
            }
            pd += n as usize;
            used += n;
        } else {
            if ((dest.len() - pd) as i64) < 2 * l || gb.left() < 2 {
                return gb.tell();
            }
            let b0 = gb.get_u8();
            let b1 = gb.get_u8();
            for _ in 0..l {
                dest[pd] = b0;
                dest[pd + 1] = b1;
                pd += 2;
            }
            used += 2 * l;
        }
        if used >= src_count {
            break;
        }
    }
    gb.tell()
}

#[derive(Debug)]
pub struct VmdDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    palette: [u32; 256],
    unpack_size: usize,
    x_off: i32,
    y_off: i32,
    prev: Vec<u8>,
}

impl Default for VmdDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            palette: [0; 256],
            unpack_size: 0,
            x_off: 0,
            y_off: 0,
            prev: Vec::new(),
        }
    }
}

impl VmdDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let mut frame_x = le16(data, 6);
        let mut frame_y = le16(data, 8);
        let frame_w = le16(data, 10) - frame_x + 1;
        let frame_h = le16(data, 12) - frame_y + 1;
        if frame_w == self.width && frame_h == self.height && (frame_x != 0 || frame_y != 0) {
            self.x_off = frame_x;
            self.y_off = frame_y;
        }
        frame_x -= self.x_off;
        frame_y -= self.y_off;
        if frame_x < 0
            || frame_w < 0
            || frame_x >= self.width
            || frame_w > self.width
            || frame_x + frame_w > self.width
            || frame_y < 0
            || frame_h < 0
            || frame_y >= self.height
            || frame_h > self.height
            || frame_y + frame_h > self.height
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut plane = vec![0u8; w * h];
        let has_prev = self.prev.len() == w * h;
        if has_prev && (frame_x != 0 || frame_y != 0 || frame_w != self.width || frame_h != self.height) {
            plane.copy_from_slice(&self.prev);
        }
        let mut gb = Gbc::new(&data[16..]);
        if data[15] & 0x02 != 0 {
            gb.skip(2);
            if gb.left() < 768 {
                return Err(AVERROR_INVALIDDATA);
            }
            for i in 0..256 {
                let r = (gb.get_u8() as u32) * 4;
                let g = (gb.get_u8() as u32) * 4;
                let b = (gb.get_u8() as u32) * 4;
                let mut v = 0xFF00_0000 | (r << 16) | (g << 8) | b;
                v |= (v >> 6) & 0x30303;
                self.palette[i] = v;
            }
        }
        if gb.left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut meth = gb.get_u8();
        let mut owned: Vec<u8> = Vec::new();
        if meth & 0x80 != 0 {
            if self.unpack_size == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut tmp = vec![0u8; self.unpack_size];
            let n = lz_unpack(&gb.buf[gb.pos..], &mut tmp)?;
            tmp.truncate(n);
            owned = tmp;
            meth &= 0x7F;
        }
        let src_data: &[u8] = if !owned.is_empty() { &owned[..] } else { &gb.buf[gb.tell()..] };
        let mut g2 = Gbc::new(src_data);
        let fx = frame_x as usize;
        let fy = frame_y as usize;
        let fw = frame_w as usize;
        let fh = frame_h as usize;
        match meth {
            1 | 3 => {
                for row in 0..fh {
                    let dbase = (fy + row) * w + fx;
                    let mut ofs = 0usize;
                    loop {
                        if g2.left() < 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let lenb = g2.get_u8();
                        if lenb & 0x80 != 0 {
                            let len = (lenb & 0x7F) as usize + 1;
                            if meth == 3 && g2.peek_u8() == 0xFF {
                                g2.skip(1);
                                let slen = len;
                                let dest = &mut plane[dbase + ofs..dbase + fw];
                                let consumed = rle_unpack(&g2.buf[g2.pos..], dest, slen as i64);
                                ofs += slen;
                                g2.skip(consumed);
                            } else {
                                if ofs + len > fw || g2.left() < len as i64 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                plane[dbase + ofs..dbase + ofs + len]
                                    .copy_from_slice(&g2.buf[g2.pos..g2.pos + len]);
                                g2.skip(len);
                                ofs += len;
                            }
                        } else {
                            let len = lenb as usize;
                            if ofs + len + 1 > fw || !has_prev {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            plane[dbase + ofs..dbase + ofs + len + 1]
                                .copy_from_slice(&self.prev[dbase + ofs..dbase + ofs + len + 1]);
                            ofs += len + 1;
                        }
                        if ofs >= fw {
                            break;
                        }
                    }
                    if ofs > fw {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
            2 => {
                for row in 0..fh {
                    if g2.left() < fw as i64 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let dbase = (fy + row) * w + fx;
                    plane[dbase..dbase + fw].copy_from_slice(&g2.buf[g2.pos..g2.pos + fw]);
                    g2.skip(fw);
                }
            }
            _ => return Err(-mktag(b'P', b'A', b'W', b'E')),
        }
        self.prev = plane.clone();
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = 11;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        frame.linesize[0] = w as i32;
        let mut pal = vec![0u8; 1024];
        for (i, v) in self.palette.iter().enumerate() {
            pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        Ok(frame)
    }
}

impl Decoder for VmdDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.extradata.len() != 0x330 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.unpack_size = le32(&par.extradata, 800) as usize;
        for i in 0..256 {
            let r = (par.extradata[28 + i * 3] as u32) * 4;
            let g = (par.extradata[28 + i * 3 + 1] as u32) * 4;
            let b = (par.extradata[28 + i * 3 + 2] as u32) * 4;
            let mut v = 0xFF00_0000 | (r << 16) | (g << 8) | b;
            v |= (v >> 6) & 0x30303;
            self.palette[i] = v;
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
                let f = self.decode_frame_inner(pkt.data())?;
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
        AV_CODEC_ID_VMDVIDEO
    }
    fn name(&self) -> &'static str {
        "vmdvideo"
    }
}
