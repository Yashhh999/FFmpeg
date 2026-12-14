//! TechSmith Screen Codec 2 decoder - port of libavcodec/tscc2.c
//! (release/9.1). LE bit reader, OUTPUT_LE VLCs, 4x4 IDCT.

use crate::tscc2_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TSCC2;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

fn le16(b: &[u8], o: usize) -> u16 { u16::from_le_bytes([b[o], b[o + 1]]) }
fn le32(b: &[u8], o: usize) -> u32 { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) }

struct Tables {
    dc: Vec<(u32, u32, i32)>, // (len, rev_code, sym)
    nc: Vec<Vec<(u32, u32, i32)>>,
    ac: Vec<Vec<(u32, u32, i32)>>,
}

fn rev_code(code: u32, len: u32) -> u32 {
    let mut r = 0u32;
    for i in 0..len {
        r |= ((code >> (len - 1 - i)) & 1) << i;
    }
    r
}

fn build_le_map(lens: &[u8], syms16: &[u16]) -> Vec<(u32, u32, i32)> {
    let syms: Vec<u16> = syms16.to_vec();
    let syms = &syms[..];
    let mut codes: Vec<u32> = Vec::with_capacity(lens.len());
    let mut code: u64 = 0;
    for &len in lens {
        let l = len as u32;
        if l == 0 {
            codes.push(0);
            continue;
        }
        codes.push((code >> (32 - l)) as u32);
        code += 1u64 << (32 - l);
    }
    let mut out = Vec::new();
    for (i, &len) in lens.iter().enumerate() {
        if len == 0 {
            continue;
        }
        out.push((len as u32, rev_code(codes[i], len as u32), syms[i] as i32));
    }
    out
}

fn le_decode(gb: &mut GetBitContext, map: &[(u32, u32, i32)], max_depth: i32) -> i32 {
    let start = gb.get_bits_count();
    let mut acc: u32 = 0;
    let mut len: u32 = 0;
    loop {
        if gb.bits_left() < 1 {
            gb.skip_bits_long(start - gb.get_bits_count());
            return -1;
        }
        acc |= gb.get_bits_le(1) << len;
        len += 1;
        for &(l, c, sym) in map {
            if l == len && c == acc {
                return sym;
            }
        }
        if len as i32 > max_depth * 9 + 9 {
            gb.skip_bits_long(start - gb.get_bits_count());
            return -1;
        }
    }
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let dc = build_le_map(&DC_LENS, &DC_SYMS);
        let mut nc = Vec::new();
        let mut ac = Vec::new();
        let mut off = 0usize;
        for i in 0..13 {
            let ncs: Vec<u16> = NC_SYMS[i * 16..i * 16 + 16].iter().map(|&v| v as u16).collect();
            nc.push(build_le_map(&NC_LENS[i * 16..i * 16 + 16], &ncs));
            let sz = AC_SIZES[i];
            ac.push(build_le_map(&AC_LENS[off..off + sz], &AC_SYMS[off..off + sz]));
            off += sz;
        }
        Tables { dc, nc, ac }
    })
}

fn sign_extend(v: i32, bits: u32) -> i32 {
    let shift = 32 - bits;
    (v << shift) >> shift
}

fn dequant(val: i32, q: i32) -> i32 {
    (q * val + 0x80) >> 8
}

fn idct4_put(input: &[i32; 16], q: &[i32; 3], dst: &mut [u8], stride: usize) {
    let mut tblk = [0i32; 16];
    for i in 0..4 {
        let t0 = dequant(input[0 * 4 + i], q[i & 1]);
        let t1 = dequant(input[1 * 4 + i], q[1 + (i & 1)]);
        let t2 = dequant(input[2 * 4 + i], q[i & 1]);
        let t3 = dequant(input[3 * 4 + i], q[1 + (i & 1)]);
        tblk[i] = 5 * (t0 + t1 + t2) + 2 * t3;
        tblk[4 + i] = 5 * (t0 - t2 - t3) + 2 * t1;
        tblk[8 + i] = 5 * (t0 - t2 + t3) - 2 * t1;
        tblk[12 + i] = 5 * (t0 + t1 - t2) - 2 * t3;
    }
    for i in 0..4 {
        let s0 = tblk[i * 4];
        let s1 = tblk[i * 4 + 1];
        let s2 = tblk[i * 4 + 2];
        let s3 = tblk[i * 4 + 3];
        dst[i * stride] = ((5 * (s0 + s1 + s2) + 2 * s3 + 0x20) >> 6).clamp(0, 255) as u8;
        dst[i * stride + 1] = ((5 * (s0 - s2 - s3) + 2 * s1 + 0x20) >> 6).clamp(0, 255) as u8;
        dst[i * stride + 2] = ((5 * (s0 - s2 + s3) - 2 * s1 + 0x20) >> 6).clamp(0, 255) as u8;
        dst[i * stride + 3] = ((5 * (s0 + s1 - s2) - 2 * s3 + 0x20) >> 6).clamp(0, 255) as u8;
    }
}

#[derive(Debug)]
pub struct Tscc2Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    mb_width: usize,
    mb_height: usize,
    slice_quants: Vec<u8>,
    quant: [i32; 2],
    q: [[i32; 3]; 2],
    plane: [Vec<u8>; 3],
}

impl Default for Tscc2Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(), flushed: false, opened: false,
            width: 0, height: 0, mb_width: 0, mb_height: 0,
            slice_quants: Vec::new(), quant: [0; 2], q: [[0; 3]; 2],
            plane: Default::default(),
        }
    }
}

impl Tscc2Decoder {
    #[must_use]
    pub fn new() -> Self { Self::default() }

    fn decode_mb(
        &mut self,
        t: &Tables,
        gb: &mut GetBitContext,
        q: [i32; 3],
        vlc_set: usize,
        dst_off: usize,
        plane_idx: usize,
    ) -> Result<(), i32> {
        let stride = self.width as usize;
        if gb.get_bits_le(1) != 0 {
            if gb.get_bits_le(1) != 0 {
                let val = gb.get_bits_le(8) as u8;
                for r in 0..8 {
                    let o = dst_off + r * stride;
                    self.plane[plane_idx][o..o + 16].fill(val);
                }
            } else {
                if gb.bits_left() < 16 * 8 * 8 {
                }
                for r in 0..8 {
                    for j in 0..16 {
                        let o = dst_off + r * stride + j;
                        self.plane[plane_idx][o] = gb.get_bits_le(8) as u8;
                    }
                }
            }
            return Ok(());
        }
        let mut prev_dc: i32 = 0;
        let mut block = [0i32; 16];
        for j in 0..2 {
            for k in 0..4 {
                let dc: i32 = if j == 0 && k == 0 {
                    gb.get_bits_le(8) as i32
                } else {
                    let mut d = le_decode(gb, &t.dc, 2);
                    if d < 0 {
                    }
                    if d == 0x100 {
                        d = gb.get_bits_le(8) as i32;
                    }
                    d
                };
                let dc = (dc + prev_dc) & 0xFF;
                prev_dc = dc;
                block[0] = dc;
                let nc = le_decode(gb, &t.nc[vlc_set], 1);
                if nc < 0 {
                }
                for b in block[1..].iter_mut() {
                    *b = 0;
                }
                let mut bpos = 1usize;
                for _ in 0..nc {
                    let mut ac = le_decode(gb, &t.ac[vlc_set], 2);
                    if ac < 0 {
                    }
                    if ac == 0x1000 {
                        ac = gb.get_bits_le(12) as i32;
                    }
                    bpos += (ac & 0xF) as usize;
                    if bpos >= 16 {
                    }
                    let val = sign_extend(ac >> 4, 8);
                    block[crate::jpeg_tables::ZIGZAG[bpos] as usize] = val;
                    bpos += 1;
                }
                let base = dst_off + j * 4 * stride + k * 4;
                let mut tmp = [0u8; 16];
                for r in 0..4 {
                    tmp[r * 4..r * 4 + 4].copy_from_slice(&self.plane[plane_idx][base + r * stride..base + r * stride + 4]);
                }
                idct4_put(&block, &q, &mut tmp, 4);
                for r in 0..4 {
                    self.plane[plane_idx][base + r * stride..base + r * stride + 4]
                        .copy_from_slice(&tmp[r * 4..r * 4 + 4]);
                }
            }
        }
        Ok(())
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.is_empty() {
        }
        let frame_type = data[0];
        if frame_type > 1 {
        }
        if frame_type == 0 {
            return Ok(None);
        }
        let mut pos = 1usize;
        if data.len() - pos < 4 {
        }
        self.quant[0] = data[pos] as i32;
        self.quant[1] = data[pos + 1] as i32;
        pos += 2;
        if self.quant[0] < 2 || self.quant[0] > 14 || self.quant[1] < 2 || self.quant[1] > 14 {
        }
        for i in 0..3 {
            self.q[0][i] = QUANTS[(self.quant[0] - 2) as usize * 3 + i] as i32;
            self.q[1][i] = QUANTS[(self.quant[1] - 2) as usize * 3 + i] as i32;
        }
        pos += 1; // skip 1
        if data.len() - pos < 4 {
        }
        let size = le32(data, pos) as usize;
        pos += 4;
        if size > data.len() - pos {
        }
        let num_mb = self.mb_width * self.mb_height;
        let mut ppos = 0usize;
        let mut i = 0usize;
        while i < size {
            let val = data[pos + i];
            i += 1;
            let len = (val & 0x3F) as usize;
            let v = val >> 6;
            if ppos + len > num_mb {
            }
            for _ in 0..len {
                self.slice_quants[ppos] = v;
                ppos += 1;
            }
        }
        pos += size;
        if ppos < num_mb {
        }
        let t = tables();
        let w = self.width as usize;
        let h = self.height as usize;
        for row in 0..self.mb_height {
            if pos >= data.len() {
            }
            let peek = data[pos];
            let ssize = if peek & 1 != 0 {
                pos += 1;
                (peek as usize).saturating_sub(1)
            } else {
                if pos + 4 > data.len() {
                }
                let v = (le32(data, pos) >> 1) as usize;
                pos += 4;
                v
            };
            if data.len() - pos < ssize {
            }
            if ssize == 0 {
                let mut skip_row = true;
                for j in 0..self.mb_width {
                    let qv = self.slice_quants[row * self.mb_width + j];
                    if qv == 1 || qv == 2 {
                        skip_row = false;
                        break;
                    }
                }
                if !skip_row {
                }
            } else {
                let mut gb = GetBitContext::init_get_bits(&data[pos..pos + ssize]);
                for mb_x in 0..self.mb_width {
                    let q = self.slice_quants[mb_x + self.mb_width * row] as i32;
                    if q == 0 || q == 3 {
                        continue;
                    }
                    for pi in 0..3 {
                        let off = mb_x * 16 + row * 8 * w;
                        self.decode_mb(
                            t,
                            &mut gb,
                            self.q[(q - 1) as usize],
                            (self.quant[(q - 1) as usize] - 2) as usize,
                            off,
                            pi,
                        )?;
                    }
                }
            }
            pos += ssize;
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = 5; // YUV444P
        for pi in 0..3 {
            frame.buf[pi] = Some(AVBuffer::from_bytes(&self.plane[pi]));
            frame.linesize[pi] = w as i32;
        }
        let _ = h;
        Ok(Some(frame))
    }
}

impl Decoder for Tscc2Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.mb_width = ((par.width as usize + 15) / 16).max(1);
        self.mb_height = ((par.height as usize + 7) / 8).max(1);
        self.slice_quants = vec![0u8; self.mb_width * self.mb_height];
        let n = self.width as usize * self.height as usize;
        self.plane = [vec![0u8; n], vec![0u8; n], vec![0u8; n]];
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
        AV_CODEC_ID_TSCC2
    }
    fn name(&self) -> &'static str {
        "tscc2"
    }
}
