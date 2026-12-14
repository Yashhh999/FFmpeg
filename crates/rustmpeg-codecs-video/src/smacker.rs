//! Smacker video decoder — port of `libavcodec/smacker.c` (release/9.1,
//! video part). Header trees built from extradata; per-frame adaptive
//! recode tables with MRU history.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SMACKVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

const SMK_NODE: i32 = 0x8000_0000u32 as i32;
const BLOCK_RUNS: [i32; 64] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
    50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 128, 256, 512, 1024, 2048,
];

struct HuffCtx {
    entries: Vec<(u8, u8)>, // (value, length)
}

fn smacker_decode_tree(gb: &mut GetBitContext, hc: &mut HuffCtx, length: i32) -> Result<(), i32> {
    if length > 27 {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.get_bits_le(1) == 0 {
        if hc.entries.len() >= 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.bits_left() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let v = gb.get_bits_le(8) as u8;
        hc.entries.push((v, length as u8));
        Ok(())
    } else {
        smacker_decode_tree(gb, hc, length + 1)?;
        smacker_decode_tree(gb, hc, length + 1)
    }
}

struct DbCtx<'a> {
    current: usize,
    length: usize,
    values: Vec<i32>,
    v1: Option<&'a VlcTable>,
    v2: Option<&'a VlcTable>,
    vals: [u8; 2],
    escapes: [i32; 3],
    last: [i32; 3],
}

fn smacker_decode_bigtree(gb: &mut GetBitContext, ctx: &mut DbCtx, length: i32) -> Result<i32, i32> {
    if length > 500 {
        return Err(AVERROR_INVALIDDATA);
    }
    if ctx.current >= ctx.length {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.bits_left() <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.get_bits_le(1) == 0 {
        let i1 = match ctx.v1 {
            Some(t) => {
                let v = t.get_vlc2_le(gb);
                if v < 0 { return Err(AVERROR_INVALIDDATA); }
                v
            }
            None => ctx.vals[0] as i32,
        };
        let i2 = match ctx.v2 {
            Some(t) => {
                let v = t.get_vlc2_le(gb);
                if v < 0 { return Err(AVERROR_INVALIDDATA); }
                v
            }
            None => ctx.vals[1] as i32,
        };
        let mut val = i1 | (i2 << 8);
        for e in 0..3 {
            if val == ctx.escapes[e] {
                ctx.last[e] = ctx.current as i32;
                val = 0;
                break;
            }
        }
        ctx.values[ctx.current] = val;
        ctx.current += 1;
        Ok(1)
    } else {
        let t = ctx.current;
        ctx.current += 1;
        let r = smacker_decode_bigtree(gb, ctx, length + 1)?;
        ctx.values[t] = SMK_NODE | r;
        let r_new = smacker_decode_bigtree(gb, ctx, length + 1)?;
        Ok(r + r_new)
    }
}

fn smacker_decode_header_tree(
    gb: &mut GetBitContext,
    size: u32,
) -> Result<(Vec<i32>, [i32; 3]), i32> {
    if size >= u32::MAX >> 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut vlcs: [Option<VlcTable>; 2] = [None, None];
    let mut vals = [0u8; 2];
    for i in 0..2 {
        if gb.get_bits_le(1) == 0 {
            vals[i] = 0;
            continue;
        }
        let mut h = HuffCtx { entries: Vec::new() };
        smacker_decode_tree(gb, &mut h, 0)?;
        gb.skip_bits(1);
        if h.entries.len() > 1 {
            // ff_vlc_init_from_lengths: incremental assignment in entry order.
            let mut codes: Vec<u32> = Vec::with_capacity(h.entries.len());
            let mut code: u64 = 0;
            for e in &h.entries {
                let len = e.1 as u32;
                codes.push((code >> (32 - len)) as u32);
                code += 1u64 << (32 - len);
                if code > 0x1_0000_0000 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            let bits: Vec<u8> = h.entries.iter().map(|e| e.1).collect();
            let syms: Vec<i32> = h.entries.iter().map(|e| e.0 as i32).collect();
            vlcs[i] = Some(VlcTable::init_sparse_le(9, &bits, &codes, Some(&syms)).map_err(|_| AVERROR_INVALIDDATA)?);
        } else {
            vals[i] = h.entries[0].0;
        }
    }
    let escapes = [gb.get_bits_le(16) as i32, gb.get_bits_le(16) as i32, gb.get_bits_le(16) as i32];
    let mut last = [-1i32; 3];
    let length = ((size + 3) >> 2) as usize;
    let mut ctx = DbCtx {
        current: 0,
        length,
        values: vec![0; length + 3],
        v1: vlcs[0].as_ref(),
        v2: vlcs[1].as_ref(),
        vals,
        escapes,
        last,
    };
    smacker_decode_bigtree(gb, &mut ctx, 0)?;
    gb.skip_bits(1);
    last = ctx.last;
    let mut current = ctx.current as i32;
    if last[0] == -1 { last[0] = current; current += 1; }
    if last[1] == -1 { last[1] = current; current += 1; }
    if last[2] == -1 { last[2] = current; }
    Ok((ctx.values, last))
}

fn decode_header_trees(extra: &[u8]) -> Result<([Vec<i32>; 4], [[i32; 3]; 4]), i32> {
    let sizes = [le32(extra, 0), le32(extra, 4), le32(extra, 8), le32(extra, 12)];
    let mut gb = GetBitContext::init_get_bits(&extra[16..]);
    let mut tables: [Option<Vec<i32>>; 4] = [None, None, None, None];
    let mut lasts: [[i32; 3]; 4] = [[0; 3]; 4];
    let mut skip = 0;
    for i in 0..4 {
        if gb.get_bits_le(1) == 0 {
            skip += 1;
            tables[i] = Some(vec![0, 0]);
            lasts[i] = [1, 1, 1];
        } else {
            let (t, l) = smacker_decode_header_tree(&mut gb, sizes[i])?;
            tables[i] = Some(t);
            lasts[i] = l;
        }
    }
    if skip == 4 || gb.bits_left() < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(([std::mem::take(&mut tables[0]).unwrap(), std::mem::take(&mut tables[1]).unwrap(), std::mem::take(&mut tables[2]).unwrap(), tables[3].take().unwrap()], lasts))
}

fn last_reset(tbl: &mut [i32], last: &[i32; 3]) {
    tbl[last[0] as usize] = 0;
    tbl[last[1] as usize] = 0;
    tbl[last[2] as usize] = 0;
}

fn smk_get_code(gb: &mut GetBitContext, recode: &mut [i32], last: &[i32; 3]) -> Result<i32, i32> {
    let mut idx = 0usize;
    loop {
        let v = recode[idx];
        if v & SMK_NODE as i32 == 0 {
            break;
        }
        if gb.bits_left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.get_bits_le(1) != 0 {
            idx += (v & !SMK_NODE) as usize;
        }
        idx += 1;
        if idx >= recode.len() {
            return Err(AVERROR_INVALIDDATA);
        }
    }
    let v = recode[idx];
    if v != recode[last[0] as usize] {
        recode[last[2] as usize] = recode[last[1] as usize];
        recode[last[1] as usize] = recode[last[0] as usize];
        recode[last[0] as usize] = v;
    }
    Ok(v)
}

#[derive(Debug)]
pub struct SmackerDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    codec_tag: u32,
    mmap_tbl: Vec<i32>,
    mclr_tbl: Vec<i32>,
    full_tbl: Vec<i32>,
    type_tbl: Vec<i32>,
    mmap_last: [i32; 3],
    mclr_last: [i32; 3],
    full_last: [i32; 3],
    type_last: [i32; 3],
    plane: Vec<u8>,
}

impl Default for SmackerDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            codec_tag: 0,
            mmap_tbl: Vec::new(),
            mclr_tbl: Vec::new(),
            full_tbl: Vec::new(),
            type_tbl: Vec::new(),
            mmap_last: [0; 3],
            mclr_last: [0; 3],
            full_last: [0; 3],
            type_last: [0; 3],
            plane: Vec::new(),
        }
    }
}

impl SmackerDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() <= 769 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = self.width as usize;
        let h = self.height as usize;
        if self.plane.len() != w * h {
            self.plane = vec![0u8; w * h];
        }
        let mut pal = [0u32; 256];
        for i in 0..256 {
            let o = 1 + i * 3;
            pal[i] = 0xFF00_0000 | ((data[o] as u32) << 16) | ((data[o + 1] as u32) << 8) | data[o + 2] as u32;
        }
        last_reset(&mut self.mmap_tbl, &self.mmap_last.clone());
        last_reset(&mut self.mclr_tbl, &self.mclr_last.clone());
        last_reset(&mut self.full_tbl, &self.full_last.clone());
        last_reset(&mut self.type_tbl, &self.type_last.clone());
        let mut gb = GetBitContext::init_get_bits(&data[769..]);
        let bw = w >> 2;
        let bh = h >> 2;
        let blocks = bw * bh;
        let mut blk = 0usize;
        while blk < blocks {
            let type_v = smk_get_code(&mut gb, &mut self.type_tbl, &self.type_last.clone())?;
            let run = BLOCK_RUNS[((type_v >> 2) & 0x3F) as usize];
            match type_v & 3 {
                0 => {
                    let mut r = run;
                    while r > 0 && blk < blocks {
                        r -= 1;
                        let clr = smk_get_code(&mut gb, &mut self.mclr_tbl, &self.mclr_last.clone())?;
                        let mut map = smk_get_code(&mut gb, &mut self.mmap_tbl, &self.mmap_last.clone())?;
                        let base = (blk / bw) * (w * 4) + (blk % bw) * 4;
                        let hi = (clr >> 8) as u8;
                        let lo = (clr & 0xFF) as u8;
                        for row in 0..4 {
                            let o = base + row * w;
                            self.plane[o] = if map & 1 != 0 { hi } else { lo };
                            self.plane[o + 1] = if map & 2 != 0 { hi } else { lo };
                            self.plane[o + 2] = if map & 4 != 0 { hi } else { lo };
                            self.plane[o + 3] = if map & 8 != 0 { hi } else { lo };
                            map >>= 4;
                        }
                        blk += 1;
                    }
                }
                1 => {
                    let mut mode = 0;
                    if self.codec_tag == mktag(b'S', b'M', b'K', b'4') as u32 {
                        if gb.bits_left() < 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if gb.get_bits_le(1) != 0 {
                            mode = 1;
                        } else if gb.get_bits_le(1) != 0 {
                            mode = 2;
                        }
                    }
                    let mut r = run;
                    while r > 0 && blk < blocks {
                        r -= 1;
                        let base = (blk / bw) * (w * 4) + (blk % bw) * 4;
                        match mode {
                            0 => {
                                for row in 0..4 {
                                    let o = base + row * w;
                                    let p1 = smk_get_code(&mut gb, &mut self.full_tbl, &self.full_last.clone())? as u16;
                                    let p2 = smk_get_code(&mut gb, &mut self.full_tbl, &self.full_last.clone())? as u16;
                                    self.plane[o..o + 2].copy_from_slice(&p2.to_le_bytes());
                                    self.plane[o + 2..o + 4].copy_from_slice(&p1.to_le_bytes());
                                }
                            }
                            1 => {
                                let pix = smk_get_code(&mut gb, &mut self.full_tbl, &self.full_last.clone())? as u16;
                                let (lo, hi) = ((pix & 0xFF) as u8, (pix >> 8) as u8);
                                for row in 0..2 {
                                    let o = base + row * w;
                                    self.plane[o] = lo;
                                    self.plane[o + 1] = lo;
                                    self.plane[o + 2] = hi;
                                    self.plane[o + 3] = hi;
                                }
                                let pix = smk_get_code(&mut gb, &mut self.full_tbl, &self.full_last.clone())? as u16;
                                let (lo, hi) = ((pix & 0xFF) as u8, (pix >> 8) as u8);
                                for row in 2..4 {
                                    let o = base + row * w;
                                    self.plane[o] = lo;
                                    self.plane[o + 1] = lo;
                                    self.plane[o + 2] = hi;
                                    self.plane[o + 3] = hi;
                                }
                            }
                            _ => {
                                for row in 0..2 {
                                    let p2 = smk_get_code(&mut gb, &mut self.full_tbl, &self.full_last.clone())? as u16;
                                    let p1 = smk_get_code(&mut gb, &mut self.full_tbl, &self.full_last.clone())? as u16;
                                    let o = base + row * 2 * w;
                                    self.plane[o..o + 2].copy_from_slice(&p1.to_le_bytes());
                                    self.plane[o + 2..o + 4].copy_from_slice(&p2.to_le_bytes());
                                    self.plane[o + w..o + w + 2].copy_from_slice(&p1.to_le_bytes());
                                    self.plane[o + w + 2..o + w + 4].copy_from_slice(&p2.to_le_bytes());
                                }
                            }
                        }
                        blk += 1;
                    }
                }
                2 => {
                    blk = (blk + run as usize).min(blocks);
                }
                _ => {
                    let col = ((type_v >> 8) & 0xFF) as u8;
                    let mut r = run;
                    while r > 0 && blk < blocks {
                        r -= 1;
                        let base = (blk / bw) * (w * 4) + (blk % bw) * 4;
                        for row in 0..4 {
                            let o = base + row * w;
                            self.plane[o..o + 4].fill(col);
                        }
                        blk += 1;
                    }
                }
            }
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = 11;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        frame.linesize[0] = w as i32;
        let mut pb = vec![0u8; 1024];
        for (i, v) in pal.iter().enumerate() {
            pb[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        frame.buf[1] = Some(AVBuffer::from_bytes(&pb));
        if data[0] & 2 != 0 {
            frame.flags |= 4;
        }
        Ok(frame)
    }
}

impl Decoder for SmackerDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.extradata.len() <= 16 {
            return Err(-22);
        }
        let ([t0, t1, t2, t3], lasts) = decode_header_trees(&par.extradata)?;
        self.mmap_tbl = t0;
        self.mclr_tbl = t1;
        self.full_tbl = t2;
        self.type_tbl = t3;
        self.mmap_last = lasts[0];
        self.mclr_last = lasts[1];
        self.full_last = lasts[2];
        self.type_last = lasts[3];
        self.width = par.width;
        self.height = par.height;
        self.codec_tag = par.codec_tag;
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
        AV_CODEC_ID_SMACKVIDEO
    }
    fn name(&self) -> &'static str {
        "smackvid"
    }
}
