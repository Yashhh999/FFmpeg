//! Resolume DXV decoder — port of `libavcodec/dxv.c` (release/9.1)
//! plus `lzf.c` and the needed `texturedsp.c` block decoders.
//! Texture expansion is done sequentially (upstream threads it; results
//! are identical raster-order block walks).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DXV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_RGBA, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUVA420P};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

// DXV_FMT_* tags are MKBETAG: first char in the most significant byte.
const FMT_DXT1: u32 = u32::from_be_bytes(*b"DXT1");
const FMT_DXT5: u32 = u32::from_be_bytes(*b"DXT5");
const FMT_YCG6: u32 = u32::from_be_bytes(*b"YCG6");
const FMT_YG10: u32 = u32::from_be_bytes(*b"YG10");
const BLOCK_H: usize = 4;

fn le16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn put_le32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}
fn put_le16(b: &mut [u8], o: usize, v: u16) {
    b[o..o + 2].copy_from_slice(&v.to_le_bytes());
}

#[derive(Clone)]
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
    fn get_le16(&mut self) -> u16 {
        let v = le16(self.buf, self.pos.min(self.buf.len().saturating_sub(2)));
        self.pos += 2;
        v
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
    fn get_buf(&mut self, n: usize) -> &[u8] {
        let s = self.pos.min(self.buf.len());
        let e = (s + n).min(self.buf.len());
        self.pos += n;
        &self.buf[s..e]
    }
    fn skip(&mut self, n: i64) {
        self.pos = (self.pos as i64 + n).max(0) as usize;
    }
    fn seek(&mut self, p: usize) {
        self.pos = p;
    }
    fn tell(&self) -> usize {
        self.pos
    }
}

// ---------------------------------------------------------------------------
// LZF (lzf.c)
// ---------------------------------------------------------------------------

fn lzf_uncompress(gb: &mut Gbc) -> Result<Vec<u8>, i32> {
    let mut out: Vec<u8> = Vec::new();
    while gb.left() > 2 {
        let s = gb.get_u8();
        if (s as usize) < 32 {
            let n = s as usize + 1;
            if gb.left() < n as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            let chunk = gb.get_buf(n);
            out.extend_from_slice(chunk);
        } else {
            let mut l = 2 + (s >> 5) as usize;
            let mut off = (((s & 0x1F) as usize) << 8) + 1;
            if l == 9 {
                l += gb.get_u8() as usize;
            }
            off += gb.get_u8() as usize;
            if off > out.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let start = out.len() - off;
            for i in 0..l {
                let v = out[start + i];
                out.push(v);
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// DXT1 / DXT5 checkpoint decompressors (dxv_decompress_dxt1/dxt5)
// ---------------------------------------------------------------------------

struct CpState {
    value: u32,
    state: i32,
    out_pos: usize,
}

fn checkpoint(gb: &mut Gbc, st: &mut CpState, x: usize, pos: usize, tex: &[u8]) -> Result<u32, i32> {
    // returns op (0..3); for op>0 sets idx via st.value side channel — we
    // instead return (op, idx) packed: encode idx in high bits.
    let _ = tex;
    if st.state == 0 {
        if gb.left() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.value = gb.get_le32();
        st.state = 16;
    }
    let op = st.value & 3;
    st.value >>= 2;
    st.state -= 1;
    let idx: usize = match op {
        1 => x,
        2 => {
            let v = (gb.get_u8() as usize + 2) * x;
            if v > pos {
                return Err(AVERROR_INVALIDDATA);
            }
            v
        }
        3 => {
            let v = (gb.get_le16() as usize + 0x102) * x;
            if v > pos {
                return Err(AVERROR_INVALIDDATA);
            }
            v
        }
        _ => 0,
    };
    Ok(op | ((idx as u32) << 2))
}

fn dxv_decompress_dxt1(gb: &mut Gbc, tex_size: usize) -> Result<Vec<u8>, i32> {
    let mut tex = vec![0u8; tex_size];
    if tex.len() < 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    put_le32(&mut tex, 0, gb.get_le32());
    put_le32(&mut tex, 4, gb.get_le32());
    let mut st = CpState { value: 0, state: 0, out_pos: 0 };
    let mut pos = 2usize; // in dwords
    let nd = tex_size / 4;
    while pos + 2 <= nd {
        let r = checkpoint(gb, &mut st, 2, pos, &tex)?;
        let op = r & 3;
        let idx_dwords = (r >> 2) as usize;
        if op != 0 {
            let p = le32(&tex, 4 * (pos - idx_dwords));
            put_le32(&mut tex, 4 * pos, p);
            pos += 1;
            let p = le32(&tex, 4 * (pos - idx_dwords));
            put_le32(&mut tex, 4 * pos, p);
            pos += 1;
        } else {
            // two singly-checkpointed elements
            let r = checkpoint(gb, &mut st, 2, pos, &tex)?;
            let op = r & 3;
            let idx_dwords = (r >> 2) as usize;
            let p = if op != 0 {
                le32(&tex, 4 * (pos - idx_dwords))
            } else {
                gb.get_le32()
            };
            put_le32(&mut tex, 4 * pos, p);
            pos += 1;
            let r = checkpoint(gb, &mut st, 2, pos, &tex)?;
            let op = r & 3;
            let idx_dwords = (r >> 2) as usize;
            let p = if op != 0 {
                le32(&tex, 4 * (pos - idx_dwords))
            } else {
                gb.get_le32()
            };
            put_le32(&mut tex, 4 * pos, p);
            pos += 1;
        }
    }
    Ok(tex)
}

fn dxv_decompress_dxt5(gb: &mut Gbc, tex_size: usize) -> Result<Vec<u8>, i32> {
    let mut tex = vec![0u8; tex_size];
    if tex.len() < 16 {
        return Err(AVERROR_INVALIDDATA);
    }
    for i in 0..4 {
        put_le32(&mut tex, 4 * i, gb.get_le32());
    }
    let mut st = CpState { value: 0, state: 0, out_pos: 0 };
    let mut pos = 4usize;
    let nd = tex_size / 4;
    let mut run: i32 = 0;
    while pos + 2 <= nd {
        if run > 0 {
            run -= 1;
            for _ in 0..2 {
                let p = le32(&tex, 4 * (pos - 4));
                put_le32(&mut tex, 4 * pos, p);
                pos += 1;
            }
        } else {
            if gb.left() < 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            if st.state == 0 {
                st.value = gb.get_le32();
                st.state = 16;
            }
            let op = st.value & 3;
            st.value >>= 2;
            st.state -= 1;
            match op {
                0 => {
                    let mut check = gb.get_u8() as i32 + 1;
                    if check == 256 {
                        loop {
                            let probe = gb.get_le16() as i32;
                            check += probe;
                            if probe != 0xFFFF {
                                break;
                            }
                        }
                    }
                    while check != 0 && pos + 4 <= nd {
                        for _ in 0..4 {
                            let p = le32(&tex, 4 * (pos - 4));
                            put_le32(&mut tex, 4 * pos, p);
                            pos += 1;
                        }
                        check -= 1;
                    }
                    continue;
                }
                1 => {
                    run = gb.get_u8() as i32;
                    if run == 255 {
                        loop {
                            let probe = gb.get_le16() as i32;
                            run += probe;
                            if probe != 0xFFFF {
                                break;
                            }
                        }
                    }
                    for _ in 0..2 {
                        let p = le32(&tex, 4 * (pos - 4));
                        put_le32(&mut tex, 4 * pos, p);
                        pos += 1;
                    }
                }
                2 => {
                    let idx = 8 + 4 * gb.get_le16() as usize;
                    if idx > pos || (pos - idx) + 2 > nd {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for _ in 0..2 {
                        let p = le32(&tex, 4 * (pos - idx));
                        put_le32(&mut tex, 4 * pos, p);
                        pos += 1;
                    }
                }
                _ => {
                    for _ in 0..2 {
                        let p = gb.get_le32();
                        put_le32(&mut tex, 4 * pos, p);
                        pos += 1;
                    }
                }
            }
        }
        let r = checkpoint(gb, &mut st, 4, pos, &tex)?;
        let op = r & 3;
        let idx_dwords = (r >> 2) as usize;
        if pos + 2 > nd {
            return Err(AVERROR_INVALIDDATA);
        }
        if op != 0 {
            if idx_dwords > pos || (pos - idx_dwords) + 2 > nd {
                return Err(AVERROR_INVALIDDATA);
            }
            for _ in 0..2 {
                let p = le32(&tex, 4 * (pos - idx_dwords));
                put_le32(&mut tex, 4 * pos, p);
                pos += 1;
            }
        } else {
            let r = checkpoint(gb, &mut st, 4, pos, &tex)?;
            let op = r & 3;
            let idx_dwords = (r >> 2) as usize;
            if op != 0 && (idx_dwords > pos || (pos - idx_dwords) + 2 > nd) {
                return Err(AVERROR_INVALIDDATA);
            }
            let p = if op != 0 { le32(&tex, 4 * (pos - idx_dwords)) } else { gb.get_le32() };
            put_le32(&mut tex, 4 * pos, p);
            pos += 1;
            let r = checkpoint(gb, &mut st, 4, pos, &tex)?;
            let op = r & 3;
            let idx_dwords = (r >> 2) as usize;
            let p = if op != 0 { le32(&tex, 4 * (pos - idx_dwords)) } else { gb.get_le32() };
            put_le32(&mut tex, 4 * pos, p);
            pos += 1;
        }
    }
    Ok(tex)
}

// ---------------------------------------------------------------------------
// Opcode-table decompression (fill_ltable / fill_optable / get_opcodes)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct OpEnt {
    next: i32,
    val1: u8,
    val2: u8,
}

fn fill_ltable(gb: &mut Gbc) -> Result<([u32; 256], usize), i32> {
    let mut table = [0u32; 256];
    let (mut half, mut bits, mut left) = (512u32, 1023u32, 1024i32);
    let mut mask: u32 = gb.get_le32() >> 2;
    let mut counter = 0usize;
    let mut rshift: i32 = 10;
    let mut lshift: i32 = 30;
    while left > 0 {
        if counter >= 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        let value = bits & mask;
        left -= (bits & mask) as i32;
        mask >>= rshift as u32;
        lshift -= rshift;
        table[counter] = value;
        counter += 1;
        if lshift < 16 {
            if gb.left() <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let input = gb.get_le16() as u32;
            mask += input << (lshift as u32);
            lshift += 16;
        }
        if left < half as i32 {
            half >>= 1;
            bits >>= 1;
            rshift -= 1;
        }
    }
    let mut c = counter;
    while c > 0 && table[c - 1] == 0 {
        c -= 1;
    }
    if c == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let nb = c;
    if lshift >= 16 {
        gb.skip(-2);
    }
    Ok((table, nb))
}

fn fill_optable(table0: &[u32; 256], nb: usize) -> Result<[OpEnt; 1024], i32> {
    let mut table1 = [OpEnt { next: 0, val1: 0, val2: 0 }; 1024];
    // C semantics:
    //   table2[0] = table0[0];
    //   for (i = 0; i < nb-1; i++, table2[i] = val0) val0 = table0[i+1] + table2[i];
    // Increment runs after the body, storing the just-computed val0.
    let mut t2 = [0u32; 256];
    t2[0] = table0[0];
    for i in 0..nb.saturating_sub(1) {
        let nv = table0[i + 1] + t2[i];
        t2[i] = nv;
    }
    let mut k = 0usize;
    if t2[0] == 0 {
        loop {
            k += 1;
            if k >= 256 || t2[k] != 0 {
                break;
            }
        }
    }
    let mut j: i32 = 2;
    let mut x: u32 = 0;
    for _i in 0..1024 {
        while k < 256 && (j as u32) > t2[k] {
            k += 1;
        }
        table1[x as usize].val1 = k.min(255) as u8;
        x = x.wrapping_sub(383) & 0x3FF;
        j += 1;
    }
    let mut t2f = [0u32; 256];
    if nb > 0 {
        t2f[..nb].copy_from_slice(&table0[..nb]);
    }
    for i in 0..1024 {
        let v1 = table1[i].val1 as usize;
        let vv = t2f[v1];
        t2f[v1] += 1;
        let xx = 31 - vv.leading_zeros();
        if xx > 10 {
            return Err(AVERROR_INVALIDDATA);
        }
        table1[i].val2 = (10 - xx) as u8;
        table1[i].next = ((vv << table1[i].val2) as i32) - 1024;
    }
    Ok(table1)
}

fn get_opcodes(gb: &mut Gbc, table: &[u32; 256], nb: usize, op_size: usize) -> Result<Vec<u8>, i32> {
    let optable = fill_optable(table, nb)?;
    let size_in_bits = gb.get_le32() as i64;
    let endoffset = (((size_in_bits + 7) >> 3) - 4) as i64;
    if endoffset <= 0 || gb.left() < endoffset {
        return Err(AVERROR_INVALIDDATA);
    }
    let endoffset = endoffset as usize;
    let src_start = gb.tell();
    let read_le32 = |o: usize| -> u32 {
        let mut t = [0u8; 4];
        for i in 0..4 {
            t[i] = gb.buf.get(src_start + o + i).copied().unwrap_or(0);
        }
        u32::from_le_bytes(t)
    };
    let mut offset = endoffset;
    let mut next = read_le32(offset);
    let rshift = ((((size_in_bits & 0xFF) as i64 - 1) & 7) + 15) as i32;
    let mut lshift = 32 - rshift;
    let mut idx = ((next >> (rshift as u32)) & 0x3FF) as usize;
    let mut dst = vec![0u8; op_size];
    for i in 0..op_size {
        dst[i] = optable[idx].val1;
        let val = optable[idx].val2 as i32;
        let sum = val + lshift;
        let x = ((next.wrapping_shl(lshift as u32) >> 1) >> ((31 - val) as u32)) as i32;
        let newoffset = offset as i32 - (sum >> 3);
        lshift = sum & 7;
        idx = (x + optable[idx].next) as usize;
        offset = newoffset as usize;
        if offset > endoffset {
            return Err(AVERROR_INVALIDDATA);
        }
        next = read_le32(offset);
    }
    gb.skip((((size_in_bits + 7) >> 3) - 4) as i64);
    Ok(dst)
}

fn dxv_decompress_opcodes(gb: &mut Gbc, op_size: usize) -> Result<(Vec<u8>, i64), i32> {
    let pos = gb.tell();
    let flag = gb.peek_u8();
    let out: Vec<u8> = if flag & 3 == 0 {
        gb.skip(1);
        let v = gb.get_buf(op_size).to_vec();
        if v.len() != op_size {
            return Err(AVERROR_INVALIDDATA);
        }
        v
    } else if flag & 3 == 1 {
        gb.skip(1);
        let b = gb.get_u8();
        vec![b; op_size]
    } else {
        let (table, nb) = fill_ltable(gb)?;
        get_opcodes(gb, &table, nb, op_size)?
    };
    Ok((out, gb.tell() as i64 - pos as i64))
}

// ---------------------------------------------------------------------------
// CGO opcode interpreter (dxv_decompress_cgo)
// ---------------------------------------------------------------------------

fn rd16(b: &[u8], o: usize) -> u16 {
    le16(b, o)
}
fn hash16(v: u16) -> usize {
    (0x9E3779B1u32.wrapping_mul(v as u32) >> 24) as usize
}
fn hash24(v: u32) -> usize {
    (0x9E3779B1u32.wrapping_mul(v & 0xFFFFFF) >> 24) as usize
}

#[allow(clippy::too_many_arguments)]
fn dxv_decompress_cgo(
    gb: &mut Gbc,
    tex: &mut [u8],
    tex_size: usize,
    op_data: &[u8],
    oi: &mut usize,
    op_size: usize,
    dst: &mut usize,
    state: &mut i32,
    tab0: &mut [Option<usize>; 256],
    tab1: &mut [Option<usize>; 256],
    offset: usize,
) -> Result<(), i32> {
    if *state <= 0 {
        if *oi >= op_size {
            return Err(AVERROR_INVALIDDATA);
        }
        let opcode = op_data[*oi];
        *oi += 1;
        let d = *dst;
        if opcode == 0 {
            let mut v = gb.get_u8() as i32;
            if v == 255 {
                loop {
                    if gb.left() <= 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let oc = gb.get_le16() as i32;
                    v += oc;
                    if oc != 0xFFFF {
                        break;
                    }
                }
            }
            let s1 = d - (8 + offset);
            let s2 = d - (4 + offset);
            put_le32(tex, d, le32(tex, s1));
            put_le32(tex, d + 4, le32(tex, s2));
            *state = v + 4;
            if d + 8 > tex_size {
                return Err(AVERROR_INVALIDDATA);
            }
            *dst = d + 8;
            return Ok(());
        }
        match opcode {
            1 => {
                let s1 = d - (8 + offset);
                let s2 = d - (4 + offset);
                put_le32(tex, d, le32(tex, s1));
                put_le32(tex, d + 4, le32(tex, s2));
            }
            2 => {
                let vv = (8 + offset) * (gb.get_le16() as usize + 1);
                if vv > d {
                    return Err(AVERROR_INVALIDDATA);
                }
                let t = d - vv;
                put_le32(tex, d, le32(tex, t));
                put_le32(tex, d + 4, le32(tex, t + 4));
                tab0[hash16(rd16(tex, t))] = Some(d);
                tab1[hash24(le32(tex, d + 2))] = Some(d + 2);
            }
            3 => {
                put_le32(tex, d, gb.get_le32());
                put_le32(tex, d + 4, gb.get_le32());
                tab0[hash16(rd16(tex, d))] = Some(d);
                tab1[hash24(le32(tex, d + 2))] = Some(d + 2);
            }
            4 => {
                let t = tab1[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                put_le16(tex, d, gb.get_le16());
                put_le16(tex, d + 2, rd16(tex, t));
                tex[d + 4] = tex[t + 2];
                put_le16(tex, d + 5, gb.get_le16());
                tex[d + 7] = gb.get_u8();
                tab0[hash16(rd16(tex, d))] = Some(d);
            }
            5 => {
                let t = tab1[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                put_le16(tex, d, gb.get_le16());
                put_le16(tex, d + 2, gb.get_le16());
                tex[d + 4] = gb.get_u8();
                put_le16(tex, d + 5, rd16(tex, t));
                tex[d + 7] = tex[t + 2];
                tab0[hash16(rd16(tex, d))] = Some(d);
                tab1[hash24(le32(tex, d + 2))] = Some(d + 2);
            }
            6 => {
                let t0 = tab1[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                let t1 = tab1[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                put_le16(tex, d, gb.get_le16());
                put_le16(tex, d + 2, rd16(tex, t0));
                tex[d + 4] = tex[t0 + 2];
                put_le16(tex, d + 5, rd16(tex, t1));
                tex[d + 7] = tex[t1 + 2];
                tab0[hash16(rd16(tex, d))] = Some(d);
            }
            7 => {
                let v = (8 + offset) * (gb.get_le16() as usize + 1);
                if v > d {
                    return Err(AVERROR_INVALIDDATA);
                }
                let t = d - v;
                put_le16(tex, d, gb.get_le16());
                put_le16(tex, d + 2, rd16(tex, t + 2));
                put_le32(tex, d + 4, le32(tex, t + 4));
                tab0[hash16(rd16(tex, d))] = Some(d);
                tab1[hash24(le32(tex, d + 2))] = Some(d + 2);
            }
            8 => {
                let t = tab0[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                put_le16(tex, d, rd16(tex, t));
                put_le16(tex, d + 2, gb.get_le16());
                put_le32(tex, d + 4, gb.get_le32());
                tab1[hash24(le32(tex, d + 2))] = Some(d + 2);
            }
            9 => {
                let t1 = tab0[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                let t3 = tab1[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                put_le16(tex, d, rd16(tex, t1));
                put_le16(tex, d + 2, rd16(tex, t3));
                tex[d + 4] = tex[t3 + 2];
                put_le16(tex, d + 5, gb.get_le16());
                tex[d + 7] = gb.get_u8();
                tab1[hash24(le32(tex, d + 2))] = Some(d + 2);
            }
            10 => {
                let t1 = tab0[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                let t3 = tab1[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                put_le16(tex, d, rd16(tex, t1));
                put_le16(tex, d + 2, gb.get_le16());
                tex[d + 4] = gb.get_u8();
                put_le16(tex, d + 5, rd16(tex, t3));
                tex[d + 7] = tex[t3 + 2];
                tab1[hash24(le32(tex, d + 2))] = Some(d + 2);
            }
            11 => {
                let t0 = tab0[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                let t3 = tab1[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                let t1 = tab1[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                put_le16(tex, d, rd16(tex, t0));
                put_le16(tex, d + 2, rd16(tex, t3));
                tex[d + 4] = tex[t3 + 2];
                put_le16(tex, d + 5, rd16(tex, t1));
                tex[d + 7] = tex[t1 + 2];
            }
            12 => {
                let t1 = tab0[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                let v = (8 + offset) * (gb.get_le16() as usize + 1);
                if v > d {
                    return Err(AVERROR_INVALIDDATA);
                }
                let t = d - v;
                put_le16(tex, d, rd16(tex, t1));
                put_le16(tex, d + 2, rd16(tex, t + 2));
                put_le32(tex, d + 4, le32(tex, t + 4));
                tab1[hash24(le32(tex, d + 2))] = Some(d + 2);
            }
            13 => {
                put_le16(tex, d, rd16(tex, d - (8 + offset)));
                put_le16(tex, d + 2, gb.get_le16());
                put_le32(tex, d + 4, gb.get_le32());
                tab1[hash24(le32(tex, d + 2))] = Some(d + 2);
            }
            14 => {
                let t3 = tab1[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                put_le16(tex, d, rd16(tex, d - (8 + offset)));
                put_le16(tex, d + 2, rd16(tex, t3));
                tex[d + 4] = tex[t3 + 2];
                put_le16(tex, d + 5, gb.get_le16());
                tex[d + 7] = gb.get_u8();
                tab1[hash24(le32(tex, d + 2))] = Some(d + 2);
            }
            15 => {
                let t3 = tab1[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                put_le16(tex, d, rd16(tex, d - (8 + offset)));
                put_le16(tex, d + 2, gb.get_le16());
                tex[d + 4] = gb.get_u8();
                put_le16(tex, d + 5, rd16(tex, t3));
                tex[d + 7] = tex[t3 + 2];
                tab1[hash24(le32(tex, d + 2))] = Some(d + 2);
            }
            16 => {
                let t3 = tab1[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                let t1 = tab1[gb.get_u8() as usize].ok_or(AVERROR_INVALIDDATA)?;
                put_le16(tex, d, rd16(tex, d - (8 + offset)));
                put_le16(tex, d + 2, rd16(tex, t3));
                tex[d + 4] = tex[t3 + 2];
                put_le16(tex, d + 5, rd16(tex, t1));
                tex[d + 7] = tex[t1 + 2];
            }
            17 => {
                let v = (8 + offset) * (gb.get_le16() as usize + 1);
                if v > d {
                    return Err(AVERROR_INVALIDDATA);
                }
                put_le16(tex, d, rd16(tex, d - (8 + offset)));
                put_le16(tex, d + 2, rd16(tex, d - v + 2));
                put_le32(tex, d + 4, le32(tex, d - v + 4));
                tab1[hash24(le32(tex, d + 2))] = Some(d + 2);
            }
            _ => {}
        }
    } else {
        let d = *dst;
        let s1 = d - (8 + offset);
        let s2 = d - (4 + offset);
        put_le32(tex, d, le32(tex, s1));
        put_le32(tex, d + 4, le32(tex, s2));
        *state -= 1;
    }
    let d = *dst;
    if d + 8 > tex_size {
        return Err(AVERROR_INVALIDDATA);
    }
    *dst = d + 8;
    Ok(())
}

fn dxv_decompress_cocg(
    gb: &mut Gbc,
    tex_size: usize,
    max_op0: usize,
    max_op1: usize,
) -> Result<Vec<u8>, i32> {
    let mut tex = vec![0u8; tex_size];
    let op_offset = gb.get_le32() as i64;
    let op_size0 = gb.get_le32() as usize;
    let op_size1 = gb.get_le32() as usize;
    let data_start = gb.tell() as i64;
    if op_offset < 12 || op_offset - 12 > gb.left() {
        return Err(AVERROR_INVALIDDATA);
    }
    gb.skip(op_offset - 12);
    if op_size0 > max_op0 || op_size1 > max_op1 {
        return Err(AVERROR_INVALIDDATA);
    }
    let (op0, skip0) = dxv_decompress_opcodes(gb, op_size0)?;
    let (op1, skip1) = dxv_decompress_opcodes(gb, op_size1)?;
    gb.seek(data_start as usize);
    put_le32(&mut tex, 0, gb.get_le32());
    put_le32(&mut tex, 4, gb.get_le32());
    put_le32(&mut tex, 8, gb.get_le32());
    put_le32(&mut tex, 12, gb.get_le32());
    let mut tab0: [Option<usize>; 256] = [None; 256];
    let mut tab1: [Option<usize>; 256] = [None; 256];
    let mut tab2: [Option<usize>; 256] = [None; 256];
    let mut tab3: [Option<usize>; 256] = [None; 256];
    tab0[hash16(rd16(&tex, 0))] = Some(0);
    tab1[hash24(le32(&tex, 2))] = Some(2);
    tab2[hash16(rd16(&tex, 8))] = Some(8);
    tab3[hash24(le32(&tex, 10))] = Some(10);
    let mut dst = 16usize;
    let (mut oi0, mut oi1) = (0usize, 0usize);
    let (mut st0, mut st1) = (0i32, 0i32);
    while dst + 10 < tex_size {
        dxv_decompress_cgo(gb, &mut tex, tex_size, &op0, &mut oi0, op_size0, &mut dst, &mut st0, &mut tab0, &mut tab1, 8)?;
        dxv_decompress_cgo(gb, &mut tex, tex_size, &op1, &mut oi1, op_size1, &mut dst, &mut st1, &mut tab2, &mut tab3, 8)?;
    }
    gb.seek((data_start - 12 + op_offset + skip0 + skip1) as usize);
    Ok(tex)
}

fn dxv_decompress_yo(gb: &mut Gbc, tex_size: usize, max_op: usize) -> Result<Vec<u8>, i32> {
    let mut tex = vec![0u8; tex_size];
    let op_offset = gb.get_le32() as i64;
    let op_size = gb.get_le32() as usize;
    let data_start = gb.tell() as i64;
    let mut table0: [Option<usize>; 256] = [None; 256];
    let mut table1: [Option<usize>; 256] = [None; 256];
    if op_offset < 8 || op_offset - 8 > gb.left() {
        return Err(AVERROR_INVALIDDATA);
    }
    gb.skip(op_offset - 8);
    if op_size > max_op {
        return Err(AVERROR_INVALIDDATA);
    }
    let (op, skip) = dxv_decompress_opcodes(gb, op_size)?;
    gb.seek(data_start as usize);
    let v = gb.get_le32();
    put_le32(&mut tex, 0, v);
    table0[hash16((v & 0xFFFF) as u16)] = Some(0);
    let vv = gb.get_le32();
    put_le32(&mut tex, 4, vv);
    table1[hash24(le32(&tex, 2))] = Some(2);
    let mut dst = 8usize;
    let (mut oi, mut state) = (0usize, 0i32);
    while dst < tex_size {
        dxv_decompress_cgo(gb, &mut tex, tex_size, &op, &mut oi, op_size, &mut dst, &mut state, &mut table0, &mut table1, 0)?;
    }
    gb.seek((data_start + op_offset + skip - 8) as usize);
    Ok(tex)
}

// ---------------------------------------------------------------------------
// texturedsp blocks (subset: dxt1, dxt4, rgtc1u gray)
// ---------------------------------------------------------------------------

fn expand565(c: u16) -> (u32, u32, u32) {
    let tmp = ((c >> 11) as u32) * 255 + 16;
    let r = (tmp / 32 + tmp) / 32;
    let tmp = (((c & 0x07E0) >> 5) as u32) * 255 + 32;
    let g = (tmp / 64 + tmp) / 64;
    let tmp = ((c & 0x001F) as u32) * 255 + 16;
    let b = (tmp / 32 + tmp) / 32;
    (r, g, b)
}

fn extract_color(colors: &mut [u32; 4], c0: u16, c1: u16, dxtn: bool, alpha: u32) {
    let (r0, g0, b0) = expand565(c0);
    let (r1, g1, b1) = expand565(c1);
    let a: u32 = if dxtn { 0 } else { 255 };
    let rgba = |r: u32, g: u32, b: u32, a: u32| -> u32 {
        (r & 0xFF) | ((g & 0xFF) << 8) | ((b & 0xFF) << 16) | ((a & 0xFF) << 24)
    };
    if dxtn || c0 > c1 {
        colors[0] = rgba(r0, g0, b0, a);
        colors[1] = rgba(r1, g1, b1, a);
        colors[2] = rgba((2 * r0 + r1) / 3, (2 * g0 + g1) / 3, (2 * b0 + b1) / 3, a);
        colors[3] = rgba((2 * r1 + r0) / 3, (2 * g1 + g0) / 3, (2 * b1 + b0) / 3, a);
    } else {
        colors[0] = rgba(r0, g0, b0, a);
        colors[1] = rgba(r1, g1, b1, a);
        colors[2] = rgba((r0 + r1) / 2, (g0 + g1) / 2, (b0 + b1) / 2, a);
        colors[3] = rgba(0, 0, 0, alpha);
    }
}

fn decompress_indices(block: &[u8], src_off: usize) -> [u8; 16] {
    let mut dst = [0u8; 16];
    for b in 0..2 {
        let o = src_off + b * 3;
        let tmp = (block[o] as u32) | ((block[o + 1] as u32) << 8) | ((block[o + 2] as u32) << 16);
        for i in 0..8 {
            dst[b * 8 + i] = ((tmp >> (i * 3)) & 7) as u8;
        }
    }
    dst
}

fn dxt1_block(dst: &mut [u8], stride: usize, block: &[u8]) {
    let mut colors = [0u32; 4];
    extract_color(&mut colors, le16(block, 0), le16(block, 2), false, 255);
    let mut code = le32(block, 4);
    for y in 0..4 {
        for x in 0..4 {
            let p = colors[(code & 3) as usize];
            code >>= 2;
            dst[y * stride + x * 4..y * stride + x * 4 + 4].copy_from_slice(&p.to_le_bytes());
        }
    }
}

fn premult2straight(p: &mut [u8]) {
    let (r, g, b, a) = (p[0] as u32, p[1] as u32, p[2] as u32, p[3] as u32);
    if a == 0 {
        return;
    }
    p[0] = (r * 255 / a).min(255) as u8;
    p[1] = (g * 255 / a).min(255) as u8;
    p[2] = (b * 255 / a).min(255) as u8;
}

fn dxt4_block(dst: &mut [u8], stride: usize, block: &[u8]) {
    let mut colors = [0u32; 4];
    extract_color(&mut colors, le16(block, 8), le16(block, 10), true, 0);
    let indices = decompress_indices(block, 2);
    let (a0, a1) = (block[0] as u32, block[1] as u32);
    let mut code = le32(block, 12);
    for y in 0..4 {
        for x in 0..4 {
            let ac = indices[x + y * 4] as u32;
            let alpha = if ac == 0 {
                a0
            } else if ac == 1 {
                a1
            } else if a0 > a1 {
                ((8 - ac) * a0 + (ac - 1) * a1) / 7
            } else if ac == 6 {
                0
            } else if ac == 7 {
                255
            } else {
                ((6 - ac) * a0 + (ac - 1) * a1) / 5
            };
            let pixel = (colors[(code & 3) as usize] & 0x00FFFFFF) | (alpha << 24);
            code >>= 2;
            let o = y * stride + x * 4;
            dst[o..o + 4].copy_from_slice(&pixel.to_le_bytes());
            premult2straight(&mut dst[o..o + 4]);
        }
    }
}

fn rgtc1_gray_block(dst: &mut [u8], stride: usize, block: &[u8]) {
    let (r0, r1) = (block[0] as i32, block[1] as i32);
    let mut tab = [0i32; 8];
    tab[0] = r0;
    tab[1] = r1;
    if r0 > r1 {
        tab[2] = (6 * r0 + r1) / 7;
        tab[3] = (5 * r0 + 2 * r1) / 7;
        tab[4] = (4 * r0 + 3 * r1) / 7;
        tab[5] = (3 * r0 + 4 * r1) / 7;
        tab[6] = (2 * r0 + 5 * r1) / 7;
        tab[7] = (r0 + 6 * r1) / 7;
    } else {
        tab[2] = (4 * r0 + r1) / 5;
        tab[3] = (3 * r0 + 2 * r1) / 5;
        tab[4] = (2 * r0 + 3 * r1) / 5;
        tab[5] = (r0 + 4 * r1) / 5;
        tab[6] = 0;
        tab[7] = 255;
    }
    let indices = decompress_indices(block, 2);
    for y in 0..4 {
        for x in 0..4 {
            dst[y * stride + x] = tab[indices[x + y * 4] as usize] as u8;
        }
    }
}

fn expand_texture(
    tex: &[u8],
    tex_ratio: usize,
    raw_ratio: usize,
    width: usize,
    height: usize,
    plane: &mut [u8],
    stride: usize,
    kind: u8, // 0=dxt1 1=dxt4 2=gray
) {
    let w_block = width / 4;
    let h_block = height / BLOCK_H;
    for by in 0..h_block {
        for bx in 0..w_block {
            let boff = (by * w_block + bx) * tex_ratio;
            let poff = by * stride * BLOCK_H + bx * raw_ratio;
            match kind {
                0 => dxt1_block(&mut plane[poff..], stride, &tex[boff..]),
                1 => dxt4_block(&mut plane[poff..], stride, &tex[boff..]),
                _ => rgtc1_gray_block(&mut plane[poff..], stride, &tex[boff..]),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct DxvDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Default for DxvDecoder {
    fn default() -> Self {
        Self { queue: VecDeque::new(), flushed: false, opened: false, width: 0, height: 0 }
    }
}

impl DxvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut gb = Gbc::new(data);
        let coded_w = ((self.width as usize + 15) / 16 * 16).max(16);
        let coded_h = ((self.height as usize + BLOCK_H - 1) / BLOCK_H * BLOCK_H).max(BLOCK_H);
        if coded_h / 2 / BLOCK_H < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let tag0 = gb.get_le32();
        let (mut tag, mut size, mut old_type, decompress_kind): (u32, usize, u32, u8) =
            match tag0 {
                FMT_DXT1 => (FMT_DXT1, 0, 0, 0),
                FMT_DXT5 => (FMT_DXT5, 0, 0, 1),
                FMT_YCG6 => (FMT_YCG6, 0, 0, 2),
                FMT_YG10 => (FMT_YG10, 0, 0, 3),
                _ => {
                    let old = tag0 >> 24;
                    let kind = if old & 0x80 != 0 { 4 } else { 5 }; // raw / lzf
                    let t = if old & 0x40 != 0 {
                        FMT_DXT5
                    } else if old & 0x20 != 0 || ((old & 0x0F).wrapping_sub(1)) == 1 {
                        FMT_DXT1
                    } else {
                        return Err(AVERROR_INVALIDDATA);
                    };
                    (t, (tag0 & 0x00FFFFFF) as usize, old, kind)
                }
            };
        let (tex_ratio, raw_ratio, ctex_ratio, craw_ratio): (usize, usize, usize, usize) = match tag {
            FMT_DXT1 => (8, 16, 0, 0),
            FMT_DXT5 => (16, 16, 0, 0),
            FMT_YCG6 => (8, 4, 16, 4),
            FMT_YG10 => (16, 4, 16, 4),
            _ => unreachable!(),
        };
        let mut is_raw = decompress_kind == 4;
        if old_type == 0 {
            let _vmaj = gb.get_u8();
            let _vmin = gb.get_u8();
            if gb.get_u8() != 0 {
                is_raw = true;
            }
            gb.skip(1);
            size = gb.get_le32() as usize;
        }
        if size != gb.left() as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        let is_rgba = tag == FMT_DXT1 || tag == FMT_DXT5;
        let pix_fmt = if is_rgba {
            AV_PIX_FMT_RGBA
        } else if tag == FMT_YCG6 {
            AV_PIX_FMT_YUV420P
        } else {
            AV_PIX_FMT_YUVA420P
        };
        let tex_size = coded_w / (raw_ratio / if is_rgba { 4 } else { 1 }) * (coded_h / BLOCK_H) * tex_ratio;
        let mut ctex_size = 0usize;
        let (op0_max, op1_max, op2_max, op3_max) = if !is_rgba {
            ctex_size = coded_w / 2 / craw_ratio * (coded_h / 2 / BLOCK_H) * ctex_ratio;
            (
                coded_w * coded_h / 16,
                coded_w * coded_h / 32,
                coded_w * coded_h / 32,
                coded_w * coded_h / 16,
            )
        } else {
            (0, 0, 0, 0)
        };
        let tex: Vec<u8> = if is_raw {
            if gb.left() < tex_size as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            gb.get_buf(tex_size).to_vec()
        } else if decompress_kind == 5 {
            let mut v = lzf_uncompress(&mut gb)?;
            v.resize(tex_size, 0);
            v
        } else {
            match decompress_kind {
                0 => dxv_decompress_dxt1(&mut gb, tex_size)?,
                1 => dxv_decompress_dxt5(&mut gb, tex_size)?,
                2 => {
                    let t = dxv_decompress_yo(&mut gb, tex_size, op0_max)?;
                    t
                }
                _ => dxv_decompress_cocg(&mut gb, tex_size, op0_max, op3_max)?,
            }
        };
        let ctex: Vec<u8> = if !is_rgba && decompress_kind != 4 && decompress_kind != 5 {
            match decompress_kind {
                2 => dxv_decompress_cocg(&mut gb, ctex_size, op1_max, op2_max)?,
                3 => dxv_decompress_cocg(&mut gb, ctex_size, op1_max, op2_max)?,
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };
        let _ = (op1_max, op2_max);
        // expand
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = pix_fmt;
        if is_rgba {
            let kind = if tag == FMT_DXT1 { 0 } else { 1 };
            let mut plane = vec![0u8; coded_w * coded_h * 4];
            expand_texture(&tex, tex_ratio, raw_ratio, coded_w, coded_h, &mut plane, coded_w * 4, kind);
            frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
            frame.linesize[0] = (coded_w * 4) as i32;
        } else {
            let cw = coded_w / 2;
            let ch = coded_h / 2;
            let mut y_plane = vec![0u8; coded_w * coded_h];
            let mut u_plane = vec![0u8; cw * ch];
            let mut v_plane = vec![0u8; cw * ch];
            // Y from tex first half (gray)
            if tag == FMT_YG10 {
                // alpha in second half of each 16-byte block -> plane 3 from tex tex_ratio/2 offset
                let mut a_plane = vec![0u8; cw * ch];
                expand_texture(&tex, tex_ratio, raw_ratio, coded_w, coded_h, &mut y_plane, coded_w, 2);
                // second half: expand with block offset tex_ratio/2 — emulate by slicing
                let tex_a: Vec<u8> = tex.chunks(tex_ratio).flat_map(|c| c[tex_ratio / 2..].iter().copied()).collect();
                let _ = tex_a;
                // proper: build shifted tex array
                let mut shifted = vec![0u8; tex.len()];
                for (i, ch2) in tex.iter().enumerate() {
                    // block i/tex_ratio, byte within block
                    let blk = i / tex_ratio;
                    let within = i % tex_ratio;
                    if within >= tex_ratio / 2 {
                        shifted[blk * (tex_ratio / 2) + (within - tex_ratio / 2)] = *ch2;
                    }
                }
                expand_texture(&shifted, tex_ratio / 2, raw_ratio, coded_w, coded_h, &mut a_plane, coded_w, 2);
                frame.buf[3] = Some(AVBuffer::from_bytes(&a_plane));
                frame.linesize[3] = coded_w as i32;
            } else {
                expand_texture(&tex, tex_ratio, raw_ratio, coded_w, coded_h, &mut y_plane, coded_w, 2);
            }
            // chroma: first half -> plane2 (Cg?), second half -> plane1
            let mut c_first = vec![0u8; ctex.len()];
            let mut c_second = vec![0u8; ctex.len()];
            for (i, &b) in ctex.iter().enumerate() {
                let blk = i / ctex_ratio;
                let within = i % ctex_ratio;
                if within < ctex_ratio / 2 {
                    c_first[blk * (ctex_ratio / 2) + within] = b;
                } else {
                    c_second[blk * (ctex_ratio / 2) + (within - ctex_ratio / 2)] = b;
                }
            }
            expand_texture(&c_first, ctex_ratio / 2, craw_ratio, cw, ch, &mut v_plane, cw, 2);
            expand_texture(&c_second, ctex_ratio / 2, craw_ratio, cw, ch, &mut u_plane, cw, 2);
            frame.buf[0] = Some(AVBuffer::from_bytes(&y_plane));
            frame.linesize[0] = coded_w as i32;
            frame.buf[1] = Some(AVBuffer::from_bytes(&u_plane));
            frame.linesize[1] = cw as i32;
            frame.buf[2] = Some(AVBuffer::from_bytes(&v_plane));
            frame.linesize[2] = cw as i32;
        }
        Ok(frame)
    }
}

impl Decoder for DxvDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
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
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DXV
    }
    fn name(&self) -> &'static str {
        "dxv"
    }
}

