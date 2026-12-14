//! 4X Movie decoder - port of libavcodec/4xm.c (release/9.1).

use crate::fourxm_tables::MV_XY;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_4XM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

fn le16(b: &[u8], o: usize) -> u16 { u16::from_le_bytes([b[o], b[o + 1]]) }
fn le32(b: &[u8], o: usize) -> u32 { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) }

const BLOCK_TYPE_TAB: [[[[u16; 2]; 7]; 4]; 2] = [
    [
        [[0, 1], [2, 2], [6, 3], [14, 4], [30, 5], [31, 5], [0, 0]],
        [[0, 1], [0, 0], [2, 2], [6, 3], [14, 4], [15, 4], [0, 0]],
        [[0, 1], [2, 2], [0, 0], [6, 3], [14, 4], [15, 4], [0, 0]],
        [[0, 1], [0, 0], [0, 0], [2, 2], [6, 3], [14, 4], [15, 4]],
    ],
    [
        [[1, 2], [4, 3], [5, 3], [0, 2], [6, 3], [7, 3], [0, 0]],
        [[1, 2], [0, 0], [2, 2], [0, 2], [6, 3], [7, 3], [0, 0]],
        [[1, 2], [2, 2], [0, 0], [0, 2], [6, 3], [7, 3], [0, 0]],
        [[1, 2], [0, 0], [0, 0], [0, 2], [2, 2], [6, 3], [7, 3]],
    ],
];
const SIZE2INDEX: [[i32; 4]; 4] = [[-1, 3, 1, 1], [3, 0, 0, 0], [2, 0, 0, 0], [2, 0, 0, 0]];
const DEQUANT: [u16; 64] = [
    16, 15, 13, 19, 24, 31, 28, 17, 17, 23, 25, 31, 36, 63, 45, 21,
    18, 24, 27, 37, 52, 59, 49, 20, 16, 28, 34, 40, 60, 80, 51, 20,
    18, 31, 48, 66, 68, 86, 56, 21, 19, 38, 56, 59, 64, 64, 48, 20,
    27, 48, 55, 55, 56, 51, 35, 15, 20, 35, 34, 32, 31, 22, 15, 8,
];

fn block_type_vlcs() -> &'static [[VlcTable; 4]; 2] {
    static T: OnceLock<[[VlcTable; 4]; 2]> = OnceLock::new();
    T.get_or_init(|| {
        let mut out: [[VlcTable; 4]; 2] = [
            [VlcTable::empty(5).unwrap(), VlcTable::empty(5).unwrap(), VlcTable::empty(5).unwrap(), VlcTable::empty(5).unwrap()],
            [VlcTable::empty(5).unwrap(), VlcTable::empty(5).unwrap(), VlcTable::empty(5).unwrap(), VlcTable::empty(5).unwrap()],
        ];
        for i in 0..2 {
            for j in 0..4 {
                let mut bits = Vec::new();
                let mut codes = Vec::new();
                let mut syms = Vec::new();
                for k in 0..7 {
                    let (c, l) = (BLOCK_TYPE_TAB[i][j][k][0], BLOCK_TYPE_TAB[i][j][k][1]);
                    if l == 0 { continue; }
                    bits.push(l as u8);
                    codes.push(c as u32);
                    syms.push(k as i32);
                }
                out[i][j] = VlcTable::init_sparse(5, &bits, &codes, Some(&syms)).unwrap();
            }
        }
        out
    })
}

fn mv_table(linesize: i32, version: i32) -> [i32; 256] {
    let mut mv = [0i32; 256];
    for i in 0..256 {
        if version > 1 {
            mv[i] = MV_XY[i][0] as i32 + MV_XY[i][1] as i32 * linesize / 2;
        } else {
            mv[i] = (i as i32 & 15) - 8 + (((i as i32) >> 4) - 8) * linesize / 2;
        }
    }
    mv
}

fn idct_4xm(block: &mut [i16; 64]) {
    const C1: i32 = 70936;
    const C2: i32 = 92682;
    const C3: i32 = 121095;
    const C4: i32 = 171254;
    fn mul(v: i32, c: i32) -> i32 { ((v as u32).wrapping_mul(c as u32) as i32) >> 16 }
    let mut temp = [0i32; 64];
    for i in 0..8 {
        let tmp10 = block[i] as i32 + block[32 + i] as i32;
        let tmp11 = block[i] as i32 - block[32 + i] as i32;
        let tmp13 = block[16 + i] as i32 + block[48 + i] as i32;
        let tmp12 = mul(block[16 + i] as i32 - block[48 + i] as i32, C2) - tmp13;
        let tmp0 = tmp10 + tmp13;
        let tmp3 = tmp10 - tmp13;
        let tmp1 = tmp11 + tmp12;
        let tmp2 = tmp11 - tmp12;
        let z13 = block[40 + i] as i32 + block[24 + i] as i32;
        let z10 = block[40 + i] as i32 - block[24 + i] as i32;
        let z11 = block[8 + i] as i32 + block[56 + i] as i32;
        let z12 = block[8 + i] as i32 - block[56 + i] as i32;
        let tmp7 = z11 + z13;
        let tmp11b = mul(z11 - z13, C2);
        let z5 = mul(z10 + z12, C3);
        let tmp10b = mul(z12, C1) - z5;
        let tmp12b = mul(z10, -C4) + z5;
        let tmp6 = tmp12b - tmp7;
        let tmp5 = tmp11b - tmp6;
        let tmp4 = tmp10b + tmp5;
        temp[i] = tmp0 + tmp7;
        temp[56 + i] = tmp0 - tmp7;
        temp[8 + i] = tmp1 + tmp6;
        temp[48 + i] = tmp1 - tmp6;
        temp[16 + i] = tmp2 + tmp5;
        temp[40 + i] = tmp2 - tmp5;
        temp[32 + i] = tmp3 + tmp4;
        temp[24 + i] = tmp3 - tmp4;
    }
    for i in (0..64).step_by(8) {
        let tmp10 = temp[i] + temp[i + 4];
        let tmp11 = temp[i] - temp[i + 4];
        let tmp13 = temp[i + 2] + temp[i + 6];
        let tmp12 = mul(temp[i + 2] - temp[i + 6], C2) - tmp13;
        let tmp0 = tmp10 + tmp13;
        let tmp3 = tmp10 - tmp13;
        let tmp1 = tmp11 + tmp12;
        let tmp2 = tmp11 - tmp12;
        let z13 = temp[i + 5] + temp[i + 3];
        let z10 = temp[i + 5] - temp[i + 3];
        let z11 = temp[i + 1] + temp[i + 7];
        let z12 = temp[i + 1] - temp[i + 7];
        let tmp7 = z11 + z13;
        let tmp11b = mul(z11 - z13, C2);
        let z5 = mul(z10 + z12, C3);
        let tmp10b = mul(z12, C1) - z5;
        let tmp12b = mul(z10, -C4) + z5;
        let tmp6 = tmp12b - tmp7;
        let tmp5 = tmp11b - tmp6;
        let tmp4 = tmp10b + tmp5;
        block[i] = ((tmp0 + tmp7) >> 6) as i16;
        block[i + 7] = ((tmp0 - tmp7) >> 6) as i16;
        block[i + 1] = ((tmp1 + tmp6) >> 6) as i16;
        block[i + 6] = ((tmp1 - tmp6) >> 6) as i16;
        block[i + 2] = ((tmp2 + tmp5) >> 6) as i16;
        block[i + 5] = ((tmp2 - tmp5) >> 6) as i16;
        block[i + 4] = ((tmp3 + tmp4) >> 6) as i16;
        block[i + 3] = ((tmp3 - tmp4) >> 6) as i16;
    }
}

struct ByteRd<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> ByteRd<'a> {
    fn new(buf: &'a [u8]) -> Self { Self { buf, pos: 0 } }
    fn left(&self) -> i64 { self.buf.len() as i64 - self.pos as i64 }
    fn get_u8(&mut self) -> u8 {
        let v = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    fn get_le16(&mut self) -> u16 {
        let v = if self.pos + 2 <= self.buf.len() { le16(self.buf, self.pos) } else { 0 };
        self.pos += 2;
        v
    }
}

pub struct FourXDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    version: i32,
    frame_buffer: Vec<u16>,
    last_frame_buffer: Vec<u16>,
    pre_vlc: Option<VlcTable>,
    last_dc: i32,
    frame_num: i64,
    cfrm: Vec<(i32, Vec<u8>)>,
}

impl Default for FourXDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(), flushed: false, opened: false,
            width: 0, height: 0, version: 0,
            frame_buffer: Vec::new(), last_frame_buffer: Vec::new(),
            pre_vlc: None, last_dc: 0, frame_num: 0,
            cfrm: vec![(0, Vec::new()); 100],
        }
    }
}

fn mcdc(dst: &mut [u16], src: &[u16], log2w: i32, h: i32, stride: usize, scale: i32, dc_in: u32, src_off: usize) {
    let dc = dc_in.wrapping_mul(0x10001);
    let w = (1usize << log2w) as usize;
    for r in 0..h as usize {
        let so = if scale != 0 { src_off + r * stride } else { src_off };
        let dbase = r * stride;
        match w {
            1 => {
                dst[dbase] = (scale as u32 * src[so] as u32 + dc) as u16;
            }
            2 => {
                dst[dbase] = (scale as u32 * src[so] as u32 + dc) as u16;
                dst[dbase + 1] = (scale as u32 * src[so] as u32 >> 16) as u16;
                // LE_CENTRIC_MUL on pairs: (v*scale+dc) per 16-bit lane via RN32 trick:
                let v = ((src[so + 1] as u32) << 16 | src[so] as u32).wrapping_mul(scale as u32).wrapping_add(dc);
                dst[dbase] = (v & 0xFFFF) as u16;
                dst[dbase + 1] = ((v >> 16) & 0xFFFF) as u16;
            }
            4 => {
                for k in 0..2 {
                    let v = ((src[so + 2 * k + 1] as u32) << 16 | src[so + 2 * k] as u32).wrapping_mul(scale as u32).wrapping_add(dc);
                    dst[dbase + 2 * k] = (v & 0xFFFF) as u16;
                    dst[dbase + 2 * k + 1] = ((v >> 16) & 0xFFFF) as u16;
                }
            }
            _ => {
                for k in 0..4 {
                    let v = ((src[so + 2 * k + 1] as u32) << 16 | src[so + 2 * k] as u32).wrapping_mul(scale as u32).wrapping_add(dc);
                    dst[dbase + 2 * k] = (v & 0xFFFF) as u16;
                    dst[dbase + 2 * k + 1] = ((v >> 16) & 0xFFFF) as u16;
                }
            }
        }
    }
}

struct PState<'a> {
    gb: GetBitContext<'a>,
    g: ByteRd<'a>,
    g2: ByteRd<'a>,
    mv: [i32; 256],
    version: i32,
    height: usize,
    stride: usize,
}

impl FourXDecoder {
    #[must_use]
    pub fn new() -> Self { Self::default() }

    fn decode_p_block(
        &mut self,
        st: &mut PState,
        dst: &mut [u16],
        dst_off: usize,
        src: &[u16],
        src_off: usize,
        log2w: i32,
        log2h: i32,
    ) -> Result<(), i32> {
        let index = SIZE2INDEX[log2h as usize][log2w as usize];
        if index < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if st.gb.bits_left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let h = 1 << log2h;
        let table_idx = if self.version > 1 { 0 } else { 1 };
        let code = block_type_vlcs()[table_idx][index as usize].get_vlc2(&mut st.gb, 3);
        if !(0..=6).contains(&code) {
            return Err(AVERROR_INVALIDDATA);
        }
        let start = 0isize;
        let end = (st.stride * (st.height - h as usize + 1)) as isize - (1 << log2w);
        if code == 1 {
            let nh = log2h - 1;
            self.decode_p_block(st, dst, dst_off, src, src_off, log2w, nh)?;
            let off = (st.stride << nh) as usize;
            return self.decode_p_block(st, dst, dst_off + off, src, src_off + off, log2w, nh);
        } else if code == 2 {
            let nw = log2w - 1;
            self.decode_p_block(st, dst, dst_off, src, src_off, nw, log2h)?;
            let off = 1usize << nw;
            return self.decode_p_block(st, dst, dst_off + off, src, src_off + off, nw, log2h);
        } else if code == 6 {
            if st.g2.left() < 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            if log2w != 0 {
                dst[dst_off] = st.g2.get_le16();
                dst[dst_off + 1] = st.g2.get_le16();
            } else {
                dst[dst_off] = st.g2.get_le16();
                dst[dst_off + st.stride] = st.g2.get_le16();
            }
            return Ok(());
        }
        if (code & 3) == 0 && st.g.left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut soff = src_off as isize;
        let mut scale: i32 = 1;
        let mut dc: u32 = 0;
        match code {
            0 => {
                let b = st.g.get_u8() as usize;
                soff += st.mv[b] as isize;
            }
            3 => {
                if self.version >= 2 {
                    return Ok(());
                }
            }
            4 => {
                let b = st.g.get_u8() as usize;
                soff += st.mv[b] as isize;
                if st.g2.left() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                dc = st.g2.get_le16() as u32;
            }
            5 => {
                if st.g2.left() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if soff < start || soff > end {
                    return Err(AVERROR_INVALIDDATA);
                }
                scale = 0;
                dc = st.g2.get_le16() as u32;
            }
            _ => {}
        }
        if soff < start || soff > end {
            return Err(AVERROR_INVALIDDATA);
        }
        let stride = st.stride;
        let soff = soff as usize;
        let (src_snap, dst_tmp): (Vec<u16>, Vec<u16>) = (src.to_vec(), dst.to_vec());
        let _ = dst_tmp;
        // mcdc writes dst block region from src snapshot region
        let mut tmpdst: Vec<u16> = vec![0; stride * (h as usize)];
        mcdc(&mut tmpdst, &src_snap, log2w, h, stride, scale, dc, soff);
        // copy tmpdst rows into dst at dst_off (rows are stride-wide in tmp; only first 2^log2w cols meaningful per row)
        let wcols = 1usize << log2w;
        for r in 0..h as usize {
            dst[dst_off + r * stride..dst_off + r * stride + wcols]
                .copy_from_slice(&tmpdst[r * stride..r * stride + wcols]);
        }
        Ok(())
    }

    fn decode_p_frame(&mut self, buf: &[u8], length: usize) -> Result<(), i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        let (extra, bitstream_size, wordstream_size, bytestream_size) = if self.version > 1 {
            if length < 20 {
                return Err(AVERROR_INVALIDDATA);
            }
            (20usize, le32(buf, 8) as usize, le32(buf, 12) as usize, le32(buf, 16) as usize)
        } else {
            (0usize, le16(buf, 0) as usize, le16(buf, 2) as usize, 0usize)
        };
        let bytestream_size = if self.version > 1 {
            bytestream_size
        } else {
            length.saturating_sub(bitstream_size + wordstream_size)
        };
        if bitstream_size > length
            || bytestream_size > length - bitstream_size
            || wordstream_size > length - bytestream_size - bitstream_size
            || extra > length - bytestream_size - bitstream_size - wordstream_size
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut bitstream_buf = buf[extra..extra + bitstream_size].to_vec();
        for c in bitstream_buf.chunks_exact_mut(4) {
            c.reverse();
        }
        let words = ByteRd::new(&buf[extra + bitstream_size..extra + bitstream_size + wordstream_size]);
        let bytes = ByteRd::new(&buf[extra + bitstream_size + wordstream_size..extra + bitstream_size + wordstream_size + bytestream_size]);
        let _ = words;
        let mut st = PState {
            gb: GetBitContext::init_get_bits(&bitstream_buf),
            g: ByteRd::new(&buf[extra + bitstream_size + wordstream_size..extra + bitstream_size + wordstream_size + bytestream_size]),
            g2: ByteRd::new(&buf[extra + bitstream_size..extra + bitstream_size + wordstream_size]),
            mv: mv_table(width as i32 * 2, self.version),
            version: self.version,
            height,
            stride: width,
        };
        let src = self.last_frame_buffer.clone();
        let mut dst = std::mem::take(&mut self.frame_buffer);
        for y in (0..height).step_by(8) {
            for x in (0..width).step_by(8) {
                let dst_off = y * width + x;
                self.decode_p_block(&mut st, &mut dst, dst_off, &src, dst_off, 3, 3)?;
            }
        }
        self.frame_buffer = dst;
        Ok(())
    }

    fn read_huffman_tables(&mut self, buf: &[u8]) -> Result<usize, i32> {
        let mut frequency = [0i32; 512];
        let mut flag = [0u8; 512];
        let mut up = [-1i32; 512];
        let mut ptr = 0usize;
        if buf.len() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut start = buf[ptr] as usize;
        ptr += 1;
        let mut end = buf[ptr] as usize;
        ptr += 1;
        loop {
            if buf.len() - ptr < (end as i64 - start as i64 + 1).max(0) as usize + 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            for i in start..=end {
                frequency[i] = buf[ptr] as i32;
                ptr += 1;
            }
            if ptr >= buf.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            start = buf[ptr] as usize;
            ptr += 1;
            if start == 0 {
                break;
            }
            if ptr >= buf.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            end = buf[ptr] as usize;
            ptr += 1;
        }
        frequency[256] = 1;
        while ptr & 3 != 0 {
            ptr += 1;
        }
        if ptr > buf.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        for j in 257..512 {
            let mut min_freq = [256 * 256i32; 2];
            let mut smallest = [0usize; 2];
            for i in 0..j {
                if frequency[i] == 0 {
                    continue;
                }
                if frequency[i] < min_freq[1] {
                    if frequency[i] < min_freq[0] {
                        min_freq[1] = min_freq[0];
                        smallest[1] = smallest[0];
                        min_freq[0] = frequency[i];
                        smallest[0] = i;
                    } else {
                        min_freq[1] = frequency[i];
                        smallest[1] = i;
                    }
                }
            }
            if min_freq[1] == 256 * 256 {
                break;
            }
            frequency[j] = min_freq[0] + min_freq[1];
            flag[smallest[0]] = 0;
            flag[smallest[1]] = 1;
            up[smallest[0]] = j as i32;
            up[smallest[1]] = j as i32;
            frequency[smallest[0]] = 0;
            frequency[smallest[1]] = 0;
        }
        let mut len_tab = [0u8; 257];
        let mut bits_tab = [0u32; 257];
        for j in 0..257 {
            let mut node = j as i32;
            let mut len = 0i32;
            let mut bits: u32 = 0;
            while up[node as usize] != -1 {
                bits += (flag[node as usize] as u32) << len;
                len += 1;
                node = up[node as usize];
            }
            bits_tab[j] = bits;
            len_tab[j] = len as u8;
        }
        let syms: Vec<i32> = (0..257).collect();
        self.pre_vlc = Some(VlcTable::init_sparse(9, &len_tab, &bits_tab, Some(&syms)).map_err(|_| AVERROR_INVALIDDATA)?);
        Ok(ptr)
    }

    fn decode_i_block(&mut self, pre_gb: &mut GetBitContext, gb: &mut GetBitContext, block: &mut [i16; 64]) -> Result<(), i32> {
        block.fill(0);
        if pre_gb.bits_left() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let vlc = self.pre_vlc.as_ref().ok_or(AVERROR_INVALIDDATA)?;
        let mut val = vlc.get_vlc2(pre_gb, 3);
        if val < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if val >> 4 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if val != 0 {
            val = gb.get_xbits(val);
        }
        let dc = val * DEQUANT[0] as i32 + self.last_dc;
        self.last_dc = dc;
        block[0] = dc as i16;
        let mut i = 1usize;
        loop {
            let code = vlc.get_vlc2(pre_gb, 3);
            if code < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if code == 0 {
                break;
            }
            if code == 0xF0 {
                i += 16;
                if i >= 64 {
                    return Ok(());
                }
            } else {
                if code & 0xF == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let level = gb.get_xbits(code & 0xF);
                i += (code >> 4) as usize;
                if i >= 64 {
                    return Ok(());
                }
                let j = crate::jpeg_tables::ZIGZAG[i] as usize;
                block[j] = (level * DEQUANT[j] as i32) as i16;
                i += 1;
                if i >= 64 {
                    break;
                }
            }
        }
        Ok(())
    }

    fn idct_put(&mut self, x: usize, y: usize, blocks: &mut [[i16; 64]; 6]) {
        let stride = self.width as usize;
        for i in 0..4 {
            blocks[i][0] = blocks[i][0].wrapping_add(0x80 * 8 * 8);
            idct_4xm(&mut blocks[i]);
        }
        for i in 4..6 {
            idct_4xm(&mut blocks[i]);
        }
        for yy in 0..8 {
            let mut dst_base = (y + yy) * stride + x;
            for xx in (0..8).step_by(2) {
                let temp = &blocks[(xx >> 2) + 2 * (yy >> 2)];
                let off = 2 * (xx & 3) + 2 * 8 * (yy & 3);
                let cb = blocks[4][xx + 8 * yy] as i32;
                let cr = blocks[5][xx + 8 * yy] as i32;
                let cg = (cb + cr) >> 1;
                let cb2 = cb + cb;
                let mk = |yv: i32| -> u16 {
                    (((yv + cb2) >> 3) + (((yv - cg) & 0xFC) << 3) + (((yv + cr) & 0xF8) << 8)) as u16
                };
                self.frame_buffer[dst_base] = mk(temp[off] as i32);
                self.frame_buffer[dst_base + 1] = mk(temp[off + 1] as i32);
                self.frame_buffer[dst_base + stride] = mk(temp[off + 8] as i32);
                self.frame_buffer[dst_base + stride + 1] = mk(temp[off + 9] as i32);
                dst_base += 2;
            }
        }
    }
}

impl FourXDecoder {
    fn decode_i_mb(
        &mut self,
        pre_gb: &mut GetBitContext,
        gb: &mut GetBitContext,
        blocks: &mut [[i16; 64]; 6],
    ) -> Result<(), i32> {
        for b in blocks.iter_mut() {
            b.fill(0);
        }
        for i in 0..6 {
            let blk = &mut blocks[i];
            self.decode_i_block(pre_gb, gb, blk)?;
        }
        Ok(())
    }

    fn decode_i_frame(&mut self, buf: &[u8], length: usize) -> Result<(), i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        if buf.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let bitstream_size = le32(buf, 0) as usize;
        if bitstream_size > (1 << 26) {
            return Err(AVERROR_INVALIDDATA);
        }
        if length < bitstream_size + 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let prestream_size = 4 * le32(buf, bitstream_size + 4) as usize;
        let prestream = &buf[bitstream_size + 12..];
        if prestream_size + bitstream_size + 12 != length || prestream_size > (1 << 26) {
            return Err(AVERROR_INVALIDDATA);
        }
        let used = self.read_huffman_tables(prestream)?;
        let prestream_rest = &prestream[used..];
        let mut gb = GetBitContext::init_get_bits(&buf[4..4 + bitstream_size]);
        let mut pre_buf = prestream_rest.to_vec();
        for c in pre_buf.chunks_exact_mut(4) {
            c.reverse();
        }
        let mut pre_gb = GetBitContext::init_get_bits(&pre_buf);
        self.last_dc = 0;
        let mut blocks = [[0i16; 64]; 6];
        for y in (0..height).step_by(16) {
            for x in (0..width).step_by(16) {
                self.decode_i_mb(&mut pre_gb, &mut gb, &mut blocks)?;
                self.idct_put(x, y, &mut blocks);
            }
        }
        Ok(())
    }

    fn mix(c0: u16, c1: u16) -> u16 {
        let blue = 2 * (c0 as u32 & 0x001F) + (c1 as u32 & 0x001F);
        let green = (2 * (c0 as u32 & 0x03E0) + (c1 as u32 & 0x03E0)) >> 5;
        let red = 2 * (c0 as u32 >> 10) + (c1 as u32 >> 10);
        (red / 3 * 1024 + green / 3 * 32 + blue / 3) as u16
    }

    fn decode_i2_frame(&mut self, buf: &[u8], length: usize) -> Result<(), i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        let mbs = ((width + 15) / 16) * ((height + 15) / 16);
        if length < mbs * 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut g3 = ByteRd::new(buf);
        for y in (0..height).step_by(16) {
            for x in (0..width).step_by(16) {
                if g3.left() < 8 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let c0 = g3.get_le16();
                let c1 = g3.get_le16();
                let color = [c0, c1, Self::mix(c0, c1), Self::mix(c1, c0)];
                let bits = g3.get_le32_val();
                for y2 in 0..16 {
                    for x2 in 0..16 {
                        let index = 2 * (x2 >> 2) + 8 * (y2 >> 2);
                        let o = (y + y2) * width + x + x2;
                        if o < self.frame_buffer.len() {
                            self.frame_buffer[o] = color[((bits >> index) & 3) as usize];
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < 20 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data.len() < le32(data, 4) as usize + 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let frame_4cc = le32(data, 0);
        let (buf, frame_size, fcc) = if frame_4cc == mktag(b'c', b'f', b'r', b'm') as u32 {
            if self.version <= 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            let id = le32(data, 12) as i32;
            let whole_size = le32(data, 16) as i64;
            let data_size = (data.len() - 20) as i64;
            if data_size < 0 || whole_size < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut idx = None;
            let mut free_index = None;
            for i in 0..100 {
                if self.cfrm[i].0 == id {
                    idx = Some(i);
                    break;
                }
                if self.cfrm[i].1.is_empty() {
                    free_index = Some(i);
                }
            }
            let i = match idx {
                Some(v) => v,
                None => match free_index {
                    Some(v) => {
                        self.cfrm[v].0 = id;
                        v
                    }
                    None => return Err(AVERROR_INVALIDDATA),
                },
            };
            self.cfrm[i].1.extend_from_slice(&data[20..]);
            if (self.cfrm[i].1.len() as i64) >= whole_size {
                let owned = std::mem::take(&mut self.cfrm[i].1);
                self.cfrm[i].0 = 0;
                // decode as pfrm from owned
                let owned2 = owned.clone();
                // leak-free: decode then drop
                self.decode_p_frame(&owned2, owned2.len())?;
                return Ok(Some(self.make_frame(false)));
            }
            return Ok(None);
        } else {
            (&data[12..], data.len() - 12, frame_4cc)
        };
        let is_key_fcc = fcc == mktag(b'i', b'f', b'r', b'2') as u32
            || fcc == mktag(b'i', b'f', b'r', b'm') as u32
            || fcc == mktag(b'p', b'f', b'r', b'm') as u32
            || fcc == mktag(b'p', b'f', b'r', b'2') as u32;
        if !is_key_fcc {
            return Err(AVERROR_INVALIDDATA);
        }
        let pict_i = if fcc == mktag(b'i', b'f', b'r', b'2') as u32 {
            self.decode_i2_frame(&data[8..], frame_size + 4)?;
            true
        } else if fcc == mktag(b'i', b'f', b'r', b'm') as u32 {
            self.decode_i_frame(buf, frame_size)?;
            true
        } else {
            self.decode_p_frame(buf, frame_size)?;
            false
        };
        Ok(Some(self.make_frame(pict_i)))
    }

    fn make_frame(&mut self, is_key: bool) -> AVFrame {
        let w = self.width as usize;
        let h = self.height as usize;
        let mut bytes = vec![0u8; w * h * 2];
        for (i, &v) in self.frame_buffer.iter().enumerate() {
            bytes[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = if self.version > 2 { 37 } else { 43 };
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = (w * 2) as i32;
        if is_key {
            frame.flags |= 4;
        }
        std::mem::swap(&mut self.frame_buffer, &mut self.last_frame_buffer);
        self.frame_num += 1;
        frame
    }
}

impl ByteRd<'_> {
    fn get_le32_val(&mut self) -> u32 {
        let v = if self.pos + 4 <= self.buf.len() {
            le32(self.buf, self.pos)
        } else {
            0
        };
        self.pos += 4;
        v
    }
}

impl Decoder for FourXDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.extradata.len() != 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.width % 16 != 0 || par.height % 16 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.version = (le32(&par.extradata, 0) >> 16) as i32;
        let n = (par.width as usize) * (par.height as usize);
        self.frame_buffer = vec![0u16; n];
        self.last_frame_buffer = vec![0u16; n];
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
        AV_CODEC_ID_4XM
    }
    fn name(&self) -> &'static str {
        "4xm"
    }
}
