//! VC3/DNxHD decoder — port of `libavcodec/dnxhddec.c` (release/9.1).
//! Sequential row decode (upstream threads rows; identical output).
//! IDCT: exact simple IDCT (8/10/12-bit paths via depth-parameterized
//! port in idct.rs style) — DNxHD uses FF_IDCT_PERM_NONE in the C path
//! (idct_put with permutated scantable = zigzag_direct here).

use crate::dnxhd_tables::{get_cid_table, CidEntry};
use crate::jpeg_tables::ZIGZAG;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DNXHD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

fn rb16(b: &[u8], o: usize) -> usize {
    ((b[o] as usize) << 8) | b[o + 1] as usize
}
fn rb32(b: &[u8], o: usize) -> usize {
    ((b[o] as usize) << 24) | ((b[o + 1] as usize) << 16) | ((b[o + 2] as usize) << 8) | b[o + 3] as usize
}

struct VlcSet {
    ac: VlcTable,
    dc: VlcTable,
    run: VlcTable,
}

fn build_vlcs(entry: &'static CidEntry, bitdepth: i32) -> Option<VlcSet> {
    let ac_syms: Vec<i32> = (0..entry.ac_bits.len() as i32).collect();
    let ac = VlcTable::init_sparse(9, entry.ac_bits, &entry.ac_codes.iter().map(|&c| c as u32).collect::<Vec<_>>(), Some(&ac_syms)).ok()?;
    let dc_n = if bitdepth > 8 { 14 } else { 12 };
    let dc_syms: Vec<i32> = (0..dc_n as i32).collect();
    let dc_bits = &entry.dc_bits[..dc_n.min(entry.dc_bits.len())];
    let dc_codes: Vec<u32> = entry.dc_codes[..dc_n.min(entry.dc_codes.len())].iter().map(|&c| c as u32).collect();
    let dc = VlcTable::init_sparse(7, dc_bits, &dc_codes, Some(&dc_syms[..dc_bits.len()])).ok()?;
    let run_syms: Vec<i32> = entry.run.iter().map(|&v| v as i32).collect();
    let run = VlcTable::init_sparse(9, entry.run_bits, &entry.run_codes.iter().map(|&c| c as u32).collect::<Vec<_>>(), Some(&run_syms)).ok()?;
    Some(VlcSet { ac, dc, run })
}

// 10/12-bit simple IDCT (int16 in/out) — same constants as prores W10/W12
// but DNxHD uses extra_shift=0 (ROW_SHIFT 12 for 10bit non-extra path:
// template: BIT_DEPTH 10, no EXTRA_SHIFT => ROW_SHIFT 12, COL_SHIFT 19, DC_SHIFT 2)
// 12-bit: ROW 16 COL 17 DC -1 (as prores).
struct W {
    w1: i32, w2: i32, w3: i32, w4: i32, w5: i32, w6: i32, w7: i32,
    row_shift: i32, col_shift: u32, dc_shift: i32,
}
const W8: W = W { w1: 22725, w2: 21407, w3: 19266, w4: 16383, w5: 12873, w6: 8867, w7: 4520, row_shift: 11, col_shift: 20, dc_shift: 3 };
const W10: W = W { w1: 22725, w2: 21407, w3: 19265, w4: 16384, w5: 12873, w6: 8867, w7: 4520, row_shift: 12, col_shift: 19, dc_shift: 2 };
const W12: W = W { w1: 45451, w2: 42813, w3: 38531, w4: 32767, w5: 25746, w6: 17734, w7: 9041, row_shift: 16, col_shift: 17, dc_shift: -1 };

fn idct_row(row: &mut [i16; 8], w: &W) {
    if row[1] == 0 && row[2] == 0 && row[3] == 0 && row[4] == 0 && row[5] == 0 && row[6] == 0 && row[7] == 0 {
        let d = w.dc_shift;
        let temp: i32 = if d >= 0 {
            (row[0] as i32 * (1 << d)) & 0xFFFF
        } else {
            ((row[0] as i32 + (1 << (-d - 1))) >> (-d)) & 0xFFFF
        };
        row.fill((temp as u16) as i16);
        return;
    }
    let mut a0 = w.w4 * row[0] as i32 + (1 << (w.row_shift - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    a0 += w.w2 * row[2] as i32;
    a1 += w.w6 * row[2] as i32;
    a2 -= w.w6 * row[2] as i32;
    a3 -= w.w2 * row[2] as i32;
    let mut b0 = w.w1 * row[1] as i32 + w.w3 * row[3] as i32;
    let mut b1 = w.w3 * row[1] as i32 - w.w7 * row[3] as i32;
    let mut b2 = w.w5 * row[1] as i32 - w.w1 * row[3] as i32;
    let mut b3 = w.w7 * row[1] as i32 - w.w5 * row[3] as i32;
    if row[4] != 0 || row[5] != 0 || row[6] != 0 || row[7] != 0 {
        a0 += w.w4 * row[4] as i32 + w.w6 * row[6] as i32;
        a1 += -w.w4 * row[4] as i32 - w.w2 * row[6] as i32;
        a2 += -w.w4 * row[4] as i32 + w.w2 * row[6] as i32;
        a3 += w.w4 * row[4] as i32 - w.w6 * row[6] as i32;
        b0 += w.w5 * row[5] as i32 + w.w7 * row[7] as i32;
        b1 += -w.w1 * row[5] as i32 - w.w5 * row[7] as i32;
        b2 += w.w7 * row[5] as i32 + w.w3 * row[7] as i32;
        b3 += w.w3 * row[5] as i32 - w.w1 * row[7] as i32;
    }
    let sh = w.row_shift as u32;
    row[0] = ((a0 + b0) >> sh) as i16;
    row[7] = ((a0 - b0) >> sh) as i16;
    row[1] = ((a1 + b1) >> sh) as i16;
    row[6] = ((a1 - b1) >> sh) as i16;
    row[2] = ((a2 + b2) >> sh) as i16;
    row[5] = ((a2 - b2) >> sh) as i16;
    row[3] = ((a3 + b3) >> sh) as i16;
    row[4] = ((a3 - b3) >> sh) as i16;
}

fn idct_col(block: &mut [i16; 64], c: usize, w: &W) {
    let col = |r: usize| block[r * 8 + c] as i32;
    let mut a0 = w.w4 * (col(0) + ((1i32 << (w.col_shift - 1)) / w.w4));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    a0 += w.w2 * col(2);
    a1 += w.w6 * col(2);
    a2 -= w.w6 * col(2);
    a3 -= w.w2 * col(2);
    let mut b0 = w.w1 * col(1) + w.w3 * col(3);
    let mut b1 = w.w3 * col(1) - w.w7 * col(3);
    let mut b2 = w.w5 * col(1) - w.w1 * col(3);
    let mut b3 = w.w7 * col(1) - w.w5 * col(3);
    if col(4) != 0 {
        a0 += w.w4 * col(4);
        a1 -= w.w4 * col(4);
        a2 -= w.w4 * col(4);
        a3 += w.w4 * col(4);
    }
    if col(5) != 0 {
        b0 += w.w5 * col(5);
        b1 -= w.w1 * col(5);
        b2 += w.w7 * col(5);
        b3 += w.w3 * col(5);
    }
    if col(6) != 0 {
        a0 += w.w6 * col(6);
        a1 -= w.w2 * col(6);
        a2 += w.w2 * col(6);
        a3 -= w.w6 * col(6);
    }
    if col(7) != 0 {
        b0 += w.w7 * col(7);
        b1 -= w.w5 * col(7);
        b2 += w.w3 * col(7);
        b3 -= w.w1 * col(7);
    }
    let s = w.col_shift;
    block[c] = ((a0 + b0) >> s) as i16;
    block[8 + c] = ((a1 + b1) >> s) as i16;
    block[16 + c] = ((a2 + b2) >> s) as i16;
    block[24 + c] = ((a3 + b3) >> s) as i16;
    block[32 + c] = ((a3 - b3) >> s) as i16;
    block[40 + c] = ((a2 - b2) >> s) as i16;
    block[48 + c] = ((a1 - b1) >> s) as i16;
    block[56 + c] = ((a0 - b0) >> s) as i16;
}

fn idct_put(block: &[i16; 64], w: &W, maxpix: i32, dst: &mut [u8], doff: usize, stride: usize) {
    let mut b = *block;
    for r in 0..8 {
        let mut row = [0i16; 8];
        row.copy_from_slice(&b[r * 8..r * 8 + 8]);
        idct_row(&mut row, w);
        b[r * 8..r * 8 + 8].copy_from_slice(&row);
    }
    for c in 0..8 {
        idct_col(&mut b, c, w);
    }
    let wide = maxpix > 255;
    for y in 0..8 {
        for x in 0..8 {
            let v = (b[y * 8 + x] as i32).clamp(0, maxpix) as u16;
            let o = doff + y * stride + x * if wide { 2 } else { 1 };
            if wide {
                dst[o..o + 2].copy_from_slice(&v.to_le_bytes());
            } else {
                dst[o] = v as u8;
            }
        }
    }
}

pub struct DnxhdDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    vlc_cache: Option<(i32, i32, std::sync::Arc<VlcSet>)>,
    cur_field: bool,
}

impl Default for DnxhdDecoder {
    fn default() -> Self {
        Self { queue: VecDeque::new(), flushed: false, opened: false, width: 0, height: 0, vlc_cache: None, cur_field: false }
    }
}

struct RowCtx<'a> {
    gb: GetBitContext<'a>,
    last_dc: [i32; 3],
    luma_scale: [i32; 64],
    chroma_scale: [i32; 64],
    last_qscale: i32,
    blocks: Vec<[i16; 64]>,
}

impl DnxhdDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn vlcs(&mut self, cid: i32, bitdepth: i32, entry: &'static CidEntry) -> Result<std::sync::Arc<VlcSet>, i32> {
        if let Some((c, b, v)) = &self.vlc_cache {
            if *c == cid && *b == bitdepth {
                return Ok(v.clone());
            }
        }
        let v = build_vlcs(entry, bitdepth).ok_or(AVERROR_INVALIDDATA)?;
        let arc = std::sync::Arc::new(v);
        self.vlc_cache = Some((cid, bitdepth, arc.clone()));
        Ok(arc)
    }

    fn decode_block(
        &self,
        row: &mut RowCtx,
        n: usize,
        entry: &CidEntry,
        vlcs: &VlcSet,
        index_bits: i32,
        level_bias: i32,
        level_shift: u32,
        dc_shift: u32,
        is_444: bool,
    ) -> Result<(), i32> {
        let block = &mut row.blocks[n];
        block.fill(0);
        let component = if !is_444 {
            if n & 2 != 0 { 1 + (n & 1) } else { 0 }
        } else {
            (n >> 1) % 3
        };
        let (scale, weight): (&[i32; 64], &[u8]) = if component != 0 {
            (&row.chroma_scale, entry.chroma_weight)
        } else {
            (&row.luma_scale, entry.luma_weight)
        };
        let len = vlcs.dc.get_vlc2(&mut row.gb, 1);
        if len < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if len > 0 {
            let level_raw = row.gb.show_bits(len);
            row.gb.skip_bits(len);
            // C: sign = ~cache>>31 — arithmetic: -1 when the first stream bit
            // is 0, 0 when it is 1. level = (NEG_USR32(sign^cache,len)^sign)-sign.
            let signbit: i32 = if ((level_raw >> (len - 1)) & 1) == 1 { 0 } else { -1 };
            let mask: u32 = if len >= 32 { u32::MAX } else { (1u32 << len) - 1 };
            let lv = ((level_raw ^ (signbit as u32)) & mask) as i32;
            let level = (lv ^ signbit) - signbit;
            row.last_dc[component] += level * (1i32 << dc_shift);
        }
        block[0] = row.last_dc[component] as i16;
        let mut i = 0usize;
        let mut index1 = loop {
            let v = vlcs.ac.get_vlc2(&mut row.gb, 2);
            if v < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            break v;
        };
        while index1 != entry.eob_index {
            let level_base = entry.ac_info[2 * index1 as usize] as i32;
            let flags = entry.ac_info[2 * index1 as usize + 1] as i32;
            let sign: i32 = if row.gb.get_bits1() != 0 { -1 } else { 0 };
            let mut level = level_base;
            if flags & 1 != 0 {
                level += (row.gb.get_bits(index_bits) as i32) << 7;
            }
            if flags & 2 != 0 {
                let run = vlcs.run.get_vlc2(&mut row.gb, 2);
                if run < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                i += run as usize;
            }
            i += 1;
            if i > 63 {
                return Err(AVERROR_INVALIDDATA);
            }
            let j = ZIGZAG[i] as usize;
            level = level * scale[i];
            level += scale[i] >> 1;
            if level_bias < 32 || (weight[i] as i32) != level_bias {
                level += level_bias;
            }
            level >>= level_shift;
            block[j] = ((level ^ sign) - sign) as i16;
            index1 = {
                let v = vlcs.ac.get_vlc2(&mut row.gb, 2);
                if v < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                v
            };
        }
        Ok(())
    }

    fn decode_coding_unit(&mut self, data: &[u8], frame: &mut AVFrame, first_field: bool) -> Result<bool, i32> {
        if data.len() < 0x280 {
            return Err(AVERROR_INVALIDDATA);
        }
        let hdr_prefix: u64 = ((rb32(data, 0) as u64) << 16) | ((data[4] as u64) << 8);
        let hr_ok = {
            let doff = hdr_prefix >> 16;
            (hdr_prefix & 0xFFFF_0000_FFFFu64) == 0x0300 && (0x0280..=0x2170).contains(&doff) && (doff & 3) == 0
        };
        if hdr_prefix != 0x0000_0280_0100 && hdr_prefix != 0x0000_0280_0200 && !hr_ok {
            return Err(AVERROR_INVALIDDATA);
        }
        let interlaced = data[5] & 2 != 0;
        self.cur_field = if interlaced {
            if first_field { data[5] & 1 != 0 } else { !self.cur_field }
        } else {
            false
        };
        if interlaced {
            frame.flags |= 1;
            if first_field ^ self.cur_field {
                frame.flags |= 2;
            }
        }
        let mbaff = (data[0x6] >> 5) & 1 != 0;
        let mut height = rb16(data, 0x18) as i32;
        let mut width = rb16(data, 0x1a) as i32;
        let bitdepth = match data[0x21] >> 5 {
            1 => 8,
            2 => 10,
            3 => 12,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let cid = rb32(data, 0x28) as i32;
        let entry = get_cid_table(cid).ok_or(AVERROR_INVALIDDATA)?;
        if entry.bit_depth != bitdepth && entry.bit_depth != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let act = data[0x2C] & 1 != 0;
        let is_444 = (data[0x2C] >> 6) & 1 != 0;
        if is_444 && bitdepth == 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        if width as u32 != entry.width && entry.width != 0 {
            width = entry.width as i32;
        }
        if (data.len() as u32) < entry.coding_unit_size && data.len() < 0x280 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data.len() < entry.coding_unit_size as usize && entry.coding_unit_size > 0 && (data.len() as u32) < entry.coding_unit_size {
            // C checks buf_size < coding_unit_size (whole packet may hold 2 fields)
            if data.len() < entry.coding_unit_size as usize {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        let mb_width = ((width as usize) + 15) >> 4;
        let mb_height = rb16(data, 0x16c);
        if interlaced && (((height as usize) + 15) >> 4 == mb_height) {
            height <<= 1;
        }
        let data_offset = if mb_height > 68 && hr_ok {
            0x170 + (mb_height << 2)
        } else {
            if mb_height > 68 {
                return Err(AVERROR_INVALIDDATA);
            }
            0x280
        };
        if data.len() < data_offset {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut scan_index: Vec<usize> = Vec::with_capacity(mb_height);
        for i in 0..mb_height {
            let v = rb32(data, 0x170 + (i << 2));
            if data.len() - data_offset < v {
                return Err(AVERROR_INVALIDDATA);
            }
            scan_index.push(v);
        }
        if (mb_height << (interlaced as usize)) > ((height as usize) + 15) >> 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let vlcs = self.vlcs(cid, bitdepth, entry)?;
        let (index_bits, level_bias, level_shift, dc_shift) = if is_444 {
            if bitdepth == 10 { (entry.index_bits, 32, 6, 0) } else { (entry.index_bits, 32, 4, 2) }
        } else if bitdepth == 12 {
            (entry.index_bits, 8, 4, 2)
        } else if bitdepth == 10 {
            (entry.index_bits, 8, 4, 0)
        } else {
            (entry.index_bits, 32, 6, 0)
        };
        let hqx = cid == 1271;
        let (index_bits, level_bias, level_shift, dc_shift) = if hqx && !is_444 && bitdepth == 10 {
            (entry.index_bits, 32, 6, 0)
        } else {
            (index_bits, level_bias, level_shift, dc_shift)
        };
        let pix_fmt = if is_444 {
            if act {
                if bitdepth == 10 { 68 } else { 131 }
            } else if bitdepth == 10 { 75 } else { 135 }
        } else if bitdepth == 12 {
            127
        } else if bitdepth == 10 {
            64
        } else {
            4
        };
        frame.width = width;
        frame.height = height;
        frame.format = pix_fmt;
        self.width = width;
        self.height = height;
        let wct = &W10;
        let (wc, maxpix): (&W, i32) = if bitdepth == 8 {
            (&W8, 255)
        } else if bitdepth == 12 {
            (&W12, 4095)
        } else {
            (&W10, 1023)
        };
        let _ = wct;
        let wide = bitdepth > 8;
        let coded_w = ((width as usize + 15) / 16) * 16;
        let coded_h = if interlaced { mb_height * 32 } else { mb_height * 16 };
        let chroma_w = if is_444 { coded_w } else { coded_w / 2 };
        let chroma_h = coded_h;
        let mut planes: Vec<Vec<u8>> = vec![
            vec![0u8; coded_w * coded_h * if wide { 2 } else { 1 }],
            vec![0u8; chroma_w * chroma_h * if wide { 2 } else { 1 }],
            vec![0u8; chroma_w * chroma_h * if wide { 2 } else { 1 }],
        ];
        let nblocks = if is_444 { 12 } else { 8 };
        for (ry, &off) in scan_index.iter().enumerate() {
            let rowdata = &data[data_offset + off..];
            let mut gb = GetBitContext::init_get_bits(rowdata);
            let mut row = RowCtx {
                gb: gb.clone_ctx(),
                last_dc: [1 << (bitdepth + 2); 3],
                luma_scale: [0; 64],
                chroma_scale: [0; 64],
                last_qscale: -1,
                blocks: vec![[0i16; 64]; nblocks],
            };
            std::mem::swap(&mut gb, &mut row.gb);
            for x in 0..mb_width {
                let (interlaced_mb, qscale) = if mbaff {
                    let v = row.gb.get_bits1() != 0;
                    let q = row.gb.get_bits(10) as i32;
                    (v, q)
                } else {
                    (false, row.gb.get_bits(11) as i32)
                };
                let _act = row.gb.get_bits1();
                if qscale != row.last_qscale {
                    for i in 0..64 {
                        row.luma_scale[i] = qscale * entry.luma_weight[i] as i32;
                        row.chroma_scale[i] = qscale * entry.chroma_weight[i] as i32;
                    }
                    row.last_qscale = qscale;
                }
                for n in 0..nblocks {
                    self.decode_block(&mut row, n, entry, &vlcs, index_bits, level_bias, level_shift, dc_shift, is_444)?;
                }
                // IDCT put with C offsets (byte strides; shift1 = bit_depth>=10)
                let shift1: usize = if bitdepth >= 10 { 1 } else { 0 };
                let y_ls_mult = if interlaced { 2 } else { 1 };
                let dct_ls_y = coded_w * if wide { 2 } else { 1 } * y_ls_mult;
                let dct_ls_c = chroma_w * if wide { 2 } else { 1 } * y_ls_mult;
                let dest_y = ry * 16 * dct_ls_y + x * (1usize << (4 + shift1)) * if wide { 1 } else { 1 };
                let dest_u = ry * 16 * dct_ls_c + x * (1usize << (3 + shift1 + if is_444 { 1 } else { 0 }));
                // NOTE byte offsets: C x<<(4+shift1) bytes for 8-bit (shift1=0 -> 16B per MB), 10-bit shift1=1 -> 32B
                let mut dy = dest_y;
                let mut du = dest_u;
                let mut dv = dest_u;
                if interlaced && self.cur_field {
                    dy += coded_w * if wide { 2 } else { 1 };
                    du += chroma_w * if wide { 2 } else { 1 };
                    dv += chroma_w * if wide { 2 } else { 1 };
                }
                let dct_y_off = if interlaced_mb {
                    coded_w * if wide { 2 } else { 1 }
                } else {
                    dct_ls_y * 8
                };
                let dct_c_off = if interlaced_mb {
                    chroma_w * if wide { 2 } else { 1 }
                } else {
                    dct_ls_c * 8
                };
                let xoff = 8usize << shift1;
                let xoff_b = if wide { 16 } else { 8 };
                let _ = xoff_b;
                if !is_444 {
                    idct_put(&row.blocks[0], wc, maxpix, &mut planes[0], dy, dct_ls_y);
                    idct_put(&row.blocks[1], wc, maxpix, &mut planes[0], dy + xoff, dct_ls_y);
                    idct_put(&row.blocks[4], wc, maxpix, &mut planes[0], dy + dct_y_off, dct_ls_y);
                    idct_put(&row.blocks[5], wc, maxpix, &mut planes[0], dy + dct_y_off + xoff, dct_ls_y);
                    idct_put(&row.blocks[2], wc, maxpix, &mut planes[1], du, dct_ls_c);
                    idct_put(&row.blocks[3], wc, maxpix, &mut planes[2], dv, dct_ls_c);
                    idct_put(&row.blocks[6], wc, maxpix, &mut planes[1], du + dct_c_off, dct_ls_c);
                    idct_put(&row.blocks[7], wc, maxpix, &mut planes[2], dv + dct_c_off, dct_ls_c);
                } else {
                    idct_put(&row.blocks[0], wc, maxpix, &mut planes[0], dy, dct_ls_y);
                    idct_put(&row.blocks[1], wc, maxpix, &mut planes[0], dy + xoff, dct_ls_y);
                    idct_put(&row.blocks[6], wc, maxpix, &mut planes[0], dy + dct_y_off, dct_ls_y);
                    idct_put(&row.blocks[7], wc, maxpix, &mut planes[0], dy + dct_y_off + xoff, dct_ls_y);
                    idct_put(&row.blocks[2], wc, maxpix, &mut planes[1], du, dct_ls_c);
                    idct_put(&row.blocks[3], wc, maxpix, &mut planes[1], du + xoff, dct_ls_c);
                    idct_put(&row.blocks[8], wc, maxpix, &mut planes[1], du + dct_c_off, dct_ls_c);
                    idct_put(&row.blocks[9], wc, maxpix, &mut planes[1], du + dct_c_off + xoff, dct_ls_c);
                    idct_put(&row.blocks[4], wc, maxpix, &mut planes[2], dv, dct_ls_c);
                    idct_put(&row.blocks[5], wc, maxpix, &mut planes[2], dv + xoff, dct_ls_c);
                    idct_put(&row.blocks[10], wc, maxpix, &mut planes[2], dv + dct_c_off, dct_ls_c);
                    idct_put(&row.blocks[11], wc, maxpix, &mut planes[2], dv + dct_c_off + xoff, dct_ls_c);
                }
            }
        }
        for (i, pl) in planes.into_iter().enumerate() {
            frame.buf[i] = Some(AVBuffer::from_bytes(&pl));
            let lw = if i == 0 { coded_w } else { chroma_w };
            frame.linesize[i] = (lw * if wide { 2 } else { 1 }) as i32;
        }
        Ok(interlaced)
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut frame = AVFrame::new();
        let interlaced = self.decode_coding_unit(data, &mut frame, true)?;
        if interlaced && data.len() > 0 {
            // second field follows; coding_unit_size from CID
            let cid = rb32(data, 0x28) as i32;
            if let Some(entry) = get_cid_table(cid) {
                let cus = entry.coding_unit_size as usize;
                if cus > 0 && cus < data.len() {
                    // decode second field into same frame (planes preserved via buf clone)
                    let mut frame2 = frame.clone();
                    self.decode_coding_unit(&data[cus..], &mut frame2, false)?;
                    frame.buf = frame2.buf;
                    frame.linesize = frame2.linesize;
                }
            }
        }
        Ok(frame)
    }
}

impl Decoder for DnxhdDecoder {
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
        AV_CODEC_ID_DNXHD
    }
    fn name(&self) -> &'static str {
        "dnxhd"
    }
}
