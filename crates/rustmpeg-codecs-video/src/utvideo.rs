//! Ut Video decoder — port of `libavcodec/utvideodec.c` (+ C paths of
//! `utvideodsp.c` and `lossless_videodsp.c`). Huffman-coded planes with
//! left/median/gradient prediction restoration, pro (10-bit) and
//! packed (UMY2/UMH2/UMY4/UMH4/UMRG/UMRA) variants.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

const PRED_NONE: i32 = 0;
const PRED_LEFT: i32 = 1;
const PRED_GRADIENT: i32 = 2;
const PRED_MEDIAN: i32 = 3;

fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    u32::from_le_bytes([a, b, c, d])
}

fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    // upstream median3_c: clamp(c, min(a,b), max(a,b))
    let (max2, min2) = if a >= b { (a, b) } else { (b, a) };
    let m = if c >= max2 { max2 } else { c };
    if m >= min2 { m } else { min2 }
}

/// Build Huffman table UtVideo-style: returns (table, fsym).
/// fsym >= 0 signals the single-symbol fill path (table unused).
fn build_huff(src: &[u8], nb_elems: usize) -> Result<(Option<VlcTable>, i32), i32> {
    let mut bits = vec![0u8; nb_elems];
    let mut codes_count = [0i32; 33];
    for i in 0..nb_elems {
        if src[i] == 0 {
            return Ok((None, i as i32));
        } else if src[i] == 255 {
            bits[i] = 0;
        } else if src[i] <= 32 {
            bits[i] = src[i];
        } else {
            return Err(AVERROR_INVALIDDATA);
        }
        codes_count[bits[i] as usize] += 1;
    }
    if codes_count[0] == nb_elems as i32 {
        return Err(AVERROR_INVALIDDATA);
    }
    for i in (0..32).rev() {
        codes_count[i] += codes_count[i + 1];
    }
    let mut he_len = vec![0u8; nb_elems];
    let mut he_sym = vec![0u16; nb_elems];
    for i in 0..nb_elems {
        codes_count[bits[i] as usize] -= 1;
        let idx = codes_count[bits[i] as usize] as usize;
        he_len[idx] = bits[i];
        he_sym[idx] = i as u16;
    }
    let mut clens: Vec<i8> = Vec::new();
    let mut csyms: Vec<i32> = Vec::new();
    for i in 0..nb_elems {
        if he_len[i] != 0 {
            clens.push(he_len[i] as i8);
            csyms.push(he_sym[i] as i32);
        }
    }
    let t = VlcTable::init_from_lengths(11, &clens, Some(&csyms), 0)?;
    Ok((Some(t), -1))
}

fn add_left_pred(dst: &mut [u8], src: &[u8], mut acc: i32) -> i32 {
    for i in 0..src.len() {
        acc = acc.wrapping_add(src[i] as i32);
        dst[i] = acc as u8;
    }
    acc
}

fn add_left_pred_int16(dst: &mut [u16], src: &[u16], mask: u32, mut acc: u32) -> u32 {
    for i in 0..src.len() {
        acc = (acc.wrapping_add(src[i] as u32)) & mask;
        dst[i] = acc as u16;
    }
    acc
}

/// add_median_pred over one row: dst[i] = mid_pred(l, src1[i], l+src1[i]-lt) + diff[i]
fn add_median_pred(dst: &mut [u8], src1: &[u8], diff: &[u8], left: &mut i32, left_top: &mut i32) {
    let mut l = *left as u8;
    let mut lt = *left_top as u8;
    for i in 0..diff.len() {
        l = (mid_pred(l as i32, src1[i] as i32, (l as i32 + src1[i] as i32 - lt as i32) & 0xFF) as u8)
            .wrapping_add(diff[i]);
        lt = src1[i];
        dst[i] = l;
    }
    *left = l as i32;
    *left_top = lt as i32;
}

/// add_gradient_pred over one row within a strided plane:
/// src[i] = (src[i-stride] - src[i-stride-1] + src[i-1] + src[i]) & 0xFF
/// plane is addressed by absolute byte index; row_start is the row offset.
fn gradient_row(plane: &mut [u8], row_start: usize, stride: usize, width: usize) {
    for i in 0..width {
        let a = plane[row_start + i - stride] as i32;
        let b = plane[row_start + i - stride - 1] as i32;
        let c = plane[row_start + i - 1] as i32;
        let v = (a - b + c + plane[row_start + i] as i32) & 0xFF;
        plane[row_start + i] = v as u8;
    }
}

#[derive(Debug, Clone)]
struct Ctx {
    planes: usize,
    slices: usize,
    compression: i32,
    interlaced: bool,
    frame_pred: i32,
    pro: bool,
    pack: bool,
    pix_fmt: i32,
    width: i32,
    height: i32,
    frame_info_size: usize,
}

pub struct UtvideoDecoder {
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    ctx: Option<Ctx>,
    leftover: Vec<u8>,
}

impl Default for UtvideoDecoder {
    fn default() -> Self {
        Self {
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            ctx: None,
            leftover: Vec::new(),
        }
    }
}

impl UtvideoDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_plane(
        &self,
        plane_no: usize,
        dst_plane: &mut [u8],
        stride: usize,
        width: usize,
        height: usize,
        src: &[u8],
        use_pred: bool,
        packed: &[(usize, usize)],
        control: &[(usize, usize)],
        packet_buf: &[u8],
    ) -> Result<(), i32> {
        let ctx = self.ctx.as_ref().unwrap();
        let cmask = compute_cmask(plane_no, ctx.interlaced, ctx.pix_fmt);
        if ctx.pack {
            return self.decode_plane_packed(dst_plane, stride, width, height, cmask, packed, control, packet_buf);
        }
        let huff = &src[..256];
        let (table, fsym) = build_huff(huff, 256)?;
        if fsym >= 0 {
            let mut send = 0usize;
            for slice in 0..ctx.slices {
                let sstart = send;
                send = (height * (slice + 1) / ctx.slices) & cmask;
                let mut prev: i32 = 0x80;
                for j in sstart..send {
                    let row = &mut dst_plane[j * stride..j * stride + width];
                    for i in 0..width {
                        let mut pix = fsym;
                        if use_pred {
                            prev += pix;
                            pix = prev;
                        }
                        row[i] = pix as u8;
                    }
                }
            }
            return Ok(());
        }
        let table = table.unwrap();
        let src_data = &src[256..];
        let mut send = 0usize;
        let mut buffer = vec![0u8; width];
        for slice in 0..ctx.slices {
            let sstart = send;
            send = (height * (slice + 1) / ctx.slices) & cmask;
            let slice_data_start = if slice > 0 {
                u32::from_le_bytes(src_data[slice * 4 - 4..slice * 4].try_into().unwrap()) as usize
            } else {
                0
            };
            let slice_data_end = u32::from_le_bytes(src_data[slice * 4..slice * 4 + 4].try_into().unwrap()) as usize;
            let slice_size = slice_data_end - slice_data_start;
            if slice_size == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            // bswap32 the slice payload, then BE bit-read
            let raw = &src_data[slice_data_start + ctx.slices * 4..slice_data_start + ctx.slices * 4 + slice_size];
            let mut swapped: Vec<u8> = Vec::with_capacity((slice_size + 3) & !3);
            for chunk in raw.chunks(4) {
                let mut v = [0u8; 4];
                v[..chunk.len()].copy_from_slice(chunk);
                swapped.extend_from_slice(&[v[3], v[2], v[1], v[0]]);
            }
            swapped.truncate(slice_size);
            let mut gb = GetBitContext::init_get_bits(&swapped);
            let mut prev: i32 = 0x80;
            for _j in sstart..send {
                let rs = _j * stride;
                let re_ = rs + width;
                if use_pred {
                    read_plane_row(&table, &mut gb, &mut buffer, width)?;
                    let buf_copy = buffer.clone();
                    add_left_pred(&mut dst_plane[rs..re_], &buf_copy, prev);
                    prev = dst_plane[re_ - 1] as i32;
                } else {
                    read_plane_row(&table, &mut gb, &mut dst_plane[rs..re_], width)?;
                    prev = dst_plane[re_ - 1] as i32;
                }
            }
        }
        Ok(())
    }

    fn decode_plane_packed(
        &self,
        dst_plane: &mut [u8],
        stride: usize,
        width: usize,
        height: usize,
        cmask: usize,
        packed: &[(usize, usize)],
        control: &[(usize, usize)],
        buf: &[u8],
    ) -> Result<(), i32> {
        let ctx = self.ctx.as_ref().unwrap();
        let mut send = 0usize;
        for slice in 0..ctx.slices {
            let (poff, psize) = packed[slice];
            let (coff, csize) = control[slice];
            let pdata = &buf[poff..poff + psize.min(buf.len().saturating_sub(poff))];
            let cdata = &buf[coff..coff + csize.min(buf.len().saturating_sub(coff))];
            let mut cbit = GetBitContext::init_get_bits(cdata);
            let mut pbit = GetBitContext::init_get_bits(pdata);
            let sstart = send;
            send = (height * (slice + 1) / ctx.slices) & cmask;
            let dest_start = sstart * stride;
            let dest_end = send * stride;
            if 3 * ((dest_end - dest_start + 7) / 8) > cbit.bits_left() as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut p = dest_start;
            while p < dest_end {
                let bits = cbit.get_bits_le(3) as i32;
                if bits == 0 {
                    for k in 0..8 {
                        if p + k < dst_plane.len() {
                            dst_plane[p + k] = 0;
                        }
                    }
                } else {
                    let sub = 0x80u32 >> (8 - (bits + 1));
                    if ((bits + 1) * 8) as i32 > pbit.bits_left() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for k in 0..8 {
                        if p + k >= dst_plane.len() {
                            break;
                        }
                        let mut v = pbit.get_bits_le((bits + 1) as i32) as u8;
                        let add = ((!(v as u32) & sub) << (8 - bits)) as u8;
                        v = v.wrapping_sub(sub as u8).wrapping_add(add);
                        dst_plane[p + k] = v;
                    }
                }
                p += 8;
            }
            let _ = width;
        }
        Ok(())
    }

    fn decode_plane10(
        &self,
        dst_plane: &mut [u16],
        stride: usize,
        width: usize,
        height: usize,
        src: &[u8],
        huff: &[u8],
        use_pred: bool,
    ) -> Result<(), i32> {
        let ctx = self.ctx.as_ref().unwrap();
        let (table_opt, fsym) = build_huff(huff, 1024)?;
        if fsym >= 0 {
            let mut send = 0usize;
            for slice in 0..ctx.slices {
                let sstart = send;
                send = height * (slice + 1) / ctx.slices;
                let mut prev: i32 = 0x200;
                for j in sstart..send {
                    for i in 0..width {
                        let mut pix = fsym;
                        if use_pred {
                            prev += pix;
                            prev &= 0x3FF;
                            pix = prev;
                        }
                        dst_plane[j * stride + i] = pix as u16;
                    }
                }
            }
            return Ok(());
        }
        let table = table_opt.unwrap();
        let mut send = 0usize;
        let mut buffer = vec![0u16; width];
        for slice in 0..ctx.slices {
            let sstart = send;
            send = height * (slice + 1) / ctx.slices;
            let slice_data_start = if slice > 0 {
                u32::from_le_bytes(src[slice * 4 - 4..slice * 4].try_into().unwrap()) as usize
            } else {
                0
            };
            let slice_data_end = u32::from_le_bytes(src[slice * 4..slice * 4 + 4].try_into().unwrap()) as usize;
            let slice_size = slice_data_end - slice_data_start;
            if slice_size == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let raw = &src[slice_data_start + ctx.slices * 4..slice_data_start + ctx.slices * 4 + slice_size];
            let mut swapped: Vec<u8> = Vec::with_capacity((slice_size + 3) & !3);
            for chunk in raw.chunks(4) {
                let mut v = [0u8; 4];
                v[..chunk.len()].copy_from_slice(chunk);
                swapped.extend_from_slice(&[v[3], v[2], v[1], v[0]]);
            }
            swapped.truncate(slice_size);
            let mut gb = GetBitContext::init_get_bits(&swapped);
            let mut prev: i32 = 0x200;
            for j in sstart..send {
                let row = &mut dst_plane[j * stride..j * stride + width];
                let mut vals = vec![0u16; width];
                read_plane_row_u16(&table, &mut gb, &mut vals)?;
                if use_pred {
                    let acc = add_left_pred_int16(row, &vals, 0x3ff, prev as u32);
                    prev = acc as i32;
                } else {
                    row.copy_from_slice(&vals);
                    prev = row[width - 1] as i32;
                }
                let _ = &mut buffer;
            }
        }
        Ok(())
    }
}

fn compute_cmask(plane_no: usize, interlaced: bool, pix_fmt: i32) -> usize {
    let is_luma = (pix_fmt == AV_PIX_FMT_YUV420P as i32) && plane_no == 0;
    if interlaced {
        !(1 + 2 * (is_luma as usize))
    } else {
        !(is_luma as usize)
    }
}

fn read_plane_row(table: &VlcTable, gb: &mut GetBitContext, dst: &mut [u8], width: usize) -> Result<(), i32> {
    let mut i = 0usize;
    while i < width && gb.bits_left() > 0 {
        let v = table.get_vlc2(gb, 3);
        if v < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        dst[i] = v as u8;
        i += 1;
    }
    Ok(())
}

fn read_plane_row_u16(table: &VlcTable, gb: &mut GetBitContext, dst: &mut [u16]) -> Result<(), i32> {
    let mut i = 0usize;
    while i < dst.len() && gb.bits_left() > 0 {
        let v = table.get_vlc2(gb, 3);
        if v < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        dst[i] = v as u16;
        i += 1;
    }
    Ok(())
}

// ---- prediction restoration (restore_*_planar[_il]) ----

fn restore_median_planar(plane: &mut [u8], stride: usize, width: usize, height: usize, slices: usize, rmode: usize) {
    let cmask = !rmode;
    for slice in 0..slices {
        let slice_start = ((slice * height) / slices) & cmask;
        let slice_end = (((slice + 1) * height) / slices) & cmask;
        let slice_height = slice_end - slice_start;
        if slice_height == 0 {
            continue;
        }
        let mut b = slice_start * stride;
        // first line: left prediction
        plane[b] = plane[b].wrapping_add(0x80);
        {
            let row: Vec<u8> = plane[b..b + width].to_vec();
            let mut out = vec![0u8; width];
            add_left_pred(&mut out, &row, 0);
            plane[b..b + width].copy_from_slice(&out);
        }
        b += stride;
        if slice_height <= 1 {
            continue;
        }
        // second line
        let mut c = plane[b - stride] as i32;
        plane[b] = plane[b].wrapping_add(c as u8);
        let mut a = plane[b] as i32;
        let mut bb = a;
        let n16 = width.min(16);
        for i in 1..n16 {
            bb = plane[b + i - stride] as i32;
            let pred = mid_pred(a, bb, (a + bb - c) as u8 as i32);
            plane[b + i] = plane[b + i].wrapping_add(pred as u8);
            c = bb;
            a = plane[b + i] as i32;
        }
        if width > 16 {
            let mut l = a;
            let mut lt = bb;
            let src1: Vec<u8> = plane[b - stride + 16..b - stride + width].to_vec();
            let diff: Vec<u8> = plane[b + 16..b + width].to_vec();
            let mut dst: Vec<u8> = vec![0u8; width - 16];
            add_median_pred(&mut dst, &src1, &diff, &mut l, &mut lt);
            plane[b + 16..b + width].copy_from_slice(&dst);
            a = l;
            bb = lt;
        }
        b += stride;
        let mut l = a;
        let mut lt = bb;
        for _j in 2..slice_height {
            let src1: Vec<u8> = plane[b - stride..b - stride + width].to_vec();
            let diff: Vec<u8> = plane[b..b + width].to_vec();
            let mut dst: Vec<u8> = vec![0u8; width];
            add_median_pred(&mut dst, &src1, &diff, &mut l, &mut lt);
            plane[b..b + width].copy_from_slice(&dst);
            b += stride;
        }
    }
}

fn restore_median_planar_il(plane: &mut [u8], stride: usize, width: usize, height: usize, slices: usize, rmode: usize) {
    let cmask = !(if rmode != 0 { 3 } else { 1 });
    let stride2 = stride << 1;
    for slice in 0..slices {
        let slice_start = ((slice * height) / slices) & cmask;
        let slice_end = (((slice + 1) * height) / slices) & cmask;
        let slice_height = (slice_end - slice_start) >> 1;
        if slice_height == 0 {
            continue;
        }
        let mut b = slice_start * stride;
        plane[b] = plane[b].wrapping_add(0x80);
        let mut acc = {
            let row: Vec<u8> = plane[b..b + width].to_vec();
            let mut out = vec![0u8; width];
            let v = add_left_pred(&mut out, &row, 0);
            plane[b..b + width].copy_from_slice(&out);
            v
        };
        {
            let row: Vec<u8> = plane[b + stride..b + stride + width].to_vec();
            let mut out = vec![0u8; width];
            acc = add_left_pred(&mut out, &row, acc);
            plane[b + stride..b + stride + width].copy_from_slice(&out);
        }
        b += stride2;
        if slice_height <= 1 {
            continue;
        }
        let mut c = plane[b - stride2] as i32;
        plane[b] = plane[b].wrapping_add(c as u8);
        let mut a = plane[b] as i32;
        let mut bb = a;
        let n16 = width.min(16);
        for i in 1..n16 {
            bb = plane[b + i - stride2] as i32;
            let pred = mid_pred(a, bb, (a + bb - c) as u8 as i32);
            plane[b + i] = plane[b + i].wrapping_add(pred as u8);
            c = bb;
            a = plane[b + i] as i32;
        }
        if width > 16 {
            let mut l = a;
            let mut lt = bb;
            let src1: Vec<u8> = plane[b - stride2 + 16..b - stride2 + width].to_vec();
            let diff: Vec<u8> = plane[b + 16..b + width].to_vec();
            let mut dst: Vec<u8> = vec![0u8; width - 16];
            add_median_pred(&mut dst, &src1, &diff, &mut l, &mut lt);
            plane[b + 16..b + width].copy_from_slice(&dst);
            a = l;
            bb = lt;
        }
        // second field line within first pair
        {
            let mut l = a;
            let mut lt = bb;
            let src1: Vec<u8> = plane[b - stride..b - stride + width].to_vec();
            let diff: Vec<u8> = plane[b + stride..b + stride + width].to_vec();
            let mut dst: Vec<u8> = vec![0u8; width];
            add_median_pred(&mut dst, &src1, &diff, &mut l, &mut lt);
            plane[b + stride..b + stride + width].copy_from_slice(&dst);
            a = l;
            bb = lt;
        }
        b += stride2;
        let mut l = a;
        let mut lt = bb;
        for _j in 2..slice_height {
            {
                let src1: Vec<u8> = plane[b - stride2..b - stride2 + width].to_vec();
                let diff: Vec<u8> = plane[b..b + width].to_vec();
                let mut dst: Vec<u8> = vec![0u8; width];
                add_median_pred(&mut dst, &src1, &diff, &mut l, &mut lt);
                plane[b..b + width].copy_from_slice(&dst);
            }
            {
                let src1: Vec<u8> = plane[b - stride..b - stride + width].to_vec();
                let diff: Vec<u8> = plane[b + stride..b + stride + width].to_vec();
                let mut dst: Vec<u8> = vec![0u8; width];
                add_median_pred(&mut dst, &src1, &diff, &mut l, &mut lt);
                plane[b + stride..b + stride + width].copy_from_slice(&dst);
            }
            b += stride2;
        }
    }
}

fn restore_gradient_planar(plane: &mut [u8], stride: usize, width: usize, height: usize, slices: usize, rmode: usize) {
    let cmask = !rmode;
    let min_width = width.min(32);
    for slice in 0..slices {
        let slice_start = ((slice * height) / slices) & cmask;
        let slice_end = (((slice + 1) * height) / slices) & cmask;
        let slice_height = slice_end - slice_start;
        if slice_height == 0 {
            continue;
        }
        let mut b = slice_start * stride;
        plane[b] = plane[b].wrapping_add(0x80);
        {
            let row: Vec<u8> = plane[b..b + width].to_vec();
            let mut out = vec![0u8; width];
            add_left_pred(&mut out, &row, 0);
            plane[b..b + width].copy_from_slice(&out);
        }
        b += stride;
        if slice_height <= 1 {
            continue;
        }
        for _j in 1..slice_height {
            plane[b] = plane[b].wrapping_add(plane[b - stride]);
            for i in 1..min_width {
                let a = plane[b + i - stride] as i32;
                let bb = plane[b + i - stride - 1] as i32;
                let c = plane[b + i - 1] as i32;
                plane[b + i] = (a - bb + c + plane[b + i] as i32) as u8;
            }
            if width > 32 {
                gradient_row(plane, b + 32, stride, width - 32);
            }
            b += stride;
        }
    }
}

fn restore_gradient_planar_il(plane: &mut [u8], stride: usize, width: usize, height: usize, slices: usize, rmode: usize) {
    let cmask = !(if rmode != 0 { 3 } else { 1 });
    let stride2 = stride << 1;
    let min_width = width.min(32);
    for slice in 0..slices {
        let slice_start = ((slice * height) / slices) & cmask;
        let slice_end = (((slice + 1) * height) / slices) & cmask;
        let slice_height = (slice_end - slice_start) >> 1;
        if slice_height == 0 {
            continue;
        }
        let mut b = slice_start * stride;
        plane[b] = plane[b].wrapping_add(0x80);
        let mut acc = {
            let row: Vec<u8> = plane[b..b + width].to_vec();
            let mut out = vec![0u8; width];
            let v = add_left_pred(&mut out, &row, 0);
            plane[b..b + width].copy_from_slice(&out);
            v
        };
        {
            let row: Vec<u8> = plane[b + stride..b + stride + width].to_vec();
            let mut out = vec![0u8; width];
            acc = add_left_pred(&mut out, &row, acc);
            plane[b + stride..b + stride + width].copy_from_slice(&out);
        }
        let _ = acc;
        b += stride2;
        if slice_height <= 1 {
            continue;
        }
        for _j in 1..slice_height {
            plane[b] = plane[b].wrapping_add(plane[b - stride2]);
            for i in 1..min_width {
                let a = plane[b + i - stride2] as i32;
                let bb = plane[b + i - stride2 - 1] as i32;
                let c = plane[b + i - 1] as i32;
                plane[b + i] = (a - bb + c + plane[b + i] as i32) as u8;
            }
            if width > 32 {
                gradient_row(plane, b + 32, stride2, width - 32);
            }
            // odd line
            {
                let a = plane[b - stride] as i32;
                let bb = plane[b - (1 + stride + stride - width)] as i32;
                let c = plane[b + width - 1] as i32;
                plane[b + stride] = (a - bb + c + plane[b + stride] as i32) as u8;
            }
            for i in 1..width {
                let a = plane[b + i - stride] as i32;
                let bb = plane[b + i - (1 + stride)] as i32;
                let c = plane[b + i - 1 + stride] as i32;
                plane[b + i + stride] = (a - bb + c + plane[b + i + stride] as i32) as u8;
            }
            b += stride2;
        }
    }
}

fn restore_rgb_planes(plane_r: &mut [u8], plane_g: &mut [u8], plane_b: &mut [u8], stride: usize, width: usize, height: usize) {
    for j in 0..height {
        for i in 0..width {
            let r = plane_r[j * stride + i];
            let g = plane_g[j * stride + i];
            let b = plane_b[j * stride + i];
            plane_r[j * stride + i] = r.wrapping_add(g).wrapping_sub(0x80);
            plane_b[j * stride + i] = b.wrapping_add(g).wrapping_sub(0x80);
        }
    }
}

fn restore_rgb_planes10(plane_r: &mut [u16], plane_g: &mut [u16], plane_b: &mut [u16], stride: usize, width: usize, height: usize) {
    for j in 0..height {
        for i in 0..width {
            let r = plane_r[j * stride + i] as i32;
            let g = plane_g[j * stride + i] as i32;
            let b = plane_b[j * stride + i] as i32;
            plane_r[j * stride + i] = ((r + g - 0x200) & 0x3FF) as u16;
            plane_b[j * stride + i] = ((b + g - 0x200) & 0x3FF) as u16;
        }
    }
}

// ---- frame decode ----

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn get_u8(&mut self) -> u8 {
        let v = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    fn get_le32(&mut self) -> u32 {
        let v = u32::from_le_bytes([
            self.get_u8(),
            self.get_u8(),
            self.get_u8(),
            self.get_u8(),
        ]);
        v
    }
    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.data.len());
    }
}

fn plane_dims(pix_fmt: i32, width: i32, height: i32, plane: usize) -> (usize, usize) {
    let (w, h) = match pix_fmt {
        x if x == AV_PIX_FMT_YUV420P as i32 || x == AV_PIX_FMT_YUV420P10LE as i32 => {
            if plane == 0 {
                (width, height)
            } else {
                (width >> 1, height >> 1)
            }
        }
        x if x == AV_PIX_FMT_YUV422P as i32 || x == AV_PIX_FMT_YUV422P10LE as i32 => {
            if plane == 0 {
                (width, height)
            } else {
                (width >> 1, height)
            }
        }
        _ => (width, height),
    };
    (w.max(0) as usize, h.max(0) as usize)
}

impl UtvideoDecoder {
    fn decode_frame_inner(&mut self, buf: &[u8]) -> Result<AVFrame, i32> {
        let ctx0 = self.ctx.clone().ok_or(AVERROR_INVALIDDATA)?;
        let mut ctx = ctx0.clone();
        let mut gb = ByteReader::new(buf);
        let mut plane_start: Vec<usize> = vec![0; ctx.planes + 1];
        let mut packed: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ctx.planes];
        let mut control: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ctx.planes];
        let mut frame_info: u32 = 0;

        if ctx.pack {
            frame_info = (PRED_GRADIENT as u32) << 8;
            if gb.get_u8() != 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            gb.skip(3);
            let offset = gb.get_le32() as usize;
            if buf.len() <= offset + 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut pb = ByteReader::new(&buf[8 + offset..]);
            let nb_cbs = pb.get_le32() as usize;
            if nb_cbs > offset {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut packed_stream = 8usize;
            let control_stream = packed_stream + (offset - nb_cbs);
            let mut left = control_stream - packed_stream;
            for i in 0..ctx.planes {
                packed[i] = Vec::new();
                for _j in 0..ctx.slices {
                    let sz = pb.get_le32() as usize;
                    if sz > left {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    left -= sz;
                    packed[i].push((packed_stream, sz));
                    packed_stream += sz;
                }
            }
            let mut left2 = buf.len() - control_stream;
            let mut cs = control_stream;
            for i in 0..ctx.planes {
                control[i] = Vec::new();
                for _j in 0..ctx.slices {
                    let sz = pb.get_le32() as usize;
                    if sz > left2 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    left2 -= sz;
                    control[i].push((cs, sz));
                    cs += sz;
                }
            }
            // materialize slices as owned subslices via offsets into buf
            // (decode_plane_packed receives offset/size pairs + base buf)
        } else if ctx.pro {
            if gb.left() < ctx.frame_info_size {
                return Err(AVERROR_INVALIDDATA);
            }
            frame_info = gb.get_le32();
            ctx.slices = ((frame_info >> 16) & 0xff) as usize + 1;
            for i in 0..ctx.planes {
                plane_start[i] = gb.pos;
                if gb.left() < 1024 + 4 * ctx.slices {
                    return Err(AVERROR_INVALIDDATA);
                }
                gb.skip(1024);
                let mut slice_start = 0i64;
                let mut slice_end = 0i64;
                for _j in 0..ctx.slices {
                    slice_end = gb.get_le32() as i32 as i64;
                    if slice_end < 0 || slice_end < slice_start || gb.left() < (slice_end + 1024) as usize {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    slice_start = slice_end;
                }
                gb.skip(slice_end as usize);
                // huff table follows plane data in pro layout (1024 bytes)
                gb.skip(1024);
            }
            plane_start[ctx.planes] = gb.pos;
        } else {
            for i in 0..ctx.planes {
                plane_start[i] = gb.pos;
                if gb.left() < 256 + 4 * ctx.slices {
                    return Err(AVERROR_INVALIDDATA);
                }
                gb.skip(256);
                let mut slice_start = 0i64;
                let mut slice_end = 0i64;
                for _j in 0..ctx.slices {
                    slice_end = gb.get_le32() as i32 as i64;
                    if slice_end < 0 || slice_end < slice_start || gb.left() < slice_end as usize {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    slice_start = slice_end;
                }
                gb.skip(slice_end as usize);
            }
            plane_start[ctx.planes] = gb.pos;
            if gb.left() < ctx.frame_info_size {
                return Err(AVERROR_INVALIDDATA);
            }
            frame_info = gb.get_le32();
        }
        ctx.frame_pred = ((frame_info >> 8) & 3) as i32;
        self.ctx = Some(ctx.clone());

        let pix_fmt = ctx.pix_fmt;
        let is10 = matches!(pix_fmt, x if x == AV_PIX_FMT_YUV420P10LE as i32 || x == AV_PIX_FMT_YUV422P10LE as i32 || x == AV_PIX_FMT_GBRP10LE as i32 || x == AV_PIX_FMT_GBRAP10LE as i32);
        let nb_planes = ctx.planes;
        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.channels = 0;
        frame.sample_rate = 0;
        frame.width = ctx.width;
        frame.height = ctx.height;
        frame.nb_samples = 0;
        frame.time_base = rustmpeg_util::AVRational::new(1, 25);
        let _ = AVERROR_EOF;

        let bpp_bytes: usize = if is10 { 2 } else { 1 };
        // allocate planes
        let mut planes_u8: Vec<Vec<u8>> = Vec::new();
        let mut planes_u16: Vec<Vec<u16>> = Vec::new();
        let mut strides: Vec<usize> = Vec::new();
        for i in 0..nb_planes {
            let (pw, ph) = plane_dims(pix_fmt, ctx.width, ctx.height, i);
            if is10 {
                planes_u16.push(vec![0u16; pw * ph]);
                strides.push(pw);
            } else {
                planes_u8.push(vec![0u8; pw * ph]);
                strides.push(pw);
            }
        }

        let use_pred = ctx.frame_pred == PRED_LEFT;
        match pix_fmt {
            x if x == AV_PIX_FMT_GBRP as i32 || x == AV_PIX_FMT_GBRAP as i32 => {
                for i in 0..nb_planes {
                    let (pw, ph) = plane_dims(pix_fmt, ctx.width, ctx.height, i);
                    let pst = plane_start[i];
                    let pend = plane_start[i + 1];
                    let src = &buf[pst..pend];
                    if ctx.pack {
                        let pk: Vec<(usize, usize)> = packed[i].iter().map(|&(o, s)| (o, s)).collect();
                        let ct: Vec<(usize, usize)> = control[i].iter().map(|&(o, s)| (o, s)).collect();
                        self.decode_plane(i, &mut planes_u8[i], pw, pw, ph, src, use_pred, &pk, &ct, buf)?;
                    } else {
                        self.decode_plane(i, &mut planes_u8[i], pw, pw, ph, src, use_pred, &packed[i], &control[i], buf)?;
                        if ctx.frame_pred == PRED_MEDIAN {
                            if !ctx.interlaced {
                                restore_median_planar(&mut planes_u8[i], pw, pw, ph, ctx.slices, 0);
                            } else {
                                restore_median_planar_il(&mut planes_u8[i], pw, pw, ph, ctx.slices, 0);
                            }
                        } else if ctx.frame_pred == PRED_GRADIENT {
                            if !ctx.interlaced {
                                restore_gradient_planar(&mut planes_u8[i], pw, pw, ph, ctx.slices, 0);
                            } else {
                                restore_gradient_planar_il(&mut planes_u8[i], pw, pw, ph, ctx.slices, 0);
                            }
                        }
                    }
                }
                if nb_planes >= 3 {
                    let (head, tail) = planes_u8.split_at_mut(2);
                    let (g_plane, rest) = head.split_at_mut(1);
                    let (b_plane, _) = rest.split_at_mut(1);
                    restore_rgb_planes(&mut tail[0], &mut g_plane[0], &mut b_plane[0], pw_of(pix_fmt, ctx.width, ctx.height, 0), ctx.width as usize, ctx.height as usize);
                }
            }
            x if x == AV_PIX_FMT_YUV420P as i32
                || x == AV_PIX_FMT_YUV422P as i32
                || x == AV_PIX_FMT_YUV444P as i32 =>
            {
                for i in 0..3 {
                    let (pw, ph) = plane_dims(pix_fmt, ctx.width, ctx.height, i);
                    let pst = plane_start[i];
                    let pend = plane_start[i + 1];
                    let src = &buf[pst..pend];
                    let rmode = if pix_fmt == AV_PIX_FMT_YUV420P as i32 { if i == 0 { 0 } else { 1 } } else { 0 };
                    if ctx.pack {
                        let pk: Vec<(usize, usize)> = packed[i].iter().map(|&(o, s)| (o, s)).collect();
                        let ct: Vec<(usize, usize)> = control[i].iter().map(|&(o, s)| (o, s)).collect();
                        self.decode_plane(i, &mut planes_u8[i], pw, pw, ph, src, use_pred, &pk, &ct, buf)?;
                    } else {
                        self.decode_plane(i, &mut planes_u8[i], pw, pw, ph, src, use_pred, &packed[i], &control[i], buf)?;
                    }
                    if ctx.frame_pred == PRED_MEDIAN {
                        if !ctx.interlaced {
                            restore_median_planar(&mut planes_u8[i], pw, pw, ph, ctx.slices, rmode);
                        } else {
                            restore_median_planar_il(&mut planes_u8[i], pw, pw, ph, ctx.slices, rmode);
                        }
                    } else if ctx.frame_pred == PRED_GRADIENT {
                        if !ctx.interlaced {
                            restore_gradient_planar(&mut planes_u8[i], pw, pw, ph, ctx.slices, rmode);
                        } else {
                            restore_gradient_planar_il(&mut planes_u8[i], pw, pw, ph, ctx.slices, rmode);
                        }
                    }
                }
            }
            x if is10 => {
                for i in 0..3 {
                    let (pw, ph) = plane_dims(pix_fmt, ctx.width, ctx.height, i);
                    let pst = plane_start[i];
                    let pend = plane_start[i + 1];
                    let src_full = &buf[pst..pend];
                    let data_part = &src_full[..src_full.len().saturating_sub(1024)];
                    let huff_part = &src_full[src_full.len().saturating_sub(1024)..];
                    self.decode_plane10(&mut planes_u16[i], pw, pw, ph, data_part, huff_part, use_pred)?;
                }
                if pix_fmt == AV_PIX_FMT_GBRP10LE as i32 {
                    let (pw, ph) = plane_dims(pix_fmt, ctx.width, ctx.height, 0);
                    let (head, tail) = planes_u16.split_at_mut(2);
                    let (g_plane, rest) = head.split_at_mut(1);
                    let (b_plane, _) = rest.split_at_mut(1);
                    restore_rgb_planes10(&mut tail[0], &mut g_plane[0], &mut b_plane[0], pw, pw, ph);
                }
            }
            _ => {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        for i in 0..nb_planes.min(8) {
            frame.linesize[i] = strides[i] as i32 * if is10 { 2 } else { 1 };
            if is10 {
                let bytes: Vec<u8> = planes_u16[i].iter().flat_map(|v| v.to_le_bytes()).collect();
                frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
            } else {
                frame.buf[i] = Some(AVBuffer::from_bytes(&planes_u8[i]));
            }
        }
        Ok(frame)
    }

    fn decode_plane_packed_buf(
        &self,
        _dst: &mut [u8],
        _pw: usize,
        _ph: usize,
        _packed: &[(usize, usize)],
        _control: &[(usize, usize)],
        _buf: &[u8],
    ) -> Result<(), i32> {
        // handled in decode_plane via packed/control slices (unused path kept for compile symmetry)
        Err(AVERROR_INVALIDDATA)
    }
}

fn pw_of(_pix_fmt: i32, width: i32, _height: i32, _plane: usize) -> usize {
    width.max(0) as usize
}

impl Decoder for UtvideoDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let tag = par.codec_tag;
        let mut ctx = Ctx {
            planes: 3,
            slices: 1,
            compression: 0,
            interlaced: false,
            frame_pred: PRED_NONE,
            pro: false,
            pack: false,
            pix_fmt: -1,
            width: par.width,
            height: par.height,
            frame_info_size: 4,
        };
        match tag {
            x if x == mktag(b'U', b'L', b'R', b'G') => {
                ctx.planes = 3;
                ctx.pix_fmt = AV_PIX_FMT_GBRP;
            }
            x if x == mktag(b'U', b'L', b'R', b'A') => {
                ctx.planes = 4;
                ctx.pix_fmt = AV_PIX_FMT_GBRAP;
            }
            x if x == mktag(b'U', b'L', b'Y', b'0') => {
                ctx.planes = 3;
                ctx.pix_fmt = AV_PIX_FMT_YUV420P;
            }
            x if x == mktag(b'U', b'L', b'Y', b'2') => {
                ctx.planes = 3;
                ctx.pix_fmt = AV_PIX_FMT_YUV422P;
            }
            x if x == mktag(b'U', b'L', b'Y', b'4') => {
                ctx.planes = 3;
                ctx.pix_fmt = AV_PIX_FMT_YUV444P;
            }
            x if x == mktag(b'U', b'Q', b'Y', b'0') => {
                ctx.planes = 3;
                ctx.pro = true;
                ctx.pix_fmt = AV_PIX_FMT_YUV420P10LE;
            }
            x if x == mktag(b'U', b'Q', b'Y', b'2') => {
                ctx.planes = 3;
                ctx.pro = true;
                ctx.pix_fmt = AV_PIX_FMT_YUV422P10LE;
            }
            x if x == mktag(b'U', b'Q', b'R', b'G') => {
                ctx.planes = 3;
                ctx.pro = true;
                ctx.pix_fmt = AV_PIX_FMT_GBRP10LE;
            }
            x if x == mktag(b'U', b'Q', b'R', b'A') => {
                ctx.planes = 4;
                ctx.pro = true;
                ctx.pix_fmt = AV_PIX_FMT_GBRAP10LE;
            }
            x if x == mktag(b'U', b'L', b'H', b'0') => {
                ctx.planes = 3;
                ctx.pix_fmt = AV_PIX_FMT_YUV420P;
            }
            x if x == mktag(b'U', b'L', b'H', b'2') => {
                ctx.planes = 3;
                ctx.pix_fmt = AV_PIX_FMT_YUV422P;
            }
            x if x == mktag(b'U', b'L', b'H', b'4') => {
                ctx.planes = 3;
                ctx.pix_fmt = AV_PIX_FMT_YUV444P;
            }
            x if x == mktag(b'U', b'M', b'Y', b'2') => {
                ctx.planes = 3;
                ctx.pack = true;
                ctx.pix_fmt = AV_PIX_FMT_YUV422P;
            }
            x if x == mktag(b'U', b'M', b'H', b'2') => {
                ctx.planes = 3;
                ctx.pack = true;
                ctx.pix_fmt = AV_PIX_FMT_YUV422P;
            }
            x if x == mktag(b'U', b'M', b'Y', b'4') => {
                ctx.planes = 3;
                ctx.pack = true;
                ctx.pix_fmt = AV_PIX_FMT_YUV444P;
            }
            x if x == mktag(b'U', b'M', b'H', b'4') => {
                ctx.planes = 3;
                ctx.pack = true;
                ctx.pix_fmt = AV_PIX_FMT_YUV444P;
            }
            x if x == mktag(b'U', b'M', b'R', b'G') => {
                ctx.planes = 3;
                ctx.pack = true;
                ctx.pix_fmt = AV_PIX_FMT_GBRP;
            }
            x if x == mktag(b'U', b'M', b'R', b'A') => {
                ctx.planes = 4;
                ctx.pack = true;
                ctx.pix_fmt = AV_PIX_FMT_GBRAP;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        let (h_shift, v_shift) = chroma_shifts(ctx.pix_fmt);
        if (par.width & ((1 << h_shift) - 1)) != 0 || (par.height & ((1 << v_shift) - 1)) != 0 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let ed = &par.extradata;
        if ctx.pack && ed.len() >= 16 {
            ctx.compression = ed[8] as i32;
            ctx.slices = ed[9] as usize + 1;
        } else if !ctx.pro && ed.len() >= 16 {
            ctx.frame_info_size = u32::from_le_bytes(ed[8..12].try_into().unwrap()) as usize;
            let flags = u32::from_le_bytes(ed[12..16].try_into().unwrap());
            ctx.slices = ((flags >> 24) & 0xff) as usize + 1;
            ctx.compression = (flags & 1) as i32;
            ctx.interlaced = flags & 0x800 != 0;
        } else if ctx.pro && ed.len() == 8 {
            ctx.interlaced = false;
            ctx.frame_info_size = 4;
        } else {
            return Err(AVERROR_INVALIDDATA);
        }
        self.ctx = Some(ctx);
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
                let mut buf: Vec<u8> = Vec::with_capacity(self.leftover.len() + pkt.data().len());
                buf.extend_from_slice(&self.leftover);
                buf.extend_from_slice(pkt.data());
                self.leftover.clear();
                let frame = self.decode_frame_inner(&buf)?;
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
        self.leftover.clear();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_UTVIDEO
    }

    fn name(&self) -> &'static str {
        "utvideo"
    }
}

fn chroma_shifts(pix_fmt: i32) -> (i32, i32) {
    match pix_fmt {
        x if x == AV_PIX_FMT_YUV420P as i32 || x == AV_PIX_FMT_YUV420P10LE as i32 => (1, 1),
        x if x == AV_PIX_FMT_YUV422P as i32 || x == AV_PIX_FMT_YUV422P10LE as i32 => (1, 0),
        _ => (0, 0),
    }
}
