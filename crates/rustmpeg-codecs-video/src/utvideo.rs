//! Ut Video decoder — port of `libavcodec/utvideodec.c` (+ C paths of
//! `utvideodsp.c` and `lossless_videodsp.c`). Huffman-coded planes with
//! left/median/gradient prediction restoration, pro (10-bit) and
//! packed (UMY2/UMH2/UMY4/UMH4/UMRG/UMRA) variants.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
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

// ===========================================================================
// Ut Video encoder — port of libavcodec/utvideoenc.c (+ the C paths of
// lossless_videoencdsp.c and bswapdsp.c it calls, and libavcodec/huffman.c
// shared with the Huffyuv encoder).
// ===========================================================================

/// MSB-first bit writer with libavcodec `put_bits` semantics (byte output
/// independent of the C buffer width).
#[derive(Debug, Default)]
struct UtBitWriter {
    out: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl UtBitWriter {
    fn new() -> Self {
        Self::default()
    }

    fn put_bits(&mut self, n: u32, v: u32) {
        if n == 0 {
            return;
        }
        debug_assert!(n <= 32);
        let mask = (1u64 << n) - 1;
        self.acc = (self.acc << n) | (u64::from(v) & mask);
        self.nbits += n;
        while self.nbits >= 8 {
            self.nbits -= 8;
            self.out.push((self.acc >> self.nbits) as u8);
        }
        self.acc &= (1u64 << self.nbits) - 1;
    }

    fn bit_count(&self) -> u64 {
        self.out.len() as u64 * 8 + u64::from(self.nbits)
    }

    fn flush(&mut self) {
        if self.nbits > 0 {
            self.out.push((self.acc << (8 - self.nbits)) as u8);
        }
        self.acc = 0;
        self.nbits = 0;
    }
}

fn ut_bswap_words(buf: &mut [u8]) {
    for c in buf.chunks_exact_mut(4) {
        c.swap(0, 3);
        c.swap(1, 2);
    }
}

#[derive(Debug, Clone, Copy)]
struct HuffEntry {
    sym: u16,
    len: u8,
    code: u32,
}

/// `ut_huff_cmp_len` / `huff_cmp_sym` ordering keys.
fn ut_cmp_len(a: &HuffEntry, b: &HuffEntry) -> std::cmp::Ordering {
    ((a.len as i32 - b.len as i32) * 256 + a.sym as i32 - b.sym as i32).cmp(&0)
}

#[derive(Debug, Clone)]
struct UtEncCtx {
    planes: usize,
    slices: usize,
    frame_pred: i32,
    slice_stride: usize,
    width: i32,
    height: i32,
    pix_fmt: i32,
    codec_tag: u32,
}

/// `mangle_rgb_planes`: G stays, B/R become differences against G + 0x80.
fn ut_mangle_rgb_planes(
    dst: &mut [Vec<u8>],
    dst_stride: usize,
    frame: &AVFrame,
    planes: usize,
    width: usize,
    height: usize,
) -> Result<(), i32> {
    let mut k = 2 * dst_stride;
    for j in 0..height {
        let sg = ut_frame_row(frame, 0, j, width)?;
        let sb = ut_frame_row(frame, 1, j, width)?;
        let sr = ut_frame_row(frame, 2, j, width)?;
        let sa = if planes == 4 {
            Some(ut_frame_row(frame, 3, j, width)?)
        } else {
            None
        };
        if planes == 3 {
            for i in 0..width {
                let g = sg[i];
                dst[0][k] = g;
                let g = u32::from(g) + 0x80;
                dst[1][k] = (u32::from(sb[i])).wrapping_sub(g) as u8;
                dst[2][k] = (u32::from(sr[i])).wrapping_sub(g) as u8;
                k += 1;
            }
        } else {
            for i in 0..width {
                let g = sg[i];
                dst[0][k] = g;
                let g = u32::from(g) + 0x80;
                dst[1][k] = (u32::from(sb[i])).wrapping_sub(g) as u8;
                dst[2][k] = (u32::from(sr[i])).wrapping_sub(g) as u8;
                dst[3][k] = sa.unwrap()[i];
                k += 1;
            }
        }
        k += dst_stride - width;
    }
    Ok(())
}

fn ut_frame_row<'a>(frame: &'a AVFrame, plane: usize, y: usize, need: usize) -> Result<&'a [u8], i32> {
    let ls = frame.linesize[plane];
    if ls <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let start = y.checked_mul(ls as usize).ok_or(AVERROR_INVALIDDATA)?;
    let data = frame.plane(plane);
    if start.checked_add(need).map_or(true, |e| e > data.len()) {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(&data[start..start + need])
}

/// `sub_left_predict` (lossless_videoencdsp.c): per slice, prev restarts
/// at 0x80.
fn ut_sub_left_predict(dst: &mut [u8], src: &[u8], stride: usize, width: usize, height: usize) {
    let mut prev: u8 = 0x80;
    for j in 0..height {
        for i in 0..width {
            let s = src[j * stride + i];
            dst[j * width + i] = s.wrapping_sub(prev);
            prev = s;
        }
    }
}

/// `median_predict` (utvideoenc.c): first row left, then median with
/// A = B = 0 seeds.
fn ut_median_predict(dst: &mut [u8], src: &[u8], stride: usize, width: usize, height: usize) {
    let mut prev: u8 = 0x80;
    for i in 0..width {
        dst[i] = src[i].wrapping_sub(prev);
        prev = src[i];
    }
    if height == 1 {
        return;
    }
    let mut a = 0i32;
    let mut b = 0i32;
    for j in 1..height {
        let srcrow = &src[j * stride..j * stride + width];
        let prevrow = &src[(j - 1) * stride..(j - 1) * stride + width];
        let dstrow = &mut dst[j * width..(j + 1) * width];
        let mut l = a as u8;
        let mut lt = b as u8;
        for i in 0..width {
            let pred = mid_pred(
                i32::from(l),
                i32::from(prevrow[i]),
                (i32::from(l) + i32::from(prevrow[i]) - i32::from(lt)) & 0xFF,
            );
            lt = prevrow[i];
            l = srcrow[i];
            dstrow[i] = l.wrapping_sub(pred as u8);
        }
        a = i32::from(l);
        b = i32::from(lt);
    }
}

/// `count_usage`.
fn ut_count_usage(src: &[u8], width: usize, height: usize, counts: &mut [u64; 256]) {
    for j in 0..height {
        for i in 0..width {
            counts[src[j * width + i] as usize] += 1;
        }
    }
}

/// `calculate_codes`.
fn ut_calculate_codes(he: &mut [HuffEntry; 256]) {
    he.sort_by(ut_cmp_len);
    let mut last = 255usize;
    while he[last].len == 255 && last > 0 {
        last -= 1;
    }
    let mut code: u32 = 0;
    for i in (0..=last).rev() {
        let len = he[i].len;
        he[i].code = if len >= 32 { code } else { code >> (32 - len) };
        if len >= 1 && len < 32 {
            code = code.wrapping_add(0x8000_0000u32 >> (len - 1));
        }
    }
    he.sort_by(|a, b| a.sym.cmp(&b.sym));
}

/// `write_huff_codes`: Huffman-code one slice, pad to 32 bits, return bytes.
fn ut_write_huff_codes(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    he: &[HuffEntry; 256],
) -> usize {
    let mut bw = UtBitWriter::new();
    for j in 0..height {
        for i in 0..width {
            let e = &he[src[j * width + i] as usize];
            bw.put_bits(u32::from(e.len), e.code);
        }
    }
    let count = (bw.bit_count() & 0x1F) as u32;
    if count != 0 {
        bw.put_bits(32 - count, 0);
    }
    bw.flush();
    let n = bw.out.len();
    dst[..n].copy_from_slice(&bw.out);
    n
}

/// `encode_plane`: prediction, Huffman lengths, per-slice coding.
#[allow(clippy::too_many_arguments)]
fn ut_encode_plane(
    ctx: &UtEncCtx,
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    plane_no: usize,
    width: usize,
    height: usize,
    out: &mut Vec<u8>,
    slice_bits: &mut [u8],
) -> Result<(), i32> {
    let slices = ctx.slices;
    let cmask: i32 = if plane_no == 0 && ctx.pix_fmt == AV_PIX_FMT_YUV420P {
        !1
    } else {
        !0
    };
    let slice_end = |i: usize| -> usize { (((height * (i + 1)) / slices) as i32 & cmask) as usize };

    match ctx.frame_pred {
        PRED_NONE => {
            let mut send = 0usize;
            for i in 0..slices {
                let sstart = send;
                send = slice_end(i);
                for y in sstart..send {
                    dst[y * width..(y + 1) * width]
                        .copy_from_slice(&src[y * src_stride..y * src_stride + width]);
                }
            }
        }
        PRED_LEFT => {
            let mut send = 0usize;
            for i in 0..slices {
                let sstart = send;
                send = slice_end(i);
                ut_sub_left_predict(
                    &mut dst[sstart * width..],
                    &src[sstart * src_stride..],
                    src_stride,
                    width,
                    send - sstart,
                );
            }
        }
        PRED_MEDIAN => {
            let mut send = 0usize;
            for i in 0..slices {
                let sstart = send;
                send = slice_end(i);
                ut_median_predict(
                    &mut dst[sstart * width..],
                    &src[sstart * src_stride..],
                    src_stride,
                    width,
                    send - sstart,
                );
            }
        }
        _ => return Err(AVERROR_INVALIDDATA),
    }

    let mut counts = [0u64; 256];
    ut_count_usage(dst, width, height, &mut counts);

    // Special case: a single symbol fills the plane.
    for symbol in 0..256usize {
        if counts[symbol] != 0 {
            if counts[symbol] == (width as i64 * height as i64) as u64 {
                for i in 0..256usize {
                    out.push(if i == symbol { 0 } else { 0xFF });
                }
                for _ in 0..slices {
                    out.extend_from_slice(&0u32.to_le_bytes());
                }
                return Ok(());
            }
            break;
        }
    }

    let mut lengths = [0u8; 256];
    crate::huffyuv::huff_gen_len_table(&mut lengths, &counts, true);

    let mut he = [HuffEntry {
        sym: 0,
        len: 0,
        code: 0,
    }; 256];
    for i in 0..256 {
        out.push(lengths[i]);
        he[i].len = lengths[i];
        he[i].sym = i as u16;
    }
    ut_calculate_codes(&mut he);

    let off_pos = out.len();
    out.extend_from_slice(&vec![0u8; 4 * slices]);
    let mut offset = 0usize;
    let mut send = 0usize;
    for i in 0..slices {
        let sstart = send;
        send = slice_end(i);
        let n = ut_write_huff_codes(
            &dst[sstart * width..],
            slice_bits,
            width,
            send - sstart,
            &he,
        );
        offset += n;
        ut_bswap_words(&mut slice_bits[..n]);
        out[off_pos + 4 * i..off_pos + 4 * i + 4].copy_from_slice(&(offset as u32).to_le_bytes());
        out.extend_from_slice(&slice_bits[..n]);
    }
    Ok(())
}

/// `utvideo_encode_frame`.
fn ut_encode_frame(ctx: &UtEncCtx, frame: &AVFrame) -> Result<Vec<u8>, i32> {
    let width = ctx.width as usize;
    let height = ctx.height as usize;
    let mut out: Vec<u8> = Vec::new();
    let mut slice_bits = vec![0u8; width * height + 4];

    match ctx.pix_fmt {
        x if x == AV_PIX_FMT_GBRP || x == AV_PIX_FMT_GBRAP => {
            let mut bufs: Vec<Vec<u8>> = (0..ctx.planes)
                .map(|_| vec![0u8; ctx.slice_stride * (height + 2)])
                .collect();
            ut_mangle_rgb_planes(&mut bufs, ctx.slice_stride, frame, ctx.planes, width, height)?;
            for i in 0..ctx.planes {
                let src_copy = bufs[i][2 * ctx.slice_stride..].to_vec();
                ut_encode_plane(
                    ctx,
                    &src_copy,
                    ctx.slice_stride,
                    &mut bufs[i],
                    i,
                    width,
                    height,
                    &mut out,
                    &mut slice_bits,
                )?;
            }
        }
        x if x == AV_PIX_FMT_YUV444P => {
            let mut temp = vec![0u8; width * height];
            for i in 0..3 {
                let ls = frame.linesize[i];
                if ls <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                ut_encode_plane(
                    ctx,
                    frame.plane(i),
                    ls as usize,
                    &mut temp,
                    i,
                    width,
                    height,
                    &mut out,
                    &mut slice_bits,
                )?;
            }
        }
        x if x == AV_PIX_FMT_YUV422P => {
            let mut temp = vec![0u8; width * height];
            for i in 0..3 {
                let ls = frame.linesize[i];
                if ls <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let w = width >> usize::from(i != 0);
                ut_encode_plane(
                    ctx,
                    frame.plane(i),
                    ls as usize,
                    &mut temp,
                    i,
                    w,
                    height,
                    &mut out,
                    &mut slice_bits,
                )?;
            }
        }
        x if x == AV_PIX_FMT_YUV420P => {
            let mut temp = vec![0u8; width * height];
            for i in 0..3 {
                let ls = frame.linesize[i];
                if ls <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let w = width >> usize::from(i != 0);
                let h = height >> usize::from(i != 0);
                ut_encode_plane(
                    ctx,
                    frame.plane(i),
                    ls as usize,
                    &mut temp,
                    i,
                    w,
                    h,
                    &mut out,
                    &mut slice_bits,
                )?;
            }
        }
        _ => return Err(AVERROR_INVALIDDATA),
    }

    out.extend_from_slice(&((ctx.frame_pred as u32) << 8).to_le_bytes());
    Ok(out)
}

/// Ut Video encoder (`libavcodec/utvideoenc.c`).
pub struct UtVideoEncoder {
    /// Prediction: 0 none, 1 left, 3 median (`pred` option).
    pub pred: i32,
    /// Slice count (0 = upstream default `subsampled_height / 120`).
    pub slices: usize,
    queue: std::collections::VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    ctx: Option<UtEncCtx>,
    extradata: Vec<u8>,
}

impl UtVideoEncoder {
    /// Encoder with upstream defaults (left prediction, automatic slices).
    #[must_use]
    pub fn new() -> Self {
        Self::with_options(1, 0)
    }

    /// Encoder with explicit `pred` and slice count.
    #[must_use]
    pub fn with_options(pred: i32, slices: usize) -> Self {
        Self {
            pred,
            slices,
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            ctx: None,
            extradata: Vec::new(),
        }
    }

    /// Extradata generated by `open` (upstream `avctx->extradata`).
    #[must_use]
    pub fn extradata(&self) -> &[u8] {
        &self.extradata
    }

    /// Codec tag the encoder would publish (`avctx->codec_tag`).
    #[must_use]
    pub fn codec_tag(&self) -> u32 {
        self.ctx.as_ref().map(|c| c.codec_tag).unwrap_or(0)
    }

    /// `utvideo_encode_init`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let width = par.width;
        let height = par.height;
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let pix_fmt = par.format;
        let (planes, codec_tag, original_format) = if pix_fmt == AV_PIX_FMT_GBRP {
            (3usize, mktag(b'U', b'L', b'R', b'G'), mktag(0x00, 0x00, 0x01, 0x18))
        } else if pix_fmt == AV_PIX_FMT_GBRAP {
            (4, mktag(b'U', b'L', b'R', b'A'), mktag(0x00, 0x00, 0x02, 0x18))
        } else if pix_fmt == AV_PIX_FMT_YUV420P {
            if width & 1 != 0 || height & 1 != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let tag = if par.color_space == rustmpeg_codec_core::codec_par::color::SPC_BT709 {
                mktag(b'U', b'L', b'H', b'0')
            } else {
                mktag(b'U', b'L', b'Y', b'0')
            };
            (3, tag, mktag(b'Y', b'V', b'1', b'2'))
        } else if pix_fmt == AV_PIX_FMT_YUV422P {
            if width & 1 != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let tag = if par.color_space == rustmpeg_codec_core::codec_par::color::SPC_BT709 {
                mktag(b'U', b'L', b'H', b'2')
            } else {
                mktag(b'U', b'L', b'Y', b'2')
            };
            (3, tag, mktag(b'Y', b'U', b'Y', b'2'))
        } else if pix_fmt == AV_PIX_FMT_YUV444P {
            let tag = if par.color_space == rustmpeg_codec_core::codec_par::color::SPC_BT709 {
                mktag(b'U', b'L', b'H', b'4')
            } else {
                mktag(b'U', b'L', b'Y', b'4')
            };
            (3, tag, mktag(b'Y', b'V', b'2', b'4'))
        } else {
            return Err(AVERROR_INVALIDDATA);
        };

        let frame_pred = self.pred;
        if frame_pred == PRED_GRADIENT {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        if !(0..=3).contains(&frame_pred) {
            return Err(-22);
        }

        let slices_opt = self.slices;
        if slices_opt > 256 {
            return Err(-22);
        }
        let (_, vshift) = chroma_shifts(pix_fmt);
        let subsampled_height = (height >> vshift) as usize;
        if slices_opt > subsampled_height {
            return Err(-22);
        }
        let slices = if slices_opt == 0 {
            let mut s = subsampled_height / 120;
            if s == 0 {
                s = 1;
            } else if s > 256 {
                s = 256;
            }
            s
        } else {
            slices_opt
        };

        let compression: i32 = 1; // COMP_HUFF
        let flags: u32 = (((slices - 1) as u32) << 24) | compression as u32;

        let mut ed = vec![0u8; 16];
        ed[0..4].copy_from_slice(&0xF000_0001u32.to_be_bytes());
        ed[4..8].copy_from_slice(&original_format.to_le_bytes());
        ed[8..12].copy_from_slice(&4u32.to_le_bytes());
        ed[12..16].copy_from_slice(&flags.to_le_bytes());

        self.extradata = ed;
        self.ctx = Some(UtEncCtx {
            planes,
            slices,
            frame_pred,
            slice_stride: (width as usize + 31) & !31,
            width,
            height,
            pix_fmt,
            codec_tag,
        });
        Ok(())
    }
}

impl Encoder for UtVideoEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init(par)?;
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let ctx = self.ctx.as_ref().ok_or(AVERROR_INVALIDDATA)?;
                let data = ut_encode_frame(ctx, f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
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
        AV_CODEC_ID_UTVIDEO
    }

    fn name(&self) -> &'static str {
        "utvideo"
    }
}

#[cfg(test)]
mod enc_tests {
    use super::*;

    fn par(pix: i32, w: i32, h: i32) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(0, AV_CODEC_ID_UTVIDEO);
        p.format = pix;
        p.width = w;
        p.height = h;
        p
    }

    #[test]
    fn rejects_gradient_prediction() {
        let mut e = UtVideoEncoder::with_options(PRED_GRADIENT, 0);
        assert_eq!(e.open(&par(AV_PIX_FMT_YUV420P, 64, 48)).unwrap_err(), rustmpeg_util::AVERROR_PATCHWELCOME);
    }

    #[test]
    fn rejects_too_many_slices() {
        let mut e = UtVideoEncoder::with_options(PRED_LEFT, 25);
        assert_eq!(e.open(&par(AV_PIX_FMT_YUV420P, 64, 48)).unwrap_err(), -22);
        let mut e = UtVideoEncoder::with_options(PRED_LEFT, 257);
        assert_eq!(e.open(&par(AV_PIX_FMT_YUV444P, 64, 48)).unwrap_err(), -22);
    }

    #[test]
    fn rejects_odd_420_and_unknown_formats() {
        let mut e = UtVideoEncoder::new();
        assert_eq!(e.open(&par(AV_PIX_FMT_YUV420P, 63, 48)).unwrap_err(), AVERROR_INVALIDDATA);
        let mut e = UtVideoEncoder::new();
        assert_eq!(e.open(&par(AV_PIX_FMT_YUV420P, 64, 47)).unwrap_err(), AVERROR_INVALIDDATA);
        let mut e = UtVideoEncoder::new();
        assert_eq!(e.open(&par(AV_PIX_FMT_YUV422P10LE, 64, 48)).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn extradata_and_tags() {
        let mut e = UtVideoEncoder::new();
        e.open(&par(AV_PIX_FMT_YUV420P, 64, 48)).unwrap();
        // version word big-endian F0 00 00 01, YV12, frame_info 4, 1 slice huff
        assert_eq!(
            e.extradata(),
            &[0xF0, 0x00, 0x00, 0x01, b'Y', b'V', b'1', b'2', 4, 0, 0, 0, 1, 0, 0, 0]
        );
        assert_eq!(e.codec_tag(), mktag(b'U', b'L', b'Y', b'0'));

        // gbrp uses the RGB original-format marker and ULRG tag
        let mut e = UtVideoEncoder::new();
        e.open(&par(AV_PIX_FMT_GBRP, 70, 48)).unwrap();
        assert_eq!(e.extradata()[4..8], [0x00, 0x00, 0x01, 0x18]);
        assert_eq!(e.codec_tag(), mktag(b'U', b'L', b'R', b'G'));

        // BT.709 colorspace selects the ULH* tag family
        let mut p = par(AV_PIX_FMT_YUV422P, 64, 48);
        p.color_space = rustmpeg_codec_core::codec_par::color::SPC_BT709;
        let mut e = UtVideoEncoder::new();
        e.open(&p).unwrap();
        assert_eq!(e.codec_tag(), mktag(b'U', b'L', b'H', b'2'));
    }

    #[test]
    fn default_slices_from_height() {
        // yuv420p: subsampled height 120 -> 1 slice, 240 -> 2, 360 -> 3
        let mut e = UtVideoEncoder::new();
        e.open(&par(AV_PIX_FMT_YUV420P, 64, 240)).unwrap();
        assert_eq!(e.extradata()[12..16], [1, 0, 0, 0]);
        let mut e = UtVideoEncoder::new();
        e.open(&par(AV_PIX_FMT_YUV420P, 64, 480)).unwrap();
        assert_eq!(e.extradata()[12..16], [1, 0, 0, 1]);
        let mut e = UtVideoEncoder::new();
        e.open(&par(AV_PIX_FMT_YUV420P, 64, 720)).unwrap();
        assert_eq!(e.extradata()[12..16], [1, 0, 0, 2]);
    }
}
