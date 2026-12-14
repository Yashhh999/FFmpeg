//! MagicYUV decoder — port of `libavcodec/magicyuv.c` (release/9.1).
//! Huffman tables are built from per-plane code-length counts stored in
//! reverse order (like UtVideo's build_huff); slices decode sequentially.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MAGICYUV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn le32o(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

struct Fmt {
    pix_fmt: i32,
    planes: usize,
    hs1: i32,
    vs1: i32,
    bps: i32,
    is_rgb: bool,
}

fn fmt_of(code: u8) -> Option<Fmt> {
    // (pix_fmt, planes, hshift_cd, vshift_cd, bps); values from pixfmt.rs table
    let (pix_fmt, planes, hs, vs, bps, rgb): (i32, usize, i32, i32, i32, bool) = match code {
        0x65 => (71, 3, 0, 0, 8, true),   // GBRP
        0x66 => (111, 4, 0, 0, 8, true),  // GBRAP
        0x67 => (5, 3, 0, 0, 8, false),   // YUV444P
        0x68 => (4, 3, 1, 0, 8, false),   // YUV422P
        0x69 => (0, 3, 1, 1, 8, false),   // YUV420P
        0x6a => (79, 4, 0, 0, 8, false),  // YUVA444P
        0x6b => (8, 1, 0, 0, 8, false),   // GRAY8 (check name table)
        0x6c => (64, 3, 1, 0, 10, false), // YUV422P10LE
        0x76 => (68, 3, 0, 0, 10, false), // YUV444P10LE
        0x6d => (75, 3, 0, 0, 10, true),  // GBRP10LE
        0x6e => (163, 4, 0, 0, 10, true), // GBRAP10LE
        0x6f => (135, 3, 0, 0, 12, true), // GBRP12LE
        0x70 => (161, 4, 0, 0, 12, true), // GBRAP12LE
        0x71 => (137, 3, 0, 0, 14, true), // GBRP14LE
        0x72 => (226, 4, 0, 0, 14, true), // GBRAP14LE
        0x73 => (168, 1, 0, 0, 10, false), // GRAY10LE
        0x7b => (62, 3, 1, 1, 10, false), // YUV420P10LE
        _ => return None,
    };
    Some(Fmt { pix_fmt, planes, hs1: hs, vs1: vs, bps, is_rgb: rgb })
}

fn build_huff_vlc(len: &[u8], max: usize) -> Option<VlcTable> {
    // counts per length (1..32), suffix sums, fill he[] from the END
    // (symbols in decreasing order fill from the back), then canonical
    // assignment in he order — mirrors huff_build + ff_vlc_init_multi.
    let mut codes_pos = [0usize; 33];
    for &l in len.iter().take(max) {
        if l == 0 || l > 32 {
            return None;
        }
        codes_pos[l as usize] += 1;
    }
    for i in (1..32).rev() {
        codes_pos[i] += codes_pos[i + 1];
    }
    // he index for symbol s is placed so lengths are non-increasing;
    // canonical codes assigned in he order.
    let mut he_len = vec![0u8; max];
    let mut he_sym = vec![0u16; max];
    let mut pos = codes_pos;
    for i in (0..max).rev() {
        let l = len[i] as usize;
        pos[l] -= 1;
        he_len[pos[l]] = len[i];
        he_sym[pos[l]] = i as u16;
    }
    // ff_vlc_init_multi_from_lengths assigns canonical codes in he order
    // (descending lengths); init_from_lengths mirrors that (cf. UtVideo).
    let clens: Vec<i8> = he_len.iter().map(|&l| l as i8).collect();
    let syms: Vec<i32> = he_sym.iter().map(|&s| s as i32).collect();
    VlcTable::init_from_lengths(12, &clens, Some(&syms), 0).ok()
}

fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let t = a.min(b).max(c.min(a.max(b)));
    t
}

#[derive(Debug)]
pub struct MagicyuvDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Default for MagicyuvDecoder {
    fn default() -> Self {
        Self { queue: VecDeque::new(), flushed: false, opened: false, width: 0, height: 0 }
    }
}

struct SliceDesc {
    start: usize,
    size: usize,
}

impl MagicyuvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 36 {
            return Err(AVERROR_INVALIDDATA);
        }
        if le32(data, 0) != mktag(b'M', b'A', b'G', b'Y') as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let header_size = le32(data, 4) as usize;
        if header_size < 32 || header_size >= data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let version = data[8];
        if version != 7 {
            return Err(-mktag(b'P', b'A', b'W', b'E'));
        }
        let fmt = fmt_of(data[9]).ok_or(-mktag(b'P', b'A', b'W', b'E'))?;
        let is_rgb = fmt.is_rgb;
        let planes = fmt.planes;
        let bps = fmt.bps;
        let maxv: usize = 1usize << bps;
        let color_matrix = data[11];
        let flags = data[12];
        let interlaced = flags & 2 != 0;
        let width = le32(data, 16) as i32;
        let height = le32(data, 20) as i32;
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let slice_width = le32(data, 24);
        if slice_width as i32 != width {
            return Err(-mktag(b'P', b'A', b'W', b'E'));
        }
        let slice_height = le32(data, 28) as usize;
        if slice_height == 0 || slice_height > i32::MAX as usize - height as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        if fmt.vs1 > 0 && (slice_height & ((1usize << fmt.vs1) - 1)) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let nb_slices = (height as usize + slice_height - 1) / slice_height;
        if (slice_height >> fmt.vs1) <= interlaced as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        if interlaced {
            let rem = height as usize % slice_height;
            if rem != 0 && (rem >> fmt.vs1) < 2 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        // slice offset tables per plane at byte 36 (after trailing skip(4))
        let mut p = 36usize;
        if data.len() - p <= nb_slices * planes * 5 + 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut slices: Vec<Vec<SliceDesc>> = Vec::with_capacity(planes);
        let mut first_offset = 0usize;
        for i in 0..planes {
            let mut offset = le32(data, p) as usize;
            p += 4;
            if offset >= data.len() - header_size {
                return Err(AVERROR_INVALIDDATA);
            }
            if i == 0 {
                first_offset = offset;
            }
            let mut list: Vec<SliceDesc> = Vec::with_capacity(nb_slices);
            for _j in 0..nb_slices.saturating_sub(1) {
                let start = offset + header_size;
                let next = le32(data, p) as usize;
                p += 4;
                if next <= offset || next >= data.len() - header_size {
                    return Err(AVERROR_INVALIDDATA);
                }
                let size = next - offset;
                if size < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                list.push(SliceDesc { start, size });
                offset = next;
            }
            let start = offset + header_size;
            let size = data.len().saturating_sub(start);
            if size < 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            list.push(SliceDesc { start, size });
            slices.push(list);
        }
        if data[p] as usize != planes {
            return Err(AVERROR_INVALIDDATA);
        }
        p += 1;
        p += nb_slices * planes;
        if p > header_size + first_offset {
            return Err(AVERROR_INVALIDDATA);
        }
        let table_size = header_size + first_offset - p;
        if table_size < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let table = &data[p..p + table_size];
        // build per-plane VLCs from length-count stream
        let mut vlcs: Vec<VlcTable> = Vec::with_capacity(planes);
        {
            let mut len = vec![0u8; maxv];
            let (mut i, mut j) = (0usize, 0usize);
            let mut tp = 0usize;
            while tp < table.len() {
                let b = table[tp] & 0x80;
                let x = (table[tp] & !0x80) as usize;
                tp += 1;
                let mut l = 1usize;
                if b != 0 {
                    if tp >= table.len() {
                        break;
                    }
                    l += table[tp] as usize;
                    tp += 1;
                }
                let k = j + l;
                if k > maxv || x == 0 || x > 32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                for jj in j..k {
                    len[jj] = x as u8;
                }
                j = k;
                if j == maxv {
                    j = 0;
                    let vlc = build_huff_vlc(&len, maxv).ok_or(AVERROR_INVALIDDATA)?;
                    vlcs.push(vlc);
                    i += 1;
                    if i == planes {
                        break;
                    }
                    len.iter_mut().for_each(|v| *v = 0);
                }
            }
            if i != planes {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        // output planes
        let w = width as usize;
        let h = height as usize;
        let cw = [w, (w + (1usize << fmt.hs1) - 1) >> fmt.hs1, (w + (1usize << fmt.hs1) - 1) >> fmt.hs1, w];
        let ch = [h, (h + (1usize << fmt.vs1) - 1) >> fmt.vs1, (h + (1usize << fmt.vs1) - 1) >> fmt.vs1, h];
        let nbytes = ((bps + 7) / 8) as usize;
        let mut out: Vec<Vec<u8>> = (0..planes).map(|i| vec![0u8; cw[i] * ch[i] * nbytes]).collect();
        let maxmask: i32 = (1 << bps) - 1;
        for (j, list) in slices.iter().enumerate() {
            // decorrelate needs slice-local planes; handle after predictors below
            let _ = j;
        }
        for j in 0..nb_slices {
            for i in 0..planes {
                let sd = &slices[i][j];
                let sdata = &data[sd.start..sd.start + sd.size];
                if sdata.len() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let sflags = sdata[0];
                let pred = sdata[1];
                let sheight_full = ((slice_height + (1usize << fmt.vs1) - 1) >> if i == 1 || i == 2 { fmt.vs1 as u32 } else { 0 }) as usize;
                let _ = sheight_full;
                let vshift = if i == 1 || i == 2 { fmt.vs1 } else { 0 };
                let hshift = if i == 1 || i == 2 { fmt.hs1 } else { 0 };
                let plane_h = ((slice_height.min(h - j * slice_height) + (1usize << vshift) - 1) >> vshift) as usize;
                let plane_w = ((w + (1usize << hshift) - 1) >> hshift) as usize;
                let sheight = ((slice_height + (1usize << vshift) - 1) >> vshift) as usize;
                let stride_samples = cw[i];
                let y0 = j * sheight;
                if sflags & 1 != 0 {
                    if bps == 8 {
                        if sd.size - 2 < plane_w * plane_h {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        for row in 0..plane_h {
                            let so = 2 + row * plane_w;
                            let doff = (y0 + row) * stride_samples;
                            out[i][doff..doff + plane_w].copy_from_slice(&sdata[so..so + plane_w]);
                        }
                    } else {
                        let mut gb = GetBitContext::init_get_bits(&sdata[2..]);
                        if gb.bits_left() < bps * plane_w as i32 * plane_h as i32 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        for row in 0..plane_h {
                            for x in 0..plane_w {
                                let v = gb.get_bits(bps) as u16;
                                let doff = ((y0 + row) * stride_samples + x) * 2;
                                out[i][doff..doff + 2].copy_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                } else {
                    let mut gb = GetBitContext::init_get_bits(&sdata[2..]);
                    let vlc = &vlcs[i];
                    let getv = |gb: &mut GetBitContext| -> Result<u32, i32> {
                        let s = vlc.get_vlc2(gb, 3);
                        if s < 0 {
                            Err(AVERROR_INVALIDDATA)
                        } else {
                            Ok(s as u32)
                        }
                    };
                    if bps == 8 {
                        for row in 0..plane_h {
                            for x in 0..plane_w {
                                if gb.bits_left() <= 0 {
                                    break;
                                }
                                let v = getv(&mut gb)?;
                                out[i][(y0 + row) * stride_samples + x] = v as u8;
                            }
                        }
                    } else {
                        for row in 0..plane_h {
                            for x in 0..plane_w {
                                if gb.bits_left() <= 0 {
                                    break;
                                }
                                let v = getv(&mut gb)? as u16;
                                let doff = ((y0 + row) * stride_samples + x) * 2;
                                out[i][doff..doff + 2].copy_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                }
                // predictors on this plane slice (in-place, sample space)
                self.apply_pred(&mut out[i], cw[i], ch[i], y0, plane_w, plane_h, pred, interlaced, bps, maxmask);
            }
            if is_rgb && bps == 8 {
                let hh = slice_height.min(h - j * slice_height);
                for row in 0..hh {
                    let y = j * slice_height + row;
                    for x in 0..w {
                        let o = y * w + x;
                        let g = out[1][o] as u32;
                        out[2][o] = ((out[2][o] as u32 + g) & 0xFF) as u8;
                        out[0][o] = ((out[0][o] as u32 + g) & 0xFF) as u8;
                    }
                }
            } else if is_rgb {
                let hh = slice_height.min(h - j * slice_height);
                for row in 0..hh {
                    let y = j * slice_height + row;
                    for x in 0..w {
                        let o = (y * w + x) * 2;
                        let g = u16::from_le_bytes([out[1][o], out[1][o + 1]]) as i32;
                        let b = (u16::from_le_bytes([out[2][o], out[2][o + 1]]) as i32 + g) & maxmask;
                        let r = (u16::from_le_bytes([out[0][o], out[0][o + 1]]) as i32 + g) & maxmask;
                        out[2][o..o + 2].copy_from_slice(&(b as u16).to_le_bytes());
                        out[0][o..o + 2].copy_from_slice(&(r as u16).to_le_bytes());
                    }
                }
            }
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = fmt.pix_fmt;
        self.width = width;
        self.height = height;
        let order: Vec<usize> = if is_rgb && bps == 8 || is_rgb {
            // C swaps data[0]/data[1] for RGB (encoded G first)
            vec![1, 0, 2, 3]
        } else {
            vec![0, 1, 2, 3]
        };
        for (fi, &pi) in order.iter().enumerate().take(planes) {
            frame.buf[fi] = Some(AVBuffer::from_bytes(&out[pi]));
            frame.linesize[fi] = (cw[pi] * nbytes) as i32;
        }
        if !is_rgb {
            match color_matrix {
                2 => frame.flags |= 0x100,
                _ => {}
            }
        }
        // encode colorspace/range into flags loosely (not pixel-affecting)
        let _ = color_matrix;
        Ok(frame)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_pred(
        &self,
        plane: &mut [u8],
        pw: usize,
        _ph: usize,
        y0: usize,
        width: usize,
        height: usize,
        pred: u8,
        interlaced: bool,
        bps: i32,
        maxmask: i32,
    ) {
        let nbytes = ((bps + 7) / 8) as usize;
        let get = |plane: &[u8], x: usize, y: usize| -> i32 {
            let o = (y * pw + x) * nbytes;
            if bps == 8 {
                plane[o] as i32
            } else {
                u16::from_le_bytes([plane[o], plane[o + 1]]) as i32
            }
        };
        let set = |plane: &mut [u8], x: usize, y: usize, v: i32| {
            let o = (y * pw + x) * nbytes;
            if bps == 8 {
                plane[o] = (v & 0xFF) as u8;
            } else {
                plane[o..o + 2].copy_from_slice(&((v & 0xFFFF) as u16).to_le_bytes());
            }
        };
        let add_left = |plane: &mut [u8], y: usize, init: i32| {
            let mut left = init;
            for x in 0..width {
                left = (left + get(plane, x, y)) & maxmask;
                set(plane, x, y, left);
            }
        };
        let fake = if interlaced { 2 } else { 1 };
        // first row(s)
        add_left(plane, y0, 0);
        if interlaced && height >= 2 {
            add_left(plane, y0 + 1, 0);
        }
        let start_k = 1 + interlaced as usize;
        match pred {
            1 => {
                // LEFT
                for k in start_k..height {
                    let top0 = get(plane, 0, y0 + k - fake);
                    add_left(plane, y0 + k, top0);
                }
            }
            2 => {
                // GRADIENT
                for k in start_k..height {
                    let y = y0 + k;
                    let mut left = get(plane, 0, y - fake) + get(plane, 0, y);
                    set(plane, 0, y, left & maxmask);
                    for x in 1..width {
                        let top = get(plane, x, y - fake);
                        let lt = get(plane, x - 1, y - fake);
                        left += top - lt + get(plane, x, y);
                        set(plane, x, y, left & maxmask);
                    }
                }
            }
            3 => {
                // MEDIAN
                if start_k < height {
                    let mut left = get(plane, 0, y0 + start_k - 1);
                    let mut lefttop = left;
                    for k in start_k..height {
                        let y = y0 + k;
                        for x in 0..width {
                            let above = get(plane, x, y - fake);
                            let v = mid_pred(left, above, left + above - lefttop) + get(plane, x, y);
                            let v = v & maxmask;
                            set(plane, x, y, v);
                            lefttop = above;
                            left = v;
                        }
                        lefttop = left;
                        left = get(plane, 0, y);
                    }
                }
            }
            _ => {}
        }
    }
}

impl Decoder for MagicyuvDecoder {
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
        AV_CODEC_ID_MAGICYUV
    }
    fn name(&self) -> &'static str {
        "magicyuv"
    }
}
