//! Fraps FPS1 decoder — port of `libavcodec/fraps.c` (release/9.1)
//! plus `huffman.c` tree builder (Fraps uses ZERO_COUNT flag).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FRAPS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn le32v(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

const HNODE: i32 = -1;

#[derive(Clone, Copy)]
struct Node {
    count: u32,
    sym: i32,
    n0: i32,
}

fn get_tree_codes(
    lens: &mut [i8; 256],
    xlat: &mut [u8; 256],
    nodes: &[Node],
    node: usize,
    pl: i8,
    pos: &mut usize,
    no_zero: bool,
) {
    let s = nodes[node].sym;
    if s != HNODE || (no_zero && nodes[node].count == 0) {
        lens[*pos] = pl;
        xlat[*pos] = s as u8;
        *pos += 1;
    } else {
        let pl1 = pl + 1;
        let n0 = nodes[node].n0 as usize;
        get_tree_codes(lens, xlat, nodes, n0, pl1, pos, no_zero);
        get_tree_codes(lens, xlat, nodes, n0 + 1, pl1, pos, no_zero);
    }
}

/// ff_huff_build_tree with Fraps' huff_cmp and ZERO_COUNT flag.
fn build_tree(counts: &[u32; 256]) -> Option<VlcTable> {
    let nb = 256usize;
    let mut nodes: Vec<Node> = vec![
        Node { count: 0, sym: 0, n0: -2 };
        nb * 2
    ];
    let mut sum: i64 = 0;
    for i in 0..nb {
        nodes[i].count = counts[i];
        nodes[i].sym = i as i32;
        nodes[i].n0 = -2;
        sum += counts[i] as i64;
    }
    if (sum >> 31) != 0 {
        return None;
    }
    nodes[..nb].sort_by(|a, b| {
        let d = (a.count as i64 - b.count as i64) * 256 + (a.sym as i64 - b.sym as i64);
        d.cmp(&0)
    });
    let mut cur_node = nb;
    nodes[nb * 2 - 1].count = 0;
    let mut i = 0usize;
    while i < nb * 2 - 1 {
        let cur_count = nodes[i].count + nodes[i + 1].count;
        let mut j = cur_node;
        while j > i + 2 {
            if cur_count >= nodes[j - 1].count {
                break;
            }
            nodes[j] = nodes[j - 1];
            j -= 1;
        }
        nodes[j].sym = HNODE;
        nodes[j].count = cur_count;
        nodes[j].n0 = i as i32;
        cur_node += 1;
        i += 2;
    }
    let mut lens = [0i8; 256];
    let mut xlat = [0u8; 256];
    let mut pos = 0usize;
    get_tree_codes(&mut lens, &mut xlat, &nodes, nb * 2 - 2, 0, &mut pos, false);
    let clens: Vec<i8> = lens[..pos].to_vec();
    let csyms: Vec<i32> = xlat[..pos].iter().map(|&s| s as i32).collect();
    VlcTable::init_from_lengths(11, &clens, Some(&csyms), 0).ok()
}

/// Fraps v2 plane: 256 LE32 counts, then bswap32'd Huffman payload.
fn fraps2_decode_plane(
    dst: &mut [u8],
    stride: usize,
    w: usize,
    h: usize,
    src: &[u8],
    uoff: bool,
    step: usize,
) -> Result<(), i32> {
    if src.len() < 1024 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut counts = [0u32; 256];
    for i in 0..256 {
        counts[i] = le32(src, i * 4);
    }
    let payload = &src[1024..];
    let vlc = build_tree(&counts).ok_or(AVERROR_INVALIDDATA)?;
    let mut tmp = payload.to_vec();
    for c in tmp.chunks_exact_mut(4) {
        c.reverse();
    }
    let mut gb = GetBitContext::init_get_bits(&tmp);
    for j in 0..h {
        let row_off = j * stride;
        let mut i = 0usize;
        while i < w * step {
            let sym = vlc.get_vlc2(&mut gb, 3);
            if sym < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut v = sym as u32;
            if j > 0 {
                v = v.wrapping_add(dst[row_off - stride + i] as u32) & 0xFF;
            } else if uoff {
                v = (v + 0x80) & 0xFF;
            }
            dst[row_off + i] = v as u8;
            if gb.bits_left() < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            i += step;
        }
    }
    Ok(())
}

#[derive(Debug)]
pub struct FrapsDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Default for FrapsDecoder {
    fn default() -> Self {
        Self { queue: VecDeque::new(), flushed: false, opened: false, width: 0, height: 0 }
    }
}

impl FrapsDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let header = le32v(data);
        let version = header & 0xFF;
        let is_pal = data[1] == 2 && version == 1;
        let header_size = if header & (1 << 30) != 0 { 8 } else { 4 } as usize;
        if version > 5 {
            return Err(-mktag(b'P', b'A', b'W', b'E'));
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let buf = &data[header_size..];
        if is_pal {
            let needed = w * h + 1024 + header_size;
            if data.len() != needed {
                return Err(AVERROR_INVALIDDATA);
            }
        } else if version < 2 {
            let mut needed = w * h * 3;
            if version == 0 {
                needed /= 2;
            }
            needed += header_size;
            if header & (1u32 << 31) != 0 {
                return Ok(None);
            }
            if data.len() != needed {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            if data.len() == 8 {
                return Ok(None);
            }
            if le32v(&buf[..4]) != mktag(b'F', b'P', b'S', b'x') as u32 || data.len() < 3 * 1024 + 24 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut offs = [0usize; 4];
            for i in 0..3 {
                offs[i] = le32(buf, 4 + i * 4) as usize;
                if offs[i] >= data.len() - header_size || (i > 0 && offs[i] <= offs[i - 1] + 1024) {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            offs[3] = data.len() - header_size;
            return self.decode_v234(buf, &offs, version, w, h);
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        match version {
            0 => {
                frame.format = 12;
                if w % 8 != 0 || h % 2 != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let cw = w / 2;
                let ch = h / 2;
                let mut planes: Vec<Vec<u8>> = vec![vec![0u8; w * h], vec![0u8; cw * ch], vec![0u8; cw * ch]];
                let mut src = buf;
                for yy in 0..h / 2 {
                    for gx in 0..w / 8 {
                        planes[0][(yy * 2) * w + gx * 8..(yy * 2) * w + gx * 8 + 4].copy_from_slice(&src[0..4]);
                        planes[0][(yy * 2) * w + gx * 8 + 4..(yy * 2) * w + gx * 8 + 8].copy_from_slice(&src[4..8]);
                        planes[0][(yy * 2 + 1) * w + gx * 8..(yy * 2 + 1) * w + gx * 8 + 4].copy_from_slice(&src[8..12]);
                        planes[0][(yy * 2 + 1) * w + gx * 8 + 4..(yy * 2 + 1) * w + gx * 8 + 8].copy_from_slice(&src[12..16]);
                        planes[1][yy * cw + gx * 4..yy * cw + gx * 4 + 4].copy_from_slice(&src[16..20]);
                        planes[2][yy * cw + gx * 4..yy * cw + gx * 4 + 4].copy_from_slice(&src[20..24]);
                        src = &src[24..];
                    }
                }
                for (i, pl) in planes.iter().enumerate() {
                    frame.buf[i] = Some(AVBuffer::from_bytes(pl));
                    frame.linesize[i] = (if i == 0 { w } else { cw }) as i32;
                }
            }
            1 => {
                if is_pal {
                    frame.format = 11;
                    let mut plane = buf[1024..].to_vec();
                    plane.resize(w * h, 0);
                    frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
                    frame.linesize[0] = w as i32;
                    let mut pal = vec![0u8; 1024];
                    for y in 0..256 {
                        let v = le32(buf, y * 4) | 0xFF000000;
                        pal[y * 4..y * 4 + 4].copy_from_slice(&v.to_le_bytes());
                    }
                    frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
                } else {
                    frame.format = 3;
                    let mut plane = vec![0u8; w * h * 3];
                    for yy in 0..h {
                        let so = yy * w * 3;
                        let doff = (h - yy - 1) * w * 3;
                        plane[doff..doff + w * 3].copy_from_slice(&buf[so..so + w * 3]);
                    }
                    frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
                    frame.linesize[0] = (w * 3) as i32;
                }
            }
            _ => unreachable!(),
        }
        Ok(Some(frame))
    }

    fn decode_v234(&mut self, buf: &[u8], offs: &[usize; 4], version: u32, w: usize, h: usize) -> Result<Option<AVFrame>, i32> {
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        match version {
            2 | 4 => {
                frame.format = 12;
                let cw = w / 2;
                let ch = h / 2;
                let mut planes: Vec<Vec<u8>> = vec![vec![0u8; w * h], vec![0u8; cw * ch], vec![0u8; cw * ch]];
                for i in 0..3 {
                    let (pw, ph) = if i == 0 { (w, h) } else { (cw, ch) };
                    let src = &buf[offs[i]..offs[i + 1]];
                    fraps2_decode_plane(&mut planes[i], pw, pw, ph, src, i > 0, 1)?;
                }
                for (i, pl) in planes.iter().enumerate() {
                    frame.buf[i] = Some(AVBuffer::from_bytes(pl));
                    frame.linesize[i] = (if i == 0 { w } else { cw }) as i32;
                }
            }
            3 | 5 => {
                frame.format = 3;
                let mut plane = vec![0u8; w * h * 3];
                for i in 0..3 {
                    let src = &buf[offs[i]..offs[i + 1]];
                    let mut chplane = vec![0u8; w * h];
                    fraps2_decode_plane(&mut chplane, w, w, h, src, false, 1)?;
                    for y in 0..h {
                        for x in 0..w {
                            plane[(h - 1 - y) * w * 3 + x * 3 + i] = chplane[y * w + x];
                        }
                    }
                }
                for j in 0..h {
                    let row = j * w * 3;
                    for x in 0..w {
                        let o = row + x * 3;
                        plane[o] = plane[o].wrapping_add(plane[o + 1]);
                        plane[o + 2] = plane[o + 2].wrapping_add(plane[o + 1]);
                    }
                }
                frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
                frame.linesize[0] = (w * 3) as i32;
            }
            _ => unreachable!(),
        }
        Ok(Some(frame))
    }
}

impl Decoder for FrapsDecoder {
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
        AV_CODEC_ID_FRAPS
    }
    fn name(&self) -> &'static str {
        "fraps"
    }
}
