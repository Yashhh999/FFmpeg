//! MVHA codec — port of `libavcodec/mvha.c` (MidiVid Archive Codec).
//!
//! Two packet types, both YUV422P:
//! * `LZYV` (tag read big-endian, see [`tag`]): a zlib stream of rows inflated
//!   bottom-up per plane, each row exactly `width >> (plane > 0)` bytes
//!   (missing bytes are zero-filled, as upstream does after every partial
//!   inflate).
//! * `HUFY`: a per-packet Huffman table (probabilities coded in 3 or 12 bits)
//!   followed by one VLC-coded symbol per output byte, then the lossless
//!   left/median prediction pass.
//!
//! The VLC tree construction (`build_vlc` + `get_tree_codes`) is ported
//! literally, including its specific tie-breaking order, because the code
//! assignment depends on it.

use crate::inflate_safe::inflate_raw_partial_bounded;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::{ff_vlc_init_sparse, VlcTable};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MVHA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `MKTAG()` is little-endian while the packet tag is read big-endian, exactly
/// like upstream (`AV_RB32` compared against `MKTAG`).
const fn tag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

const LZYV: u32 = tag(b'L', b'Z', b'Y', b'V');
const HUFY: u32 = tag(b'H', b'U', b'F', b'Y');

/// Huffman node (`Node` in C).
#[derive(Clone, Copy, Default)]
struct Node {
    sym: i16,
    l: i16,
    r: i16,
    count: u32,
}

fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let (max2, min2) = if a >= b { (a, b) } else { (b, a) };
    let m = if c >= max2 { max2 } else { c };
    if m >= min2 { m } else { min2 }
}

fn add_left_pred_inplace(row: &mut [u8], w: usize, mut acc: i32) -> i32 {
    for v in row.iter_mut().take(w) {
        acc = acc.wrapping_add(i32::from(*v));
        *v = acc as u8;
    }
    acc
}

fn add_median_pred_inplace(
    row: &mut [u8],
    src1: &[u8],
    w: usize,
    left: &mut i32,
    left_top: &mut i32,
) {
    let mut l = *left as u8;
    let mut lt = *left_top as u8;
    for i in 0..w {
        let diff = row[i];
        l = (mid_pred(
            i32::from(l),
            i32::from(src1[i]),
            (i32::from(l) + i32::from(src1[i]) - i32::from(lt)) & 0xFF,
        ) as u8)
            .wrapping_add(diff);
        lt = src1[i];
        row[i] = l;
    }
    *left = i32::from(l);
    *left_top = i32::from(lt);
}

/// `get_tree_codes()`: walk the tree, emitting inverted-prefix codes.
fn get_tree_codes(
    bits: &mut [u32; 256],
    lens: &mut [u8; 256],
    xlat: &mut [u8; 256],
    nodes: &[Node],
    node: usize,
    pfx: u32,
    pl: i32,
    pos: &mut usize,
) {
    let s = nodes[node].sym;
    if s != -1 {
        let maxpl = pl.max(1);
        let mask: u64 = if maxpl >= 64 {
            u64::MAX
        } else {
            (1u64 << maxpl) - 1
        };
        bits[*pos] = ((!(pfx) as u64) & mask) as u32;
        lens[*pos] = maxpl.min(255) as u8;
        xlat[*pos] = (s as u8).wrapping_add(u8::from(pl == 0));
        *pos += 1;
    } else {
        let pfx = pfx << 1;
        let pl = pl + 1;
        get_tree_codes(bits, lens, xlat, nodes, nodes[node].l as usize, pfx, pl, pos);
        get_tree_codes(
            bits,
            lens,
            xlat,
            nodes,
            nodes[node].r as usize,
            pfx | 1,
            pl,
            pos,
        );
    }
}

/// Build the per-packet Huffman VLC table from `symb`/`prob`.
fn build_vlc(
    nb_symbols: usize,
    symb: &[u8; 256],
    prob: &[u32; 256],
) -> Result<VlcTable, i32> {
    let mut nodes = [Node::default(); 512];
    let mut cur_node = nb_symbols;
    let mut j = 0usize;

    for i in 0..nb_symbols {
        nodes[i].count = prob[i];
        nodes[i].sym = i16::from(symb[i]);
        nodes[i].l = i as i16;
        nodes[i].r = i as i16;
    }

    loop {
        loop {
            let mut new_node = j;
            let mut first_node = cur_node;
            let mut second_node = cur_node;
            nodes[cur_node].count = u32::MAX; // (uint32_t)-1

            loop {
                let val = nodes[new_node].count;
                if val != 0 && val < nodes[first_node].count {
                    if val >= nodes[second_node].count {
                        first_node = new_node;
                    } else {
                        first_node = second_node;
                        second_node = new_node;
                    }
                }
                new_node += 1;
                if new_node == cur_node {
                    break;
                }
            }

            if first_node == cur_node {
                break;
            }

            let nd = nodes[second_node].count;
            let st = nodes[first_node].count;
            nodes[second_node].count = 0;
            nodes[first_node].count = 0;
            if nd >= u32::MAX - st {
                return Err(AVERROR_INVALIDDATA); // count overflow
            }
            nodes[cur_node].count = nd + st;
            nodes[cur_node].sym = -1;
            nodes[cur_node].l = first_node as i16;
            nodes[cur_node].r = second_node as i16;
            cur_node += 1;
        }
        j += 1;
        if cur_node - nb_symbols != j {
            break;
        }
    }

    let mut bits = [0u32; 256];
    let mut lens = [0u8; 256];
    let mut xlat = [0u8; 256];
    let mut pos = 0usize;
    get_tree_codes(
        &mut bits,
        &mut lens,
        &mut xlat,
        &nodes,
        cur_node - 1,
        0,
        0,
        &mut pos,
    );

    let symbols: Vec<i32> = xlat[..pos].iter().map(|&x| i32::from(x)).collect();
    ff_vlc_init_sparse(12, &lens[..pos], &bits[..pos], Some(&symbols))
}

/// MVHA decoder.
#[derive(Debug)]
pub struct MvhaDecoder {
    width: i32,
    height: i32,
    opened: bool,
    flushed: bool,
    queue: VecDeque<AVFrame>,
}

impl Default for MvhaDecoder {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            opened: false,
            flushed: false,
            queue: VecDeque::new(),
        }
    }
}

/// `av_frame_get_buffer` alignment (32 bytes).
fn align32(v: usize) -> usize {
    (v + 31) & !31
}

struct Yuv422pFrame {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    ls_y: usize,
    ls_u: usize,
}

impl Yuv422pFrame {
    fn new(width: usize, height: usize) -> Self {
        let ls_y = align32(width);
        let ls_u = align32((width + 1) / 2);
        Self {
            y: vec![0u8; ls_y * height],
            u: vec![0u8; ls_u * height],
            v: vec![0u8; ls_u * height],
            ls_y,
            ls_u,
        }
    }

    fn plane_mut(&mut self, p: usize) -> &mut [u8] {
        match p {
            0 => &mut self.y,
            1 => &mut self.u,
            _ => &mut self.v,
        }
    }
}

impl MvhaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_lzyv(&self, data: &[u8], pkt_size: usize) -> Result<AVFrame, i32> {
        let width = self.width.max(0) as usize;
        let height = self.height.max(0) as usize;
        let mut frame = Yuv422pFrame::new(width, height);

        // inflateReset + inflate per row with Z_SYNC_FLUSH; a partial row is
        // zero-filled by upstream. The zlib header is validated once and the
        // deflate stream is inflated with an output cap equal to the total row
        // bytes, so a truncated stream always terminates.
        let payload = data.get(8..pkt_size).unwrap_or(&[]);
        let total_rows: usize = (0..3)
            .map(|p| (width >> usize::from(p > 0)).saturating_mul(height))
            .sum();
        let out = if payload.len() >= 2 && {
            let (cmf, flg) = (payload[0], payload[1]);
            (u16::from(cmf) * 256 + u16::from(flg)) % 31 == 0 && cmf & 0x0F == 8 && (cmf >> 4) <= 7
        } {
            inflate_raw_partial_bounded(&payload[2..], total_rows)
        } else {
            return Err(rustmpeg_util::error::AVERROR_EXTERNAL);
        };

        let mut pos = 0usize;
        for p in 0..3 {
            let roww = width >> usize::from(p > 0);
            let ls = if p == 0 {
                frame.ls_y
            } else {
                frame.ls_u
            };
            let plane = frame.plane_mut(p);
            for y in 0..height {
                let dst = (height - 1 - y) * ls;
                let avail = out.len().saturating_sub(pos).min(roww);
                if avail > 0 {
                    plane[dst..dst + avail].copy_from_slice(&out[pos..pos + avail]);
                }
                for b in &mut plane[dst + avail..dst + roww] {
                    *b = 0;
                }
                pos = pos.saturating_add(roww);
            }
        }

        apply_prediction(&mut frame, width, height);

        Ok(build_frame(
            &frame.y, &frame.u, &frame.v, frame.ls_y, frame.ls_u, self.width, self.height,
        ))
    }

    fn decode_hufy(&mut self, data: &[u8], pkt_size: usize) -> Result<AVFrame, i32> {
        let width = self.width.max(0) as usize;
        let height = self.height.max(0) as usize;
        let mut frame = Yuv422pFrame::new(width, height);

        let mut gb = GetBitContext::init_get_bits(data.get(8..pkt_size).unwrap_or(&[]));
        gb.skip_bits(24);
        let first_symbol = gb.get_bits(8) as u8;
        let nb_symbols = gb.get_bits(8) as usize + 1;

        let mut symb = [0u8; 256];
        let mut prob = [0u32; 256];
        let mut symbol = first_symbol;
        let mut i = 0usize;
        while i < nb_symbols {
            if gb.bits_left() < 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            let p = if gb.get_bits1() != 0 {
                gb.get_bits(12)
            } else {
                gb.get_bits(3)
            };
            if p != 0 {
                symb[i] = symbol;
                prob[i] = p;
                i += 1;
            }
            symbol = symbol.wrapping_add(1);
        }

        if (gb.bits_left() as i64) < height as i64 * width as i64 {
            return Err(AVERROR_INVALIDDATA);
        }

        let vlc = build_vlc(nb_symbols, &symb, &prob)?;

        for p in 0..3 {
            let w = width >> usize::from(p > 0);
            let ls = if p == 0 {
                frame.ls_y
            } else {
                frame.ls_u
            };
            let plane = frame.plane_mut(p);
            for y in 0..height {
                if gb.bits_left() < w as i32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let dst = (height - 1 - y) * ls;
                for x in 0..w {
                    let v = vlc.get_vlc2(&mut gb, 3);
                    if v < 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    plane[dst + x] = v as u8;
                }
            }
        }

        apply_prediction(&mut frame, width, height);

        Ok(build_frame(
            &frame.y, &frame.u, &frame.v, frame.ls_y, frame.ls_u, self.width, self.height,
        ))
    }

    fn decode_packet(&mut self, pkt: &[u8]) -> Result<AVFrame, i32> {
        if pkt.len() <= 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ty = u32::from_be_bytes([pkt[0], pkt[1], pkt[2], pkt[3]]);
        let size = u32::from_le_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]);
        if size < 1 || size as usize >= pkt.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        if ty == LZYV {
            self.decode_lzyv(pkt, pkt.len())
        } else if ty == HUFY {
            self.decode_hufy(pkt, pkt.len())
        } else {
            Err(AVERROR_INVALIDDATA)
        }
    }
}

/// The shared lossless prediction pass (`add_left_pred` on the bottom row,
/// then `add_median_pred` row by row upwards) applied to all three planes of
/// both packet types.
fn apply_prediction(frame: &mut Yuv422pFrame, width: usize, height: usize) {
    for p in 0..3 {
        let w = width >> usize::from(p > 0);
        let ls = if p == 0 { frame.ls_y } else { frame.ls_u };
        let plane = frame.plane_mut(p);
        let mut dst = height.saturating_sub(1) * ls;
        add_left_pred_inplace(&mut plane[dst..], w, 0);
        if height > 1 {
            dst -= ls;
            let mut left_top = i32::from(plane[dst]);
            let mut left = left_top;
            for _y in 1..height {
                let below = dst + ls;
                let (row, rest) = plane.split_at_mut(below);
                let cur = &mut row[dst..];
                let src1 = &rest[..w];
                add_median_pred_inplace(cur, src1, w, &mut left, &mut left_top);
                left_top = i32::from(plane[dst]);
                left = left_top;
                dst = dst.saturating_sub(ls);
            }
        }
    }
}

fn build_frame(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    ls_y: usize,
    ls_u: usize,
    width: i32,
    height: i32,
) -> AVFrame {    let mut frame = AVFrame::new();
    frame.format = AV_PIX_FMT_YUV422P;
    frame.width = width;
    frame.height = height;
    frame.linesize[0] = ls_y as i32;
    frame.linesize[1] = ls_u as i32;
    frame.linesize[2] = ls_u as i32;
    frame.buf[0] = Some(AVBuffer::from_bytes(y));
    frame.buf[1] = Some(AVBuffer::from_bytes(u));
    frame.buf[2] = Some(AVBuffer::from_bytes(v));
    frame.pict_type = 1;
    frame
}

impl Decoder for MvhaDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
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
                let frame = self.decode_packet(pkt.data())?;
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
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MVHA
    }

    fn name(&self) -> &'static str {
        "mvha"
    }
}
