//! YLC codec — port of `libavcodec/ylc.c` (YUY2 Lossless Codec decoder).
//!
//! The bitstream first carries four 256-entry code-length tables (one each
//! for Y1, U, Y2, V), each Huffman tree rebuilt per frame, followed by the
//! pixel data. Every 32-bit word of the payload is byte-swapped before the
//! bit reader sees it (`bswapdsp.bswap_buf`), hence the explicit
//! [`bswap_buf`] step.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::{VlcTable, ff_vlc_init_sparse, get_vlc2};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_YLC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUYV422;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const YLC_VLC_BITS: i32 = 10;

/// `get_unary()` from `libavcodec/unary.h`: count bits != `stop`, up to `len`.
fn get_unary(gb: &mut GetBitContext, stop: u32, len: i32) -> i32 {
    let mut i = 0;
    while i < len && gb.get_bits1() != stop {
        i += 1;
    }
    i
}

/// `ff_bswapdsp.bswap_buf()`: reverse the byte order of every 32-bit word.
fn bswap_buf(buf: &mut [u8], words: usize) {
    for w in 0..words {
        let off = w * 4;
        if off + 4 <= buf.len() {
            buf.swap(off, off + 3);
            buf.swap(off + 1, off + 2);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Node {
    sym: i16,
    count: u32,
    l: i16,
    r: i16,
}

/// `get_tree_codes()`: walk the Huffman tree, emitting inverted-prefix codes.
#[allow(clippy::too_many_arguments)]
fn get_tree_codes(
    bits: &mut [u32],
    lens: &mut [u8],
    xlat: &mut [i32],
    nodes: &[Node],
    node: usize,
    pfx: u32,
    pl: i32,
    pos: &mut usize,
) {
    let s = i32::from(nodes[node].sym);
    if s != -1 {
        let maxpl = pl.max(1);
        let mask: u64 = if maxpl >= 64 {
            u64::MAX
        } else {
            (1u64 << maxpl) - 1
        };
        bits[*pos] = ((!(pfx as u64)) & mask) as u32;
        lens[*pos] = maxpl as u8;
        xlat[*pos] = s + i32::from(pl == 0);
        *pos += 1;
    } else {
        let pfx = pfx << 1;
        let pl = pl + 1;
        get_tree_codes(
            bits,
            lens,
            xlat,
            nodes,
            nodes[node].l as usize,
            pfx,
            pl,
            pos,
        );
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

/// `build_vlc()`: build a Huffman tree from 256 symbol counts and turn it
/// into a sparse VLC table.
fn build_vlc(table: &[u32; 256]) -> Result<VlcTable, i32> {
    let mut nodes = [Node::default(); 512];
    let mut bits = [0u32; 256];
    let mut lens = [0u8; 256];
    let mut xlat = [0i32; 256];
    let mut pos = 0usize;

    for i in 0..256 {
        nodes[i].count = table[i];
        nodes[i].sym = i as i16;
        nodes[i].l = i as i16;
        nodes[i].r = i as i16;
    }

    let mut cur_node = 256usize;
    let mut j = 0i32;
    loop {
        loop {
            let mut new_node = j as usize;
            let mut first_node = cur_node;
            let mut second_node = cur_node;

            nodes[cur_node].count = u32::MAX; // (unsigned)-1

            loop {
                let val = nodes[new_node].count as i32;
                if val != 0 && (val as u32) < nodes[first_node].count {
                    if (val as u32) >= nodes[second_node].count {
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
                return Err(AVERROR_INVALIDDATA);
            }
            nodes[cur_node].count = nd + st;
            nodes[cur_node].sym = -1;
            nodes[cur_node].l = first_node as i16;
            nodes[cur_node].r = second_node as i16;
            cur_node += 1;
        }
        j += 1;
        if cur_node - 256 != j as usize {
            break;
        }
    }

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

    ff_vlc_init_sparse(YLC_VLC_BITS, &lens[..pos], &bits[..pos], Some(&xlat[..pos]))
}

const TABLE_Y1: [u8; 226] = [
    0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE,
    0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE,
    0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
    0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
    0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
    0x02, 0x00,
];

const TABLE_U: [u8; 226] = [
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x00,
];

const TABLE_Y2: [u8; 226] = [
    0xFC, 0xFC, 0xFC, 0xFD, 0xFD, 0xFD, 0xFE, 0xFE, 0xFE, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0xFC,
    0xFC, 0xFC, 0xFD, 0xFD, 0xFD, 0xFE, 0xFE, 0xFE, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0xFC, 0xFC,
    0xFC, 0xFD, 0xFD, 0xFD, 0xFE, 0xFE, 0xFE, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0xFD, 0xFD, 0xFD,
    0xFE, 0xFE, 0xFE, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0xFD, 0xFD, 0xFD, 0xFE,
    0xFE, 0xFE, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0xFD, 0xFD, 0xFD, 0xFE, 0xFE,
    0xFE, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0xFE, 0xFE, 0xFE, 0xFF, 0xFF, 0xFF,
    0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0xFE, 0xFE, 0xFE, 0xFF, 0xFF, 0xFF, 0x00,
    0x00, 0x00, 0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0xFE, 0xFE, 0xFE, 0xFF, 0xFF, 0xFF, 0x00, 0x00,
    0x00, 0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01,
    0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x02,
    0x02, 0x02, 0x03, 0x03, 0x03, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x02, 0x02,
    0x02, 0x03, 0x03, 0x03, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03,
    0x04, 0x04, 0x04, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x04,
    0x04, 0x04, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x04, 0x04,
    0x04, 0x00,
];

const TABLE_V: [u8; 226] = [
    0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF,
    0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00,
    0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01,
    0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF,
    0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00,
    0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01,
    0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF,
    0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00,
    0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01,
    0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF,
    0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00,
    0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01,
    0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF,
    0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0x00,
    0x01, 0x00,
];

/// YLC decoder.
#[derive(Debug)]
pub struct YlcDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Default for YlcDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
        }
    }
}

impl YlcDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let width = self.width;
        let height = self.height;
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let width = width as usize;
        let height = height as usize;

        if data.len() <= 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        if &data[0..4] != b"YLC0" || data[4..8] != [0, 0, 0, 0] {
            return Err(AVERROR_INVALIDDATA);
        }

        let toffset = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        if toffset < 16 || toffset >= data.len() {
            return Err(AVERROR_INVALIDDATA);
        }

        let boffset = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        if toffset >= boffset || boffset >= data.len() {
            return Err(AVERROR_INVALIDDATA);
        }

        // av_fast_malloc(&s->buffer, ...) size:
        //   FFMAX(boffset - toffset, avpkt->size - boffset) + padding.
        // The two uses of the buffer are sequential, so size it for the
        // larger of the two payloads.
        let max_len = (boffset - toffset).max(data.len() - boffset);

        // --- first payload: the four code tables -------------------------
        let mut buffer = vec![0u8; max_len + 64];
        buffer[..boffset - toffset].copy_from_slice(&data[toffset..boffset]);
        bswap_buf(&mut buffer, (boffset - toffset + 3) >> 2);
        let mut gb = GetBitContext::init_get_bits(&buffer[..boffset - toffset]);

        let mut vlc: [Option<VlcTable>; 4] = [None, None, None, None];
        for slot in &mut vlc {
            let mut table = [0u32; 256];
            for entry in &mut table {
                let len = get_unary(&mut gb, 1, 31);
                let val = if len == 0 {
                    0u32
                } else {
                    ((1u32 << len) - 1).wrapping_add(gb.get_bits_long(len))
                };
                *entry = val;
            }
            *slot = Some(build_vlc(&table)?);
        }
        let vlc: [VlcTable; 4] = vlc.map(|t| t.expect("all four tables built"));

        // --- second payload: pixel data ----------------------------------
        buffer[..data.len() - boffset].copy_from_slice(&data[boffset..]);
        for b in &mut buffer[data.len() - boffset..] {
            *b = 0;
        }
        bswap_buf(&mut buffer, (data.len() - boffset) >> 2);
        let mut gb = GetBitContext::init_get_bits(&buffer[..data.len() - boffset]);

        let row_bytes = width * 2;
        let mut dst = vec![0u8; row_bytes * height];

        let mut x = 0usize;
        let mut y = 0usize;
        while y < height {
            while x < row_bytes && y < height {
                if gb.bits_left() <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let row = y * row_bytes;
                if gb.get_bits1() != 0 {
                    let val = get_vlc2(&vlc[0], &mut gb, 3);
                    if val < 0 {
                        return Err(AVERROR_INVALIDDATA);
                    } else if val < 0xE1 {
                        let val = val as usize;
                        // The C writes 4 bytes unconditionally; for odd
                        // widths the tail spills into the next row of the
                        // contiguous plane, which we mirror here.
                        store(&mut dst, row + x, TABLE_Y1[val]);
                        store(&mut dst, row + x + 1, TABLE_U[val]);
                        store(&mut dst, row + x + 2, TABLE_Y2[val]);
                        store(&mut dst, row + x + 3, TABLE_V[val]);
                        x += 4;
                    } else {
                        let incr = (val as usize - 0xDF) * 4;
                        if x + incr >= row_bytes {
                            let iy = (x + incr) / row_bytes;
                            x = (x + incr) % row_bytes;
                            y += iy;
                            // `dst += iy * linesize` is implicit in `row`.
                        } else {
                            x += incr;
                        }
                    }
                } else {
                    let y1 = get_vlc2(&vlc[1], &mut gb, 3);
                    let u = get_vlc2(&vlc[2], &mut gb, 3);
                    let y2 = get_vlc2(&vlc[1], &mut gb, 3);
                    let v = get_vlc2(&vlc[3], &mut gb, 3);
                    if y1 < 0 || y2 < 0 || u < 0 || v < 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    store(&mut dst, row + x, y1 as u8);
                    store(&mut dst, row + x + 1, u as u8);
                    store(&mut dst, row + x + 2, (y1 as u8).wrapping_add(y2 as u8));
                    store(&mut dst, row + x + 3, v as u8);
                    x += 4;
                }
            }
            if y < height {
                y += 1;
            }
            x = 0;
        }

        // --- delta reconstruction ---------------------------------------
        let mut l = [128i32; 4];
        let mut tl = [128i32; 4];

        let row0 = 0usize;
        for x in (0..row_bytes).step_by(4) {
            if x >= row_bytes {
                break;
            }
            let cur = dst[row0 + x] as i32;
            delta_store(&mut dst, row0 + x, cur + l[0]);
            let v = dst[row0 + x + 2] as i32 + l[0];
            l[0] = v;
            delta_store(&mut dst, row0 + x + 2, v);
            l[1] = dst[row0 + x + 1] as i32 + l[1];
            delta_store(&mut dst, row0 + x + 1, l[1]);
            l[2] = dst[row0 + x + 3] as i32 + l[2];
            delta_store(&mut dst, row0 + x + 3, l[2]);
        }

        for y in 1..height {
            let row = y * row_bytes;
            let prev = row - row_bytes;
            let mut x = 0usize;
            while x < row_bytes {
                let p0 = dst[prev + x] as i32;
                let p1 = dst[prev + x + 1] as i32;
                let p2 = dst[prev + x + 2] as i32;
                let p3 = dst[prev + x + 3] as i32;

                let cur = dst[row + x] as i32;
                delta_store(&mut dst, row + x, cur + l[0] + p0 - tl[0]);
                let v = dst[row + x + 2] as i32 + l[0] + p2 - tl[0];
                l[0] = v;
                delta_store(&mut dst, row + x + 2, v);
                tl[0] = p2;
                l[1] = dst[row + x + 1] as i32 + l[1] + p1 - tl[1];
                delta_store(&mut dst, row + x + 1, l[1]);
                tl[1] = p1;
                l[2] = dst[row + x + 3] as i32 + l[2] + p3 - tl[2];
                delta_store(&mut dst, row + x + 3, l[2]);
                tl[2] = p3;
                x += 4;
            }
        }

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUYV422;
        frame.width = width as i32;
        frame.height = height as i32;
        frame.linesize[0] = row_bytes as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&dst));
        Ok(frame)
    }
}

/// `dst[i] = v` with C `uint8_t` truncation; out-of-range writes (past the
/// last row) are dropped exactly like they would land in padding in C.
fn delta_store(dst: &mut [u8], i: usize, v: i32) {
    if let Some(slot) = dst.get_mut(i) {
        *slot = v as u8;
    }
}

/// Bounds-checked byte store for the pixel loop (C writes raw pointers).
fn store(dst: &mut [u8], i: usize, v: u8) {
    if let Some(slot) = dst.get_mut(i) {
        *slot = v;
    }
}

impl Decoder for YlcDecoder {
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

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_YLC
    }

    fn name(&self) -> &'static str {
        "ylc"
    }
}
