//! id Quake II CIN video decoder - port of `libavcodec/idcinvideo.c`.
//!
//! The demuxer hands the decoder the 256-entry Huffman histogram table
//! (64 KiB of extradata). Each of the 256 histograms is turned into a
//! binary tree; pixel decoding walks the tree selected by the previously
//! decoded symbol, consuming bits LSB-first from the packet.
//!
//! Output is PAL8: the index plane plus a palette taken from
//! `AV_PKT_DATA_PALETTE` side data when present.
//!
//! Limits: the C decoder trusts the Huffman trees built from extradata;
//! the port bounds-checks node walks and returns -1 instead of reading
//! out of bounds. A missing/short packet is a decode error (-1), exactly
//! like C.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_IDCIN;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF};
use std::collections::VecDeque;

const HUFFMAN_TABLE_SIZE: usize = 64 * 1024;
const HUF_TOKENS: usize = 256;

/// `AV_PKT_DATA_PALETTE`.
const AV_PKT_DATA_PALETTE: i32 = 0;
/// `AVPALETTE_SIZE`.
const AVPALETTE_SIZE: usize = 1024;

/// `struct hnode`.
#[derive(Clone, Copy, Default, Debug)]
struct HNode {
    count: i32,
    used: bool,
    children: [i32; 2],
}

/// Find the lowest probability unused node and mark it used.
fn huff_smallest_node(hnodes: &mut [HNode], num_hnodes: usize) -> i32 {
    let mut best = 99_999_999i32;
    let mut best_node = -1i32;
    for i in 0..num_hnodes {
        if hnodes[i].used {
            continue;
        }
        if hnodes[i].count == 0 {
            continue;
        }
        if hnodes[i].count < best {
            best = hnodes[i].count;
            best_node = i as i32;
        }
    }
    if best_node == -1 {
        return -1;
    }
    hnodes[best_node as usize].used = true;
    best_node
}

fn huff_build_tree(nodes: &mut [HNode; HUF_TOKENS * 2]) -> i32 {
    let mut num_hnodes = HUF_TOKENS;
    for n in nodes.iter_mut() {
        n.used = false;
    }

    loop {
        let idx = num_hnodes;
        let c0 = huff_smallest_node(&mut nodes[..], num_hnodes);
        nodes[idx].children[0] = c0;
        if c0 == -1 {
            break;
        }
        let c1 = huff_smallest_node(&mut nodes[..], num_hnodes);
        nodes[idx].children[1] = c1;
        if c1 == -1 {
            break;
        }
        nodes[idx].count = nodes[c0 as usize].count + nodes[c1 as usize].count;
        num_hnodes += 1;
    }

    (num_hnodes - 1) as i32
}

/// `IdcinContext`.
#[derive(Debug)]
pub struct IdcinDecoder {
    width: usize,
    height: usize,
    huff_nodes: Vec<[HNode; HUF_TOKENS * 2]>,
    num_huff_nodes: [i32; 256],
    pal: [u32; 256],
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for IdcinDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl IdcinDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            huff_nodes: Vec::new(),
            num_huff_nodes: [0; 256],
            pal: [0; 256],
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `idcin_decode_vlcs`.
    fn decode_vlcs(&mut self, buf: &[u8], plane: &mut [u8]) -> Result<(), i32> {
        let width = self.width;
        let height = self.height;
        let mut prev = 0usize;
        let mut v = 0u8;
        let mut bit_pos = 0i32;
        let mut dat_pos = 0usize;

        for y in 0..height {
            for x in 0..width {
                let hnodes = &self.huff_nodes[prev];
                let mut node_num = self.num_huff_nodes[prev];

                while node_num >= HUF_TOKENS as i32 {
                    if bit_pos == 0 {
                        if dat_pos >= buf.len() {
                            return Err(-1);
                        }
                        bit_pos = 8;
                        v = buf[dat_pos];
                        dat_pos += 1;
                    }
                    let child = hnodes
                        .get(node_num as usize)
                        .map(|n| n.children[(v & 0x01) as usize])
                        .unwrap_or(-1);
                    node_num = child;
                    v >>= 1;
                    bit_pos -= 1;
                }

                plane[y * width + x] = node_num as u8;
                // C: prev = node_num; a negative value would index out of
                // bounds there (UB), so fail cleanly instead.
                if !(0..256).contains(&node_num) {
                    return Err(-1);
                }
                prev = node_num as usize;
            }
        }

        Ok(())
    }

    fn decode_frame(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let mut plane = vec![0u8; self.width * self.height];
        self.decode_vlcs(pkt.data(), &mut plane)?;

        // ff_copy_palette(s->pal, avpkt, avctx)
        for (ty, bytes) in &pkt.side_data {
            if *ty == AV_PKT_DATA_PALETTE && bytes.len() == AVPALETTE_SIZE {
                for i in 0..256 {
                    self.pal[i] = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                }
                break;
            }
        }

        let mut frame = AVFrame::new();
        frame.width = self.width as i32;
        frame.height = self.height as i32;
        frame.format = AV_PIX_FMT_PAL8;
        frame.linesize[0] = self.width as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        let mut pal = Vec::with_capacity(AVPALETTE_SIZE);
        for v in self.pal {
            pal.extend_from_slice(&v.to_le_bytes());
        }
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        Ok(frame)
    }
}

impl Decoder for IdcinDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(-1);
        }
        if par.extradata.len() != HUFFMAN_TABLE_SIZE {
            // C: return -1 (not AVERROR_INVALIDDATA).
            return Err(-1);
        }
        self.width = par.width as usize;
        self.height = par.height as usize;
        self.huff_nodes = vec![[HNode::default(); HUF_TOKENS * 2]; 256];
        for i in 0..256 {
            for j in 0..HUF_TOKENS {
                self.huff_nodes[i][j].count = par.extradata[i * HUF_TOKENS + j] as i32;
            }
            self.num_huff_nodes[i] = huff_build_tree(&mut self.huff_nodes[i]);
        }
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
                    return Err(-1);
                }
                let f = self.decode_frame(pkt)?;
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
        AV_CODEC_ID_IDCIN
    }

    fn name(&self) -> &'static str {
        "idcinvideo"
    }
}
