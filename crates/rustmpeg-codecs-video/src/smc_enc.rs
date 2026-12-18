//! QuickTime Graphics (SMC) encoder - literal port of
//! `libavcodec/smcenc.c` (FFmpeg release/9.1).
//!
//! `CODEC_PIXFMTS(AV_PIX_FMT_PAL8)`. The encoder is stateful: the colour pair /
//! quad / octet caches and the previous frame persist across packets, and the
//! frame is a keyframe when `gop_size == 0`, on the first frame, or every
//! `gop_size` frames (`AVCodecContext.gop_size`, default 12). Each packet is
//! `00 <24-bit BE size>` followed by the block stream; the palette is carried
//! as `AV_PKT_DATA_PALETTE` side data (not part of the packet payload).
//!
//! Block opcodes: mono, 2/4/8-colour cached and uncached, raw 4x4, and intra
//! (17/18) / inter (19/20) skip runs. Upstream pointer arithmetic is preserved
//! literally; all plane reads are bounds-checked (missing bytes read as 0).
//! A missing or short palette plane returns `AVERROR_INVALIDDATA` where C
//! would copy `frame->data[1]` unconditionally.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SMC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket, pkt_flag};
use std::collections::VecDeque;

const CPAIR: usize = 2;
const CQUAD: usize = 4;
const COCTET: usize = 8;
const COLORS_PER_TABLE: usize = 256;

/// `AV_PKT_DATA_PALETTE`.
pub const AV_PKT_DATA_PALETTE: i32 = 0;
/// `AVPALETTE_SIZE`.
pub const AVPALETTE_SIZE: usize = 1024;

/// Cursor mirroring `pixel_ptr` / `row_ptr` / `cur_x` / `cur_y`.
#[derive(Clone, Copy, Debug, Default)]
struct Walk {
    pixel: usize,
    row: usize,
    x: i32,
    y: i32,
}

impl Walk {
    /// `ADVANCE_BLOCK(pixel_ptr, row_ptr, n)`.
    fn advance(&mut self, width: i32, stride: usize, n: i32) {
        for _ in 0..n {
            self.pixel += 4;
            self.x += 4;
            if self.pixel - self.row >= width as usize {
                self.row += stride * 4;
                self.pixel = self.row;
                self.y += 4;
                self.x = 0;
            }
        }
    }
}

/// `memcmp` over `y_size` rows of `x_size` bytes.
fn block_diff(
    a: &[u8],
    ao: usize,
    b: &[u8],
    bo: usize,
    stride: usize,
    x_size: usize,
    y_size: usize,
) -> bool {
    for y in 0..y_size {
        for x in 0..x_size {
            let av = a.get(ao + y * stride + x).copied().unwrap_or(0);
            let bv = b.get(bo + y * stride + x).copied().unwrap_or(0);
            if av != bv {
                return true;
            }
        }
    }
    false
}

/// `count_distinct_items`.
fn count_distinct(block_values: &[u8], distinct_values: &mut [u8; 16], size: usize) -> i32 {
    let mut n = 1usize;
    distinct_values[0] = block_values[0];
    for i in 1..size {
        if block_values[i] != block_values[i - 1] {
            distinct_values[n] = block_values[i];
            n += 1;
        }
    }
    n as i32
}

/// SMC encoder (`ff_smc_encoder`).
#[derive(Debug)]
pub struct SmcEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    /// `avctx->gop_size` (default 12).
    pub gop_size: i32,
    /// `avctx->frame_num`.
    frame_num: i64,
    prev_frame: Option<AVFrame>,
    mono_value: u8,
    nb_distinct: i32,
    next_nb_distinct: i32,
    distinct_values: [u8; 16],
    next_distinct_values: [u8; 16],
    color_pairs: [[u8; CPAIR]; COLORS_PER_TABLE],
    color_quads: [[u8; CQUAD]; COLORS_PER_TABLE],
    color_octets: [[u8; COCTET]; COLORS_PER_TABLE],
    key_frame: bool,
}

impl Default for SmcEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            gop_size: 12,
            frame_num: 0,
            prev_frame: None,
            mono_value: 0,
            nb_distinct: 0,
            next_nb_distinct: 0,
            distinct_values: [0; 16],
            next_distinct_values: [0; 16],
            color_pairs: [[0; CPAIR]; COLORS_PER_TABLE],
            color_quads: [[0; CQUAD]; COLORS_PER_TABLE],
            color_octets: [[0; COCTET]; COLORS_PER_TABLE],
            key_frame: false,
        }
    }
}

impl SmcEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Encoder with an explicit `gop_size`.
    #[must_use]
    pub fn with_gop_size(gop_size: i32) -> Self {
        Self {
            gop_size,
            ..Self::default()
        }
    }

    fn cache_pair(&self, i: usize, x: usize) -> bool {
        self.color_pairs[i][0] == self.distinct_values[x]
            || self.color_pairs[i][1] == self.distinct_values[x]
    }

    fn cache_quad(&self, i: usize, x: usize) -> bool {
        (0..CQUAD).any(|k| self.color_quads[i][k] == self.distinct_values[x])
    }

    fn cache_octet(&self, i: usize, x: usize) -> bool {
        (0..COCTET).any(|k| self.color_octets[i][k] == self.distinct_values[x])
    }

    fn put_be16(out: &mut Vec<u8>, v: u16) {
        out.extend_from_slice(&v.to_be_bytes());
    }

    fn put_be32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_be_bytes());
    }

    /// `smc_encode_stream`.
    fn encode_stream(&mut self, frame: &AVFrame, out: &mut Vec<u8>) -> Result<(), i32> {
        let src = frame.plane(0);
        if frame.linesize[0] <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let stride = frame.linesize[0] as usize;
        let width = self.width;
        let height = self.height;
        let prev: Option<(Vec<u8>, usize)> = match &self.prev_frame {
            Some(f) => {
                if f.linesize[0] <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                Some((f.plane(0).to_vec(), f.linesize[0] as usize))
            }
            None => None,
        };
        let prev_pixels: Option<(&[u8], usize)> = prev.as_ref().map(|(p, s)| (p.as_slice(), *s));

        let total_blocks = (((width + 3) / 4) as i64 * ((height + 3) / 4) as i64) as i32;
        let mut block_counter = 0i32;
        let mut color_pair_index = 0usize;
        let mut color_quad_index = 0usize;
        let mut color_octet_index = 0usize;
        let mut walk = Walk::default();

        while block_counter < total_blocks {
            let xpixel_ptr = walk.pixel;
            let xrow_ptr = walk.row;
            let mut intra_skip_blocks = 0i32;
            let mut inter_skip_blocks = 0i32;
            let mut coded_distinct = 0i32;
            let mut coded_blocks = 0i32;
            let frame_y = walk.y;
            let frame_x = walk.x;

            while prev_pixels.is_some()
                && !self.key_frame
                && block_counter + inter_skip_blocks < total_blocks
            {
                let y_size = 4.min(height - walk.y) as usize;
                let x_size = 4.min(width - walk.x) as usize;
                let (pp, ps) = prev_pixels.unwrap();
                let prev_off = walk.y as usize * ps + walk.x as usize;
                if block_diff(pp, prev_off, src, walk.pixel, stride, x_size, y_size) {
                    break;
                }
                inter_skip_blocks += 1;
                if inter_skip_blocks >= 256 {
                    break;
                }
                walk.advance(width, stride, 1);
            }

            walk.pixel = xpixel_ptr;
            walk.row = xrow_ptr;
            walk.y = frame_y;
            walk.x = frame_x;

            while block_counter > 0 && block_counter + intra_skip_blocks < total_blocks {
                let y_size = 4.min(height - walk.y) as usize;
                let x_size = 4.min(width - walk.x) as usize;
                let offset = xpixel_ptr;
                let sy = offset / stride;
                let sx = offset % stride;
                let ny = if sx < 4 { sy.saturating_sub(4) } else { sy };
                let nx = if sx < 4 {
                    (width - 4 + (width & 3)).max(0) as usize
                } else {
                    sx - 4
                };
                let old_pixel_ptr = nx + ny * stride;
                if block_diff(src, old_pixel_ptr, src, walk.pixel, stride, x_size, y_size) {
                    break;
                }
                intra_skip_blocks += 1;
                if intra_skip_blocks >= 256 {
                    break;
                }
                walk.advance(width, stride, 1);
            }

            walk.pixel = xpixel_ptr;
            walk.row = xrow_ptr;
            walk.y = frame_y;
            walk.x = frame_x;

            while block_counter + coded_blocks < total_blocks && coded_blocks < 256 {
                let y_size = 4.min(height - walk.y) as usize;
                let x_size = 4.min(width - walk.x) as usize;
                let nb_elements = x_size * y_size;
                let mut block_values = [0u8; 16];
                for y in 0..y_size {
                    for x in 0..x_size {
                        block_values[y * x_size + x] =
                            src.get(walk.pixel + y * stride + x).copied().unwrap_or(0);
                    }
                }
                block_values[..nb_elements].sort_unstable();
                self.next_nb_distinct =
                    count_distinct(&block_values, &mut self.next_distinct_values, nb_elements);
                if coded_blocks == 0 {
                    self.distinct_values = self.next_distinct_values;
                    self.nb_distinct = self.next_nb_distinct;
                } else if self.next_nb_distinct != self.nb_distinct
                    || self.distinct_values[..self.nb_distinct as usize]
                        != self.next_distinct_values[..self.nb_distinct as usize]
                {
                    break;
                }
                self.mono_value = block_values[0];

                coded_distinct = self.nb_distinct;
                coded_blocks += 1;
                if coded_distinct > 1 && coded_blocks >= 16 {
                    break;
                }
                walk.advance(width, stride, 1);
            }

            walk.pixel = xpixel_ptr;
            walk.row = xrow_ptr;
            walk.y = frame_y;
            walk.x = frame_x;

            let mut blocks = if coded_distinct <= 8 { coded_blocks } else { 0 };
            let mut distinct = coded_distinct;

            if intra_skip_blocks >= blocks && intra_skip_blocks >= inter_skip_blocks {
                distinct = 17;
                blocks = intra_skip_blocks;
            }
            if intra_skip_blocks > 16
                && intra_skip_blocks >= inter_skip_blocks
                && intra_skip_blocks >= blocks
            {
                distinct = 18;
                blocks = intra_skip_blocks;
            }
            if inter_skip_blocks >= blocks && inter_skip_blocks > intra_skip_blocks {
                distinct = 19;
                blocks = inter_skip_blocks;
            }
            if inter_skip_blocks > 16
                && inter_skip_blocks > intra_skip_blocks
                && inter_skip_blocks >= blocks
            {
                distinct = 20;
                blocks = inter_skip_blocks;
            }

            if blocks == 0 {
                blocks = coded_blocks;
                distinct = coded_distinct;
            }

            match distinct {
                1 => {
                    if blocks <= 16 {
                        out.push(0x60 | (blocks - 1) as u8);
                    } else {
                        out.push(0x70);
                        out.push((blocks - 1) as u8);
                    }
                    out.push(self.mono_value);
                    walk.advance(width, stride, blocks);
                }
                2 => {
                    let mut cache_index: i32 = -1;
                    for i in 0..COLORS_PER_TABLE {
                        if self.cache_pair(i, 0) && self.cache_pair(i, 1) {
                            cache_index = i as i32;
                            break;
                        }
                    }
                    let color_table_index;
                    if cache_index >= 0 {
                        out.push(0x90 | (blocks - 1) as u8);
                        out.push(cache_index as u8);
                        color_table_index = cache_index as usize;
                    } else {
                        out.push(0x80 | (blocks - 1) as u8);
                        color_table_index = color_pair_index;
                        for i in 0..CPAIR {
                            self.color_pairs[color_table_index][i] = self.distinct_values[i];
                            out.push(self.distinct_values[i]);
                        }
                        color_pair_index += 1;
                        if color_pair_index == COLORS_PER_TABLE {
                            color_pair_index = 0;
                        }
                    }
                    for _ in 0..blocks {
                        let y_size = 4.min(height - walk.y);
                        let x_size = 4.min(width - walk.x);
                        let value = self.color_pairs[color_table_index][1];
                        let mut flags: u16 = 0;
                        let mut shift: i32 = 15;
                        for y in 0..y_size {
                            for x in 0..x_size {
                                let pixel = src
                                    .get(walk.pixel + x as usize + y as usize * stride)
                                    .copied()
                                    .unwrap_or(0);
                                if value == pixel {
                                    flags |= 1u16 << shift as u32;
                                }
                                shift -= 1;
                            }
                            shift -= 4 - x_size;
                        }
                        Self::put_be16(out, flags);
                        walk.advance(width, stride, 1);
                    }
                }
                3..=4 => {
                    let mut cache_index: i32 = -1;
                    for i in 0..COLORS_PER_TABLE {
                        if (0..CQUAD).all(|k| self.cache_quad(i, k)) {
                            cache_index = i as i32;
                            break;
                        }
                    }
                    let color_table_index;
                    if cache_index >= 0 {
                        out.push(0xB0 | (blocks - 1) as u8);
                        out.push(cache_index as u8);
                        color_table_index = cache_index as usize;
                    } else {
                        out.push(0xA0 | (blocks - 1) as u8);
                        color_table_index = color_quad_index;
                        for i in 0..CQUAD {
                            self.color_quads[color_table_index][i] = self.distinct_values[i];
                            out.push(self.distinct_values[i]);
                        }
                        color_quad_index += 1;
                        if color_quad_index == COLORS_PER_TABLE {
                            color_quad_index = 0;
                        }
                    }
                    for _ in 0..blocks {
                        let y_size = 4.min(height - walk.y);
                        let x_size = 4.min(width - walk.x);
                        let quad = self.color_quads[color_table_index];
                        let mut flags: u32 = 0;
                        let mut shift: i32 = 30;
                        for y in 0..y_size {
                            for x in 0..x_size {
                                let pixel = src
                                    .get(walk.pixel + x as usize + y as usize * stride)
                                    .copied()
                                    .unwrap_or(0);
                                let idx = quad.iter().position(|&q| q == pixel).unwrap_or(0);
                                flags |= (idx as u32) << shift as u32;
                                shift -= 2;
                            }
                            shift -= 2 * (4 - x_size);
                        }
                        Self::put_be32(out, flags);
                        walk.advance(width, stride, 1);
                    }
                }
                5..=8 => {
                    let mut cache_index: i32 = -1;
                    for i in 0..COLORS_PER_TABLE {
                        if (0..COCTET).all(|k| self.cache_octet(i, k)) {
                            cache_index = i as i32;
                            break;
                        }
                    }
                    let color_table_index;
                    if cache_index >= 0 {
                        out.push(0xD0 | (blocks - 1) as u8);
                        out.push(cache_index as u8);
                        color_table_index = cache_index as usize;
                    } else {
                        out.push(0xC0 | (blocks - 1) as u8);
                        color_table_index = color_octet_index;
                        for i in 0..COCTET {
                            self.color_octets[color_table_index][i] = self.distinct_values[i];
                            out.push(self.distinct_values[i]);
                        }
                        color_octet_index += 1;
                        if color_octet_index == COLORS_PER_TABLE {
                            color_octet_index = 0;
                        }
                    }
                    for _ in 0..blocks {
                        let y_size = 4.min(height - walk.y);
                        let x_size = 4.min(width - walk.x);
                        let octet = self.color_octets[color_table_index];
                        let mut flags: u64 = 0;
                        let mut shift: i32 = 45;
                        for y in 0..y_size {
                            for x in 0..x_size {
                                let pixel = src
                                    .get(walk.pixel + x as usize + y as usize * stride)
                                    .copied()
                                    .unwrap_or(0);
                                let idx = octet.iter().position(|&q| q == pixel).unwrap_or(0);
                                flags |= (idx as u64) << shift as u32;
                                shift -= 3;
                            }
                            shift -= 3 * (4 - x_size);
                        }
                        Self::put_be16(
                            out,
                            (((flags >> 32) & 0xFFF0) | ((flags >> 8) & 0xF)) as u16,
                        );
                        Self::put_be16(
                            out,
                            (((flags >> 20) & 0xFFF0) | ((flags >> 4) & 0xF)) as u16,
                        );
                        Self::put_be16(out, ((flags >> 8) & 0xFFF0) as u16 | (flags & 0xF) as u16);
                        walk.advance(width, stride, 1);
                    }
                }
                17 => {
                    out.push(0x20 | (blocks - 1) as u8);
                    walk.advance(width, stride, blocks);
                }
                18 => {
                    out.push(0x30);
                    out.push((blocks - 1) as u8);
                    walk.advance(width, stride, blocks);
                }
                19 => {
                    out.push((blocks - 1) as u8);
                    walk.advance(width, stride, blocks);
                }
                20 => {
                    out.push(0x10);
                    out.push((blocks - 1) as u8);
                    walk.advance(width, stride, blocks);
                }
                _ => {
                    out.push(0xE0 | (blocks - 1) as u8);
                    for _ in 0..blocks {
                        let y_size = 4.min(height - walk.y);
                        let x_size = 4.min(width - walk.x);
                        for y in 0..y_size {
                            for x in 0..x_size {
                                out.push(
                                    src.get(walk.pixel + x as usize + y as usize * stride)
                                        .copied()
                                        .unwrap_or(0),
                                );
                            }
                            for _ in x_size..4 {
                                out.push(0);
                            }
                        }
                        for _ in y_size..4 {
                            for _ in 0..4 {
                                out.push(0);
                            }
                        }
                        walk.advance(width, stride, 1);
                    }
                }
            }

            block_counter += blocks;
        }
        Ok(())
    }

    fn encode(&mut self, f: &AVFrame) -> Result<AVPacket, i32> {
        self.key_frame = self.gop_size == 0
            || self.prev_frame.is_none()
            || (self.frame_num % i64::from(self.gop_size)) == 0;
        let mut data = vec![0u8; 4];
        self.encode_stream(f, &mut data)?;
        let size = data.len() as u32;
        data[0] = 0;
        data[1] = (size >> 16) as u8;
        data[2] = (size >> 8) as u8;
        data[3] = size as u8;

        let mut pkt = AVPacket::new(&data);
        // Upstream copies frame->data[1] unconditionally (PAL8 frames always
        // carry a palette); the safe layer rejects a missing/short palette.
        let pal = f.buf[1].as_ref().ok_or(AVERROR_INVALIDDATA)?;
        {
            let pal = pal.as_slice();
            let off = f.data_offset[1];
            if pal.len() < off + AVPALETTE_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            pkt.side_data
                .push((AV_PKT_DATA_PALETTE, pal[off..off + AVPALETTE_SIZE].to_vec()));
        }
        if self.key_frame {
            pkt.flags |= pkt_flag::KEY;
        }
        self.prev_frame = Some(f.clone());
        Ok(pkt)
    }
}

impl Encoder for SmcEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.format != AV_PIX_FMT_PAL8 {
            return Err(-22);
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(-22);
        }
        self.width = par.width;
        self.height = par.height;
        self.frame_num = 0;
        self.prev_frame = None;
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
                let mut pkt = self.encode(f)?;
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                self.queue.push_back(pkt);
                self.frame_num += 1;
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
        AV_CODEC_ID_SMC
    }

    fn name(&self) -> &'static str {
        "smc"
    }
}
