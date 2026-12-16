//! QuickTime RPZA decoder and encoder — ports of `libavcodec/rpza.c`
//! (RGB555 native-endian output, persistent frame) and
//! `libavcodec/rpzaenc.c` (4x4 block encoding: skip / one-color /
//! four-color / sixteen-color opcodes, exact C operation order and
//! block-skip heuristics). The encoder accepts `AV_PIX_FMT_RGB555` only
//! (`CODEC_PIXFMTS` upstream); rgb24/bgr24 input is converted to RGB555
//! by the caller/swscale before it reaches the encoder.

use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RPZA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_RGB555;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// RPZA decoder.
#[derive(Debug)]
pub struct RpzaDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    plane: Vec<u8>,
}

impl Default for RpzaDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            plane: Vec::new(),
        }
    }
}

impl RpzaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        // stored stride in u16 samples == width
        let stride = w;
        let row_inc = stride as i64 - 4;
        if self.plane.len() != w * h * 2 {
            self.plane = vec![0u8; w * h * 2];
        }
        let mut pos = 0usize;
        let u8at = |pos: usize| data.get(pos).copied().unwrap_or(0);
        let be16at = |pos: usize| -> u16 {
            u16::from_be_bytes([u8at(pos), u8at(pos + 1)])
        };
        let mut total_blocks = (((w + 3) / 4) * ((h + 3) / 4)) as i64;
        pos += 4; // chunk size field (masked 24-bit length upstream)
        if total_blocks / 32 > (data.len() - pos.min(data.len())) as i64 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut row_ptr: i64 = 0;
        let mut pixel_ptr: i64 = 0;
        let put16 = |plane: &mut [u8], base: i64, v: u16| {
            let o = base as usize * 2;
            if o + 1 < plane.len() {
                plane[o..o + 2].copy_from_slice(&v.to_le_bytes());
            }
        };
        while pos < data.len() {
            let mut opcode = data[pos] as i32;
            pos += 1;
            let mut n_blocks = (opcode & 0x1F) + 1;
            let mut color_a: u16 = 0;
            if opcode & 0x80 == 0 {
                color_a = (((opcode << 8) & 0xFFFF) | data.get(pos).copied().unwrap_or(0) as i32) as u16;
                pos += 1;
                opcode = 0;
                if data.get(pos).copied().unwrap_or(0) & 0x80 != 0 {
                    opcode = 0x20;
                    n_blocks = 1;
                }
            }
            n_blocks = n_blocks.min(total_blocks as i32);
            match opcode & 0xE0 {
                0x80 => {
                    while n_blocks > 0 {
                        if total_blocks < 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        pixel_ptr += 4;
                        if pixel_ptr >= w as i64 {
                            pixel_ptr = 0;
                            row_ptr += stride as i64 * 4;
                        }
                        total_blocks -= 1;
                        n_blocks -= 1;
                    }
                }
                0xA0 => {
                    color_a = be16at(pos);
                    pos += 2;
                    while n_blocks > 0 {
                        if total_blocks < 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let mut block_ptr = row_ptr + pixel_ptr;
                        for _ in 0..4 {
                            for _ in 0..4 {
                                put16(&mut self.plane, block_ptr, color_a);
                                block_ptr += 1;
                            }
                            block_ptr += row_inc;
                        }
                        pixel_ptr += 4;
                        if pixel_ptr >= w as i64 {
                            pixel_ptr = 0;
                            row_ptr += stride as i64 * 4;
                        }
                        total_blocks -= 1;
                        n_blocks -= 1;
                    }
                }
                0xC0 | 0x20 => {
                    if opcode & 0xE0 == 0xC0 {
                        color_a = be16at(pos);
                        pos += 2;
                    }
                    let color_b = be16at(pos);
                    pos += 2;
                    let mut color4 = [0u16; 4];
                    color4[0] = color_b;
                    color4[3] = color_a;
                    let blend = |a: u16, b: u16| -> u16 { ((a as u32 + 3 * b as u32) >> 2) as u16 };
                    let blend2 = |a: u16, b: u16| -> u16 { ((3 * a as u32 + b as u32) >> 2) as u16 };
                    color4[1] |= blend((color_a >> 10) & 0x1F, (color_b >> 10) & 0x1F) << 10;
                    color4[2] |= blend2((color_a >> 10) & 0x1F, (color_b >> 10) & 0x1F) << 10;
                    color4[1] |= blend((color_a >> 5) & 0x1F, (color_b >> 5) & 0x1F) << 5;
                    color4[2] |= blend2((color_a >> 5) & 0x1F, (color_b >> 5) & 0x1F) << 5;
                    color4[1] |= blend(color_a & 0x1F, color_b & 0x1F);
                    color4[2] |= blend2(color_a & 0x1F, color_b & 0x1F);
                    if ((data.len() - pos) as i64) < (n_blocks as i64) * 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    while n_blocks > 0 {
                        if total_blocks < 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let mut block_ptr = row_ptr + pixel_ptr;
                        for _ in 0..4 {
                            let index = data[pos];
                            pos += 1;
                            for px in 0..4 {
                                let idx = ((index >> (2 * (3 - px))) & 0x03) as usize;
                                put16(&mut self.plane, block_ptr, color4[idx]);
                                block_ptr += 1;
                            }
                            block_ptr += row_inc;
                        }
                        pixel_ptr += 4;
                        if pixel_ptr >= w as i64 {
                            pixel_ptr = 0;
                            row_ptr += stride as i64 * 4;
                        }
                        total_blocks -= 1;
                        n_blocks -= 1;
                    }
                }
                0x00 => {
                    if data.len() - pos < 30 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if total_blocks < 1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut block_ptr = row_ptr + pixel_ptr;
                    for py in 0..4 {
                        for px in 0..4 {
                            let mut ca = color_a;
                            if py != 0 || px != 0 {
                                ca = be16at(pos);
                                pos += 2;
                            }
                            put16(&mut self.plane, block_ptr, ca);
                            block_ptr += 1;
                        }
                        block_ptr += row_inc;
                    }
                    pixel_ptr += 4;
                    if pixel_ptr >= w as i64 {
                        pixel_ptr = 0;
                        row_ptr += stride as i64 * 4;
                    }
                    total_blocks -= 1;
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_RGB555;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = (w * 2) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        Ok(frame)
    }
}

impl Decoder for RpzaDecoder {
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

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.plane.clear();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_RPZA
    }

    fn name(&self) -> &'static str {
        "rpza"
    }
}

// ===========================================================================
// Encoder — port of libavcodec/rpzaenc.c
//
// The C encoder consumes AV_PIX_FMT_RGB555 (native u16 words; the decoder
// side of this module writes RGB555LE words). All block bookkeeping uses
// the frame and previous-frame strides in u16 units; this port keeps the
// same offset arithmetic over tightly packed planes, which is equivalent
// because every read/write is bounded by the block's edge-clamped
// width/height (the row-break heuristic `block_offset - prev > 12` is
// stride-independent: it is already > 12 for any row stride >= 4).
//
// The FOUR COLOR opcode is only chosen when the least-squares fit error
// is <= `sixteen_color_thresh` (default 1). A search over millions of
// blocks with the upstream decision code never produced it at the default
// threshold, so the oracle test raises the threshold (`-sixteen_color_thresh
// 24`) to exercise that path; all other opcodes occur with defaults.
// ===========================================================================

/// `channel_offset` in rpzaenc.c.
const CH_RED: i32 = 2;
const CH_GREEN: i32 = 1;
const CH_BLUE: i32 = 0;

/// `GET_CHAN(color, chan)` on a 15-bit color.
#[inline]
fn get_chan(color: u16, chan: i32) -> i32 {
    (i32::from(color) >> (chan * 5)) & 0x1F
}
#[inline]
fn chan_r(color: u16) -> i32 {
    get_chan(color, CH_RED)
}
#[inline]
fn chan_g(color: u16) -> i32 {
    get_chan(color, CH_GREEN)
}
#[inline]
fn chan_b(color: u16) -> i32 {
    get_chan(color, CH_BLUE)
}

/// `av_clip_uint8`.
#[inline]
fn clip_uint8(a: i32) -> u8 {
    if a & !0xFF != 0 {
        ((-a) >> 31) as u8
    } else {
        a as u8
    }
}

/// Exact integer square root. `ff_sqrt` (libavcodec/mathops.h) is the
/// table-driven floor(sqrt(a)); this returns the identical value.
#[inline]
fn ff_sqrt(a: u32) -> u32 {
    u64::from(a).isqrt() as u32
}

/// `rgb24_to_rgb555`: C shifts in uint32_t and truncates on the uint16_t
/// store; shifting a u16 discards the same high bits.
#[inline]
fn rgb24_to_rgb555(rgb24: &[u8; 3]) -> u16 {
    let mut rgb555: u16 = 0;
    rgb555 |= u16::from(rgb24[0]) << 10;
    rgb555 |= u16::from(rgb24[1]) << 5;
    rgb555 |= u16::from(rgb24[2]);
    rgb555
}

/// `diff_colors`.
#[inline]
fn diff_colors(color_a: &[u8; 3], color_b: &[u8; 3]) -> i32 {
    let mut tot = 0;
    for i in 0..3 {
        let d = i32::from(color_a[i]) - i32::from(color_b[i]);
        tot += d * d;
    }
    tot
}

/// `max_component_diff`.
fn max_component_diff(color_a: u16, color_b: u16) -> i32 {
    let mut max = 0;
    for d in [
        (chan_r(color_a) - chan_r(color_b)).abs(),
        (chan_g(color_a) - chan_g(color_b)).abs(),
        (chan_b(color_a) - chan_b(color_b)).abs(),
    ] {
        if d > max {
            max = d;
        }
    }
    max
}

/// `BlockInfo`.
#[derive(Debug, Clone, Copy, Default)]
struct BlockInfo {
    row: i32,
    col: i32,
    block_width: i32,
    block_height: i32,
    image_width: i32,
    image_height: i32,
    rowstride: i32,
    prev_rowstride: i32,
    blocks_per_row: i32,
}

/// `get_block_info`: returns the pixel offset of the block (u16 units).
fn get_block_info(bi: &mut BlockInfo, block: usize, prev_frame: bool) -> usize {
    let block = block as i32;
    bi.row = block / bi.blocks_per_row;
    bi.col = block % bi.blocks_per_row;

    // right edge block
    bi.block_width = if bi.col == bi.blocks_per_row - 1 && bi.image_width % 4 != 0 {
        bi.image_width % 4
    } else {
        4
    };
    // bottom edge block
    bi.block_height = if bi.row == bi.image_height / 4 && bi.image_height % 4 != 0 {
        bi.image_height % 4
    } else {
        4
    };

    if block != 0 {
        (bi.col * 4 + bi.row * (if prev_frame { bi.prev_rowstride } else { bi.rowstride }) * 4) as usize
    } else {
        0
    }
}

/// `get_colors`.
fn get_colors(min: &[u8; 3], max: &[u8; 3], color4: &mut [[u8; 3]; 4]) {
    color4[0] = *min;
    color4[3] = *max;
    for c in 0..3 {
        // C: uint8_t step = (color4[3][c] - color4[0][c] + 1) / 3;
        // (int arithmetic, then truncating stores back to uint8_t)
        let step = (i32::from(color4[3][c]) - i32::from(color4[0][c]) + 1) / 3;
        color4[1][c] = (i32::from(color4[0][c]) + step) as u8;
        color4[2][c] = (i32::from(color4[3][c]) - step) as u8;
    }
}

/// `match_color`: note the upstream channel mismatch (the dithered pixel is
/// read in channel order B,G,R while `colors` is stored R,G,B) is preserved.
fn match_color(color: u16, colors: &[[u8; 3]; 4]) -> u32 {
    let mut ret = 0u32;
    let mut smallest_variance = i32::MAX;
    let mut dithered_color = [0u8; 3];
    for (channel, d) in dithered_color.iter_mut().enumerate() {
        *d = get_chan(color, channel as i32) as u8;
    }
    for (palette_entry, c) in colors.iter().enumerate() {
        let variance = diff_colors(&dithered_color, c);
        if variance < smallest_variance {
            smallest_variance = variance;
            ret = palette_entry as u32;
        }
    }
    ret
}

/// `get_max_component_diff`.
fn get_max_component_diff(
    bi: &BlockInfo,
    block: &[u16],
    min: &mut u8,
    max: &mut u8,
    chan: &mut i32,
) {
    let mut min_r = u8::MAX;
    let mut min_g = u8::MAX;
    let mut min_b = u8::MAX;
    let mut max_r = 0u8;
    let mut max_g = 0u8;
    let mut max_b = 0u8;
    let stride = bi.rowstride as usize;
    for y in 0..bi.block_height as usize {
        for x in 0..bi.block_width as usize {
            let c = block[y * stride + x];
            min_r = min_r.min(chan_r(c) as u8);
            min_g = min_g.min(chan_g(c) as u8);
            min_b = min_b.min(chan_b(c) as u8);
            max_r = max_r.max(chan_r(c) as u8);
            max_g = max_g.max(chan_g(c) as u8);
            max_b = max_b.max(chan_b(c) as u8);
        }
    }
    let r = max_r.wrapping_sub(min_r);
    let g = max_g.wrapping_sub(min_g);
    let b = max_b.wrapping_sub(min_b);
    if r > g && r > b {
        *max = max_r;
        *min = min_r;
        *chan = CH_RED;
    } else if g > b && g >= r {
        *max = max_g;
        *min = min_g;
        *chan = CH_GREEN;
    } else {
        *max = max_b;
        *min = min_b;
        *chan = CH_BLUE;
    }
}

/// `compare_blocks`: true when upstream returns -1 (difference exceeds
/// the threshold).
fn compare_blocks(block1: &[u16], block2: &[u16], bi: &BlockInfo, thresh: i32) -> bool {
    let rs1 = bi.prev_rowstride as usize;
    let rs2 = bi.rowstride as usize;
    for y in 0..bi.block_height as usize {
        for x in 0..bi.block_width as usize {
            if max_component_diff(block1[y * rs1 + x], block2[y * rs2 + x]) >= thresh {
                return true;
            }
        }
    }
    false
}

/// `leastsquares`.
#[allow(clippy::too_many_arguments)]
fn leastsquares(
    block: &[u16],
    bi: &BlockInfo,
    xchannel: i32,
    ychannel: i32,
    slope: &mut i32,
    y_intercept: &mut i32,
    correlation_coef: &mut i32,
) -> i32 {
    let mut sumx = 0i32;
    let mut sumy = 0i32;
    let mut sumx2 = 0i32;
    let mut sumy2 = 0i32;
    let mut sumxy = 0i32;
    let count = bi.block_height * bi.block_width;
    if count < 2 {
        return -1;
    }
    let stride = bi.rowstride as usize;
    for i in 0..bi.block_height as usize {
        for j in 0..bi.block_width as usize {
            let x = get_chan(block[i * stride + j], xchannel);
            let y = get_chan(block[i * stride + j], ychannel);
            sumx += x;
            sumy += y;
            sumx2 += x * x;
            sumy2 += y * y;
            sumxy += x * y;
        }
    }
    let sumx_sq = sumx * sumx;
    let tmp = count * sumx2 - sumx_sq;
    if tmp == 0 {
        return -2;
    }
    let sumy_sq = sumy * sumy;
    *slope = (sumx * sumy - sumxy) / tmp;
    *y_intercept = (sumy - *slope * sumx) / count;
    let tmp2 = count * sumy2 - sumy_sq;
    if tmp2 == 0 {
        *correlation_coef = 0;
    } else {
        *correlation_coef =
            (count * sumxy - sumx * sumy) / ff_sqrt((tmp as u32).wrapping_mul(tmp2 as u32)) as i32;
    }
    0
}

/// `calc_lsq_max_fit_error`: note the upstream `max_err += err` (instead of
/// an assignment) on the lin_x branch, preserved here.
#[allow(clippy::too_many_arguments)]
fn calc_lsq_max_fit_error(
    block: &[u16],
    bi: &BlockInfo,
    min: i32,
    max: i32,
    tmp_min: i32,
    tmp_max: i32,
    xchannel: i32,
    ychannel: i32,
) -> i32 {
    let mut max_err = 0;
    let stride = bi.rowstride as usize;
    for i in 0..bi.block_height as usize {
        for j in 0..bi.block_width as usize {
            let x = get_chan(block[i * stride + j], xchannel);
            let y = get_chan(block[i * stride + j], ychannel);

            // 4-color index (0..3)
            let mut x_inc = (x - min) * 3 / (max - min) + 1;
            x_inc = 3.min(x_inc).max(0);

            // linear y corresponding to x_inc
            let lin_y = tmp_min + (tmp_max - tmp_min) * x_inc / 3 + 1;
            let err = (lin_y - y).abs();
            if err > max_err {
                max_err = err;
            }

            // linear x corresponding to x_inc
            let lin_x = min + (max - min) * x_inc / 3 + 1;
            let err = (lin_x - x).abs();
            if err > max_err {
                max_err += err;
            }
        }
    }
    max_err
}

/// `update_block_stats`.
#[allow(clippy::too_many_arguments)]
fn update_block_stats(
    bi: &BlockInfo,
    block: &[u16],
    min_color: &mut [u8; 3],
    max_color: &mut [u8; 3],
    total_rgb: &mut [i32; 3],
    total_pixels: &mut i32,
    avg_color: &mut [u8; 3],
    first_block: bool,
    start_thresh: i32,
    continue_thresh: i32,
) -> bool {
    let threshold = if first_block {
        min_color[0] = u8::MAX;
        min_color[1] = u8::MAX;
        min_color[2] = u8::MAX;
        max_color[0] = 0;
        max_color[1] = 0;
        max_color[2] = 0;
        total_rgb[0] = 0;
        total_rgb[1] = 0;
        total_rgb[2] = 0;
        *total_pixels = 0;
        start_thresh
    } else {
        continue_thresh
    };

    let mut min_color_blk = *min_color;
    let mut max_color_blk = *max_color;
    let mut total_rgb_blk = *total_rgb;
    let total_pixels_blk = *total_pixels + bi.block_height * bi.block_width;

    let stride = bi.rowstride as usize;
    for y in 0..bi.block_height as usize {
        for x in 0..bi.block_width as usize {
            let c = block[y * stride + x];
            total_rgb_blk[0] += chan_r(c);
            total_rgb_blk[1] += chan_g(c);
            total_rgb_blk[2] += chan_b(c);

            min_color_blk[0] = min_color_blk[0].min(chan_r(c) as u8);
            min_color_blk[1] = min_color_blk[1].min(chan_g(c) as u8);
            min_color_blk[2] = min_color_blk[2].min(chan_b(c) as u8);

            max_color_blk[0] = max_color_blk[0].max(chan_r(c) as u8);
            max_color_blk[1] = max_color_blk[1].max(chan_g(c) as u8);
            max_color_blk[2] = max_color_blk[2].max(chan_b(c) as u8);
        }
    }

    let mut avg_color_blk = [0u8; 3];
    for i in 0..3 {
        avg_color_blk[i] = (total_rgb_blk[i] / total_pixels_blk) as u8;
    }

    let is_in_range = i32::from(max_color_blk[0]) - i32::from(avg_color_blk[0]) <= threshold
        && i32::from(max_color_blk[1]) - i32::from(avg_color_blk[1]) <= threshold
        && i32::from(max_color_blk[2]) - i32::from(avg_color_blk[2]) <= threshold
        && i32::from(avg_color_blk[0]) - i32::from(min_color_blk[0]) <= threshold
        && i32::from(avg_color_blk[1]) - i32::from(min_color_blk[1]) <= threshold
        && i32::from(avg_color_blk[2]) - i32::from(min_color_blk[2]) <= threshold;

    if is_in_range {
        *min_color = min_color_blk;
        *max_color = max_color_blk;
        *total_rgb = total_rgb_blk;
        *total_pixels = total_pixels_blk;
        *avg_color = avg_color_blk;
    }

    is_in_range
}

/// `encode_four_color_block` (always encodes a single block).
fn encode_four_color_block(
    min_color: &[u8; 3],
    max_color: &[u8; 3],
    pb: &mut PutBitContext,
    block: &[u16],
    bi: &BlockInfo,
) -> i32 {
    let y_size = 4.min(bi.image_height - bi.row * 4) as usize;
    let x_size = 4.min(bi.image_width - bi.col * 4) as usize;
    let mut color4 = [[0u8; 3]; 4];

    let rounded_min = rgb24_to_rgb555(min_color);
    let rounded_max = rgb24_to_rgb555(max_color);

    // first 16-bit color with MSB zeroed, second with MSB on
    pb.put_bits(16, u64::from(rounded_max & !0x8000));
    pb.put_bits(16, u64::from(rounded_min | 0x8000));

    get_colors(min_color, max_color, &mut color4);

    let stride = bi.rowstride as usize;
    let mut idx = 0u32;
    for y in 0..y_size {
        for x in 0..x_size {
            idx = match_color(block[y * stride + x], &color4);
            pb.put_bits(2, u64::from(idx));
        }
        for _ in x_size..4 {
            pb.put_bits(2, u64::from(idx));
        }
    }
    for _ in y_size..4 {
        for _ in 0..4 {
            pb.put_bits(2, 0);
        }
    }
    1
}

/// `update_block_in_prev_frame` (the unused `block_counter` argument is
/// dropped).
fn update_block_in_prev_frame(
    src: &[u16],
    dst: &mut [u16],
    bi: &BlockInfo,
    block_offset: usize,
    pblock_offset: usize,
) {
    let y_size = 4.min(bi.image_height - bi.row * 4) as usize;
    let x_size = 4.min(bi.image_width - bi.col * 4) as usize;
    let stride = bi.rowstride as usize;
    let pstride = bi.prev_rowstride as usize;
    for y in 0..y_size {
        for x in 0..x_size {
            dst[pblock_offset + y * pstride + x] = src[block_offset + y * stride + x];
        }
    }
}

/// RPZA encoder (`libavcodec/rpzaenc.c`), default AVOption thresholds.
#[derive(Debug)]
pub struct RpzaEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    /// Previous frame pixels (`prev_frame->data[0]`), tight stride.
    prev: Vec<u16>,
    /// `prev_frame->data[0]` was already allocated (i.e. not the first frame).
    have_prev: bool,
    /// `skip_frame_thresh` (default 1).
    pub skip_frame_thresh: i32,
    /// `start_one_color_thresh` (default 1).
    pub start_one_color_thresh: i32,
    /// `continue_one_color_thresh` (default 0).
    pub continue_one_color_thresh: i32,
    /// `sixteen_color_thresh` (default 1).
    pub sixteen_color_thresh: i32,
}

impl Default for RpzaEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            prev: Vec::new(),
            have_prev: false,
            skip_frame_thresh: 1,
            start_one_color_thresh: 1,
            continue_one_color_thresh: 0,
            sixteen_color_thresh: 1,
        }
    }
}

impl RpzaEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Encoder with explicit AVOption thresholds (`skip_frame_thresh`,
    /// `start_one_color_thresh`, `continue_one_color_thresh`,
    /// `sixteen_color_thresh`).
    #[must_use]
    pub fn with_thresholds(skip: i32, start: i32, cont: i32, sixteen: i32) -> Self {
        Self {
            skip_frame_thresh: skip,
            start_one_color_thresh: start,
            continue_one_color_thresh: cont,
            sixteen_color_thresh: sixteen,
            ..Self::default()
        }
    }

    /// `rpza_encode_stream`: writes the block opcodes into `pb`.
    /// `first_frame` mirrors `s->first_frame`: no skip check on the first
    /// frame (the previous frame buffer is still empty).
    fn encode_stream(&mut self, src: &[u16], pb: &mut PutBitContext, first_frame: bool) {
        let mut bi = BlockInfo {
            image_width: self.width,
            image_height: self.height,
            rowstride: self.width,
            prev_rowstride: self.width,
            blocks_per_row: (self.width + 3) / 4,
            ..BlockInfo::default()
        };
        let total_blocks = ((self.width + 3) / 4 * ((self.height + 3) / 4)) as usize;
        let mut block_counter = 0usize;
        let mut block_offset = 0usize;
        let mut pblock_offset = 0usize;

        let mut min_color = [0u8; 3];
        let mut max_color = [0u8; 3];
        let mut total_rgb = [0i32; 3];
        let mut avg_color = [0u8; 3];
        let mut pixel_count = 0i32;

        while block_counter < total_blocks {
            // SKIP CHECK
            if !first_frame {
                let mut n_blocks = 0usize;
                let mut prev_block_offset = 0usize;
                let mut skip_written = false;
                while n_blocks < 32 && block_counter + n_blocks < total_blocks {
                    block_offset = get_block_info(&mut bi, block_counter + n_blocks, false);
                    pblock_offset = get_block_info(&mut bi, block_counter + n_blocks, true);

                    // multi-block opcodes cannot span multiple rows
                    if prev_block_offset != 0 && block_offset - prev_block_offset > 12 {
                        break;
                    }
                    prev_block_offset = block_offset;

                    if compare_blocks(
                        &self.prev[pblock_offset..],
                        &src[block_offset..],
                        &bi,
                        self.skip_frame_thresh,
                    ) {
                        if n_blocks > 0 {
                            pb.put_bits(8, (0x80 | (n_blocks - 1)) as u64);
                            block_counter += n_blocks;
                            skip_written = true;
                        }
                        break;
                    }
                    n_blocks += 1;
                }
                if skip_written {
                    continue;
                }
                if n_blocks > 0 {
                    pb.put_bits(8, (0x80 | (n_blocks - 1)) as u64);
                    block_counter += n_blocks;
                    continue;
                }
            } else {
                block_offset = get_block_info(&mut bi, block_counter, false);
                pblock_offset = get_block_info(&mut bi, block_counter, true);
            }

            // ONE COLOR CHECK
            if update_block_stats(
                &bi,
                &src[block_offset..],
                &mut min_color,
                &mut max_color,
                &mut total_rgb,
                &mut pixel_count,
                &mut avg_color,
                true,
                self.start_one_color_thresh,
                self.continue_one_color_thresh,
            ) {
                let mut prev_block_offset = block_offset;
                let mut n_blocks = 1usize;

                update_block_in_prev_frame(src, &mut self.prev, &bi, block_offset, pblock_offset);

                // check for subsequent blocks with the same color
                while n_blocks < 32 && block_counter + n_blocks < total_blocks {
                    block_offset = get_block_info(&mut bi, block_counter + n_blocks, false);
                    pblock_offset = get_block_info(&mut bi, block_counter + n_blocks, true);

                    // multi-block opcodes cannot span multiple rows
                    if block_offset - prev_block_offset > 12 {
                        break;
                    }

                    if !update_block_stats(
                        &bi,
                        &src[block_offset..],
                        &mut min_color,
                        &mut max_color,
                        &mut total_rgb,
                        &mut pixel_count,
                        &mut avg_color,
                        false,
                        self.start_one_color_thresh,
                        self.continue_one_color_thresh,
                    ) {
                        break;
                    }

                    prev_block_offset = block_offset;

                    update_block_in_prev_frame(src, &mut self.prev, &bi, block_offset, pblock_offset);

                    n_blocks += 1;
                }

                // one color opcode + color
                pb.put_bits(8, (0xa0 | (n_blocks - 1)) as u64);
                pb.put_bits(16, u64::from(rgb24_to_rgb555(&avg_color)));
                block_counter += n_blocks;
            } else {
                // FOUR COLOR CHECK
                let mut err = 0i32;
                let mut min = 0u8;
                let mut max = 0u8;
                let mut chan = 0i32;

                get_max_component_diff(&bi, &src[block_offset..], &mut min, &mut max, &mut chan);

                min_color = [0; 3];
                max_color = [0; 3];

                // run least squares against the other two components
                for i in 0..3 {
                    if i == chan {
                        min_color[i as usize] = min;
                        max_color[i as usize] = max;
                        continue;
                    }
                    let mut slope = 0i32;
                    let mut y_intercept = 0i32;
                    let mut correlation_coef = 0i32;

                    if leastsquares(
                        &src[block_offset..],
                        &bi,
                        chan,
                        i,
                        &mut slope,
                        &mut y_intercept,
                        &mut correlation_coef,
                    ) != 0
                    {
                        min_color[i as usize] = get_chan(src[block_offset], i) as u8;
                        max_color[i as usize] = get_chan(src[block_offset], i) as u8;
                    } else {
                        let tmp_min = 1 + i32::from(min) * slope + y_intercept;
                        let tmp_max = 1 + i32::from(max) * slope + y_intercept;

                        debug_assert!(tmp_min <= tmp_max);
                        // clamp min and max color values
                        let tmp_min = clip_uint8(tmp_min);
                        let tmp_max = clip_uint8(tmp_max);

                        err = err.max(calc_lsq_max_fit_error(
                            &src[block_offset..],
                            &bi,
                            i32::from(min),
                            i32::from(max),
                            i32::from(tmp_min),
                            i32::from(tmp_max),
                            chan,
                            i,
                        ));

                        min_color[i as usize] = tmp_min;
                        max_color[i as usize] = tmp_max;
                    }
                }

                if err > self.sixteen_color_thresh {
                    // DO SIXTEEN COLOR BLOCK
                    block_offset = get_block_info(&mut bi, block_counter, false);
                    pblock_offset = get_block_info(&mut bi, block_counter, true);

                    let y_size = 4.min(bi.image_height - bi.row * 4) as usize;
                    let x_size = 4.min(bi.image_width - bi.col * 4) as usize;
                    let stride = bi.rowstride as usize;
                    for y in 0..y_size {
                        for x in 0..x_size {
                            let rgb555 = src[block_offset + y * stride + x] & !0x8000;
                            pb.put_bits(16, u64::from(rgb555));
                        }
                        for _ in x_size..4 {
                            pb.put_bits(16, 0);
                        }
                    }
                    for _ in y_size..4 {
                        for _ in 0..4 {
                            pb.put_bits(16, 0);
                        }
                    }
                    block_counter += 1;
                } else {
                    // FOUR COLOR BLOCK
                    let n = encode_four_color_block(
                        &min_color,
                        &max_color,
                        pb,
                        &src[block_offset..],
                        &bi,
                    );
                    block_counter += n as usize;
                }

                update_block_in_prev_frame(src, &mut self.prev, &bi, block_offset, pblock_offset);
            }
        }
    }

    /// `rpza_encode_frame`: returns the packet payload.
    fn encode_frame(&mut self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let ls = frame.linesize[0];
        if ls <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let stride = ls as usize / 2;
        let plane = frame.plane(0);
        if plane.len() < stride * h {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut src = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let o = 2 * (y * stride + x);
                src[y * w + x] = u16::from_le_bytes([plane[o], plane[o + 1]]);
            }
        }

        // rpza_encode_frame: `if (!s->prev_frame->data[0]) first_frame = 1`
        let first_frame = !self.have_prev;
        if first_frame {
            self.prev = vec![0u16; w * h];
            self.have_prev = true;
        }

        let mut pb = PutBitContext::with_capacity(4 + 6 * h.max(4) * w.max(4));
        // skip the 4 byte header, written once the chunk size is known
        pb.put_bits32(0);
        self.encode_stream(&src, &mut pb, first_frame);
        pb.flush_put_bits();
        let mut out = pb.finish();

        // write header opcode + chunk length
        out[0] = 0xe1;
        let size = out.len() as u32;
        out[1] = (size >> 16) as u8;
        out[2] = (size >> 8) as u8;
        out[3] = size as u8;
        Ok(out)
    }
}

impl Encoder for RpzaEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.format != AV_PIX_FMT_RGB555 || par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.prev.clear();
        self.have_prev = false;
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
                let data = self.encode_frame(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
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
        AV_CODEC_ID_RPZA
    }

    fn name(&self) -> &'static str {
        "rpza"
    }
}
