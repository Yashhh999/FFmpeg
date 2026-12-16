//! Mimic video decoder — port of `libavcodec/mimic.c` (release/9.1).
//!
//! Mimic is a DCT video codec (MSU/ML20) that codes 8x8 blocks with a custom
//! Huffman VLC. Each packet is a 20-byte header followed by a payload that is
//! byte-swapped per 32-bit word (`bswap_buf`) and then read MSB-first.
//!
//! Frames are decoded bottom-up into a ring of 16 reference slots; a P-frame
//! may copy a block from the previous frame or use a 4-bit backreference into
//! any of the 15 frames preceding the previous one. The *output* frame is
//! `flip_swap_frame`d (vertical flip + YVU→YUV plane swap) using negative
//! linesizes, while the stored references keep the raw decoder layout.
//!
//! # Variants
//!
//! `mimic.c` in release/9.1 has no version/extradata parsing and no codec
//! variant branches: Mimic 1/2/3 files share this single syntax. `open()`
//! therefore ignores `AVCodecParameters` (dimensions are fixed by the first
//! packet header, exactly like the C `ff_set_dimensions` call).
//!
//! # Verification
//!
//! Pixel-exact against system ffmpeg 9.1 on the FATE sample
//! `mimic/mimic2-womanloveffmpeg.cam` (320x240, 76 frames): every frame's
//! MD5 matches `-f framemd5`, and the first 20 frames are compared
//! byte-for-byte (see `tests/oracle_mimic.rs`).
//!
//! # Documented deviations (malformed input only)
//!
//! - The C reuses `swap_buf` between frames and never initializes the trailing
//!   `swap_buf_size & 3` bytes (the bswap writes whole words only). Here those
//!   bytes read as 0, which is deterministic; for the common multiple-of-4
//!   payload nothing differs.
//! - `vlcdec_lookup` is indexed flat in C (`((int8_t *)row)[value]`): a
//!   7-bit value >= 64 spills into row 8, and row 8 beyond 64 entries is an
//!   out-of-bounds read. The spill is reproduced; the out-of-bounds tail
//!   returns 0.
//! - New frame buffers are zeroed. C's `ff_get_buffer` data is uninitialized
//!   and is only observable after a rejected ("Buggy sample") backreference.
//! - `flush()` mirrors `avcodec_flush_buffers` for a codec without a flush
//!   callback: the reference ring and slot indices survive; only queued
//!   output is dropped.

use crate::idct::idct_put;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MIMIC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};
use std::collections::VecDeque;

/// `MIMIC_HEADER_SIZE` (bytes of packet header before the bswapped payload).
const MIMIC_HEADER_SIZE: usize = 20;
/// `MIMIC_VLC_BITS`.
const MIMIC_VLC_BITS: i32 = 11;
/// `get_vlc2(..., MIMIC_VLC_BITS, 3)`.
const MIMIC_VLC_MAX_DEPTH: i32 = 3;
/// `ctx->frames[16]`.
const NB_FRAMES: usize = 16;

/// `huffsyms[]` (libavcodec/mimic.c): packed `num_bits << 4 | pos_add`.
const HUFFSYMS: [u8; 107] = [
    0x10, 0x20, 0x30, 0x00, 0x11, 0x40, 0x50, 0x12, 0x13, 0x21, 0x31, 0x60, 0x14, 0x15, 0x16, 0x22,
    0x41, 0x17, 0x18, 0x23, 0x24, 0x25, 0x32, 0x42, 0x51, 0x61, 0x70, 0x19, 0x1A, 0x1B, 0x1C, 0x1D,
    0x1E, 0x1F, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x33, 0x34, 0x35, 0x36, 0x37,
    0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D, 0x3E, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x4B,
    0x4C, 0x4D, 0x4E, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x5B, 0x5C, 0x5D, 0x5E,
    0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x6B, 0x6C, 0x6D, 0x6E, 0x71, 0x72, 0x73,
    0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x7B, 0x7C, 0x7D, 0x7E,
];

/// `huffbits[]`: code length of each entry, in the same order as HUFFSYMS
/// (non-decreasing, as `ff_vlc_init_from_lengths` requires).
const HUFFBITS: [i8; 107] = [
    2, 2, 3, 4, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11,
    11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 16, 17, 17,
    17, 17, 18, 18, 18, 18, 19, 19, 19, 19, 20, 20, 20, 20, 21, 21, 21, 21, 22, 22, 22, 22, 23, 23,
    23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26, 26, 26, 27, 27, 27, 27, 28, 28, 28, 28, 29, 29,
    29, 29, 30, 30, 30,
];

/// `col_zag[64]`: zigzag order fed through `ff_permute_scantable`.
///
/// The IDCT used here is the C simple IDCT, whose permutation type is
/// `FF_IDCT_PERM_NONE` (identity), so `permutated_scantable[i] == col_zag[i]`.
const COL_ZAG: [u8; 64] = [
    0, 8, 1, 2, 9, 16, 24, 17, 10, 3, 4, 11, 18, 25, 32, 40, 33, 26, 19, 12, 5, 6, 13, 20, 27, 34,
    41, 48, 56, 49, 42, 35, 28, 21, 14, 7, 15, 22, 29, 36, 43, 50, 57, 58, 51, 44, 37, 30, 23, 31,
    38, 45, 52, 59, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// `vlcdec_lookup[9][64]` (int8_t). Rows 0..=6 only use their first
/// `1 << row` entries; rows 7 and 8 are full 64-entry sign/magnitude tables.
const VLCDEC_LOOKUP: [[i8; 64]; 9] = [
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ],
    [
        -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ],
    [
        -3, 3, -2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ],
    [
        -7, 7, -6, 6, -5, 5, -4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0,
    ],
    [
        -15, 15, -14, 14, -13, 13, -12, 12, -11, 11, -10, 10, -9, 9, -8, 8, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        -31, 31, -30, 30, -29, 29, -28, 28, -27, 27, -26, 26, -25, 25, -24, 24, -23, 23, -22, 22,
        -21, 21, -20, 20, -19, 19, -18, 18, -17, 17, -16, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        -63, 63, -62, 62, -61, 61, -60, 60, -59, 59, -58, 58, -57, 57, -56, 56, -55, 55, -54, 54,
        -53, 53, -52, 52, -51, 51, -50, 50, -49, 49, -48, 48, -47, 47, -46, 46, -45, 45, -44, 44,
        -43, 43, -42, 42, -41, 41, -40, 40, -39, 39, -38, 38, -37, 37, -36, 36, -35, 35, -34, 34,
        -33, 33, -32, 32,
    ],
    [
        -127, 127, -126, 126, -125, 125, -124, 124, -123, 123, -122, 122, -121, 121, -120, 120,
        -119, 119, -118, 118, -117, 117, -116, 116, -115, 115, -114, 114, -113, 113, -112, 112,
        -111, 111, -110, 110, -109, 109, -108, 108, -107, 107, -106, 106, -105, 105, -104, 104,
        -103, 103, -102, 102, -101, 101, -100, 100, -99, 99, -98, 98, -97, 97, -96, 96,
    ],
    [
        -95, 95, -94, 94, -93, 93, -92, 92, -91, 91, -90, 90, -89, 89, -88, 88, -87, 87, -86, 86,
        -85, 85, -84, 84, -83, 83, -82, 82, -81, 81, -80, 80, -79, 79, -78, 78, -77, 77, -76, 76,
        -75, 75, -74, 74, -73, 73, -72, 72, -71, 71, -70, 70, -69, 69, -68, 68, -67, 67, -66, 66,
        -65, 65, -64, 64,
    ],
];

/// `vlcdec_lookup` access with C's flattened pointer arithmetic.
fn vlcdec_lookup(num_bits: usize, value: usize) -> i32 {
    // C: ((int8_t *)vlcdec_lookup[num_bits])[value] over contiguous rows.
    let flat = num_bits * 64 + value;
    if flat >= 9 * 64 {
        // Row 8 past its 64 entries: out-of-bounds read in C.
        return 0;
    }
    i32::from(VLCDEC_LOOKUP[flat / 64][flat % 64])
}

/// `mimic_init_static`: the block VLC (MIMIC_VLC_BITS root, up to 3 levels).
fn block_vlc() -> Result<VlcTable, i32> {
    let syms: Vec<i32> = HUFFSYMS.iter().map(|&s| i32::from(s)).collect();
    VlcTable::init_from_lengths(MIMIC_VLC_BITS, &HUFFBITS, Some(&syms), 0)
}

/// One entry of `MimicContext.frames[]` (an `AVFrame` whose planes are kept
/// in the raw decoded layout, i.e. before `flip_swap_frame`).
#[derive(Debug, Clone)]
struct MimicFrame {
    /// Plane buffers in C data[] order (0 = Y, 1/2 = the two chroma planes
    /// as the bitstream stores them; the output frame swaps 1 and 2).
    planes: [AVBuffer; 3],
    /// Per-plane strides (`linesize` of the C frame, positive).
    strides: [usize; 3],
}

impl MimicFrame {
    /// `ff_progress_frame_get_buffer` for yuv420p: each plane is padded like
    /// `av_frame_get_buffer` (align 32) so that block writes that run past
    /// the visible chroma height of small frames stay in bounds.
    fn alloc(width: i32, height: i32) -> Self {
        let mut planes = [AVBuffer::default(), AVBuffer::default(), AVBuffer::default()];
        let mut strides = [0usize; 3];
        for (p, plane) in planes.iter_mut().enumerate() {
            let shift = usize::from(p != 0);
            let w = (width as usize) >> shift;
            let h = (height as usize) >> shift;
            let stride = (w + 31) & !31;
            let rows = (h + 31) & !31;
            strides[p] = stride;
            *plane = AVBuffer::new(stride * rows);
        }
        Self { planes, strides }
    }
}

/// Mimic decoder.
#[derive(Debug)]
pub struct MimicDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    /// `block_vlc`.
    vlc: Option<VlcTable>,
    /// Stream dimensions fixed by the first packet header.
    width: i32,
    height: i32,
    dims_set: bool,
    /// `num_vblocks[3]` / `num_hblocks[3]`.
    num_vblocks: [i32; 3],
    num_hblocks: [i32; 3],
    /// `cur_index` / `prev_index`.
    cur_index: usize,
    prev_index: usize,
    /// `frames[16]` ring of reference frames.
    frames: [Option<MimicFrame>; NB_FRAMES],
    /// Reused byte-swap buffer (persists between frames like the C one).
    swap_buf: Vec<u8>,
}

impl Default for MimicDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            vlc: None,
            width: 0,
            height: 0,
            dims_set: false,
            num_vblocks: [0; 3],
            num_hblocks: [0; 3],
            // mimic_decode_init: prev_index = 0; cur_index = 15.
            cur_index: 15,
            prev_index: 0,
            frames: Default::default(),
            swap_buf: Vec::new(),
        }
    }
}

impl MimicDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `decode()`: the per-plane block loop. `cur` is taken out of the ring
    /// so its planes can be written while other slots are read.
    #[allow(clippy::too_many_arguments)]
    fn decode(
        frames: &mut [Option<MimicFrame>; NB_FRAMES],
        num_vblocks: &[i32; 3],
        num_hblocks: &[i32; 3],
        cur_index: usize,
        prev_index: usize,
        gb: &mut GetBitContext,
        vlc: &VlcTable,
        quality: i32,
        num_coeffs: i32,
        is_iframe: bool,
    ) -> Result<(), i32> {
        let mut cur = frames[cur_index].take().ok_or(AVERROR_INVALIDDATA)?;
        let mut block = [0i16; 64];

        for plane in 0..3usize {
            let is_chroma = plane != 0;
            let qscale =
                (10000 - quality).clamp(if is_chroma { 1000 } else { 2000 }, 10000) << 2;
            let stride = cur.strides[plane];
            let nv = num_vblocks[plane];
            let nh = num_hblocks[plane];
            let dst = cur.planes[plane].make_mut();
            let mut off = 0usize;

            for _y in 0..nv {
                for _x in 0..nh {
                    // Change condition: I-frames always change; luma changes
                    // on bit 0, chroma on bit 1.
                    if is_iframe || gb.get_bits1() == u32::from(is_chroma) {
                        // Luma P-blocks may backreference one of the 15
                        // frames preceding the previous one.
                        if is_chroma || is_iframe || gb.get_bits1() == 0 {
                            vlc_decode_block(gb, vlc, num_coeffs, qscale, &mut block)?;
                            if off + 7 * stride + 8 <= dst.len() {
                                idct_put(&mut dst[off..], stride, &block);
                            }
                        } else {
                            let backref = gb.get_bits(4) as usize;
                            let index = (cur_index + backref) & (NB_FRAMES - 1);
                            if index != cur_index {
                                if let Some(Some(r)) = frames.get(index) {
                                    let src = r.planes[0].as_slice();
                                    put_pixels8(dst, off, stride, src, off);
                                }
                                // else: "No such backreference! Buggy
                                // sample." — the C leaves the block as is.
                            }
                        }
                    } else if let Some(Some(r)) = frames.get(prev_index) {
                        let src = r.planes[plane].as_slice();
                        put_pixels8(dst, off, stride, src, off);
                    }
                    off += 8;
                }
                off += (stride - nh as usize) * 8;
            }
        }

        frames[cur_index] = Some(cur);
        Ok(())
    }

    /// `mimic_decode_frame()` body.
    fn decode_frame_inner(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let buf = pkt.data();
        let buf_size = buf.len();
        if buf_size <= MIMIC_HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }

        // bytestream2 over exactly MIMIC_HEADER_SIZE bytes.
        let rd16 = |o: usize| i32::from(u16::from_le_bytes([buf[o], buf[o + 1]]));
        let quality = rd16(2);
        let width = rd16(4);
        let height = rd16(6);
        let is_pframe = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]) != 0;
        let num_coeffs = i32::from(buf[16]);

        if !self.dims_set {
            if !(width == 160 && height == 120) && !(width == 320 && height == 240) {
                return Err(AVERROR_INVALIDDATA);
            }
            self.width = width;
            self.height = height;
            for i in 0..3 {
                let shift = 3 + i32::from(i != 0);
                // AV_CEIL_RSHIFT(height, shift)
                self.num_vblocks[i] = (height + (1 << shift) - 1) >> shift;
                self.num_hblocks[i] = width >> shift;
            }
            self.dims_set = true;
        } else if width != self.width || height != self.height {
            return Err(AVERROR_PATCHWELCOME);
        }

        if is_pframe && self.frames[self.prev_index].is_none() {
            return Err(AVERROR_INVALIDDATA);
        }

        // bswap_buf(buf + 20, swap_buf_size >> 2): the bitstream is read from
        // 32-bit byte-swapped words (the tail stays zero, see module docs).
        let vlc = self.vlc.as_ref().ok_or(AVERROR_INVALIDDATA)?;
        let swap_buf_size = buf_size - MIMIC_HEADER_SIZE;
        let mut swap_buf = std::mem::take(&mut self.swap_buf);
        if swap_buf.len() < swap_buf_size {
            swap_buf.resize(swap_buf_size, 0);
        }
        let nwords = swap_buf_size >> 2;
        for i in 0..nwords {
            let s = MIMIC_HEADER_SIZE + 4 * i;
            swap_buf[4 * i] = buf[s + 3];
            swap_buf[4 * i + 1] = buf[s + 2];
            swap_buf[4 * i + 2] = buf[s + 1];
            swap_buf[4 * i + 3] = buf[s];
        }
        for b in &mut swap_buf[nwords * 4..swap_buf_size] {
            *b = 0;
        }
        let mut gb = GetBitContext::init_get_bits(&swap_buf[..swap_buf_size]);

        let cur_index = self.cur_index;
        let prev_index = self.prev_index;
        // ff_progress_frame_unref + get_buffer for this slot.
        self.frames[cur_index] = Some(MimicFrame::alloc(self.width, self.height));

        let res = Self::decode(
            &mut self.frames,
            &self.num_vblocks,
            &self.num_hblocks,
            cur_index,
            prev_index,
            &mut gb,
            vlc,
            quality,
            num_coeffs,
            !is_pframe,
        );
        self.swap_buf = swap_buf;
        if let Err(e) = res {
            // Single-threaded C path: unref the failed frame, keep indices.
            self.frames[cur_index] = None;
            return Err(e);
        }

        // av_frame_ref + flip_swap_frame: negate strides, start at the last
        // row, and swap the two chroma views (YVU -> YUV).
        let f = self.frames[cur_index].as_ref().ok_or(AVERROR_INVALIDDATA)?;
        let mut out = AVFrame::new();
        out.format = AV_PIX_FMT_YUV420P;
        out.width = self.width;
        out.height = self.height;
        out.buf[0] = Some(f.planes[0].clone());
        out.buf[1] = Some(f.planes[2].clone());
        out.buf[2] = Some(f.planes[1].clone());
        let h = self.height as usize;
        out.data_offset[0] = (h - 1) * f.strides[0];
        out.data_offset[1] = (h / 2 - 1) * f.strides[2];
        out.data_offset[2] = (h / 2 - 1) * f.strides[1];
        for i in 0..3 {
            out.linesize[i] = -(f.strides[i] as i32);
        }
        out.pts = pkt.pts;
        out.pkt_duration = pkt.duration;
        out.time_base = pkt.time_base;

        // next_prev_index = cur_index; next_cur_index = (cur_index - 1) & 15.
        self.prev_index = cur_index;
        self.cur_index = (cur_index + NB_FRAMES - 1) & (NB_FRAMES - 1);

        Ok(out)
    }
}

impl Decoder for MimicDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        // mimic_decode_init: no extradata or parameter use; the first packet
        // fixes the dimensions.
        self.vlc = Some(block_vlc()?);
        self.frames = Default::default();
        self.cur_index = 15;
        self.prev_index = 0;
        self.dims_set = false;
        self.width = 0;
        self.height = 0;
        self.swap_buf.clear();
        self.queue.clear();
        self.flushed = false;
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
                let frame = self.decode_frame_inner(pkt)?;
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
        // avcodec_flush_buffers: mimic has no flush callback, so the
        // reference ring and the slot indices survive.
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MIMIC
    }

    fn name(&self) -> &'static str {
        "mimic"
    }
}

/// `vlc_decode_block()`: decode one DCT block.
fn vlc_decode_block(
    gb: &mut GetBitContext,
    vlc: &VlcTable,
    num_coeffs: i32,
    qscale: i32,
    block: &mut [i16; 64],
) -> Result<(), i32> {
    block.fill(0);
    block[0] = ((gb.get_bits(8) as i32) << 3) as i16;

    let mut pos: usize = 1;
    while (pos as i32) < num_coeffs {
        let vlc_code = vlc.get_vlc2(gb, MIMIC_VLC_MAX_DEPTH);
        if vlc_code == 0 {
            // end-of-block code
            return Ok(());
        }
        if vlc_code < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let vlc_code = vlc_code as u32;
        // pos_add and num_bits are coded in the vlc code.
        pos += (vlc_code & 15) as usize;
        let num_bits = vlc_code >> 4;

        if pos >= 64 {
            return Err(AVERROR_INVALIDDATA);
        }

        let value = gb.get_bits(num_bits as i32);
        let mut coeff = vlcdec_lookup(num_bits as usize, value as usize);
        if pos < 3 {
            coeff *= 16;
        } else {
            // C: (coeff * qscale) / 1001 (truncating division)
            coeff = (coeff * qscale) / 1001;
        }
        block[COL_ZAG[pos] as usize] = coeff as i16;
        pos += 1;
    }
    Ok(())
}

/// `hdsp.put_pixels_tab[1][0]` (8x8 put, no rounding): copy 8 rows of 8 bytes.
fn put_pixels8(dst: &mut [u8], dst_off: usize, stride: usize, src: &[u8], src_off: usize) {
    for r in 0..8 {
        let d = dst_off + r * stride;
        let s = src_off + r * stride;
        if let (Some(dd), Some(ss)) = (dst.get_mut(d..d + 8), src.get(s..s + 8)) {
            dd.copy_from_slice(ss);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_bitstream::writer::PutBitContext;

    fn params() -> AVCodecParameters {
        AVCodecParameters::new(0, AV_CODEC_ID_MIMIC)
    }

    fn open_dec() -> MimicDecoder {
        let mut d = MimicDecoder::new();
        d.open(&params()).unwrap();
        d
    }

    fn header(width: u16, height: u16, is_p: bool, num_coeffs: u8, quality: u16) -> Vec<u8> {
        let mut h = vec![0u8; MIMIC_HEADER_SIZE];
        h[0] = 0x00;
        h[1] = 0x01;
        h[2..4].copy_from_slice(&quality.to_le_bytes());
        h[4..6].copy_from_slice(&width.to_le_bytes());
        h[6..8].copy_from_slice(&height.to_le_bytes());
        h[8..12].copy_from_slice(&0x82A9_267Cu32.to_le_bytes());
        h[12..16].copy_from_slice(&u32::from(is_p).to_le_bytes());
        h[16] = num_coeffs;
        h
    }

    /// Wrap a desired post-bswap bitstream into a packet: the payload is the
    /// 32-bit byte-swapped form the decoder reads back. The stream is padded
    /// with zero bytes to a whole number of words.
    fn packet(
        width: u16,
        height: u16,
        is_p: bool,
        num_coeffs: u8,
        quality: u16,
        swapped: &[u8],
    ) -> Vec<u8> {
        let mut p = header(width, height, is_p, num_coeffs, quality);
        let mut s = swapped.to_vec();
        while s.len() % 4 != 0 {
            s.push(0);
        }
        for w in s.chunks_exact(4) {
            p.extend_from_slice(&[w[3], w[2], w[1], w[0]]);
        }
        p
    }

    fn swapped_bits(f: impl FnOnce(&mut PutBitContext)) -> Vec<u8> {
        let mut pb = PutBitContext::new();
        f(&mut pb);
        pb.finish()
    }

    fn plane_dims(f: &AVFrame, p: usize) -> (usize, usize) {
        let w = f.width as usize;
        let h = f.height as usize;
        if p == 0 {
            (w, h)
        } else {
            (w / 2, h / 2)
        }
    }

    /// Read one plane in display order honouring negative linesizes and the
    /// data offset (`flip_swap_frame` output).
    fn raster_plane(f: &AVFrame, p: usize) -> Vec<u8> {
        let (w, h) = plane_dims(f, p);
        let ls = i64::from(f.linesize[p]);
        let base = f.data_offset[p] as i64;
        let data = f.buf[p].as_ref().unwrap().as_slice();
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                out[y * w + x] = data[(base + y as i64 * ls + x as i64) as usize];
            }
        }
        out
    }

    fn packed_frame(f: &AVFrame) -> Vec<u8> {
        let mut v = Vec::new();
        for p in 0..3 {
            v.extend_from_slice(&raster_plane(f, p));
        }
        v
    }

    #[test]
    fn block_vlc_is_canonical() {
        let vlc = block_vlc().unwrap();
        // Canonical codes assigned in huffbits order.
        assert_eq!(vlc.code_of(0x10), Some((0b00, 2)));
        assert_eq!(vlc.code_of(0x20), Some((0b01, 2)));
        assert_eq!(vlc.code_of(0x30), Some((0b100, 3)));
        assert_eq!(vlc.code_of(0x00), Some((0b1010, 4))); // end of block
        assert_eq!(vlc.code_of(0x11), Some((0b1011, 4)));
        assert_eq!(vlc.code_of(0x40), Some((0b1100, 4)));
        assert_eq!(vlc.code_of(0x50), Some((0b11010, 5)));
        assert_eq!(vlc.code_of(0x7E).map(|(_, l)| l), Some(30));
        assert_eq!(vlc.max_len(), 30);
    }

    #[test]
    fn vlcdec_lookup_rows() {
        assert_eq!(vlcdec_lookup(0, 0), 0);
        assert_eq!(vlcdec_lookup(1, 0), -1);
        assert_eq!(vlcdec_lookup(1, 1), 1);
        assert_eq!(vlcdec_lookup(2, 0), -3);
        assert_eq!(vlcdec_lookup(2, 3), 2);
        assert_eq!(vlcdec_lookup(6, 0), -63);
        assert_eq!(vlcdec_lookup(6, 63), 32);
        assert_eq!(vlcdec_lookup(7, 0), -127);
        assert_eq!(vlcdec_lookup(7, 63), 96);
        // C spills row 7's values >= 64 into row 8 (which continues the
        // sign/magnitude sequence: -95, 95, ...).
        assert_eq!(vlcdec_lookup(7, 64), -95);
        assert_eq!(vlcdec_lookup(7, 127), 64);
        // ... and row 8 past 64 entries reads out of bounds in C.
        assert_eq!(vlcdec_lookup(8, 64), 0);
    }

    #[test]
    fn insufficient_data() {
        let mut d = open_dec();
        for n in 0..=MIMIC_HEADER_SIZE {
            let pkt = vec![0u8; n];
            assert_eq!(
                d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap_err(),
                AVERROR_INVALIDDATA
            );
        }
    }

    #[test]
    fn invalid_dimensions() {
        let mut d = open_dec();
        let pkt = packet(320, 120, false, 0, 4500, &[]);
        assert_eq!(
            d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn resolution_change_is_patchwelcome() {
        let mut d = open_dec();
        let swapped = swapped_bits(|pb| {
            for _ in 0..(20 * 15 + 10 * 8 + 10 * 8) {
                pb.put_bits(8, 0);
            }
        });
        let pkt = packet(160, 120, false, 0, 4500, &swapped);
        d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();
        let pkt = packet(320, 240, true, 0, 4500, &[0; 8]);
        assert_eq!(
            d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap_err(),
            AVERROR_PATCHWELCOME
        );
    }

    #[test]
    fn pframe_first_is_invalid() {
        let mut d = open_dec();
        let pkt = packet(320, 240, true, 0, 4500, &[0; 8]);
        assert_eq!(
            d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // dimensions were fixed by the (failed) first packet, like the C
        // ff_set_dimensions before the keyframe check
        assert!(d.dims_set);
        assert_eq!((d.width, d.height), (320, 240));
    }

    /// DC-only I-frame: every block reads one 8-bit DC coefficient. The
    /// simple IDCT maps DC d to a constant pixel plane of value d.
    #[test]
    fn iframe_dc_only() {
        let nblocks = 40 * 30 + 20 * 15 + 20 * 15;
        let swapped = swapped_bits(|pb| {
            for _ in 0..nblocks {
                pb.put_bits(8, 16);
            }
        });
        let pkt = packet(320, 240, false, 0, 4500, &swapped);
        let mut d = open_dec();
        let f = d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_YUV420P);
        assert_eq!((f.width, f.height), (320, 240));
        for p in 0..3 {
            let r = raster_plane(&f, p);
            assert_eq!(r.len(), plane_dims(&f, p).0 * plane_dims(&f, p).1);
            assert!(r.iter().all(|&v| v == 16), "plane {p}");
        }
    }

    /// Payload is read through a 32-bit byte swap; the first DC byte of the
    /// payload [0x12, 0x34, 0x56, 0x78] is therefore 0x78.
    #[test]
    fn payload_is_32bit_bswapped() {
        let nblocks = 40 * 30 + 20 * 15 + 20 * 15;
        let mut swapped = vec![0u8; nblocks];
        swapped[..4].copy_from_slice(&[0x78, 0x56, 0x34, 0x12]);
        let pkt = packet(320, 240, false, 0, 4500, &swapped);
        assert_eq!(&pkt[MIMIC_HEADER_SIZE..MIMIC_HEADER_SIZE + 4], &[0x12, 0x34, 0x56, 0x78]);
        let mut d = open_dec();
        let f = d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();
        let y = raster_plane(&f, 0);
        // First block (internal top-left) lands in the bottom rows after
        // the flip; DC 0x78 -> pixels 0x78.
        for r in (240 - 8)..240 {
            for x in 0..8 {
                assert_eq!(y[r * 320 + x], 0x78, "({x},{r})");
            }
        }
        assert!(y[..(240 - 8) * 320].iter().all(|&v| v == 0));
    }

    /// Fill one 320x240 I-frame with a DC-only constant, then a P-frame whose
    /// luma blocks alternate backreference / copy-from-previous / coded, and
    /// whose chroma blocks are all coded.
    #[test]
    fn pframe_backref_copy_and_coded() {
        let mut d = open_dec();
        let nblocks = 40 * 30 + 20 * 15 + 20 * 15;
        let swapped = swapped_bits(|pb| {
            for _ in 0..nblocks {
                pb.put_bits(8, 16);
            }
        });
        let pkt = packet(320, 240, false, 0, 4500, &swapped);
        let f0 = d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();

        // After frame 0: cur = 14, prev = 15, so backref 1 hits frame 15.
        let swapped = swapped_bits(|pb| {
            for _y in 0..30 {
                for x in 0..40 {
                    match x % 3 {
                        0 => {
                            // change (luma bit 0) + backreference to frame 15
                            pb.put_bits(1, 0);
                            pb.put_bits(1, 1);
                            pb.put_bits(4, 1);
                        }
                        1 => {
                            // no change: copy from previous frame
                            pb.put_bits(1, 1);
                        }
                        _ => {
                            // change + coded block, DC 0
                            pb.put_bits(1, 0);
                            pb.put_bits(1, 0);
                            pb.put_bits(8, 0);
                        }
                    }
                }
            }
            for _ in 0..(20 * 15 * 2) {
                // chroma: change bit 1 + coded block, DC 0
                pb.put_bits(1, 1);
                pb.put_bits(8, 0);
            }
        });
        let pkt = packet(320, 240, true, 0, 4500, &swapped);
        let f1 = d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();
        let y0 = raster_plane(&f0, 0);
        let y1 = raster_plane(&f1, 0);
        for by in 0..30 {
            for bx in 0..40 {
                // internal block origin
                let ix = bx * 8;
                let iy = by * 8;
                for r in 0..8 {
                    // flipped row of the output for internal row iy + r
                    let oy = 240 - 1 - (iy + r);
                    for c in 0..8 {
                        let o = oy * 320 + ix + c;
                        let expected = match bx % 3 {
                            0 | 1 => y0[o],
                            _ => 0,
                        };
                        assert_eq!(y1[o], expected, "block ({bx},{by}) ({c},{r})");
                    }
                }
            }
        }
    }

    /// A backreference to an empty slot is rejected by the C (it logs
    /// "Buggy sample" and leaves the block untouched); it must not panic.
    #[test]
    fn invalid_backref_leaves_block_untouched() {
        let mut d = open_dec();
        let nblocks = 40 * 30 + 20 * 15 + 20 * 15;
        let swapped = swapped_bits(|pb| {
            for _ in 0..nblocks {
                pb.put_bits(8, 16);
            }
        });
        let pkt = packet(320, 240, false, 0, 4500, &swapped);
        d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();

        // After frame 0: cur = 14, prev = 15; backref 2 -> slot 0 (empty).
        let swapped = swapped_bits(|pb| {            // luma block 0: change + backref 2
            pb.put_bits(1, 0);
            pb.put_bits(1, 1);
            pb.put_bits(4, 2);
            // remaining luma blocks: copy from previous
            for _ in 1..(40 * 30) {
                pb.put_bits(1, 1);
            }
            // chroma: change + coded DC 16
            for _ in 0..(20 * 15 * 2) {
                pb.put_bits(1, 1);
                pb.put_bits(8, 16);
            }
        });
        let pkt = packet(320, 240, true, 0, 4500, &swapped);
        let f = d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();
        let y = raster_plane(&f, 0);
        // block 0 stored row 0 is at display row 239
        for x in 0..8 {
            assert_eq!(y[239 * 320 + x], 0, "untouched block x={x}");
        }
        // a copied block (block 1) still carries frame 0's value
        for x in 8..16 {
            assert_eq!(y[239 * 320 + x], 16, "copied block x={x}");
        }
    }

    #[test]
    fn truncated_and_garbage_never_panic() {
        let mut d = open_dec();
        let nblocks = 40 * 30 + 20 * 15 + 20 * 15;
        let swapped = swapped_bits(|pb| {
            for _ in 0..nblocks {
                pb.put_bits(8, 0x40);
            }
        });
        let pkt = packet(320, 240, false, 8, 4500, &swapped);
        let f = d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();
        assert_eq!(f.width, 320);
        // A sample of truncations of a real packet: decode or error, never
        // panic (the whole-packet truncation sweep runs in the oracle test).
        let step = (pkt.len() / 150).max(1);
        for cut in (0..pkt.len()).step_by(step) {
            let _ = d.decode_frame_inner(&AVPacket::new(&pkt[..cut]));
        }
        // Pseudo-random garbage, interleaved with the valid packet.
        let mut s = 0x1234_5678u32;
        for i in 0..100 {
            let len = (s % 500) as usize;
            let mut g = Vec::with_capacity(len);
            for _ in 0..len {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                g.push((s >> 24) as u8);
            }
            let _ = d.decode_frame_inner(&AVPacket::new(&g));
            if i % 10 == 0 {
                let _ = d.decode_frame_inner(&AVPacket::new(&pkt));
            }
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        }
    }

    #[test]
    fn send_receive_and_flush() {
        let mut d = open_dec();
        assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
        let nblocks = 40 * 30 + 20 * 15 + 20 * 15;
        let swapped = swapped_bits(|pb| {
            for _ in 0..nblocks {
                pb.put_bits(8, 0);
            }
        });
        let pkt = packet(320, 240, false, 0, 4500, &swapped);
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        assert!(d.receive_frame().is_ok());
        d.send_packet(None).unwrap();
        assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
        d.flush();
        assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
        // The reference ring survives a flush (C has no flush callback).
        assert!(d.frames[d.prev_index].is_some());
    }

    #[test]
    fn frame_reordering_slots() {
        let mut d = open_dec();
        assert_eq!((d.cur_index, d.prev_index), (15, 0));
        let swapped = swapped_bits(|pb| {
            for _ in 0..(40 * 30 + 20 * 15 + 20 * 15) {
                pb.put_bits(8, 0);
            }
        });
        let pkt = packet(320, 240, false, 0, 4500, &swapped);
        d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();
        assert_eq!((d.cur_index, d.prev_index), (14, 15));
        d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();
        assert_eq!((d.cur_index, d.prev_index), (13, 14));
    }
}
