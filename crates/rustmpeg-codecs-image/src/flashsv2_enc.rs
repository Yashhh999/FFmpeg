//! Flash Screen Video Version 2 encoder - literal port of
//! `libavcodec/flashsv2enc.c`.
//!
//! Frame layout: a 4-byte bit-packed header (block width/16-1, image width,
//! block height/16-1, image height) plus a flags byte, followed by one entry
//! per block: a big-endian compressed size (0 = predicted from the previous
//! keyframe) and, for non-empty blocks, a flags byte, optional diff-window
//! `start`/`len`, and a zlib stream. The "hybrid 15/7" colour mode writes one
//! palette byte or a two-byte 15-bit colour per pixel; rows are stored
//! bottom-up exactly like the decoder consumes them.
//!
//! Deviations (documented, safety/ownership only):
//! * Out-of-range plane reads are zero-filled instead of reading out of
//!   bounds.
//! * Blocks keep integer offsets into the frame/key/data buffers instead of C
//!   pointers; the layout and observable results are identical.
//! * `deflate()` is emulated with the workspace deflate. At compression
//!   level 0 the emulation reproduces zlib's stored blocks *including* the
//!   dictionary-primed path (raw stored blocks + running Adler-32), so packets
//!   are byte-identical to FFmpeg 9.1. At other levels a valid fixed-Huffman
//!   stream is emitted instead of zlib's entropy-coded stream (decodable, not
//!   byte-identical).
//! * `ff_alloc_packet`'s fixed buffer is a growable `Vec`; upstream ignores
//!   the error return of `write_bitstream` in `flashsv2_encode_frame`, which
//!   is propagated here instead.

// Block coordinates and dimensions are bounded by open() (<= 4095) and the
// 64x64 block constants, so the C-style casts cannot truncate.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::doc_markdown,
    clippy::similar_names,
    clippy::struct_excessive_bools,
    clippy::unreadable_literal,
    clippy::unused_self
)]

use rustmpeg_bitstream::{PutBitContext, deflate_zlib_fixed, deflate_zlib_stored};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FLASHSV2;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `HAS_IFRAME_IMAGE` (`flashsv2enc.c`).
pub const HAS_IFRAME_IMAGE: u8 = 0x02;
/// `HAS_PALLET_INFO`.
pub const HAS_PALLET_INFO: u8 = 0x01;

/// `COLORSPACE_BGR`.
pub const COLORSPACE_BGR: u8 = 0x00;
/// `COLORSPACE_15_7`.
pub const COLORSPACE_15_7: u8 = 0x10;
/// `HAS_DIFF_BLOCKS`.
pub const HAS_DIFF_BLOCKS: u8 = 0x04;
/// `ZLIB_PRIME_COMPRESS_CURRENT`.
pub const ZLIB_PRIME_COMPRESS_CURRENT: u8 = 0x02;
/// `ZLIB_PRIME_COMPRESS_PREVIOUS`.
pub const ZLIB_PRIME_COMPRESS_PREVIOUS: u8 = 0x01;

/// `FF_COMPRESSION_DEFAULT`.
pub const FF_COMPRESSION_DEFAULT: i32 = -1;

/// Block size chosen by `optimum_block_width/height` in the
/// `FLASHSV2_DUMB` build.
const BLOCK_WIDTH: i32 = 64;
const BLOCK_HEIGHT: i32 = 64;

/// `Block` (`flashsv2enc.c`): buffer offsets replace the C pointers.
#[derive(Debug, Clone, Copy, Default)]
struct Block {
    /// `b->enc` offset inside the frame or key buffer.
    enc_off: usize,
    /// `b->sl_begin` / `b->sl_end` offsets inside `enc`.
    sl_begin: usize,
    sl_end: usize,
    /// `b->enc_size`.
    enc_size: usize,
    /// `b->data` offset inside the data buffer.
    data_off: usize,
    /// `b->data_size`.
    data_size: usize,
    start: u8,
    len: u8,
    dirty: bool,
    col: u8,
    row: u8,
    width: u8,
    height: u8,
    flags: u8,
}

/// `Palette` (`flashsv2enc.c`).
struct Palette {
    colors: [u32; 128],
    index: Vec<u8>,
}

impl Palette {
    fn new() -> Self {
        Self {
            colors: [0; 128],
            index: vec![0; 1 << 15],
        }
    }
}

/// `default_screen_video_v2_palette[128]`.
const DEFAULT_SCREEN_VIDEO_V2_PALETTE: [u32; 128] = [
    0x00000000, 0x00333333, 0x00666666, 0x00999999, 0x00CCCCCC, 0x00FFFFFF, 0x00330000, 0x00660000,
    0x00990000, 0x00CC0000, 0x00FF0000, 0x00003300, 0x00006600, 0x00009900, 0x0000CC00, 0x0000FF00,
    0x00000033, 0x00000066, 0x00000099, 0x000000CC, 0x000000FF, 0x00333300, 0x00666600, 0x00999900,
    0x00CCCC00, 0x00FFFF00, 0x00003333, 0x00006666, 0x00009999, 0x0000CCCC, 0x0000FFFF, 0x00330033,
    0x00660066, 0x00990099, 0x00CC00CC, 0x00FF00FF, 0x00FFFF33, 0x00FFFF66, 0x00FFFF99, 0x00FFFFCC,
    0x00FF33FF, 0x00FF66FF, 0x00FF99FF, 0x00FFCCFF, 0x0033FFFF, 0x0066FFFF, 0x0099FFFF, 0x00CCFFFF,
    0x00CCCC33, 0x00CCCC66, 0x00CCCC99, 0x00CCCCFF, 0x00CC33CC, 0x00CC66CC, 0x00CC99CC, 0x00CCFFCC,
    0x0033CCCC, 0x0066CCCC, 0x0099CCCC, 0x00FFCCCC, 0x00999933, 0x00999966, 0x009999CC, 0x009999FF,
    0x00993399, 0x00996699, 0x0099CC99, 0x0099FF99, 0x00339999, 0x00669999, 0x00CC9999, 0x00FF9999,
    0x00666633, 0x00666699, 0x006666CC, 0x006666FF, 0x00663366, 0x00669966, 0x0066CC66, 0x0066FF66,
    0x00336666, 0x00996666, 0x00CC6666, 0x00FF6666, 0x00333366, 0x00333399, 0x003333CC, 0x003333FF,
    0x00336633, 0x00339933, 0x0033CC33, 0x0033FF33, 0x00663333, 0x00993333, 0x00CC3333, 0x00FF3333,
    0x00003366, 0x00336600, 0x00660033, 0x00006633, 0x00330066, 0x00663300, 0x00336699, 0x00669933,
    0x00993366, 0x00339966, 0x00663399, 0x00996633, 0x006699CC, 0x0099CC66, 0x00CC6699, 0x0066CC99,
    0x009966CC, 0x00CC9966, 0x0099CCFF, 0x00CCFF99, 0x00FF99CC, 0x0099FFCC, 0x00CC99FF, 0x00FFCC99,
    0x00111111, 0x00222222, 0x00444444, 0x00555555, 0x00AAAAAA, 0x00BBBBBB, 0x00DDDDDD, 0x00EEEEEE,
];

/// Flash Screen Video Version 2 encoder (`flashsv2enc.c`).
pub struct FlashSv2Encoder {
    compression_level: i32,
    gop_size: i32,
    keyint_min: i32,
    global_quality: i32,
    frame_num: i64,
    last_key_frame: i64,

    current_frame: Vec<u8>,
    key_frame: Vec<u8>,
    encbuffer: Vec<u8>,
    keybuffer: Vec<u8>,
    databuffer: Vec<u8>,
    blockbuffer: Vec<u8>,

    frame_blocks: Vec<Block>,
    key_blocks: Vec<Block>,
    blocks_size: usize,

    use15_7: bool,
    dist: i32,

    rows: usize,
    cols: usize,

    image_width: i32,
    image_height: i32,
    block_width: i32,
    block_height: i32,
    flags: u8,
    use_custom_palette: bool,
    palette_type: i32,
    palette: Palette,

    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for FlashSv2Encoder {
    fn default() -> Self {
        Self {
            compression_level: FF_COMPRESSION_DEFAULT,
            // AVCodecContext default (`options_table.h`: gop_size = 12).
            gop_size: 12,
            keyint_min: 0,
            global_quality: 0,
            frame_num: 0,
            last_key_frame: 0,
            current_frame: Vec::new(),
            key_frame: Vec::new(),
            encbuffer: Vec::new(),
            keybuffer: Vec::new(),
            databuffer: Vec::new(),
            blockbuffer: Vec::new(),
            frame_blocks: Vec::new(),
            key_blocks: Vec::new(),
            blocks_size: 0,
            use15_7: false,
            dist: 0,
            rows: 0,
            cols: 0,
            image_width: 0,
            image_height: 0,
            block_width: 0,
            block_height: 0,
            flags: 0,
            use_custom_palette: false,
            palette_type: -1,
            palette: Palette::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

/// Copy `n` bytes from `src[src_off..]` into `dst`, zero-filling reads past
/// the end of `src` (documented safe-layer deviation from C's unchecked
/// `memcpy`).
fn copy_row(dst: &mut [u8], src: &[u8], src_off: usize, n: usize) {
    for (j, d) in dst.iter_mut().take(n).enumerate() {
        *d = src.get(src_off + j).copied().unwrap_or(0);
    }
}

/// `memcmp(src + off1, buf + off2, n) != 0`, zero-filling past either end.
fn rows_differ(a: &[u8], a_off: usize, b: &[u8], b_off: usize, n: usize) -> bool {
    (0..n).any(|j| a.get(a_off + j).copied().unwrap_or(0) != b.get(b_off + j).copied().unwrap_or(0))
}

/// Adler-32 over the concatenation of `parts` (zlib `adler32`).
fn adler32(parts: &[&[u8]]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for part in parts {
        for &byte in *part {
            a = (a + u32::from(byte)) % 65521;
            b = (b + a) % 65521;
        }
    }
    (b << 16) | a
}

/// Raw DEFLATE stored blocks (`deflate_stored` at `Z_FINISH`): chunks of at
/// most 65535 bytes, last one final. No zlib header/trailer.
fn raw_stored_blocks(data: &[u8], out: &mut Vec<u8>) {
    let mut chunks = data.chunks(65535).peekable();
    if data.is_empty() {
        out.extend_from_slice(&[1u8, 0, 0, 0xFF, 0xFF]);
        return;
    }
    while let Some(chunk) = chunks.next() {
        let bfinal: u8 = u8::from(chunks.peek().is_none());
        out.push(bfinal);
        let len = chunk.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
}

impl FlashSv2Encoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `avctx->compression_level` (`-1` = zlib default; 0..=9 otherwise).
    /// Out-of-range values are rejected by [`Encoder::open`], like upstream.
    pub fn set_compression_level(&mut self, level: i32) {
        self.compression_level = level;
    }

    /// `avctx->gop_size` (<= 0 disables periodic keyframes).
    pub fn set_gop_size(&mut self, gop: i32) {
        self.gop_size = gop;
    }

    /// `avctx->keyint_min`.
    pub fn set_keyint_min(&mut self, min: i32) {
        self.keyint_min = min;
    }

    /// `avctx->global_quality` (0 selects the hybrid 15/7 colour mode).
    pub fn set_global_quality(&mut self, q: i32) {
        self.global_quality = q;
    }

    fn frame_size(&self) -> usize {
        (self.image_width as usize) * (self.image_height as usize) * 3
    }

    fn stride(&self) -> usize {
        self.image_width as usize * 3
    }

    /// `init_blocks()`.
    #[allow(clippy::too_many_arguments)]
    fn init_blocks(
        blocks: &mut [Block],
        cols: usize,
        rows: usize,
        block_width: i32,
        block_height: i32,
        image_width: i32,
        image_height: i32,
        with_data: bool,
    ) {
        let mut enc = 0usize;
        let mut dat = 0usize;
        for col in 0..cols {
            for row in 0..rows {
                let b = &mut blocks[col + row * cols];
                b.width = if col < cols - 1 {
                    block_width
                } else {
                    image_width - (col as i32) * block_width
                } as u8;
                b.height = if row < rows - 1 {
                    block_height
                } else {
                    image_height - (row as i32) * block_height
                } as u8;
                b.row = row as u8;
                b.col = col as u8;
                b.enc_off = enc;
                b.data_off = dat;
                enc += (b.width as usize) * (b.height as usize) * 3;
                dat += if with_data {
                    (b.width as usize) * (b.height as usize) * 6
                } else {
                    0
                };
            }
        }
    }

    /// `update_block_dimensions()`.
    fn update_block_dimensions(&mut self, block_width: i32, block_height: i32) -> Result<(), i32> {
        if block_width <= 0 || block_height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.block_width = block_width;
        self.block_height = block_height;
        self.rows = ((self.image_height + block_height - 1) / block_height) as usize;
        self.cols = ((self.image_width + block_width - 1) / block_width) as usize;
        let nblocks = self.rows * self.cols;
        if nblocks > self.blocks_size / std::mem::size_of::<Block>() {
            self.frame_blocks = vec![Block::default(); nblocks];
            self.key_blocks = vec![Block::default(); nblocks];
            self.blocks_size = nblocks * std::mem::size_of::<Block>();
        }
        Self::init_blocks(
            &mut self.frame_blocks,
            self.cols,
            self.rows,
            block_width,
            block_height,
            self.image_width,
            self.image_height,
            true,
        );
        Self::init_blocks(
            &mut self.key_blocks,
            self.cols,
            self.rows,
            block_width,
            block_height,
            self.image_width,
            self.image_height,
            false,
        );
        self.blockbuffer = vec![0; (block_width as usize) * (block_height as usize) * 6];
        Ok(())
    }

    /// `new_key_frame()`.
    fn new_key_frame(&mut self) {
        self.key_blocks.copy_from_slice(&self.frame_blocks);
        self.key_frame.copy_from_slice(&self.current_frame);
        for b in &mut self.key_blocks {
            b.sl_begin = 0;
            b.sl_end = 0;
            b.data_off = 0;
        }
        let n = self.frame_size();
        self.keybuffer[..n].copy_from_slice(&self.encbuffer[..n]);
    }

    /// `write_palette()`: not implemented upstream (returns -1).
    fn write_palette(&mut self, _buf: &mut [u8]) -> i32 {
        -1
    }

    /// `write_header()`.
    fn write_header(&mut self, buf: &mut [u8]) -> i32 {
        if buf.len() < 5 {
            return -1;
        }
        let mut pb = PutBitContext::with_capacity(4);
        pb.put_bits(4, ((self.block_width >> 4) - 1) as u64);
        pb.put_bits(12, self.image_width as u64);
        pb.put_bits(4, ((self.block_height >> 4) - 1) as u64);
        pb.put_bits(12, self.image_height as u64);
        pb.flush_put_bits();
        let out = pb.output().to_vec();
        buf[..4].copy_from_slice(&out[..4]);

        let mut buf_pos = 4usize;
        buf[buf_pos] = self.flags;
        buf_pos += 1;

        if self.flags & HAS_PALLET_INFO != 0 {
            let len = self.write_palette(&mut buf[buf_pos..]);
            if len < 0 {
                return -1;
            }
            buf_pos += len as usize;
        }

        buf_pos as i32
    }

    /// `write_block()`.
    fn write_block(&self, b: &Block, buf: &mut [u8]) -> i32 {
        let mut buf_pos = 0usize;
        let mut block_size = b.data_size as u32;

        if b.flags & HAS_DIFF_BLOCKS != 0 {
            block_size += 2;
        }
        if b.flags & ZLIB_PRIME_COMPRESS_CURRENT != 0 {
            block_size += 2;
        }
        if block_size > 0 {
            block_size += 1;
        }
        if buf.len() < block_size as usize + 2 {
            return -1;
        }

        buf[buf_pos] = (block_size >> 8) as u8;
        buf_pos += 1;
        buf[buf_pos] = block_size as u8;
        buf_pos += 1;

        if block_size == 0 {
            return buf_pos as i32;
        }

        buf[buf_pos] = b.flags;
        buf_pos += 1;

        if b.flags & HAS_DIFF_BLOCKS != 0 {
            buf[buf_pos] = b.start;
            buf_pos += 1;
            buf[buf_pos] = b.len;
            buf_pos += 1;
        }
        if b.flags & ZLIB_PRIME_COMPRESS_CURRENT != 0 {
            buf[buf_pos] = b.col;
            buf_pos += 1;
            buf[buf_pos] = b.row;
            buf_pos += 1;
        }

        let n = b.data_size.min(buf.len() - buf_pos);
        buf[buf_pos..buf_pos + n].copy_from_slice(&self.databuffer[b.data_off..b.data_off + n]);
        buf_pos += n;

        buf_pos as i32
    }

    /// `encode_bgr()`.
    fn encode_bgr(enc: &mut [u8], b: &mut Block, src: &[u8], stride: usize) -> usize {
        let w3 = b.width as usize * 3;
        let h = b.height as usize;
        let base = b.enc_off;
        let mut i = 0usize;
        while i < b.start as usize {
            copy_row(&mut enc[base + i * w3..base + (i + 1) * w3], src, i * stride, w3);
            i += 1;
        }
        b.sl_begin = base + i * w3;
        while i < b.start as usize + b.len as usize {
            copy_row(&mut enc[base + i * w3..base + (i + 1) * w3], src, i * stride, w3);
            i += 1;
        }
        b.sl_end = base + i * w3;
        while i < h {
            copy_row(&mut enc[base + i * w3..base + (i + 1) * w3], src, i * stride, w3);
            i += 1;
        }
        b.enc_size = h * w3;
        b.enc_size
    }

    /// `pixel_color15()`.
    fn pixel_color15(src: &[u8]) -> u32 {
        let s0 = u32::from(src.first().copied().unwrap_or(0));
        let s1 = u32::from(src.get(1).copied().unwrap_or(0));
        let s2 = u32::from(src.get(2).copied().unwrap_or(0));
        (s0 >> 3) | ((s1 & 0xf8) << 2) | ((s2 & 0xf8) << 7)
    }

    /// `chroma_diff()`.
    fn chroma_diff(c1: u32, c2: u32) -> u32 {
        let t1 = (c1 & 0xff) + ((c1 & 0xff00) >> 8) + ((c1 & 0xff_0000) >> 16);
        let t2 = (c2 & 0xff) + ((c2 & 0xff00) >> 8) + ((c2 & 0xff_0000) >> 16);
        t1.abs_diff(t2)
            + (c1 & 0xff).abs_diff(c2 & 0xff)
            + ((c1 & 0xff00) >> 8).abs_diff((c2 & 0xff00) >> 8)
            + ((c1 & 0xff_0000) >> 16).abs_diff((c2 & 0xff_0000) >> 16)
    }

    /// `pixel_bgr()`.
    fn pixel_bgr(src: &[u8]) -> u32 {
        let s0 = u32::from(src.first().copied().unwrap_or(0));
        let s1 = u32::from(src.get(1).copied().unwrap_or(0));
        let s2 = u32::from(src.get(2).copied().unwrap_or(0));
        s0 | (s1 << 8) | (s2 << 16)
    }

    /// `pixel_color7_slow()`.
    fn pixel_color7_slow(palette: &Palette, color: u32) -> i32 {
        let mut min = 0x7fff_ffffi32;
        let mut minc = -1i32;
        for (i, &c) in palette.colors.iter().enumerate() {
            let diff = Self::chroma_diff(c, color) as i32;
            if diff < min {
                min = diff;
                minc = i as i32;
            }
        }
        minc
    }

    /// `write_pixel_15_7()`: writes 1 or 2 bytes, returns the count.
    fn write_pixel_15_7(palette: &Palette, dest: &mut [u8], src: &[u8], dist: i32) -> usize {
        let c15 = Self::pixel_color15(src);
        let color = Self::pixel_bgr(src);
        let d15 = Self::chroma_diff(color, color & 0x00f8_f8f8) as i32;
        let c7 = palette.index[c15 as usize];
        let d7 = Self::chroma_diff(color, palette.colors[c7 as usize]) as i32;
        if dist + d15 >= d7 {
            if !dest.is_empty() {
                dest[0] = c7;
            }
            1
        } else {
            if dest.len() >= 2 {
                dest[0] = 0x80 | ((c15 >> 8) as u8);
                dest[1] = c15 as u8;
            }
            2
        }
    }

    /// `update_palette_index()`.
    fn update_palette_index(palette: &mut Palette) {
        for r in (4..256).step_by(8) {
            for g in (4..256).step_by(8) {
                for b in (4..256).step_by(8) {
                    let bgr = b | (g << 8) | (r << 16);
                    let c15 = (b >> 3) | ((g & 0xf8) << 2) | ((r & 0xf8) << 7);
                    let index = Self::pixel_color7_slow(palette, bgr);
                    palette.index[c15 as usize] = index as u8;
                }
            }
        }
    }

    /// `generate_default_palette()`.
    fn generate_default_palette(palette: &mut Palette) -> i32 {
        palette.colors = DEFAULT_SCREEN_VIDEO_V2_PALETTE;
        Self::update_palette_index(palette);
        0
    }

    /// `generate_optimum_palette()`: not implemented upstream (returns -1).
    fn generate_optimum_palette(&mut self) -> i32 {
        -1
    }

    /// `encode_15_7_sl()`.
    fn encode_15_7_sl(
        palette: &Palette,
        dest: &mut [u8],
        src: &[u8],
        width: usize,
        dist: i32,
    ) -> usize {
        let mut len = 0usize;
        for x in 0..width {
            let p = 3 * x;
            let s = src.get(p..).unwrap_or(&[]);
            len += Self::write_pixel_15_7(palette, &mut dest[len..], s, dist);
        }
        len
    }

    /// `encode_15_7()`.
    fn encode_15_7(
        enc: &mut [u8],
        palette: &Palette,
        b: &mut Block,
        src: &[u8],
        stride: usize,
        dist: i32,
    ) -> usize {
        let h = b.height as usize;
        let w = b.width as usize;
        let base = b.enc_off;
        let mut ptr = 0usize;
        let mut i = 0usize;
        while i < b.start as usize {
            let srow = src.get(i * stride..).unwrap_or(&[]);
            ptr += Self::encode_15_7_sl(palette, &mut enc[base + ptr..], srow, w, dist);
            i += 1;
        }
        b.sl_begin = base + ptr;
        while i < b.start as usize + b.len as usize {
            let srow = src.get(i * stride..).unwrap_or(&[]);
            ptr += Self::encode_15_7_sl(palette, &mut enc[base + ptr..], srow, w, dist);
            i += 1;
        }
        b.sl_end = base + ptr;
        while i < h {
            let srow = src.get(i * stride..).unwrap_or(&[]);
            ptr += Self::encode_15_7_sl(palette, &mut enc[base + ptr..], srow, w, dist);
            i += 1;
        }
        b.enc_size = ptr;
        ptr
    }

    /// zlib `deflate()` emulation (see module docs).
    fn deflate(&self, data: &[u8]) -> Vec<u8> {
        if self.compression_level == 0 {
            deflate_zlib_stored(data)
        } else {
            // Level -1 (zlib default) and 1..9 both take the entropy-coded
            // path upstream; only the stored path is reproduced exactly.
            deflate_zlib_fixed(data)
        }
    }

    /// `encode_zlib()`: compress `sl_begin..sl_end` into the block's data
    /// region; returns the compressed size.
    fn encode_zlib(&mut self, b: &Block) -> usize {
        let (lo, hi) = (b.sl_begin.min(b.sl_end), b.sl_begin.max(b.sl_end));
        let comp = self.deflate(&self.encbuffer[lo..hi]);
        let cap = (b.width as usize) * (b.height as usize) * 6;
        let n = comp.len().min(cap);
        self.databuffer[b.data_off..b.data_off + n].copy_from_slice(&comp[..n]);
        n
    }

    /// `encode_zlibprime()`: dictionary-primed variant; returns the
    /// compressed size written to `buf`.
    fn encode_zlibprime(&self, b: &Block, prev: &Block, buf: &mut [u8]) -> usize {
        let (lo, hi) = (b.sl_begin.min(b.sl_end), b.sl_begin.max(b.sl_end));
        let data = &self.encbuffer[lo..hi];
        let prime_end = (prev.enc_off + prev.enc_size).min(self.keybuffer.len());
        let prime = &self.keybuffer[prev.enc_off.min(prime_end)..prime_end];
        let mut out = Vec::with_capacity(data.len() + 16);
        if self.compression_level == 0 {
            // zlib's stream header was overwritten by the final call: the
            // payload is raw stored blocks plus the running Adler-32 over the
            // primed dictionary and the new data.
            raw_stored_blocks(data, &mut out);
        } else {
            // Fixed-Huffman raw deflate (header/trailer stripped); the
            // decoder re-primes the dictionary and checksum itself.
            let full = deflate_zlib_fixed(data);
            out.extend_from_slice(&full[2..full.len() - 4]);
        }
        out.extend_from_slice(&adler32(&[prime, data]).to_be_bytes());
        let n = out.len().min(buf.len());
        buf[..n].copy_from_slice(&out[..n]);
        n
    }

    /// `encode_block()`: `src_off` is the block origin inside
    /// `current_frame`; rows are addressed with the image stride.
    fn encode_block(&mut self, block_index: usize, keyframe: bool, src_off: usize) {
        let mut b = self.frame_blocks[block_index];
        let prev = self.key_blocks[block_index];
        let stride = self.stride();
        if b.flags & COLORSPACE_15_7 != 0 {
            Self::encode_15_7(
                &mut self.encbuffer,
                &self.palette,
                &mut b,
                &self.current_frame[src_off.min(self.current_frame.len())..],
                stride,
                self.dist,
            );
        } else {
            Self::encode_bgr(
                &mut self.encbuffer,
                &mut b,
                &self.current_frame[src_off.min(self.current_frame.len())..],
                stride,
            );
        }

        if b.len > 0 {
            b.data_size = self.encode_zlib(&b);
            if !keyframe {
                let mut buf = std::mem::take(&mut self.blockbuffer);
                let size = self.encode_zlibprime(&b, &prev, &mut buf);
                if size < b.data_size {
                    b.data_size = size;
                    self.databuffer[b.data_off..b.data_off + size].copy_from_slice(&buf[..size]);
                    b.flags |= ZLIB_PRIME_COMPRESS_PREVIOUS;
                }
                self.blockbuffer = buf;
            }
        } else {
            b.data_size = 0;
        }
        self.frame_blocks[block_index] = b;
    }

    /// `compare_sl()`.
    fn compare_sl(
        b: &mut Block,
        src: &[u8],
        src_off: usize,
        frame: &mut [u8],
        key: &[u8],
        pos: usize,
        y: u8,
    ) {
        let n = b.width as usize * 3;
        if rows_differ(src, src_off, frame, pos, n) {
            b.dirty = true;
            let end = (pos + n).min(frame.len());
            let start = pos.min(end);
            for j in 0..end - start {
                frame[start + j] = src.get(src_off + j).copied().unwrap_or(0);
            }
        }
        if rows_differ(src, src_off, key, pos, n) {
            if b.len == 0 {
                b.start = y;
            }
            b.len = y.wrapping_add(1).wrapping_sub(b.start);
        }
    }

    /// `mark_all_blocks()`.
    fn mark_all_blocks(&mut self, src: &[u8], stride: i32, _keyframe: bool) {
        let stride = stride as usize;
        let image_height = self.image_height;
        let image_width = self.image_width as usize;
        let block_height = self.block_height as usize;
        let block_width = self.block_width as usize;
        let cols = self.cols;
        for sl in (0..image_height).rev() {
            for col in 0..cols {
                let rsl = (image_height - sl - 1) as usize;
                let bi = col + (rsl / block_height) * cols;
                let possl = stride * sl as usize + col * block_width * 3;
                let pos = image_width * rsl * 3 + col * block_width * 3;
                let y = (rsl % block_height) as u8;
                let b = &mut self.frame_blocks[bi];
                Self::compare_sl(b, src, possl, &mut self.current_frame, &self.key_frame, pos, y);
            }
        }
    }

    /// `encode_all_blocks()`.
    fn encode_all_blocks(&mut self, keyframe: bool) {
        let rows = self.rows;
        let cols = self.cols;
        let block_height = self.block_height as usize;
        let block_width = self.block_width as usize;
        let image_width = self.image_width as usize;
        let use15_7 = self.use15_7;
        for row in 0..rows {
            for col in 0..cols {
                let bi = row * cols + col;
                {
                    let b = &mut self.frame_blocks[bi];
                    b.flags = if use15_7 { COLORSPACE_15_7 } else { 0 };
                    if keyframe {
                        b.start = 0;
                        b.len = b.height;
                    } else if !b.dirty {
                        b.start = 0;
                        b.len = 0;
                        b.data_size = 0;
                        continue;
                    } else if b.start != 0 || b.len != b.height {
                        b.flags |= HAS_DIFF_BLOCKS;
                    }
                }
                let src_off = image_width * 3 * block_height * row + block_width * col * 3;
                self.encode_block(bi, keyframe, src_off);
            }
        }
    }

    /// `write_all_blocks()`.
    fn write_all_blocks(&mut self, out: &mut [u8]) -> i32 {
        let rows = self.rows;
        let cols = self.cols;
        let mut buf_pos = 0usize;
        for row in 0..rows {
            for col in 0..cols {
                let bi = row * cols + col;
                let b = self.frame_blocks[bi];
                let len = self.write_block(&b, &mut out[buf_pos..]);
                let f = &mut self.frame_blocks[bi];
                f.start = 0;
                f.len = 0;
                f.dirty = false;
                if len < 0 {
                    return len;
                }
                buf_pos += len as usize;
            }
        }
        buf_pos as i32
    }

    /// `write_bitstream()`.
    fn write_bitstream(&mut self, src: &[u8], stride: i32, keyframe: bool) -> Result<Vec<u8>, i32> {
        self.mark_all_blocks(src, stride, keyframe);
        self.encode_all_blocks(keyframe);

        let mut out = vec![0u8; self.frame_size() + 16384];
        let res = self.write_header(&mut out);
        if res < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut buf_pos = res as usize;
        let res = self.write_all_blocks(&mut out[buf_pos..]);
        if res < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        buf_pos += res as usize;
        out.truncate(buf_pos);
        Ok(out)
    }

    /// `recommend_keyframe()` - a no-op in the `FLASHSV2_DUMB` build.
    fn recommend_keyframe(&mut self, _keyframe: &mut bool) {}

    /// `optimum_use15_7()`.
    fn optimum_use15_7(&self) -> bool {
        self.global_quality == 0
    }

    /// `optimum_dist()`.
    fn optimum_dist(&self) -> i32 {
        15
    }

    /// `reconfigure_at_keyframe()`.
    fn reconfigure_at_keyframe(&mut self) -> Result<(), i32> {
        if BLOCK_WIDTH != self.block_width || BLOCK_HEIGHT != self.block_height {
            self.update_block_dimensions(BLOCK_WIDTH, BLOCK_HEIGHT)?;
        }
        self.use15_7 = self.optimum_use15_7();
        if self.use15_7 {
            if self.use_custom_palette && self.palette_type != 1 {
                if self.generate_optimum_palette() != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.palette_type = 1;
            } else if !self.use_custom_palette && self.palette_type != 0 {
                Self::generate_default_palette(&mut self.palette);
                self.palette_type = 0;
            }
        }
        Ok(())
    }

    /// `flashsv2_encode_frame()`.
    fn encode_frame(&mut self, pict: &AVFrame) -> Result<AVPacket, i32> {
        let mut keyframe = false;
        if self.frame_num == 0 {
            keyframe = true;
        }
        if self.gop_size > 0 && self.frame_num >= self.last_key_frame + i64::from(self.gop_size) {
            keyframe = true;
        }
        if !keyframe && self.frame_num > self.last_key_frame + i64::from(self.keyint_min) {
            self.recommend_keyframe(&mut keyframe);
        }
        if keyframe {
            self.reconfigure_at_keyframe()?;
        }
        if self.use15_7 {
            self.dist = self.optimum_dist();
        }
        let stride = pict.linesize[0];
        if stride < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let plane = pict.plane(0);
        let data = self.write_bitstream(plane, stride, keyframe)?;

        if keyframe {
            self.new_key_frame();
            self.last_key_frame = self.frame_num;
        }

        let mut pkt = AVPacket::new(&data);
        if keyframe {
            pkt.flags |= rustmpeg_util::pkt_flag::KEY;
        }
        pkt.pts = pict.pts;
        pkt.dts = pict.pts;
        pkt.duration = pict.pkt_duration;
        pkt.time_base = pict.time_base;
        self.frame_num += 1;
        Ok(pkt)
    }
}

impl Encoder for FlashSv2Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width > 4095 || par.height > 4095 || par.width < 16 || par.height < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        let comp = if self.compression_level == FF_COMPRESSION_DEFAULT {
            9
        } else {
            self.compression_level
        };
        if !(0..=9).contains(&comp) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.image_width = par.width;
        self.image_height = par.height;
        let frame_size = self.frame_size();
        self.encbuffer = vec![0; frame_size];
        self.keybuffer = vec![0; frame_size];
        self.databuffer = vec![0; frame_size * 6];
        self.current_frame = vec![0; frame_size];
        self.key_frame = vec![0; frame_size];
        self.frame_num = 0;
        self.last_key_frame = 0;
        self.use_custom_palette = false;
        self.palette_type = -1;
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        self.update_block_dimensions(BLOCK_WIDTH, BLOCK_HEIGHT)
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(p) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if p.format != AV_PIX_FMT_BGR24 && p.format != -1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let pkt = self.encode_frame(p)?;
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
        AV_CODEC_ID_FLASHSV2
    }

    fn name(&self) -> &'static str {
        "flashsv2"
    }
}
