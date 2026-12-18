//! FM Screen Capture Codec decoder - literal port of `libavcodec/fmvc.c`
//! (release/9.1).
//!
//! FMVC is a lossless screen-capture codec: key frames carry an LZ-style
//! compressed bitmap (two compression types), delta frames carry per-block
//! XOR updates over a persistent frame buffer. The C code uses
//! `GetByteContext`/`PutByteContext` with the same buffer aliased for both,
//! so the port models that buffer explicitly ([`ByteWriter`]) and keeps the
//! exact clamped seek/read semantics of `bytestream.h`.
//!
//! Pixel formats (from `bits_per_coded_sample`): 16 -> RGB555LE,
//! 24 -> BGR24, 32 -> BGRA. Rows are emitted bottom-up by the C decoder,
//! reproduced here by writing source row `y` to frame row `height-1-y`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FMVC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_BGR24, AV_PIX_FMT_BGRA, AV_PIX_FMT_RGB555LE};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const BLOCK_HEIGHT: u32 = 112;
const BLOCK_WIDTH: u32 = 84;

/// `AVERROR_PATCHWELCOME` = `-MKTAG('P','A','W','E')`.
const AVERROR_PATCHWELCOME: i32 = -0x45574150;

// ------------------------------------------------------- bytestream model

/// `GetByteContext` over a byte slice with FFmpeg's clamping semantics.
#[derive(Clone, Copy)]
struct GetByte<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> GetByte<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.data.len() - self.pos
    }

    fn get_byte(&mut self) -> u8 {
        match self.data.get(self.pos) {
            Some(&v) => {
                self.pos += 1;
                v
            }
            None => 0,
        }
    }

    fn peek_byte(&self) -> u8 {
        self.data.get(self.pos).copied().unwrap_or(0)
    }

    /// `bytestream2_get_le16` (checked variant: short read returns 0 and
    /// moves to the end).
    fn get_le16(&mut self) -> u16 {
        if self.bytes_left() < 2 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u16::from_le_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        v
    }

    /// `bytestream2_get_le32` (checked variant).
    fn get_le32(&mut self) -> u32 {
        if self.bytes_left() < 4 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u32::from_le_bytes(
            self.data[self.pos..self.pos + 4].try_into().unwrap(),
        );
        self.pos += 4;
        v
    }

    /// `bytestream2_skip` (clamped).
    fn skip(&mut self, size: usize) {
        self.pos += size.min(self.bytes_left());
    }
}

/// `PutByteContext` + the aliased buffer it writes into. Back-references
/// read from the same buffer through an independent cursor (the C code
/// initialises a fresh `GetByteContext` over `[buffer_start, buffer_end)` and
/// seeks it), modelled by `read_*` methods taking `&mut cursor`.
struct ByteWriter {
    buf: Vec<u8>,
    pos: usize,
    eof: bool,
}

impl ByteWriter {
    fn new(size: usize) -> Self {
        Self {
            buf: vec![0; size],
            pos: 0,
            eof: false,
        }
    }

    /// `bytestream2_init_writer` (buffer contents are *not* cleared).
    fn init(&mut self) {
        self.pos = 0;
        self.eof = false;
    }

    fn len(&self) -> usize {
        self.buf.len()
    }

    fn tell(&self) -> usize {
        self.pos
    }

    fn put_byte(&mut self, v: u8) {
        if !self.eof && self.pos < self.buf.len() {
            self.buf[self.pos] = v;
            self.pos += 1;
        } else {
            self.eof = true;
        }
    }

    fn put_le32(&mut self, v: u32) {
        if !self.eof && self.buf.len() - self.pos >= 4 {
            self.buf[self.pos..self.pos + 4].copy_from_slice(&v.to_le_bytes());
            self.pos += 4;
        } else {
            self.eof = true;
        }
    }

    /// `bytestream2_seek(gbc, off, SEEK_SET)` - clamp into the buffer.
    fn seek(&self, off: i64) -> usize {
        off.clamp(0, self.buf.len() as i64) as usize
    }

    /// `bytestream2_get_byte` on the back-reference context.
    fn read_byte(&self, cur: &mut usize) -> u8 {
        if *cur < self.buf.len() {
            let v = self.buf[*cur];
            *cur += 1;
            v
        } else {
            0
        }
    }

    /// `bytestream2_get_le32` on the back-reference context.
    fn read_le32(&self, cur: &mut usize) -> u32 {
        if self.buf.len() - *cur < 4 {
            *cur = self.buf.len();
            return 0;
        }
        let v = u32::from_le_bytes(self.buf[*cur..*cur + 4].try_into().unwrap());
        *cur += 4;
        v
    }
}

// ----------------------------------------------------------- decompressors

/// `decode_type2` - the more common LZ variant.
fn decode_type2(gb: &mut GetByte, pb: &mut ByteWriter) {
    let mut repeat: u32 = 0;
    let mut first: u32 = 1;
    let mut opcode: u32 = 0;

    while gb.bytes_left() > 0 {
        while gb.bytes_left() > 0 {
            if first != 0 {
                first = 0;
                if u32::from(gb.peek_byte()) > 17 {
                    let mut len = i32::from(gb.get_byte()) - 17;
                    if len < 4 {
                        loop {
                            pb.put_byte(gb.get_byte());
                            len -= 1;
                            if len == 0 {
                                break;
                            }
                        }
                        opcode = u32::from(gb.peek_byte());
                        continue;
                    } else {
                        loop {
                            pb.put_byte(gb.get_byte());
                            len -= 1;
                            if len == 0 {
                                break;
                            }
                        }
                        opcode = u32::from(gb.peek_byte());
                        if opcode < 0x10 {
                            gb.skip(1);
                            let pos = -((opcode >> 2) as i64)
                                - 4 * i64::from(gb.get_byte())
                                - 2049;
                            let mut gbc = pb.seek(pb.tell() as i64 + pos);
                            let v = pb.read_byte(&mut gbc);
                            pb.put_byte(v);
                            let v = pb.read_byte(&mut gbc);
                            pb.put_byte(v);
                            let v = pb.read_byte(&mut gbc);
                            pb.put_byte(v);
                            let mut len = opcode & 3;
                            if len == 0 {
                                repeat = 1;
                            } else {
                                loop {
                                    pb.put_byte(gb.get_byte());
                                    len -= 1;
                                    if len == 0 {
                                        break;
                                    }
                                }
                                opcode = u32::from(gb.peek_byte());
                            }
                            continue;
                        }
                    }
                }
                repeat = 1;
            }
            if repeat != 0 {
                repeat = 0;
                opcode = u32::from(gb.peek_byte());
                if opcode < 0x10 {
                    gb.skip(1);
                    if opcode == 0 {
                        if gb.peek_byte() == 0 {
                            loop {
                                gb.skip(1);
                                opcode += 255;
                                if !(gb.peek_byte() == 0 && gb.bytes_left() > 0) {
                                    break;
                                }
                            }
                        }
                        opcode += u32::from(gb.get_byte()) + 15;
                    }
                    pb.put_le32(gb.get_le32());
                    let mut i = opcode as i64 - 1;
                    while i > 0 {
                        pb.put_byte(gb.get_byte());
                        i -= 1;
                    }
                    opcode = u32::from(gb.peek_byte());
                    if opcode < 0x10 {
                        gb.skip(1);
                        let pos = -((opcode >> 2) as i64) - 4 * i64::from(gb.get_byte()) - 2049;
                        let mut gbc = pb.seek(pb.tell() as i64 + pos);
                        let v = pb.read_byte(&mut gbc);
                        pb.put_byte(v);
                        let v = pb.read_byte(&mut gbc);
                        pb.put_byte(v);
                        let v = pb.read_byte(&mut gbc);
                        pb.put_byte(v);
                        let mut len = opcode & 3;
                        if len == 0 {
                            repeat = 1;
                        } else {
                            loop {
                                pb.put_byte(gb.get_byte());
                                len -= 1;
                                if len == 0 {
                                    break;
                                }
                            }
                            opcode = u32::from(gb.peek_byte());
                        }
                        continue;
                    }
                }
            }

            if opcode >= 0x40 {
                gb.skip(1);
                let pos = -(((opcode >> 2) & 7) as i64) - 1 - 8 * i64::from(gb.get_byte());
                let mut len = (opcode >> 5) as i64 - 1;
                let mut gbc = pb.seek(pb.tell() as i64 + pos);
                let v = pb.read_byte(&mut gbc);
                pb.put_byte(v);
                let v = pb.read_byte(&mut gbc);
                pb.put_byte(v);
                loop {
                    let v = pb.read_byte(&mut gbc);
                    pb.put_byte(v);
                    len -= 1;
                    if len == 0 {
                        break;
                    }
                }
                let mut len = opcode & 3;
                if len == 0 {
                    repeat = 1;
                } else {
                    loop {
                        pb.put_byte(gb.get_byte());
                        len -= 1;
                        if len == 0 {
                            break;
                        }
                    }
                    opcode = u32::from(gb.peek_byte());
                }
                continue;
            } else if opcode < 0x20 {
                break;
            }
            let mut len = (opcode & 0x1F) as i64;
            gb.skip(1);
            if len == 0 {
                if gb.peek_byte() == 0 {
                    loop {
                        gb.skip(1);
                        len += 255;
                        if !(gb.peek_byte() == 0 && gb.bytes_left() > 0) {
                            break;
                        }
                    }
                }
                len += i64::from(gb.get_byte()) + 31;
            }
            let i = u32::from(gb.get_le16());
            let pos = -i64::from(i >> 2) - 1;
            let mut gbc = pb.seek(pb.tell() as i64 + pos);
            if len < 6 || (pb.tell() as i64 - gbc as i64) < 4 {
                let v = pb.read_byte(&mut gbc);
                pb.put_byte(v);
                let v = pb.read_byte(&mut gbc);
                pb.put_byte(v);
                loop {
                    let v = pb.read_byte(&mut gbc);
                    pb.put_byte(v);
                    len -= 1;
                    if len == 0 {
                        break;
                    }
                }
            } else {
                let v = pb.read_le32(&mut gbc);
                pb.put_le32(v);
                len -= 2;
                while len != 0 {
                    let v = pb.read_byte(&mut gbc);
                    pb.put_byte(v);
                    len -= 1;
                }
            }
            let mut len = i & 3;
            if len == 0 {
                repeat = 1;
            } else {
                loop {
                    pb.put_byte(gb.get_byte());
                    len -= 1;
                    if len == 0 {
                        break;
                    }
                }
                opcode = u32::from(gb.peek_byte());
            }
        }
        gb.skip(1);
        if opcode < 0x10 {
            let pos = -((opcode >> 2) as i64) - 1 - 4 * i64::from(gb.get_byte());
            let mut gbc = pb.seek(pb.tell() as i64 + pos);
            let v = pb.read_byte(&mut gbc);
            pb.put_byte(v);
            let v = pb.read_byte(&mut gbc);
            pb.put_byte(v);
            let mut len = opcode & 3;
            if len == 0 {
                repeat = 1;
            } else {
                loop {
                    pb.put_byte(gb.get_byte());
                    len -= 1;
                    if len == 0 {
                        break;
                    }
                }
                opcode = u32::from(gb.peek_byte());
            }
            continue;
        }
        let mut len = (opcode & 7) as i64;
        if len == 0 {
            if gb.peek_byte() == 0 {
                loop {
                    gb.skip(1);
                    len += 255;
                    if !(gb.peek_byte() == 0 && gb.bytes_left() > 0) {
                        break;
                    }
                }
            }
            len += i64::from(gb.get_byte()) + 7;
        }
        let i = u32::from(gb.get_le16());
        let mut pos = pb.tell() as i64 - 2048 * i64::from(opcode & 8);
        pos -= i64::from(i >> 2);
        if pos == pb.tell() as i64 {
            break;
        }
        pos -= 0x4000;
        let mut gbc = pb.seek(pos);
        if len < 6 || (pb.tell() as i64 - gbc as i64) < 4 {
            let v = pb.read_byte(&mut gbc);
            pb.put_byte(v);
            let v = pb.read_byte(&mut gbc);
            pb.put_byte(v);
            loop {
                let v = pb.read_byte(&mut gbc);
                pb.put_byte(v);
                len -= 1;
                if len == 0 {
                    break;
                }
            }
        } else {
            let v = pb.read_le32(&mut gbc);
            pb.put_le32(v);
            len -= 2;
            while len != 0 {
                let v = pb.read_byte(&mut gbc);
                pb.put_byte(v);
                len -= 1;
            }
        }
        let mut len = i & 3;
        if len == 0 {
            repeat = 1;
        } else {
            loop {
                pb.put_byte(gb.get_byte());
                len -= 1;
                if len == 0 {
                    break;
                }
            }
            opcode = u32::from(gb.peek_byte());
        }
    }
}

/// `decode_type1` - run/back-reference variant.
fn decode_type1(gb: &mut GetByte, pb: &mut ByteWriter) {
    let mut opcode: u32 = 0;
    let mut high = false;

    while gb.bytes_left() > 0 {
        while gb.bytes_left() > 0 {
            let mut len: u32;
            while gb.bytes_left() > 0 {
                opcode = u32::from(gb.get_byte());
                high = opcode >= 0x20;
                if high || opcode != 0 {
                    break;
                }
                opcode = u32::from(gb.get_byte());
                if opcode < 0xF8 {
                    opcode += 32;
                    break;
                }
                let i = opcode - 0xF8;
                if i != 0 {
                    len = 256;
                    let mut i = i;
                    loop {
                        len *= 2;
                        i -= 1;
                        if i == 0 {
                            break;
                        }
                    }
                } else {
                    len = 280;
                }
                loop {
                    pb.put_le32(gb.get_le32());
                    pb.put_le32(gb.get_le32());
                    len -= 8;
                    if !(len != 0 && gb.bytes_left() > 0) {
                        break;
                    }
                }
            }

            if !high {
                loop {
                    pb.put_byte(gb.get_byte());
                    opcode -= 1;
                    if !(opcode != 0 && gb.bytes_left() > 0) {
                        break;
                    }
                }

                while gb.bytes_left() > 0 {
                    opcode = u32::from(gb.get_byte());
                    if opcode >= 0x20 {
                        break;
                    }
                    let pos = -(i64::from(opcode | 32 * u32::from(gb.get_byte())) + 1);
                    let mut gbc = pb.seek(pb.tell() as i64 + pos);
                    let v = pb.read_byte(&mut gbc);
                    pb.put_byte(v);
                    let v = pb.read_byte(&mut gbc);
                    pb.put_byte(v);
                    let v = pb.read_byte(&mut gbc);
                    pb.put_byte(v);
                    pb.put_byte(gb.get_byte());
                }
            }
            high = false;
            if opcode < 0x40 {
                break;
            }
            let pos = -(i64::from((opcode & 0x1F) | 32 * u32::from(gb.get_byte())) + 1);
            let mut gbc = pb.seek(pb.tell() as i64 + pos);
            let v = pb.read_byte(&mut gbc);
            pb.put_byte(v);
            let v = pb.read_byte(&mut gbc);
            pb.put_byte(v);
            len = (opcode >> 5) - 1;
            loop {
                let v = pb.read_byte(&mut gbc);
                pb.put_byte(v);
                len -= 1;
                if !(len != 0 && gbc < pb.len()) {
                    break;
                }
            }
        }
        let mut len = opcode & 0x1F;
        if len == 0 {
            if gb.peek_byte() == 0 {
                loop {
                    gb.skip(1);
                    len += 255;
                    if !(gb.peek_byte() == 0 && gb.bytes_left() > 0) {
                        break;
                    }
                }
            }
            len += u32::from(gb.get_byte()) + 31;
        }
        let pos = -i64::from(gb.get_byte());
        let mut gbc = pb.seek(
            pb.tell() as i64 + pos - (i64::from(gb.get_byte()) << 8),
        );
        if pb.tell() == gbc {
            break;
        }
        if len < 5 || (pb.tell() as i64 - gbc as i64) < 4 {
            let v = pb.read_byte(&mut gbc);
            pb.put_byte(v);
            let v = pb.read_byte(&mut gbc);
            pb.put_byte(v);
            let v = pb.read_byte(&mut gbc);
            pb.put_byte(v);
        } else {
            let v = pb.read_le32(&mut gbc);
            pb.put_le32(v);
            len -= 1;
        }
        loop {
            let v = pb.read_byte(&mut gbc);
            pb.put_byte(v);
            len -= 1;
            if !(len != 0 && gbc < pb.len()) {
                break;
            }
        }
    }
}

// -------------------------------------------------------------- decoder

#[derive(Clone, Copy, Debug, Default)]
struct InterBlock {
    w: i32,
    h: i32,
    size: i32,
    xor: bool,
}

/// FM Screen Capture decoder (`ff_fmvc_decoder`).
pub struct FmvcDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    bpp: i32,
    stride: i32,
    xb: i32,
    yb: i32,
    blocks: Vec<InterBlock>,
    buffer: ByteWriter,
    pbuffer: ByteWriter,
    pix_fmt: i32,
}

impl Default for FmvcDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            bpp: 0,
            stride: 0,
            xb: 0,
            yb: 0,
            blocks: Vec::new(),
            buffer: ByteWriter::new(0),
            pbuffer: ByteWriter::new(0),
            pix_fmt: -1,
        }
    }
}

impl FmvcDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_key(&mut self, gb: &mut GetByte) -> Result<AVFrame, i32> {
        let ty = u32::from(gb.get_le16());
        let size = u32::from(gb.get_le16());
        if size as usize > gb.bytes_left() {
            return Err(AVERROR_INVALIDDATA);
        }
        self.buffer.init();
        if ty == 1 {
            decode_type1(gb, &mut self.buffer);
        } else if ty == 2 {
            decode_type2(gb, &mut self.buffer);
        } else {
            return Err(AVERROR_PATCHWELCOME);
        }

        let row_bytes = self.width as usize * self.bpp as usize;
        let stride_bytes = self.stride as usize * 4;
        let mut out = vec![0u8; row_bytes * self.height as usize];
        let mut src = 0usize;
        let mut y = 0usize;
        while y < self.height as usize {
            let dst_row = self.height as usize - 1 - y;
            if src + row_bytes <= self.buffer.len() {
                out[dst_row * row_bytes..(dst_row + 1) * row_bytes]
                    .copy_from_slice(&self.buffer.buf[src..src + row_bytes]);
            }
            src += stride_bytes;
            if self.buffer.tell() < y * stride_bytes {
                break;
            }
            y += 1;
        }
        Ok(self.make_frame(out))
    }

    fn decode_delta(&mut self, gb: &mut GetByte) -> Result<AVFrame, i32> {
        for b in &mut self.blocks {
            b.xor = false;
        }
        let nb_blocks = u32::from(gb.get_le16());
        if nb_blocks as usize > self.blocks.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        self.pbuffer.init();
        let ty = u32::from(gb.get_le16());
        for _ in 0..nb_blocks {
            let offset = u32::from(gb.get_le16());
            if offset as usize >= self.blocks.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = u32::from(gb.get_le16());
            if size as usize > gb.bytes_left() {
                return Err(AVERROR_INVALIDDATA);
            }
            let start = self.pbuffer.tell();
            if ty == 1 {
                decode_type1(gb, &mut self.pbuffer);
            } else if ty == 2 {
                decode_type2(gb, &mut self.pbuffer);
            } else {
                return Err(AVERROR_PATCHWELCOME);
            }
            if (self.blocks[offset as usize].size as usize) * 4
                != self.pbuffer.tell() - start
            {
                return Err(AVERROR_INVALIDDATA);
            }
            self.blocks[offset as usize].xor = true;
        }

        let stride_bytes = self.stride as usize * 4;
        let mut src = 0usize;
        let mut block = 0usize;
        let mut dst = 0usize;
        for _y in 0..self.yb as usize {
            let mut block_h = self.blocks[block].h as usize;
            let rect = dst;
            for _x in 0..self.xb as usize {
                let block_w = self.blocks[block].w as usize;
                let row = dst;
                block_h = self.blocks[block].h as usize;
                if self.blocks[block].xor {
                    for _k in 0..block_h {
                        let column = dst;
                        // The C loop steps `uint32_t` words: 4 bytes each.
                        for _l in 0..block_w * 4 {
                            let s = self.pbuffer.buf.get(src).copied().unwrap_or(0);
                            if let Some(d) = self.buffer.buf.get_mut(dst) {
                                *d ^= s;
                            }
                            dst += 1;
                            src += 1;
                        }
                        dst = column + stride_bytes;
                    }
                }
                dst = row + block_w * 4;
                block += 1;
            }
            dst = rect + block_h * stride_bytes;
        }

        let row_bytes = self.width as usize * self.bpp as usize;
        let mut out = vec![0u8; row_bytes * self.height as usize];
        for y in 0..self.height as usize {
            let s = y * stride_bytes;
            if s + row_bytes <= self.buffer.len() {
                let dst_row = self.height as usize - 1 - y;
                out[dst_row * row_bytes..(dst_row + 1) * row_bytes]
                    .copy_from_slice(&self.buffer.buf[s..s + row_bytes]);
            }
        }
        Ok(self.make_frame(out))
    }

    fn make_frame(&self, data: Vec<u8>) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.format = self.pix_fmt;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = self.width * self.bpp;
        frame.buf[0] = Some(AVBuffer::from_bytes(&data));
        frame
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = GetByte::new(data);
        gb.skip(2);
        let key_frame = gb.get_le16() != 0;
        if key_frame {
            self.decode_key(&mut gb)
        } else {
            self.decode_delta(&mut gb)
        }
    }
}

impl Decoder for FmvcDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        let bpc = par.bits_per_coded_sample;
        self.pix_fmt = match bpc {
            16 => AV_PIX_FMT_RGB555LE,
            24 => AV_PIX_FMT_BGR24,
            32 => AV_PIX_FMT_BGRA,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        self.bpp = bpc >> 3;

        self.stride = (self.width * bpc + 31) / 32;
        self.xb = self.stride / BLOCK_WIDTH as i32;
        let mut m = self.stride % BLOCK_WIDTH as i32;
        let mut w = BLOCK_WIDTH as i32;
        if m != 0 {
            if m < 37 {
                w = m + BLOCK_WIDTH as i32;
            } else {
                w = m;
                self.xb += 1;
            }
        }

        self.yb = self.height / BLOCK_HEIGHT as i32;
        m = self.height % BLOCK_HEIGHT as i32;
        let mut h = BLOCK_HEIGHT as i32;
        if m != 0 {
            if m < 49 {
                h = m + BLOCK_HEIGHT as i32;
            } else {
                h = m;
                self.yb += 1;
            }
        }

        let nb_blocks = self.xb * self.yb;
        if nb_blocks == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.blocks = vec![InterBlock::default(); nb_blocks as usize];
        let mut block = 0usize;
        for i in 0..self.yb {
            for j in 0..self.xb {
                let b = &mut self.blocks[block];
                if i != self.yb - 1 || j != self.xb - 1 {
                    if i == self.yb - 1 {
                        b.w = BLOCK_WIDTH as i32;
                        b.h = h;
                        b.size = BLOCK_WIDTH as i32 * h;
                    } else if j == self.xb - 1 {
                        b.w = w;
                        b.h = BLOCK_HEIGHT as i32;
                        b.size = BLOCK_HEIGHT as i32 * w;
                    } else {
                        b.w = BLOCK_WIDTH as i32;
                        b.h = BLOCK_HEIGHT as i32;
                        b.size = (BLOCK_WIDTH * BLOCK_HEIGHT) as i32;
                    }
                } else {
                    b.w = w;
                    b.h = h;
                    b.size = w * h;
                }
                block += 1;
            }
        }

        let buffer_size = (self.width * self.height * 4) as usize;
        self.buffer = ByteWriter::new(buffer_size);
        self.pbuffer = ByteWriter::new(buffer_size);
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
                let f = self.decode(pkt.data())?;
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
        AV_CODEC_ID_FMVC
    }

    fn name(&self) -> &'static str {
        "fmvc"
    }
}
