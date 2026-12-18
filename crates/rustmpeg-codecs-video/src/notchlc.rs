//! NotchLC decoder - literal port of `libavcodec/notchlc.c` (release/9.1).
//!
//! NotchLC is a lossless-ish 12-bit 4:4:4(+alpha) intra codec. A packet carries
//! `NLC1` magic, an uncompressed size, and a compression format (0 = LZF,
//! 1 = LZ4, 2 = stored). The uncompressed payload holds texture dimensions,
//! offsets for the luma/alpha/chroma control and data regions, row offsets for
//! luma, and per-macroblock control words. All pixel writes go to a
//! `YUVA444P12` frame.
//!
//! Everything here is a direct transcription of the C control flow including
//! its clamping `bytestream2` semantics, so malformed input degrades exactly
//! as upstream does (never panics).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_NOTCHLC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket,
};
use std::collections::VecDeque;

/// `AV_PIX_FMT_YUVA444P12LE` (pixfmt.h).
const AV_PIX_FMT_YUVA444P12LE: i32 = 187;

/// `MKBETAG('N','L','C','1')`.
const NLC1_TAG: u32 = 0x4E4C_4331;

/// `HISTORY_SIZE` in `lz4_decompress`.
const HISTORY_SIZE: usize = 64 * 1024;

// ------------------------------------------------------------ bytestream

/// `GetByteContext` with FFmpeg's checked (clamping) accessors.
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

    fn tell(&self) -> usize {
        self.pos
    }

    /// `bytestream2_seek(gb, offset, SEEK_SET)` - clamped to `[0, size]`.
    fn seek(&mut self, offset: usize) {
        self.pos = offset.min(self.data.len());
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

    /// `bytestream2_get_le16` (checked: short read yields 0 at EOF).
    fn get_le16(&mut self) -> u16 {
        if self.bytes_left() < 2 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u16::from_le_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        v
    }

    /// `bytestream2_get_le32` (checked).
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

    /// `bytestream2_get_le64` (checked).
    fn get_le64(&mut self) -> u64 {
        if self.bytes_left() < 8 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u64::from_le_bytes(
            self.data[self.pos..self.pos + 8].try_into().unwrap(),
        );
        self.pos += 8;
        v
    }

    /// `bytestream2_get_buffer`: copies `min(dst.len(), bytes_left)` bytes and
    /// advances by that much; returns the number copied.
    fn get_buffer(&mut self, dst: &mut [u8]) -> usize {
        let n = dst.len().min(self.bytes_left());
        dst[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        n
    }
}

// ------------------------------------------------------------------ LZF

/// `ff_lzf_uncompress` (libavcodec/lzf.c) over a clamped byte cursor.
fn lzf_uncompress(gb: &mut GetByte) -> Result<Vec<u8>, i32> {
    let mut out: Vec<u8> = Vec::new();

    // bytestream2_get_bytes_left(gb) > 2
    while gb.bytes_left() > 2 {
        let s = gb.get_byte();

        if s < 32 {
            let size = s as usize + 1;
            let start = out.len();
            out.resize(start + size, 0);
            if gb.get_buffer(&mut out[start..]) != size {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            let mut l = 2 + ((s >> 5) as usize);
            let mut off = (((s & 0x1F) as usize) << 8) + 1;

            if l == 7 + 2 {
                l += gb.get_byte() as usize;
            }
            off += gb.get_byte() as usize;

            if off > out.len() {
                return Err(AVERROR_INVALIDDATA);
            }

            // av_memcpy_backptr: byte-wise copy handles overlap.
            let mut back = out.len() - off;
            for _ in 0..l {
                let v = out[back];
                out.push(v);
                back += 1;
            }
        }
    }

    Ok(out)
}

// ----------------------------------------------------------------- LZ4

/// `lz4_decompress` from notchlc.c. Writes into `dst` (capacity
/// `dst.len()`) but tracks the logical output position like
/// `bytestream2_tell_p`, so the caller's `ret != uncompressed_size` check is
/// bit-identical even when the stream overflows the buffer.
fn lz4_decompress(gb: &mut GetByte, dst_cap: usize) -> Result<(usize, Vec<u8>), i32> {
    let mut history = vec![0u8; HISTORY_SIZE];
    let mut out: Vec<u8> = Vec::with_capacity(dst_cap);
    let mut pos: usize = 0;
    // Logical bytes handed to the PutByteContext (clamped writes still count
    // the full length for `tell_p`).
    let mut written: usize = 0;

    // Flush `n` bytes of history to the output, clamped by the C writer.
    macro_rules! put_history {
        ($n:expr) => {{
            let n: usize = $n;
            let room = dst_cap.saturating_sub(out.len());
            let copy = n.min(room);
            out.extend_from_slice(&history[..copy]);
            written = written.saturating_add(n);
        }};
    }

    loop {
        if gb.bytes_left() == 0 {
            break;
        }
        let token = gb.get_byte();
        let mut num_literals = (token >> 4) as i32;

        if num_literals == 15 {
            loop {
                let current = gb.get_byte();
                if i32::from(current) > i32::MAX - num_literals {
                    return Err(AVERROR_INVALIDDATA);
                }
                num_literals += i32::from(current);
                if current != 255 {
                    break;
                }
            }
        }

        if gb.bytes_left() < num_literals as usize {
            return Err(AVERROR_INVALIDDATA);
        }

        if pos + (num_literals as usize) < HISTORY_SIZE {
            let n = num_literals as usize;
            gb.get_buffer(&mut history[pos..pos + n]);
            pos += n;
        } else {
            while num_literals > 0 {
                history[pos] = gb.get_byte();
                pos += 1;
                if pos == HISTORY_SIZE {
                    put_history!(HISTORY_SIZE);
                    pos = 0;
                }
                num_literals -= 1;
            }
        }

        if gb.bytes_left() == 0 {
            break;
        }

        let delta = gb.get_le16() as usize;
        if delta == 0 {
            return Ok((0, out));
        }
        let mut match_length = 4 + (token & 0x0F) as usize;
        if match_length == 4 + 0x0F {
            loop {
                let current = gb.get_byte();
                if usize::from(current) > (i32::MAX as usize) - match_length {
                    return Err(AVERROR_INVALIDDATA);
                }
                match_length += usize::from(current);
                if current != 255 {
                    break;
                }
            }
        }
        let mut reference_pos = if pos >= delta {
            pos - delta
        } else {
            HISTORY_SIZE + pos - delta
        };
        if pos + match_length < HISTORY_SIZE && reference_pos + match_length < HISTORY_SIZE
        {
            if pos >= reference_pos + match_length || reference_pos >= pos + match_length {
                history.copy_within(reference_pos..reference_pos + match_length, pos);
                pos += match_length;
            } else {
                while match_length > 0 {
                    history[pos] = history[reference_pos];
                    pos += 1;
                    reference_pos += 1;
                    match_length -= 1;
                }
            }
        } else {
            while match_length > 0 {
                history[pos] = history[reference_pos];
                pos += 1;
                reference_pos += 1;
                if pos == HISTORY_SIZE {
                    put_history!(HISTORY_SIZE);
                    pos = 0;
                }
                reference_pos %= HISTORY_SIZE;
                match_length -= 1;
            }
        }
    }

    put_history!(pos);
    Ok((written, out))
}

// --------------------------------------------------------------- helpers

/// `av_clip_uintp2(a, p)`.
fn clip_uintp2(a: i32, p: u32) -> u16 {
    let mask = ((1i64 << p) - 1) as i32;
    if a & !mask != 0 {
        if a < 0 {
            0
        } else {
            mask as u16
        }
    } else {
        a as u16
    }
}

/// Zeroed allocation that reports ENOMEM instead of aborting.
fn alloc_zeroed_u16(len: usize) -> Result<Vec<u16>, i32> {
    let mut v: Vec<u16> = Vec::new();
    v.try_reserve_exact(len).map_err(|_| -12)?;
    v.resize(len, 0);
    Ok(v)
}

// ------------------------------------------------------- block decoding

struct Planes {
    width: usize,
    height: usize,
    y: Vec<u16>,
    u: Vec<u16>,
    v: Vec<u16>,
    a: Vec<u16>,
}

impl Planes {
    fn new(width: usize, height: usize) -> Result<Self, i32> {
        let n = width.saturating_mul(height);
        Ok(Self {
            width,
            height,
            y: alloc_zeroed_u16(n)?,
            u: alloc_zeroed_u16(n)?,
            v: alloc_zeroed_u16(n)?,
            a: alloc_zeroed_u16(n)?,
        })
    }

    fn put(plane: &mut [u16], stride: usize, x: usize, y: usize, value: u16, width: usize, height: usize) {
        if y < height && x < width {
            plane[y * stride + x] = value;
        }
    }

    fn into_frame(self) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.width = self.width as i32;
        frame.height = self.height as i32;
        frame.format = AV_PIX_FMT_YUVA444P12LE;
        let stride = self.width * 2;
        let planes: [Vec<u16>; 4] = [self.y, self.u, self.v, self.a];
        for (i, plane) in planes.into_iter().enumerate() {
            let mut bytes = Vec::with_capacity(plane.len() * 2);
            for v in plane {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            frame.linesize[i] = stride as i32;
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
        }
        frame
    }
}

/// `decode_blocks` - returns the rendered planes.
fn decode_blocks(gb: &mut GetByte, uncompressed_size: u32) -> Result<Planes, i32> {
    let texture_size_x = gb.get_le32();
    let texture_size_y = gb.get_le32();

    // ff_set_dimensions + sane allocation bounds (C would fail allocation for
    // absurd sizes; we reject instead of risking OOM).
    if texture_size_x == 0
        || texture_size_y == 0
        || texture_size_x > 32768
        || texture_size_y > 32768
        || u64::from(texture_size_x) * u64::from(texture_size_y) > (1 << 27)
    {
        return Err(AVERROR_INVALIDDATA);
    }
    let width = texture_size_x as usize;
    let height = texture_size_y as usize;

    let mut uv_offset_data_offset = gb.get_le32();
    if uv_offset_data_offset >= u32::MAX / 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    uv_offset_data_offset = uv_offset_data_offset.wrapping_mul(4);
    if uv_offset_data_offset >= uncompressed_size {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut y_control_data_offset = gb.get_le32();
    if y_control_data_offset >= u32::MAX / 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    y_control_data_offset = y_control_data_offset.wrapping_mul(4);
    if y_control_data_offset >= uncompressed_size {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut a_control_word_offset = gb.get_le32();
    if a_control_word_offset >= u32::MAX / 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    a_control_word_offset = a_control_word_offset.wrapping_mul(4);
    if a_control_word_offset >= uncompressed_size {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut uv_data_offset = gb.get_le32();
    if uv_data_offset >= u32::MAX / 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    uv_data_offset = uv_data_offset.wrapping_mul(4);
    if uv_data_offset >= uncompressed_size {
        return Err(AVERROR_INVALIDDATA);
    }

    let y_data_size = gb.get_le32();
    if y_data_size >= u32::MAX / 4 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut a_data_offset = gb.get_le32();
    if a_data_offset >= u32::MAX / 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    a_data_offset = a_data_offset.wrapping_mul(4);
    if a_data_offset >= uncompressed_size {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut a_count_size = gb.get_le32();
    if a_count_size >= u32::MAX / 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    a_count_size = a_count_size.wrapping_mul(4);
    if a_count_size >= uncompressed_size {
        return Err(AVERROR_INVALIDDATA);
    }
    let _ = a_count_size;

    let data_end = gb.get_le32();
    if data_end > uncompressed_size {
        return Err(AVERROR_INVALIDDATA);
    }

    let y_data_row_offsets = gb.tell();
    if data_end <= y_data_size {
        return Err(AVERROR_INVALIDDATA);
    }
    let y_data_offset = data_end - y_data_size;
    if y_data_offset <= a_data_offset {
        return Err(AVERROR_INVALIDDATA);
    }
    let uv_count_offset = y_data_offset - a_data_offset;

    let mut planes = Planes::new(width, height)?;

    let mut rgb = *gb;
    let mut dgb = *gb;
    rgb.seek(y_data_row_offsets);
    gb.seek(y_control_data_offset as usize);

    // (height + 3) / 4 * ((width + 3) / 4) * 4
    if gb.bytes_left() < ((height + 3) / 4) * ((width + 3) / 4) * 4 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut y = 0usize;
    while y < height {
        let row_offset = rgb.get_le32();
        dgb.seek((y_data_offset.wrapping_add(row_offset)) as usize);

        let mut bit = GetBitContext::init_get_bits(&dgb.data[dgb.pos..]);

        let mut x = 0usize;
        while x < width {
            let item = gb.get_le32();
            let y_min = item & 4095;
            let y_max = (item >> 12) & 4095;
            let y_diff = y_max.wrapping_sub(y_min);
            let mut control = [0u32; 4];
            for (i, c) in control.iter_mut().enumerate() {
                *c = (item >> (24 + 2 * i)) & 3;
            }

            for (i, &c) in control.iter().enumerate() {
                let nb_bits = c + 1;
                let div = (1u32 << nb_bits) - 1;
                let add = div.wrapping_sub(1);
                for col in 0..4usize {
                    let bits = bit.get_bits_le(nb_bits as i32);
                    let val = y_min.wrapping_add(
                        y_diff.wrapping_mul(bits).wrapping_add(add) / div,
                    );
                    let val = clip_uintp2(val as i32, 12);
                    Planes::put(&mut planes.y, width, x + col, y + i, val, width, height);
                }
            }
            x += 4;
        }

        y += 4;
    }

    let mut rgb = *gb;
    let mut dgb = *gb;
    gb.seek(a_control_word_offset as usize);
    if uv_count_offset == a_control_word_offset {
        for row in 0..height {
            for col in 0..width {
                planes.a[row * width + col] = 4095;
            }
        }
    } else {
        if gb.bytes_left() < ((height + 15) / 16) * ((width + 15) / 16) * 8 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut y = 0usize;
        while y < height {
            let mut x = 0usize;
            while x < width {
                let mut m = gb.get_le32();
                let mut offset = gb.get_le32();

                if offset >= u32::MAX / 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                offset = offset
                    .wrapping_mul(4)
                    .wrapping_add(uv_data_offset)
                    .wrapping_add(a_data_offset);
                if offset >= data_end {
                    return Err(AVERROR_INVALIDDATA);
                }

                dgb.seek(offset as usize);

                // release/9.1: one control word per 16x16 block.
                let mut control = dgb.get_le64();
                let alpha0 = (control & 0xFF) as u32;
                let alpha1 = ((control >> 8) & 0xFF) as u32;
                control >>= 16;

                for by in 0..4usize {
                    for bx in 0..4usize {
                        match m & 3 {
                            0 => {
                                for i in 0..4usize {
                                    for j in 0..4usize {
                                        Planes::put(
                                            &mut planes.a,
                                            width,
                                            x + bx * 4 + j,
                                            y + (i + by * 4),
                                            0,
                                            width,
                                            height,
                                        );
                                    }
                                }
                            }
                            1 => {
                                for i in 0..4usize {
                                    for j in 0..4usize {
                                        Planes::put(
                                            &mut planes.a,
                                            width,
                                            x + bx * 4 + j,
                                            y + (i + by * 4),
                                            4095,
                                            width,
                                            height,
                                        );
                                    }
                                }
                            }
                            2 => {
                                for i in 0..4usize {
                                    for j in 0..4usize {
                                        let selector = (control & 7) as u32;
                                        let val = (alpha0
                                            .wrapping_add(
                                                (alpha1.wrapping_sub(alpha0))
                                                    .wrapping_mul(selector),
                                            )
                                            << 4)
                                            as u16;
                                        Planes::put(
                                            &mut planes.a,
                                            width,
                                            x + bx * 4 + j,
                                            y + (i + by * 4),
                                            val,
                                            width,
                                            height,
                                        );
                                    }
                                }
                            }
                            _ => return Err(AVERROR_INVALIDDATA),
                        }
                        control >>= 3;
                        m >>= 2;
                    }
                }
                x += 16;
            }
            y += 16;
        }
    }

    rgb.seek(uv_offset_data_offset as usize);

    let mut y = 0usize;
    while y < height {
        let mut x = 0usize;
        while x < width {
            let offset = rgb.get_le32().wrapping_mul(4) as usize;

            let mut u = [[0i32; 16]; 16];
            let mut v = [[0i32; 16]; 16];

            dgb.seek((uv_data_offset.wrapping_add(offset as u32)) as usize);

            let is8x8 = dgb.get_le16();
            let escape = dgb.get_le16();

            if escape == 0 && is8x8 == 0 {
                let mut u0 = i32::from(dgb.get_byte());
                let mut v0 = i32::from(dgb.get_byte());
                let mut u1 = i32::from(dgb.get_byte());
                let mut v1 = i32::from(dgb.get_byte());
                let mut loc = dgb.get_le32();
                u0 = (u0 << 4) | (u0 & 0xF);
                v0 = (v0 << 4) | (v0 & 0xF);
                u1 = (u1 << 4) | (u1 & 0xF);
                v1 = (v1 << 4) | (v1 & 0xF);
                let udif = u1 - u0;
                let vdif = v1 - v0;

                for i in (0..16).step_by(4) {
                    for j in (0..16).step_by(4) {
                        for ii in 0..4usize {
                            for jj in 0..4usize {
                                u[i + ii][j + jj] =
                                    u0 + ((udif * (loc & 3) as i32 + 2) / 3);
                                v[i + ii][j + jj] =
                                    v0 + ((vdif * (loc & 3) as i32 + 2) / 3);
                            }
                        }
                        loc >>= 2;
                    }
                }
            } else {
                let mut is8x8 = is8x8;
                for i in (0..16).step_by(8) {
                    for j in (0..16).step_by(8) {
                        if is8x8 & 1 != 0 {
                            let mut u0 = i32::from(dgb.get_byte());
                            let mut v0 = i32::from(dgb.get_byte());
                            let mut u1 = i32::from(dgb.get_byte());
                            let mut v1 = i32::from(dgb.get_byte());
                            let mut loc = dgb.get_le32();
                            u0 = (u0 << 4) | (u0 & 0xF);
                            v0 = (v0 << 4) | (v0 & 0xF);
                            u1 = (u1 << 4) | (u1 & 0xF);
                            v1 = (v1 << 4) | (v1 & 0xF);
                            let udif = u1 - u0;
                            let vdif = v1 - v0;

                            for ii in (0..8).step_by(2) {
                                for jj in (0..8).step_by(2) {
                                    for iii in 0..2usize {
                                        for jjj in 0..2usize {
                                            u[i + ii + iii][j + jj + jjj] =
                                                u0 + ((udif * (loc & 3) as i32 + 2) / 3);
                                            v[i + ii + iii][j + jj + jjj] =
                                                v0 + ((vdif * (loc & 3) as i32 + 2) / 3);
                                        }
                                    }
                                    loc >>= 2;
                                }
                            }
                        } else if escape != 0 {
                            for ii in (0..8).step_by(4) {
                                for jj in (0..8).step_by(4) {
                                    let mut u0 = i32::from(dgb.get_byte());
                                    let mut v0 = i32::from(dgb.get_byte());
                                    let mut u1 = i32::from(dgb.get_byte());
                                    let mut v1 = i32::from(dgb.get_byte());
                                    let mut loc = dgb.get_le32();
                                    u0 = (u0 << 4) | (u0 & 0xF);
                                    v0 = (v0 << 4) | (v0 & 0xF);
                                    u1 = (u1 << 4) | (u1 & 0xF);
                                    v1 = (v1 << 4) | (v1 & 0xF);
                                    let udif = u1 - u0;
                                    let vdif = v1 - v0;

                                    for iii in 0..4usize {
                                        for jjj in 0..4usize {
                                            u[i + ii + iii][j + jj + jjj] =
                                                u0 + ((udif * (loc & 3) as i32 + 2) / 3);
                                            v[i + ii + iii][j + jj + jjj] =
                                                v0 + ((vdif * (loc & 3) as i32 + 2) / 3);
                                            loc >>= 2;
                                        }
                                    }
                                }
                            }
                        }
                        is8x8 >>= 1;
                    }
                }
            }

            for i in 0..16usize {
                for j in 0..16usize {
                    if y + i < height && x + j < width {
                        planes.u[(y + i) * width + x + j] = u[i][j] as u16;
                        planes.v[(y + i) * width + x + j] = v[i][j] as u16;
                    }
                }
            }
            x += 16;
        }
        y += 16;
    }

    Ok(planes)
}

// --------------------------------------------------------------- codec

/// NotchLC decoder.
#[derive(Debug)]
pub struct NotchLcDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    lzf_buffer: Vec<u8>,
    uncompressed_buffer: Vec<u8>,
}

impl Default for NotchLcDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            lzf_buffer: Vec::new(),
            uncompressed_buffer: Vec::new(),
        }
    }
}

impl NotchLcDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() <= 40 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut gb = GetByte::new(data);

        if gb.get_le32() != NLC1_TAG {
            return Err(AVERROR_INVALIDDATA);
        }

        let uncompressed_size = gb.get_le32();
        let _compressed_size = gb.get_le32();
        let format = gb.get_le32();

        if format > 2 {
            return Err(AVERROR_PATCHWELCOME);
        }

        match format {
            0 => {
                self.lzf_buffer = lzf_uncompress(&mut gb)?;
                if uncompressed_size as usize > self.lzf_buffer.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                gb = GetByte::new(&self.lzf_buffer[..uncompressed_size as usize]);
            }
            1 => {
                if gb.bytes_left() < uncompressed_size as usize / 255 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let (ret, buf) = lz4_decompress(&mut gb, uncompressed_size as usize)?;
                if ret != uncompressed_size as usize {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.uncompressed_buffer = buf;
                gb = GetByte::new(&self.uncompressed_buffer);
            }
            _ => {}
        }

        let planes = decode_blocks(&mut gb, uncompressed_size)?;
        Ok(planes.into_frame())
    }
}

impl Decoder for NotchLcDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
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
                let frame = self.decode_frame(pkt.data())?;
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
        AV_CODEC_ID_NOTCHLC
    }

    fn name(&self) -> &'static str {
        "notchlc"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lz4_history_wraparound_roundtrip() {
        // A tiny hand-built LZ4 stream: 64KiB of literals then a back-reference
        // across the history boundary.
        let mut stream = Vec::new();
        let literals = vec![0xABu8; HISTORY_SIZE];
        // token: 15 literals, extension 0xFF... to reach 65536
        let mut n = literals.len();
        stream.push(0xF0);
        n -= 15;
        while n >= 255 {
            stream.push(255);
            n -= 255;
        }
        stream.push(n as u8);
        stream.extend_from_slice(&literals);
        // match: delta 1, length 4
        stream.push(0x00);
        stream.push(1);
        stream.push(0);
        let mut gb = GetByte::new(&stream);
        let (ret, out) = lz4_decompress(&mut gb, HISTORY_SIZE + 4).unwrap();
        assert_eq!(ret, HISTORY_SIZE + 4);
        assert_eq!(out.len(), HISTORY_SIZE + 4);
    }

    #[test]
    fn truncated_packets_never_panic() {
        let mut dec = NotchLcDecoder::new();
        for cut in 0..80 {
            let data = vec![0u8; cut];
            let _ = dec.decode_frame(&data);
        }
        // Valid magic, then garbage.
        let mut data = b"1CLN".to_vec();
        data.extend_from_slice(&[0xFF; 100]);
        for cut in 0..data.len() {
            let _ = dec.decode_frame(&data[..cut]);
        }
    }
}
