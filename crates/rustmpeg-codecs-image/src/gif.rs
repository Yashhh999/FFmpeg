//! GIF decoder — subset port of `libavcodec/gifdec.c` (first frame):
//! `GIF87a`/`GIF89a` header, logical screen descriptor, global color
//! table, extension blocks (Graphic Control Extension transparency
//! honored, others skipped as sub-block chains), and the first image
//! descriptor frame decoded through LZW (`libavcodec/lzw.c`, GIF mode,
//! ported faithfully including its code-width growth timing and
//! sub-block handling). Interlaced row order (passes 0/8, 4/8, 2/4,
//! 1/2) is supported; disposal methods / multi-frame compositing are
//! out of the first-frame subset (previous-frame disposal is always
//! `NONE` on the first frame, exactly as upstream initializes it).
//!
//! Output pix_fmt mirrors upstream `gif_decode_init`:
//! `AV_PIX_FMT_RGB32`, which is `BGRA` on little-endian (verified
//! against system ffmpeg 9.1 `ffprobe`: GIF reports `bgra`). Palette
//! colors are stored as abstract `0xFFRRGGBB` u32s (upstream
//! `gif_read_palette`) and written little-endian, giving `[B,G,R,A]`
//! pixel bytes. Before the first frame the canvas is filled with the
//! background color (no transparency set, global palette present) or
//! with `GIF_TRANSPARENT_COLOR` (`0x00FFFFFF`), replicating upstream
//! keyframe fill; transparent indices leave that fill untouched.
//!
//! Linesize is tight (`av_image_get_linesize(..., align 1)`), like
//! `png.rs`.

use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder, Encoder};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::*;
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `GIF_TRANSPARENT_COLOR` (gifdec.c): transparent white fill.
const GIF_TRANSPARENT_COLOR: u32 = 0x00FF_FFFF;

const GIF_TRAILER: u8 = 0x3B;
const GIF_EXTENSION_INTRODUCER: u8 = 0x21;
const GIF_IMAGE_SEPARATOR: u8 = 0x2C;
const GIF_GCE_EXT_LABEL: u8 = 0xF9;

const GCE_DISPOSAL_NONE: i32 = 0;

/// Cursor over the packet bytes (bytestream2 analogue).
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn byte(&mut self) -> Result<u8, i32> {
        let b = *self.data.get(self.pos).ok_or(AVERROR_INVALIDDATA)?;
        self.pos += 1;
        Ok(b)
    }

    fn le16(&mut self) -> Result<u16, i32> {
        let b = self
            .data
            .get(self.pos..self.pos + 2)
            .ok_or(AVERROR_INVALIDDATA)?;
        self.pos += 2;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8], i32> {
        let b = self
            .data
            .get(self.pos..self.pos + n)
            .ok_or(AVERROR_INVALIDDATA)?;
        self.pos += n;
        Ok(b)
    }

    fn skip(&mut self, n: usize) -> Result<(), i32> {
        if self.remaining() < n {
            return Err(AVERROR_INVALIDDATA);
        }
        self.pos += n;
        Ok(())
    }
}

/// Read `nb` RGB triples into abstract `0xFFRRGGBB` palette words
/// (`gif_read_palette`).
fn read_palette(rd: &mut Reader<'_>, pal: &mut [u32; 256], nb: usize) -> Result<(), i32> {
    for entry in pal.iter_mut().take(nb) {
        let rgb = rd.bytes(3)?;
        *entry = 0xFF00_0000 | ((rgb[0] as u32) << 16) | ((rgb[1] as u32) << 8) | rgb[2] as u32;
    }
    Ok(())
}

/// GIF LZW decoder — faithful port of `lzw.c` in `FF_LZW_GIF` mode
/// (`extra_slot = 0`): LSB-first code reading over GIF sub-blocks,
/// code width growth when `slot >= top_slot`, KwKwK handling via the
/// `code == slot` branch. Input is the remaining packet bytes starting
/// at the first sub-block size byte, exactly as upstream hands the
/// rest of its bytestream to `ff_lzw_decode_init`.
struct LzwGif<'a> {
    data: &'a [u8],
    pos: usize,
    bbits: u32,
    bbuf: u32,
    bs: i32,
    codesize: u32,
    cursize: u32,
    curmask: u32,
    clear_code: u32,
    end_code: u32,
    newcodes: u32,
    top_slot: u32,
    slot: u32,
    fc: i32,
    oc: i32,
    sp: usize,
    ended: bool,
    stack: [u8; 4096],
    suffix: [u8; 4096],
    prefix: [u16; 4096],
}

const LZW_MASK: [u32; 17] = [
    0x0000, 0x0001, 0x0003, 0x0007, 0x000F, 0x001F, 0x003F, 0x007F, 0x00FF, 0x01FF, 0x03FF, 0x07FF,
    0x0FFF, 0x1FFF, 0x3FFF, 0x7FFF, 0xFFFF,
];

impl<'a> LzwGif<'a> {
    fn new(codesize: u8, data: &'a [u8]) -> Result<Self, i32> {
        // ff_lzw_decode_init: csize < 1 || csize >= 12 -> -1
        if codesize < 1 || codesize >= 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let codesize = u32::from(codesize);
        let cursize = codesize + 1;
        let clear_code = 1u32 << codesize;
        Ok(Self {
            data,
            pos: 0,
            bbits: 0,
            bbuf: 0,
            bs: 0,
            codesize,
            cursize,
            curmask: LZW_MASK[cursize as usize],
            clear_code,
            end_code: clear_code + 1,
            newcodes: clear_code + 2,
            top_slot: 1u32 << cursize,
            slot: clear_code + 2,
            fc: -1,
            oc: -1,
            sp: 0,
            ended: false,
            stack: [0; 4096],
            suffix: [0; 4096],
            prefix: [0; 4096],
        })
    }

    /// `lzw_get_code`, GIF branch. `bytestream2_get_byte` yields 0 past
    /// the end of input; the early return mirrors upstream's
    /// `bbits < cursize && no bytes left -> end_code` guard.
    fn get_code(&mut self) -> u32 {
        if self.bbits < self.cursize && self.pos >= self.data.len() {
            return self.end_code;
        }
        while self.bbits < self.cursize {
            if self.bs == 0 {
                self.bs = i32::from(self.next_byte());
            }
            let b = u32::from(self.next_byte());
            self.bbuf |= b << self.bbits;
            self.bbits += 8;
            self.bs -= 1;
        }
        let c = self.bbuf;
        self.bbuf >>= self.cursize;
        self.bbits -= self.cursize;
        c & self.curmask
    }

    fn next_byte(&mut self) -> u8 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        if self.pos < self.data.len() {
            self.pos += 1;
        }
        b
    }

    /// `ff_lzw_decode`: fill `out`, return the number of bytes produced
    /// (less than `out.len()` when the stream ends or is invalid, which
    /// upstream's caller treats as "stop this image, keep the frame").
    fn decode_into(&mut self, out: &mut [u8]) -> usize {
        if self.ended {
            return 0;
        }
        let mut written = 0usize;
        'outer: loop {
            while self.sp > 0 {
                self.sp -= 1;
                out[written] = self.stack[self.sp];
                written += 1;
                if written == out.len() {
                    // C: goto the_end, state (sp/oc/fc) persists.
                    return written;
                }
            }
            let c = self.get_code();
            if c == self.end_code {
                self.ended = true;
                break 'outer;
            } else if c == self.clear_code {
                self.cursize = self.codesize + 1;
                self.curmask = LZW_MASK[self.cursize as usize];
                self.slot = self.newcodes;
                self.top_slot = 1u32 << self.cursize;
                self.fc = -1;
                self.oc = -1;
            } else {
                let mut code = c as i32;
                if code == self.slot as i32 && self.fc >= 0 {
                    // KwKwK: emit first char, then the previous string.
                    if self.sp >= self.stack.len() {
                        self.ended = true;
                        break 'outer;
                    }
                    self.stack[self.sp] = self.fc as u8;
                    self.sp += 1;
                    code = self.oc;
                } else if code >= self.slot as i32 {
                    self.ended = true;
                    break 'outer;
                }
                while code >= self.newcodes as i32 {
                    if self.sp >= self.stack.len() || code < 0 || code as usize >= 4096 {
                        self.ended = true;
                        break 'outer;
                    }
                    self.stack[self.sp] = self.suffix[code as usize];
                    self.sp += 1;
                    code = i32::from(self.prefix[code as usize]);
                }
                if self.sp >= self.stack.len() || code < 0 {
                    self.ended = true;
                    break 'outer;
                }
                self.stack[self.sp] = code as u8;
                self.sp += 1;
                if self.slot < self.top_slot && self.oc >= 0 {
                    let s = self.slot as usize;
                    self.suffix[s] = code as u8;
                    self.prefix[s] = self.oc as u16;
                    self.slot += 1;
                }
                self.fc = code;
                self.oc = c as i32;
                // GIF mode: extra_slot = 0.
                if self.slot >= self.top_slot && self.cursize < 12 {
                    self.top_slot <<= 1;
                    self.cursize += 1;
                    self.curmask = LZW_MASK[self.cursize as usize];
                }
            }
        }
        written
    }
}

/// GIF decoder (first frame of each packet).
#[derive(Debug)]
pub struct GifDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
    done: bool,
}

impl GifDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            par: None,
            done: false,
        }
    }

    /// `gif_read_extension`: GCE side effects + sub-block discard.
    fn read_extension(
        rd: &mut Reader<'_>,
        transparent_color_index: &mut i32,
        gce_disposal: &mut i32,
    ) -> Result<(), i32> {
        if rd.remaining() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ext_code = rd.byte()?;
        let mut ext_len = usize::from(rd.byte()?);
        if ext_code == GIF_GCE_EXT_LABEL && ext_len == 4 {
            if rd.remaining() < 5 {
                return Err(AVERROR_INVALIDDATA);
            }
            let gce_flags = rd.byte()?;
            rd.skip(2)?; // delay
            let gce_transparent_index = rd.byte()?;
            *transparent_color_index = if gce_flags & 0x01 != 0 {
                i32::from(gce_transparent_index)
            } else {
                -1
            };
            let disposal = (gce_flags >> 2) & 0x7;
            *gce_disposal = if disposal > 3 {
                GCE_DISPOSAL_NONE
            } else {
                i32::from(disposal)
            };
            ext_len = usize::from(rd.byte()?);
        }
        // discard_ext: skip the sub-block chain.
        while ext_len > 0 {
            if rd.remaining() < ext_len + 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            rd.skip(ext_len)?;
            ext_len = usize::from(rd.byte()?);
        }
        Ok(())
    }

    fn decode_all(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        // gif_read_header1
        if data.len() < 13 {
            return Err(AVERROR_INVALIDDATA);
        }
        if &data[0..6] != b"GIF87a" && &data[0..6] != b"GIF89a" {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut rd = Reader::new(data);
        rd.skip(6)?;
        let screen_width = i32::from(rd.le16()?);
        let screen_height = i32::from(rd.le16()?);
        let packed = rd.byte()?;
        let has_global_palette = packed & 0x80 != 0;
        let bits_per_pixel = (packed & 0x07) + 1;
        let background_color_index = rd.byte()?;
        let _aspect = rd.byte()?;
        if screen_width <= 0 || screen_height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut global_palette = [0u32; 256];
        let mut bg_color: u32 = 0;
        if has_global_palette {
            let n = 1usize << bits_per_pixel;
            read_palette(&mut rd, &mut global_palette, n)?;
            // Upstream indexes unchecked; guard against a bogus index
            // (valid files always have bg_index < n here).
            bg_color = global_palette
                .get(usize::from(background_color_index))
                .copied()
                .unwrap_or(0xFFFF_FFFF);
            if usize::from(background_color_index) >= n {
                bg_color = 0x00FF_FFFF;
            }
        }

        // gif_parse_next_image up to the first image separator.
        let mut transparent_color_index: i32 = -1;
        let mut gce_disposal: i32 = GCE_DISPOSAL_NONE;
        loop {
            if rd.remaining() == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            match rd.byte()? {
                GIF_IMAGE_SEPARATOR => {
                    return self.decode_image(
                        &mut rd,
                        screen_width,
                        screen_height,
                        &global_palette,
                        has_global_palette,
                        bg_color,
                        transparent_color_index,
                        gce_disposal,
                    );
                }
                GIF_EXTENSION_INTRODUCER => {
                    Self::read_extension(&mut rd, &mut transparent_color_index, &mut gce_disposal)?;
                }
                GIF_TRAILER => return Err(AVERROR_INVALIDDATA), // trailer before first image
                _ => return Err(AVERROR_INVALIDDATA),           // bad block label
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_image(
        &mut self,
        rd: &mut Reader<'_>,
        screen_width: i32,
        screen_height: i32,
        global_palette: &[u32; 256],
        has_global_palette: bool,
        bg_color: u32,
        transparent_color_index: i32,
        _gce_disposal: i32,
    ) -> Result<AVFrame, i32> {
        // gif_read_image (first-frame subset: gce_prev_disposal is
        // GCE_DISPOSAL_NONE on a keyframe, so the disposal handling
        // upstream performs here is a no-op for this frame).
        if rd.remaining() < 9 {
            return Err(AVERROR_INVALIDDATA);
        }
        let left = i32::from(rd.le16()?);
        let top = i32::from(rd.le16()?);
        let mut width = i32::from(rd.le16()?);
        let mut height = i32::from(rd.le16()?);
        let flags = rd.byte()?;
        let is_interleaved = flags & 0x40 != 0;
        let has_local_palette = flags & 0x80 != 0;
        let img_bits_per_pixel = (flags & 0x07) + 1;

        let mut pal = [0u32; 256];
        if has_local_palette {
            let pal_size = 1usize << img_bits_per_pixel;
            read_palette(rd, &mut pal, pal_size)?;
        } else {
            if !has_global_palette {
                return Err(AVERROR_INVALIDDATA);
            }
            pal = *global_palette;
        }

        let linesize0 = av_image_get_linesize(AV_PIX_FMT_BGRA, screen_width, 0)
            .map_err(|_| AVERROR_INVALIDDATA)?;
        if linesize0 <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let stride = linesize0 as usize;
        let total = stride
            .checked_mul(screen_height as usize)
            .ok_or(AVERROR_INVALIDDATA)?;
        let mut frame = AVFrame::new();
        frame.width = screen_width;
        frame.height = screen_height;
        frame.format = AV_PIX_FMT_BGRA; // upstream AV_PIX_FMT_RGB32 on LE
        frame.linesize[0] = linesize0;
        let mut out = vec![0u8; total];

        // Keyframe fill (upstream): background color when no
        // transparency was declared and a global palette exists,
        // otherwise the transparent-white color.
        let fill_color = if transparent_color_index == -1 && has_global_palette {
            bg_color
        } else {
            GIF_TRANSPARENT_COLOR
        };
        let fill_bytes = fill_color.to_le_bytes();
        for px in out.chunks_exact_mut(4) {
            px.copy_from_slice(&fill_bytes);
        }

        // Verify/truncate against the screen (upstream warns and
        // truncates width/height, errors on left/top out of range;
        // pw keeps `width` intact for LZW line length).
        if width == 0 || width > screen_width {
            width = screen_width;
        }
        if left >= screen_width {
            return Err(AVERROR_INVALIDDATA);
        }
        if height == 0 || height > screen_height {
            height = screen_height;
        }
        if top >= screen_height {
            return Err(AVERROR_INVALIDDATA);
        }
        let pw = if left + width > screen_width {
            screen_width - left
        } else {
            width
        };
        if top + height > screen_height {
            height = screen_height - top;
        }

        if rd.remaining() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let code_size = rd.byte()?;
        let mut lzw = LzwGif::new(code_size, &rd.data[rd.pos..])?;

        // Destination rows in LZW line order. Interlace passes are
        // gifdec's (0,+8), (4,+8), (2,+4), (1,+2).
        let mut rows: Vec<i32> = Vec::with_capacity(height.max(0) as usize);
        if is_interleaved {
            for (start, step) in [(0, 8), (4, 8), (2, 4), (1, 2)] {
                let mut y = start;
                while y < height {
                    rows.push(y);
                    y += step;
                }
            }
        } else {
            rows.extend(0..height);
        }

        let line_len = width as usize;
        let mut idx_line = vec![0u8; line_len];
        for dst_y in rows {
            let count = lzw.decode_into(&mut idx_line);
            if count != line_len {
                // Upstream: log, goto decode_tail, still return frame.
                break;
            }
            let row_off = (top + dst_y) as usize * stride + left as usize * 4;
            for x in 0..pw as usize {
                let idx = idx_line[x];
                if i32::from(idx) != transparent_color_index {
                    let color = pal[usize::from(idx)].to_le_bytes();
                    let off = row_off + x * 4;
                    out[off..off + 4].copy_from_slice(&color);
                }
            }
        }
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));

        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_GIF);
        par.width = frame.width;
        par.height = frame.height;
        par.format = frame.format;
        if let Some(p) = &mut self.par {
            *p = par;
        } else {
            self.par = Some(par);
        }
        Ok(frame)
    }
}

impl Default for GifDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for GifDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if self.done {
                    return Ok(());
                }
                let frame = self.decode_all(pkt.data())?;
                self.queue.push_back(frame);
                self.done = true;
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed || self.done {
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
        self.done = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_GIF
    }

    fn name(&self) -> &'static str {
        "gif"
    }
}

/// One-shot decode helper (tests/CLI): first frame only.
pub fn decode_gif(data: &[u8]) -> Result<AVFrame, i32> {
    let mut d = GifDecoder::new();
    d.decode_all(data)
}

// ===========================================================================
// Encoder — port of libavcodec/gif.c together with libavcodec/lzwenc.c
// (GIF mode) and avpriv_set_systematic_pal2 (libavutil/imgutils.c).
//
// The encoder consumes RGB8 / BGR8 / RGB4_BYTE / BGR4_BYTE / GRAY8 / PAL8
// frames. For non-PAL8 input the palette is the systematic one for the
// pixel format; PAL8 frames carry their own palette in data[1].
//
// Like upstream, each packet is a self-contained chunk: the first one
// carries the `GIF89a` header + global palette, later ones only the GCE and
// image block. The GCE delay is always the hard-coded 5; the `gif` muxer
// (not this encoder) rewrites it from timestamps and adds the NETSCAPE loop
// extension and the trailing 0x3b, so `-loop`/`-final_delay` do not change
// encoder packets.
// ===========================================================================

// pixfmt.h values not (yet) mirrored in rustmpeg-util::pixfmt.
const AV_PIX_FMT_BGR8: i32 = 17;
const AV_PIX_FMT_BGR4_BYTE: i32 = 19;
const AV_PIX_FMT_RGB8: i32 = 20;
const AV_PIX_FMT_RGB4_BYTE: i32 = 22;

const GF_OFFSETTING: i32 = 1 << 0;
const GF_TRANSDIFF: i32 = 1 << 1;

const GCE_DISPOSAL_INPLACE: i32 = 1;
const GCE_DISPOSAL_BACKGROUND: i32 = 2;

const DEFAULT_TRANSPARENCY_INDEX: u8 = 0x1f;
const AVPALETTE_COUNT: usize = 256;
const AVPALETTE_SIZE: usize = 1024;

/// `av_log2` (0 for 0).
fn av_log2(v: u32) -> u32 {
    if v == 0 { 0 } else { 31 - v.leading_zeros() }
}

/// `avpriv_set_systematic_pal2` (libavutil/imgutils.c): the RGBA word is
/// `0xAARRGGBB` in native (little-endian) storage order.
fn set_systematic_pal2(pix_fmt: i32) -> Result<[u32; AVPALETTE_COUNT], i32> {
    let mut pal = [0u32; AVPALETTE_COUNT];
    for (i, entry) in pal.iter_mut().enumerate() {
        let i = i as u32;
        let (r, g, b);
        match pix_fmt {
            x if x == AV_PIX_FMT_RGB8 => {
                r = (i >> 5) * 36;
                g = ((i >> 2) & 7) * 36;
                b = (i & 3) * 85;
            }
            x if x == AV_PIX_FMT_BGR8 => {
                b = (i >> 6) * 85;
                g = ((i >> 3) & 7) * 36;
                r = (i & 7) * 36;
            }
            x if x == AV_PIX_FMT_RGB4_BYTE => {
                r = (i >> 3) * 255;
                g = ((i >> 1) & 3) * 85;
                b = (i & 1) * 255;
            }
            x if x == AV_PIX_FMT_BGR4_BYTE => {
                b = (i >> 3) * 255;
                g = ((i >> 1) & 3) * 85;
                r = (i & 1) * 255;
            }
            x if x == AV_PIX_FMT_GRAY8 => {
                r = i;
                g = i;
                b = i;
            }
            _ => return Err(AVERROR_EINVAL),
        }
        // C: b + (g << 8) + (r << 16) + (0xFFU << 24) in unsigned int,
        // truncated on assignment to the uint32_t palette entry.
        *entry = (u64::from(b) + (u64::from(g) << 8) + (u64::from(r) << 16) + (0xFFu64 << 24))
            as u32;
    }
    Ok(pal)
}

/// `get_palette_transparency_index`: lowest alpha entry, only when the
/// smallest alpha is below 128. `None` = C NULL palette.
fn get_palette_transparency_index(palette: Option<&[u32; AVPALETTE_COUNT]>) -> i32 {
    let Some(palette) = palette else { return -1 };
    let mut transparent_color_index = -1i32;
    let mut smallest_alpha = 0xffu32;
    for (i, &v) in palette.iter().enumerate() {
        if v >> 24 < smallest_alpha {
            smallest_alpha = v >> 24;
            transparent_color_index = i as i32;
        }
    }
    if smallest_alpha < 128 {
        transparent_color_index
    } else {
        -1
    }
}

/// `shrink_palette`: `map` is only filled for first occurrences (later
/// duplicates keep their previous value, exactly as the C memset-0 array).
fn shrink_palette(
    src: &[u32; AVPALETTE_COUNT],
    map: &mut [u8; AVPALETTE_COUNT],
    dst: &mut [u32; AVPALETTE_COUNT],
    palette_count: &mut usize,
) {
    let mut colors_seen = 0usize;
    for i in 0..AVPALETTE_COUNT {
        let mut seen = false;
        for c in 0..colors_seen {
            if src[i] == dst[c] {
                seen = true;
                break;
            }
        }
        if !seen {
            dst[colors_seen] = src[i];
            map[i] = colors_seen as u8;
            colors_seen += 1;
        }
    }
    *palette_count = colors_seen;
}

// ---------------------------------------------------------------------------
// LZW encoder (libavcodec/lzwenc.c, FF_LZW_GIF, little_endian = 1)
// ---------------------------------------------------------------------------

const LZW_HASH_SIZE: i32 = 16411;
const LZW_HASH_SHIFT: i32 = 6;
const LZW_PREFIX_EMPTY: i32 = -1;
const LZW_PREFIX_FREE: i32 = -2;

/// `Code` in lzwenc.c.
#[derive(Clone, Copy, Default)]
struct LzwCode {
    hash_prefix: i32,
    code: i32,
    suffix: u8,
}

/// `LZWEncodeState`.
struct LzwEncoder {
    clear_code: i32,
    end_code: i32,
    tab: Vec<LzwCode>,
    tabsize: i32,
    bits: i32,
    maxcode: i32,
    output_bytes: i32,
    last_code: i32,
}

/// `hash(head, add)`.
fn lzw_hash(head: i32, add: i32) -> usize {
    let mut head = head ^ (add << LZW_HASH_SHIFT);
    if head >= LZW_HASH_SIZE {
        head -= LZW_HASH_SIZE;
    }
    head as usize
}

/// `hashNext`.
fn lzw_hash_next(head: usize, offset: i32) -> usize {
    let mut head = head as i32 - offset;
    if head < 0 {
        head += LZW_HASH_SIZE;
    }
    head as usize
}

/// `hashOffset`.
fn lzw_hash_offset(head: usize) -> i32 {
    if head != 0 {
        LZW_HASH_SIZE - head as i32
    } else {
        1
    }
}

impl LzwEncoder {
    fn new() -> Self {
        Self {
            clear_code: 0,
            end_code: 0,
            tab: vec![LzwCode::default(); LZW_HASH_SIZE as usize],
            tabsize: 0,
            bits: 0,
            maxcode: 0,
            output_bytes: 0,
            last_code: 0,
        }
    }

    /// `ff_lzw_encode_init` (mode is always FF_LZW_GIF here).
    fn init(&mut self, maxbits: i32) {
        self.clear_code = 256;
        self.end_code = 257;
        self.maxcode = 1 << maxbits;
        self.output_bytes = 0;
        self.last_code = LZW_PREFIX_EMPTY;
        self.bits = 9;
    }

    /// `writeCode` (little_endian = 1).
    fn write_code(&self, pb: &mut PutBitContext, c: i32) {
        pb.put_bits_le(self.bits, c as u64);
    }

    /// `findCode`.
    fn find_code(&self, c: u8, hash_prefix: i32) -> usize {
        let mut h = lzw_hash(hash_prefix.max(0), i32::from(c));
        let hash_offset = lzw_hash_offset(h);
        while self.tab[h].hash_prefix != LZW_PREFIX_FREE {
            if self.tab[h].suffix == c && self.tab[h].hash_prefix == hash_prefix {
                return h;
            }
            h = lzw_hash_next(h, hash_offset);
        }
        h
    }

    /// `addCode`.
    fn add_code(&mut self, c: u8, hash_prefix: i32, hash_code: usize) {
        self.tab[hash_code].code = self.tabsize;
        self.tab[hash_code].suffix = c;
        self.tab[hash_code].hash_prefix = hash_prefix;
        self.tabsize += 1;
        // FF_LZW_GIF adds one to the slot limit.
        if self.tabsize >= (1 << self.bits) + 1 {
            self.bits += 1;
        }
    }

    /// `clearTable`.
    fn clear_table(&mut self, pb: &mut PutBitContext) {
        self.write_code(pb, self.clear_code);
        self.bits = 9;
        for e in self.tab.iter_mut() {
            e.hash_prefix = LZW_PREFIX_FREE;
        }
        for i in 0..256 {
            let h = lzw_hash(0, i);
            self.tab[h].code = i;
            self.tab[h].suffix = i as u8;
            self.tab[h].hash_prefix = LZW_PREFIX_EMPTY;
        }
        self.tabsize = 258;
    }

    /// `writtenBytes`.
    fn written_bytes(&mut self, pb: &PutBitContext) -> i32 {
        let mut ret = pb.put_bytes_count(false);
        ret -= self.output_bytes;
        self.output_bytes += ret;
        ret
    }

    /// `ff_lzw_encode`. The C out-of-space guard cannot trigger with the
    /// GIF buffer size (`buf_size = w*h*2 + 1000`) and the growable writer,
    /// so it is omitted.
    fn encode(&mut self, pb: &mut PutBitContext, input: &[u8]) -> i32 {
        if self.last_code == LZW_PREFIX_EMPTY {
            self.clear_table(pb);
        }
        for &c in input {
            let mut code = self.find_code(c, self.last_code);
            if self.tab[code].hash_prefix == LZW_PREFIX_FREE {
                self.write_code(pb, self.last_code);
                self.add_code(c, self.last_code, code);
                code = lzw_hash(0, i32::from(c));
            }
            self.last_code = self.tab[code].code;
            if self.tabsize >= self.maxcode - 1 {
                self.clear_table(pb);
            }
        }
        self.written_bytes(pb)
    }

    /// `ff_lzw_encode_flush`.
    fn flush(&mut self, pb: &mut PutBitContext) -> i32 {
        if self.last_code != -1 {
            self.write_code(pb, self.last_code);
        }
        self.write_code(pb, self.end_code);
        pb.put_bits_le(1, 0);
        pb.flush_put_bits();
        self.last_code = -1;
        self.written_bytes(pb)
    }
}

// ---------------------------------------------------------------------------
// GIF encoder context
// ---------------------------------------------------------------------------

/// GIF encoder (`libavcodec/gif.c`), default AVOptions (`gifflags =
/// offsetting|transdiff`, `gifimage = 0`, `global_palette = 1`).
pub struct GifEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    format: i32,
    palette: [u32; AVPALETTE_COUNT],
    palette_loaded: bool,
    transparent_index: i32,
    last_frame: Option<AVFrame>,
    shrunk_buf: Option<Vec<u8>>,
    frame_num: i64,
    sar: AVRational,
    /// `gifflags` AVOption (`GF_OFFSETTING | GF_TRANSDIFF` by default).
    pub flags: i32,
    /// `gifimage` AVOption: encode only images per frame.
    pub image: bool,
    /// `global_palette` AVOption.
    pub use_global_palette: bool,
}

impl Default for GifEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            format: -1,
            palette: [0u32; AVPALETTE_COUNT],
            palette_loaded: false,
            transparent_index: -1,
            last_frame: None,
            shrunk_buf: None,
            frame_num: 0,
            sar: AVRational::new(0, 1),
            flags: GF_OFFSETTING | GF_TRANSDIFF,
            image: false,
            use_global_palette: true,
        }
    }
}

impl GifEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Row `y` of the packed plane, `width` bytes.
    fn row<'a>(&self, buf: &'a [u8], linesize: usize, y: usize) -> Result<&'a [u8], i32> {
        let start = y * linesize;
        let end = start + self.width as usize;
        buf.get(start..end).ok_or(AVERROR_INVALIDDATA)
    }

    /// `is_image_translucent`.
    fn is_image_translucent(&self, buf: &[u8], linesize: usize) -> bool {
        let trans = self.transparent_index;
        if trans < 0 {
            return false;
        }
        for y in 0..self.height as usize {
            let Ok(row) = self.row(buf, linesize, y) else {
                return false;
            };
            if row.contains(&(trans as u8)) {
                return true;
            }
        }
        false
    }

    /// `gif_crop_translucent`.
    fn crop_translucent(
        &self,
        buf: &[u8],
        linesize: usize,
        width: &mut i32,
        height: &mut i32,
        x_start: &mut i32,
        y_start: &mut i32,
    ) {
        let trans = self.transparent_index as u8;
        if self.flags & GF_OFFSETTING == 0 || self.transparent_index < 0 {
            return;
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let mut x_end = w as i32 - 1;
        let mut y_end = h as i32 - 1;

        // crop top
        while *y_start < y_end {
            let mut is_trans = true;
            let row = &buf[linesize * *y_start as usize..][..w];
            for &px in row {
                if px != trans {
                    is_trans = false;
                    break;
                }
            }
            if !is_trans {
                break;
            }
            *y_start += 1;
        }
        // crop bottom
        while y_end > *y_start {
            let mut is_trans = true;
            let row = &buf[linesize * y_end as usize..][..w];
            for &px in row {
                if px != trans {
                    is_trans = false;
                    break;
                }
            }
            if !is_trans {
                break;
            }
            y_end -= 1;
        }
        // crop left (rows y_start..y_end, y_end exclusive)
        while *x_start < x_end {
            let mut is_trans = true;
            for i in *y_start..y_end {
                if buf[linesize * i as usize + *x_start as usize] != trans {
                    is_trans = false;
                    break;
                }
            }
            if !is_trans {
                break;
            }
            *x_start += 1;
        }
        // crop right
        while x_end > *x_start {
            let mut is_trans = true;
            for i in *y_start..y_end {
                if buf[linesize * i as usize + x_end as usize] != trans {
                    is_trans = false;
                    break;
                }
            }
            if !is_trans {
                break;
            }
            x_end -= 1;
        }

        *height = y_end + 1 - *y_start;
        *width = x_end + 1 - *x_start;
    }

    /// `gif_crop_opaque`.
    #[allow(clippy::too_many_arguments)]
    fn crop_opaque(
        &self,
        buf: &[u8],
        linesize: usize,
        width: &mut i32,
        height: &mut i32,
        x_start: &mut i32,
        y_start: &mut i32,
    ) {
        if self.flags & GF_OFFSETTING == 0 {
            return;
        }
        let Some(last) = &self.last_frame else { return };
        let ref_linesize = last.linesize[0];
        if ref_linesize <= 0 {
            return;
        }
        let ref_linesize = ref_linesize as usize;
        let ref_buf = last.plane(0);
        let w = self.width as usize;
        let h = self.height as usize;
        let mut x_end = w as i32 - 1;
        let mut y_end = h as i32 - 1;

        // skip common lines
        while *y_start < y_end {
            let ys = *y_start as usize;
            if ref_buf[ys * ref_linesize..][..w] != buf[ys * linesize..][..w] {
                break;
            }
            *y_start += 1;
        }
        while y_end > *y_start {
            let ye = y_end as usize;
            if ref_buf[ye * ref_linesize..][..w] != buf[ye * linesize..][..w] {
                break;
            }
            y_end -= 1;
        }
        *height = y_end + 1 - *y_start;

        // skip common columns
        while *x_start < x_end {
            let mut same_column = true;
            for y in *y_start..=y_end {
                let (yu, xu) = (y as usize, *x_start as usize);
                if ref_buf[yu * ref_linesize + xu] != buf[yu * linesize + xu] {
                    same_column = false;
                    break;
                }
            }
            if !same_column {
                break;
            }
            *x_start += 1;
        }
        while x_end > *x_start {
            let mut same_column = true;
            for y in *y_start..=y_end {
                let (yu, xu) = (y as usize, x_end as usize);
                if ref_buf[yu * ref_linesize + xu] != buf[yu * linesize + xu] {
                    same_column = false;
                    break;
                }
            }
            if !same_column {
                break;
            }
            x_end -= 1;
        }
        *width = x_end + 1 - *x_start;
    }

    /// `pick_palette_entry`: first unused index in the (cropped) image.
    fn pick_palette_entry(&self, buf: &[u8], linesize: usize, w: usize, h: usize) -> i32 {
        let mut histogram = [0u32; AVPALETTE_COUNT];
        for y in 0..h {
            let row = &buf[y * linesize..][..w];
            for &px in row {
                histogram[px as usize] += 1;
            }
        }
        for (i, &count) in histogram.iter().enumerate() {
            if count == 0 {
                return i as i32;
            }
        }
        -1
    }

    /// `gif_image_write_image`: appends one frame's payload to `out`.
    fn write_image(&mut self, frame: &AVFrame, out: &mut Vec<u8>) -> Result<(), i32> {
        let linesize = frame.linesize[0];
        if linesize <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let linesize = linesize as usize;
        let buf = frame.plane(0);

        // PAL8: the frame carries the palette in data[1].
        let mut palette: Option<[u32; AVPALETTE_COUNT]> = None;
        if self.format == AV_PIX_FMT_PAL8 {
            let pal_bytes = frame.plane(1);
            if pal_bytes.len() < AVPALETTE_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut pal = [0u32; AVPALETTE_COUNT];
            for (i, e) in pal.iter_mut().enumerate() {
                *e = u32::from_le_bytes(pal_bytes[4 * i..4 * i + 4].try_into().unwrap());
            }
            if !self.palette_loaded {
                self.palette = pal;
                self.transparent_index = get_palette_transparency_index(Some(&pal));
                self.palette_loaded = true;
                if self.use_global_palette {
                    palette = None;
                } else {
                    palette = Some(pal);
                }
            } else if self.palette == pal {
                palette = None;
            } else {
                palette = Some(pal);
            }
        }

        let mut width = self.width;
        let mut height = self.height;
        let mut x_start = 0i32;
        let mut y_start = 0i32;
        let mut trans = self.transparent_index;
        let mut bcid;
        let mut honor_transparency = (self.flags & GF_TRANSDIFF) != 0
            && self.last_frame.is_some()
            && palette.is_none();
        let mut shrunk_palette = [0xFFFF_FFFFu32; AVPALETTE_COUNT];
        let mut map = [0u8; AVPALETTE_COUNT];
        let mut shrunk_palette_count = 0usize;

        let disposal;
        if !self.image && self.is_image_translucent(buf, linesize) {
            self.crop_translucent(
                buf,
                linesize,
                &mut width,
                &mut height,
                &mut x_start,
                &mut y_start,
            );
            honor_transparency = false;
            disposal = GCE_DISPOSAL_BACKGROUND;
        } else {
            // gif_crop_opaque only crops when no local palette is in use
            if palette.is_none() {
                self.crop_opaque(
                    buf,
                    linesize,
                    &mut width,
                    &mut height,
                    &mut x_start,
                    &mut y_start,
                );
            }
            disposal = GCE_DISPOSAL_INPLACE;
        }

        if self.image || self.frame_num == 0 {
            // GIF header
            let global_palette = palette.unwrap_or(self.palette);
            let mut aspect: i64 = 0;
            // AVCodecContext.sample_aspect_ratio comes from the parameters.
            let sar = self.sar;
            if sar.num > 0 && sar.den > 0 {
                aspect = i64::from(sar.num) * 64 / i64::from(sar.den) - 15;
                if aspect < 0 || aspect > 255 {
                    aspect = 0;
                }
            }

            out.extend_from_slice(b"GIF89a");
            out.extend_from_slice(&(self.width as u16).to_le_bytes());
            out.extend_from_slice(&(self.height as u16).to_le_bytes());

            bcid = get_palette_transparency_index(Some(&global_palette));

            out.push(
                ((self.use_global_palette as u8) << 7)
                    | 0x70
                    | if self.use_global_palette { 7 } else { 0 },
            );
            out.push(if bcid < 0 {
                DEFAULT_TRANSPARENCY_INDEX
            } else {
                bcid as u8
            });
            out.push(aspect as u8);
            if self.use_global_palette {
                for &v in global_palette.iter() {
                    let v = v & 0xFFFFFF;
                    out.extend_from_slice(&[(v >> 16) as u8, (v >> 8) as u8, v as u8]);
                }
            }
        }

        if honor_transparency && trans < 0 {
            trans = self.pick_palette_entry(
                &buf[y_start as usize * linesize + x_start as usize..],
                linesize,
                width as usize,
                height as usize,
            );
        }
        if trans < 0 {
            honor_transparency = false;
        }

        if palette.is_some() || !self.use_global_palette {
            let pal = palette.unwrap_or(self.palette);
            shrink_palette(
                &pal,
                &mut map,
                &mut shrunk_palette,
                &mut shrunk_palette_count,
            );
        }

        bcid = if honor_transparency || disposal == GCE_DISPOSAL_BACKGROUND {
            trans
        } else {
            get_palette_transparency_index(palette.as_ref())
        };

        // graphic control extension
        out.push(GIF_EXTENSION_INTRODUCER);
        out.push(GIF_GCE_EXT_LABEL);
        out.push(0x04); // block size
        out.push(((disposal << 2) | i32::from(bcid >= 0)) as u8);
        out.extend_from_slice(&5u16.to_le_bytes()); // default delay
        out.push(if bcid < 0 {
            DEFAULT_TRANSPARENCY_INDEX
        } else if shrunk_palette_count > 0 {
            map[bcid as usize]
        } else {
            bcid as u8
        });
        out.push(0x00);

        // image block
        out.push(GIF_IMAGE_SEPARATOR);
        out.extend_from_slice(&(x_start as u16).to_le_bytes());
        out.extend_from_slice(&(y_start as u16).to_le_bytes());
        out.extend_from_slice(&(width as u16).to_le_bytes());
        out.extend_from_slice(&(height as u16).to_le_bytes());

        if palette.is_some() || !self.use_global_palette {
            debug_assert!(shrunk_palette_count > 0);
            let pow2_count = av_log2(shrunk_palette_count.saturating_sub(1) as u32);
            out.push(0x80 | pow2_count as u8); // flags
            for &v in shrunk_palette.iter().take(1usize << (pow2_count + 1)) {
                out.extend_from_slice(&[(v >> 16) as u8, (v >> 8) as u8, v as u8]);
            }
        } else {
            out.push(0x00); // flags
        }

        out.push(0x08);

        let mut lzw = LzwEncoder::new();
        lzw.init(12);
        let mut pb = PutBitContext::new_le();
        let mut len = 0i32;

        let width_us = width as usize;
        let height_us = height as usize;
        if shrunk_palette_count > 0 {
            if self.shrunk_buf.is_none() {
                self.shrunk_buf = Some(vec![0u8; self.width as usize * self.height as usize]);
            }
            let shrunk = self.shrunk_buf.as_mut().unwrap();
            let dst_linesize = self.width as usize;
            for i in 0..self.height as usize {
                for j in 0..self.width as usize {
                    shrunk[i * dst_linesize + j] = map[buf[i * linesize + j] as usize];
                }
            }
            let ptr_base = y_start as usize * dst_linesize + x_start as usize;
            let ptr = &shrunk[ptr_base..];
            let ptr_linesize = dst_linesize;

            if honor_transparency {
                let ref_ls = self.last_frame.as_ref().unwrap().linesize[0] as usize;
                let ref_buf = self.last_frame.as_ref().unwrap().plane(0);
                let ref_base = y_start as usize * ref_ls + x_start as usize;
                let mut tmpl = vec![0u8; width_us];
                for y in 0..height_us {
                    let p = &ptr[y * ptr_linesize..y * ptr_linesize + width_us];
                    let r = &ref_buf[ref_base + y * ref_ls..ref_base + y * ref_ls + width_us];
                    tmpl.copy_from_slice(p);
                    for x in 0..width_us {
                        if r[x] == p[x] {
                            tmpl[x] = trans as u8;
                        }
                    }
                    len += lzw.encode(&mut pb, &tmpl);
                }
            } else {
                for y in 0..height_us {
                    len += lzw.encode(&mut pb, &ptr[y * ptr_linesize..y * ptr_linesize + width_us]);
                }
            }
        } else if honor_transparency {
            let ref_ls = self.last_frame.as_ref().unwrap().linesize[0] as usize;
            let ref_buf = self.last_frame.as_ref().unwrap().plane(0);
            let ref_base = y_start as usize * ref_ls + x_start as usize;
            let ptr_base = y_start as usize * linesize + x_start as usize;
            let mut tmpl = vec![0u8; width_us];
            for y in 0..height_us {
                let p = &buf[ptr_base + y * linesize..ptr_base + y * linesize + width_us];
                let r = &ref_buf[ref_base + y * ref_ls..ref_base + y * ref_ls + width_us];
                tmpl.copy_from_slice(p);
                for x in 0..width_us {
                    if r[x] == p[x] {
                        tmpl[x] = trans as u8;
                    }
                }
                len += lzw.encode(&mut pb, &tmpl);
            }
        } else {
            let ptr_base = y_start as usize * linesize + x_start as usize;
            for y in 0..height_us {
                len += lzw.encode(
                    &mut pb,
                    &buf[ptr_base + y * linesize..ptr_base + y * linesize + width_us],
                );
            }
        }
        len += lzw.flush(&mut pb);

        let data = pb.output();
        debug_assert_eq!(len as usize, data.len());
        let mut p = 0usize;
        while len > 0 {
            let size = len.min(255) as usize;
            out.push(size as u8);
            out.extend_from_slice(&data[p..p + size]);
            p += size;
            len -= size as i32;
        }
        out.push(0x00); // end of image block

        Ok(())
    }
}

impl Encoder for GifEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 || par.width > 65535 || par.height > 65535 {
            return Err(AVERROR_EINVAL);
        }
        let supported = [
            AV_PIX_FMT_RGB8,
            AV_PIX_FMT_BGR8,
            AV_PIX_FMT_RGB4_BYTE,
            AV_PIX_FMT_BGR4_BYTE,
            AV_PIX_FMT_GRAY8,
            AV_PIX_FMT_PAL8,
        ];
        if !supported.contains(&par.format) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.format = par.format;
        self.sar = par.sample_aspect_ratio;
        self.palette = match set_systematic_pal2(par.format) {
            Ok(p) => p,
            Err(e) => {
                debug_assert_eq!(par.format, AV_PIX_FMT_PAL8);
                let _ = e;
                [0u32; AVPALETTE_COUNT]
            }
        };
        self.palette_loaded = false;
        self.transparent_index = -1;
        self.last_frame = None;
        self.shrunk_buf = None;
        self.frame_num = 0;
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
                let mut out = Vec::new();
                self.write_image(f, &mut out)?;
                if !self.image {
                    self.last_frame = Some(f.clone());
                }
                let mut pkt = AVPacket::new(&out);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                if self.image || self.frame_num == 0 {
                    pkt.flags |= rustmpeg_util::pkt_flag::KEY;
                }
                self.frame_num += 1;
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
        AV_CODEC_ID_GIF
    }

    fn name(&self) -> &'static str {
        "gif"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lzw_literal_codes_with_width_growth() {
        // codesize=2: clear=4, eoi=5. Literal indices [0,1,2,3] packed
        // LSB-first: clear(3b), 0, 1, 2 (3b each), then the decoder
        // grows to 4 bits (slot reaches top_slot=8 after the third
        // literal), so 3 and eoi are 4b. Sub-block framed: [3, ...bytes, 0].
        let framed = [3u8, 0x44, 0x34, 0x05, 0];
        let mut lzw = LzwGif::new(2, &framed).unwrap();
        let mut out = [0u8; 4];
        assert_eq!(lzw.decode_into(&mut out), 4);
        assert_eq!(out, [0, 1, 2, 3]);
    }

    #[test]
    fn rejected_inputs() {
        assert_eq!(decode_gif(b"GIF89a").unwrap_err(), AVERROR_INVALIDDATA);
        assert_eq!(
            decode_gif(b"NOTGIF1234567").unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // header only, trailer with no image
        let mut g = Vec::new();
        g.extend_from_slice(b"GIF89a");
        g.extend_from_slice(&1u16.to_le_bytes());
        g.extend_from_slice(&1u16.to_le_bytes());
        g.push(0x70); // no GCT, color res 8, bpp 1
        g.push(0); // bg index
        g.push(0); // aspect
        g.push(GIF_TRAILER);
        assert_eq!(decode_gif(&g).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn minimal_gif_first_frame_and_transparency() {
        // 2x1 GIF89a, 2-entry GCT (black, white), GCE transparent idx 1,
        // pixels [white(transparent -> fill), black].
        // LZW codesize=2: clear,1,0,eoi packed 3-bit: bits:
        // 100 100 000 -> bytes: b0..: 0,0,1,1,0,0,0,0 = 0x0C; then 0.
        // Decoder: clear (width3), idx1 pushed, idx0: slot6 added..
        // widths stay 3. eoi.
        let mut g = Vec::new();
        g.extend_from_slice(b"GIF89a");
        g.extend_from_slice(&2u16.to_le_bytes());
        g.extend_from_slice(&1u16.to_le_bytes());
        g.push(0xF0); // GCT present, 8-bit res, GCT size 2 (bpp field 0)
        g.push(0); // bg index 0 (black)
        g.push(0);
        g.extend_from_slice(&[0, 0, 0, 255, 255, 255]); // GCT black, white
        // GCE: label F9, len 4, flags=1 (transparent), delay 0, trans=1, term 0
        g.extend_from_slice(&[
            GIF_EXTENSION_INTRODUCER,
            GIF_GCE_EXT_LABEL,
            4,
            1,
            0,
            0,
            1,
            0,
        ]);
        // image descriptor 2x1 at 0,0, flags 0
        g.push(GIF_IMAGE_SEPARATOR);
        g.extend_from_slice(&0u16.to_le_bytes());
        g.extend_from_slice(&0u16.to_le_bytes());
        g.extend_from_slice(&2u16.to_le_bytes());
        g.extend_from_slice(&1u16.to_le_bytes());
        g.push(0);
        g.push(2); // LZW min code size
        g.extend_from_slice(&[2, 0x0C, 0x0A, 0]); // sub-block: len2, bytes, term
        g.push(GIF_TRAILER);
        let f = decode_gif(&g).unwrap();
        assert_eq!((f.width, f.height, f.format), (2, 1, AV_PIX_FMT_BGRA));
        // pixel0 transparent -> keyframe fill is transparent-white
        // (0x00FFFFFF LE = FF FF FF 00); pixel1 black opaque (FF<<24|0 LE = 00 00 00 FF)
        assert_eq!(f.plane(0), &[255u8, 255, 255, 0, 0, 0, 0, 255][..]);
    }
}
