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

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::*;
use std::collections::VecDeque;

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
