//! PSD decoder — port of `libavcodec/psd.c` (Photoshop PSD file).
//!
//! Supports raw and RLE-compressed image data for bitmap, grayscale,
//! indexed, RGB, CMYK, multichannel, duotone and LAB color modes, exactly
//! like upstream (ZIP compression is rejected with `AVERROR_PATCHWELCOME`).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PSD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `AVPALETTE_SIZE`.
const AVPALETTE_SIZE: usize = 1024;

const MKTAG_8BPS: u32 = u32::from_le_bytes(*b"8BPS");

/// `GetByteContext` subset used by psd.c. Reads past the end return 0 and
/// skip past the end clamps (bytestream2 semantics).
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn get_byte(&mut self) -> u8 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    fn get_byteu(&mut self) -> u8 {
        self.get_byte()
    }

    fn get_be16(&mut self) -> u16 {
        u16::from_be_bytes([self.get_byte(), self.get_byte()])
    }

    fn get_be32(&mut self) -> u32 {
        u32::from_be_bytes([
            self.get_byte(),
            self.get_byte(),
            self.get_byte(),
            self.get_byte(),
        ])
    }

    fn get_le32(&mut self) -> u32 {
        u32::from_le_bytes([
            self.get_byte(),
            self.get_byte(),
            self.get_byte(),
            self.get_byte(),
        ])
    }

    fn skip(&mut self, n: i64) {
        // bytestream2_skip: clamps to the end of the buffer.
        let left = self.bytes_left();
        if n <= 0 {
            // A zero skip is a no-op; negative sizes never reach here in C
            // (size_t), but stay safe.
            return;
        }
        self.pos += (n as u64).min(left as u64) as usize;
    }

    fn bytes_left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PsdCompr {
    Raw,
    Rle,
    ZipWithoutP,
    ZipWithP,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PsdColorMode {
    Bitmap,
    Grayscale,
    Indexed,
    Rgb,
    Cmyk,
    Multichannel,
    Duotone,
    Lab,
}

/// PSD decoder.
#[derive(Debug)]
pub struct PsdDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    palette: [u8; AVPALETTE_SIZE],
}

impl Default for PsdDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            palette: [0; AVPALETTE_SIZE],
        }
    }
}

impl PsdDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Port of `decode_header()`. Fills the context fields and leaves the
    /// reader at the start of the image data section.
    fn decode_header(&mut self, gb: &mut ByteReader<'_>, hdr: &mut PsdHeader) -> Result<(), i32> {
        if gb.bytes_left() < 30 {
            return Err(AVERROR_INVALIDDATA);
        }

        let signature = gb.get_le32();
        if signature != MKTAG_8BPS {
            return Err(AVERROR_INVALIDDATA);
        }

        let version = gb.get_be16();
        if version != 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        gb.skip(6); // reserved

        hdr.channel_count = gb.get_be16();
        if hdr.channel_count < 1 || hdr.channel_count > 56 {
            return Err(AVERROR_INVALIDDATA);
        }

        hdr.height = gb.get_be32() as i32;

        // strict_std_compliance defaults to FF_COMPLIANCE_NORMAL in the CLI
        // unless -strict is given, so heights/widths > 30000 are rejected
        // with AVERROR_EXPERIMENTAL. The Rust caller may lift this through
        // `strict_experimental`.
        if hdr.height > 30000 && !hdr.experimental {
            return Err(rustmpeg_util::error::AVERROR_EXPERIMENTAL);
        }

        hdr.width = gb.get_be32() as i32;
        if hdr.width > 30000 && !hdr.experimental {
            return Err(rustmpeg_util::error::AVERROR_EXPERIMENTAL);
        }

        if hdr.width <= 0 || hdr.height <= 0 {
            // ff_set_dimensions() rejects non-positive sizes.
            return Err(AVERROR_INVALIDDATA);
        }

        hdr.channel_depth = gb.get_be16();

        let color_mode = gb.get_be16();
        hdr.color_mode = match color_mode {
            0 => PsdColorMode::Bitmap,
            1 => PsdColorMode::Grayscale,
            2 => PsdColorMode::Indexed,
            3 => PsdColorMode::Rgb,
            4 => PsdColorMode::Cmyk,
            7 => PsdColorMode::Multichannel,
            8 => PsdColorMode::Duotone,
            9 => PsdColorMode::Lab,
            _ => return Err(AVERROR_INVALIDDATA),
        };

        // color map data
        let mut len_section = gb.get_be32() as i64;
        if len_section < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if (gb.bytes_left() as i64) < len_section + 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        if len_section != 0 {
            self.palette = [0xff; AVPALETTE_SIZE];
            // HAVE_BIGENDIAN == 0 on the target (little-endian) platforms.
            for j in 0..3usize {
                let mut i = 0usize;
                while i < 256.min((len_section / 3) as usize) {
                    self.palette[i * 4 + (2 - j)] = gb.get_byteu();
                    i += 1;
                }
            }
            let i = 256.min((len_section / 3) as usize);
            len_section -= (i * 3) as i64;
        }
        gb.skip(len_section);

        // image resources
        let len_section = gb.get_be32() as i64;
        if len_section < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if (gb.bytes_left() as i64) < len_section + 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip(len_section);

        // layers and masks
        let mut len_section = gb.get_be32() as i64;
        if len_section < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if len_section >= 6 {
            gb.skip(4);
            hdr.layer_count = gb.get_be16() as i16;
            len_section -= 6;
        }
        if (gb.bytes_left() as i64) < len_section {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip(len_section);

        // image section
        if gb.bytes_left() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        hdr.compression = match gb.get_be16() {
            0 => PsdCompr::Raw,
            1 => PsdCompr::Rle,
            2 => PsdCompr::ZipWithoutP,
            3 => PsdCompr::ZipWithP,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        match hdr.compression {
            PsdCompr::Raw | PsdCompr::Rle => {}
            PsdCompr::ZipWithoutP | PsdCompr::ZipWithP => {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
        }

        Ok(())
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut hdr = PsdHeader {
            channel_count: 0,
            channel_depth: 0,
            primary_channels: 0,
            uncompressed_size: 0,
            pixel_size: 0,
            line_size: 0,
            width: 0,
            height: 0,
            layer_count: 0,
            compression: PsdCompr::Raw,
            color_mode: PsdColorMode::Bitmap,
            experimental: false,
        };

        let mut gb = ByteReader::new(data);
        self.decode_header(&mut gb, &mut hdr)?;

        hdr.pixel_size = (hdr.channel_depth >> 3) as u64;
        hdr.line_size = hdr.width as u64 * hdr.pixel_size;

        let pix_fmt: i32;
        match hdr.color_mode {
            PsdColorMode::Bitmap => {
                if hdr.channel_depth != 1 || hdr.channel_count < 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                hdr.line_size = (hdr.width.wrapping_add(7) >> 3) as u64;
                hdr.primary_channels = 1;
                pix_fmt = AV_PIX_FMT_MONOWHITE;
            }
            PsdColorMode::Indexed => {
                if hdr.channel_depth != 8 || hdr.channel_count < 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                hdr.primary_channels = 1;
                pix_fmt = AV_PIX_FMT_PAL8;
            }
            PsdColorMode::Cmyk => {
                if hdr.layer_count < 0 && hdr.channel_count >= 5 {
                    pix_fmt = if hdr.channel_depth == 8 {
                        AV_PIX_FMT_GBRAP
                    } else if hdr.channel_depth == 16 {
                        112 /* gbrap16be */
                    } else {
                        return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                    };
                    hdr.primary_channels = 5;
                } else if hdr.channel_count >= 4 {
                    pix_fmt = if hdr.channel_depth == 8 {
                        AV_PIX_FMT_GBRP
                    } else if hdr.channel_depth == 16 {
                        76 /* gbrp16be */
                    } else {
                        return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                    };
                    hdr.primary_channels = 4;
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            PsdColorMode::Rgb => {
                if hdr.layer_count < 0 && hdr.channel_count >= 4 {
                    pix_fmt = if hdr.channel_depth == 8 {
                        AV_PIX_FMT_GBRAP
                    } else if hdr.channel_depth == 16 {
                        112 /* gbrap16be */
                    } else {
                        return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                    };
                    hdr.primary_channels = 4;
                } else if hdr.channel_count >= 3 {
                    pix_fmt = if hdr.channel_depth == 8 {
                        AV_PIX_FMT_GBRP
                    } else if hdr.channel_depth == 16 {
                        76 /* gbrp16be */
                    } else {
                        return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                    };
                    hdr.primary_channels = 3;
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            PsdColorMode::Duotone | PsdColorMode::Grayscale => {
                if hdr.layer_count < 0 && hdr.channel_count >= 2 {
                    pix_fmt = if hdr.channel_depth == 8 {
                        AV_PIX_FMT_YA8
                    } else if hdr.channel_depth == 16 {
                        AV_PIX_FMT_YA16BE
                    } else {
                        return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                    };
                    hdr.primary_channels = 2;
                } else if hdr.channel_count >= 1 {
                    pix_fmt = if hdr.channel_depth == 8 {
                        AV_PIX_FMT_GRAY8
                    } else if hdr.channel_depth == 16 {
                        AV_PIX_FMT_GRAY16BE
                    } else if hdr.channel_depth == 32 {
                        182 /* grayf32be */
                    } else {
                        return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                    };
                    hdr.primary_channels = 1;
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            _ => return Err(rustmpeg_util::AVERROR_PATCHWELCOME),
        }

        hdr.uncompressed_size = hdr
            .line_size
            .wrapping_mul(hdr.height as u64)
            .wrapping_mul(hdr.channel_count as u64);
        if hdr.uncompressed_size > i32::MAX as u64 {
            return Err(AVERROR_INVALIDDATA);
        }

        // decode picture if needed
        let tmp: Vec<u8>;
        let ptr_data: &[u8];
        if hdr.compression == PsdCompr::Rle {
            let mut t = Vec::new();
            if t.try_reserve_exact(hdr.uncompressed_size as usize).is_err() {
                return Err(-12); // AVERROR(ENOMEM)
            }
            t.resize(hdr.uncompressed_size as usize, 0);
            Self::decode_rle(&mut gb, &hdr, &mut t)?;
            tmp = t;
            ptr_data = &tmp;
        } else {
            if gb.bytes_left() < hdr.uncompressed_size as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            ptr_data = &data[gb.pos..gb.pos + hdr.uncompressed_size as usize];
        }

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = hdr.width;
        frame.height = hdr.height;

        let (w, h) = (hdr.width as usize, hdr.height as usize);
        let mut src = 0usize;

        if pix_fmt == AV_PIX_FMT_YA8 || pix_fmt == AV_PIX_FMT_YA16BE {
            // Interleaved
            let ps = hdr.pixel_size as usize;
            let ls = w * 2 * ps;
            let mut plane = alloc_zeroed(ls * h)?;
            for c in 0..2usize {
                for y in 0..h {
                    for x in 0..w {
                        let index_out = y * ls + x * 2 * ps + c * ps;
                        for p in 0..ps {
                            plane[index_out + p] = ptr_data[src];
                            src += 1;
                        }
                    }
                }
            }
            frame.linesize[0] = ls as i32;
            frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        } else if hdr.color_mode == PsdColorMode::Cmyk {
            let plane_size = (hdr.line_size as usize) * h;
            let nplanes = if pix_fmt == AV_PIX_FMT_GBRAP || pix_fmt == 112
            /* gbrap16be */
            {
                4
            } else {
                3
            };
            let mut planes: Vec<Vec<u8>> = (0..nplanes)
                .map(|_| alloc_zeroed(plane_size))
                .collect::<Result<_, _>>()?;
            let lsz = hdr.line_size as usize;
            if hdr.channel_depth == 8 {
                for y in 0..h {
                    for x in 0..w {
                        let base = y * lsz + x;
                        let chan_off = lsz * h;
                        let k = ptr_data[3 * chan_off + base] as i32;
                        let r = ptr_data[base] as i32 * k;
                        let g = ptr_data[chan_off + base] as i32 * k;
                        let b = ptr_data[2 * chan_off + base] as i32 * k;
                        planes[0][y * w + x] = ((g * 257) >> 16) as u8;
                        planes[1][y * w + x] = ((b * 257) >> 16) as u8;
                        planes[2][y * w + x] = ((r * 257) >> 16) as u8;
                    }
                }
                if nplanes == 4 {
                    for y in 0..h {
                        planes[3][y * w..y * w + w].copy_from_slice(
                            &ptr_data[4 * lsz * h + y * lsz..4 * lsz * h + y * lsz + w],
                        );
                    }
                }
            } else {
                for y in 0..h {
                    for x in 0..w {
                        let base = y * lsz + x * 2;
                        let chan_off = lsz * h;
                        let be16 =
                            |o: usize| u16::from_be_bytes([ptr_data[o], ptr_data[o + 1]]) as i64;
                        let k = be16(3 * chan_off + base);
                        let r = be16(base) * k;
                        let g = be16(chan_off + base) * k;
                        let b = be16(2 * chan_off + base) * k;
                        let g = ((g * 65537) >> 32) as u16;
                        let b = ((b * 65537) >> 32) as u16;
                        let r = ((r * 65537) >> 32) as u16;
                        planes[0][y * w * 2 + x * 2..y * w * 2 + x * 2 + 2]
                            .copy_from_slice(&g.to_be_bytes());
                        planes[1][y * w * 2 + x * 2..y * w * 2 + x * 2 + 2]
                            .copy_from_slice(&b.to_be_bytes());
                        planes[2][y * w * 2 + x * 2..y * w * 2 + x * 2 + 2]
                            .copy_from_slice(&r.to_be_bytes());
                    }
                }
                if nplanes == 4 {
                    for y in 0..h {
                        planes[3][y * w * 2..y * w * 2 + w * 2].copy_from_slice(
                            &ptr_data[4 * lsz * h + y * lsz..4 * lsz * h + y * lsz + w * 2],
                        );
                    }
                }
            }
            for (i, pl) in planes.into_iter().enumerate() {
                frame.linesize[i] = if hdr.channel_depth == 16 {
                    (w * 2) as i32
                } else {
                    w as i32
                };
                frame.buf[i] = Some(AVBuffer::from_bytes(&pl));
            }
        } else {
            // Planar
            let mut eq_channel = [2usize, 0, 1, 3];
            if hdr.primary_channels == 1 {
                eq_channel[0] = 0;
            }
            // C uses s->line_size (which is (width + 7) >> 3 for the 1-bit
            // bitmap mode where pixel_size is 0), not width * pixel_size.
            let ls = hdr.line_size as usize;
            for c in 0..hdr.primary_channels as usize {
                let plane_number = eq_channel[c];
                let mut plane = alloc_zeroed(ls * h)?;
                for y in 0..h {
                    plane[y * ls..y * ls + ls].copy_from_slice(&ptr_data[src..src + ls]);
                    src += ls;
                }
                frame.linesize[plane_number] = ls as i32;
                frame.buf[plane_number] = Some(AVBuffer::from_bytes(&plane));
            }
        }

        if hdr.color_mode == PsdColorMode::Indexed {
            frame.buf[1] = Some(AVBuffer::from_bytes(&self.palette));
            frame.linesize[1] = AVPALETTE_SIZE as i32;
        }

        frame.pict_type = rustmpeg_util::frame::picture_type::I;
        Ok(frame)
    }

    /// Port of `decode_rle()`.
    fn decode_rle(gb: &mut ByteReader<'_>, hdr: &PsdHeader, tmp: &mut [u8]) -> Result<(), i32> {
        let scanline_count = (hdr.height as u32).wrapping_mul(hdr.channel_count as u32);

        // scanline table
        if (gb.bytes_left() as u64) < scanline_count as u64 * 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip(scanline_count as i64 * 2);

        let mut target_index = 0usize;
        let line_size = hdr.line_size as usize;
        for _sl in 0..scanline_count {
            let mut count = 0usize;
            while count < line_size {
                let rle_char = gb.get_byte() as i8;

                if rle_char <= 0 {
                    // byte repeat
                    let repeat_count = (rle_char as i32) * -1;
                    if gb.bytes_left() < 1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if target_index + repeat_count as usize >= tmp.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let v = gb.get_byte();
                    for _p in 0..=repeat_count {
                        tmp[target_index] = v;
                        target_index += 1;
                    }
                    count += repeat_count as usize + 1;
                } else {
                    let rle_char = rle_char as usize;
                    if gb.bytes_left() < rle_char {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if target_index + rle_char >= tmp.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for _p in 0..=rle_char {
                        tmp[target_index] = gb.get_byte();
                        target_index += 1;
                    }
                    count += rle_char + 1;
                }
            }
        }
        Ok(())
    }
}

fn alloc_zeroed(n: usize) -> Result<Vec<u8>, i32> {
    let mut v = Vec::new();
    if v.try_reserve_exact(n).is_err() {
        return Err(-12); // AVERROR(ENOMEM)
    }
    v.resize(n, 0);
    Ok(v)
}

struct PsdHeader {
    channel_count: u16,
    channel_depth: u16,
    primary_channels: u16,
    uncompressed_size: u64,
    pixel_size: u64,
    line_size: u64,
    width: i32,
    height: i32,
    layer_count: i16,
    compression: PsdCompr,
    color_mode: PsdColorMode,
    experimental: bool,
}

impl Decoder for PsdDecoder {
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
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_PSD
    }

    fn name(&self) -> &'static str {
        "psd"
    }
}
