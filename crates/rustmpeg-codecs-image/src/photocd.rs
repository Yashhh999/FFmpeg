//! Kodak Photo CD (ImagePac) decoder — literal port of
//! `libavcodec/photocd.c`.
//!
//! Supports the thumbnail ("PCD_OPA") layout, the uncompressed
//! base/4-base/16-base resolutions and the Huffman-coded high
//! resolutions, including the `lowres` option. Output is `yuv420p`
//! with the decoder's BT.709 / sRGB tagging; chroma is biased by
//! -28/-9 exactly as upstream.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PHOTOCD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `ImageInfo { start, width, height }` for the six Photo CD resolutions.
#[derive(Clone, Copy)]
struct ImageInfo {
    start: usize,
    width: usize,
    height: usize,
}

const IMG_INFO: [ImageInfo; 6] = [
    ImageInfo { start: 8192, width: 192, height: 128 },
    ImageInfo { start: 47104, width: 384, height: 256 },
    ImageInfo { start: 196608, width: 768, height: 512 },
    ImageInfo { start: 0, width: 1536, height: 1024 },
    ImageInfo { start: 0, width: 3072, height: 2048 },
    ImageInfo { start: 0, width: 6144, height: 4096 },
];

/// `GetByteContext` subset with upstream `bytestream2_*` clamping
/// semantics: reads at EOF return 0 without advancing; `get_buffer`
/// copies only the bytes still available.
struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// `bytestream2_seek(gb, offset, SEEK_SET)` (offset clamped to size).
    fn seek(&mut self, offset: usize) {
        self.pos = offset.min(self.buf.len());
    }

    fn tell(&self) -> usize {
        self.pos
    }

    fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    /// `bytestream2_get_byte`.
    fn get_byte(&mut self) -> u8 {
        match self.buf.get(self.pos) {
            Some(&b) => {
                self.pos += 1;
                b
            }
            None => 0,
        }
    }

    /// `bytestream2_get_byteu` (unchecked upstream; safe 0 at EOF here).
    fn get_byteu(&mut self) -> u8 {
        self.get_byte()
    }

    /// `bytestream2_peek_byte`.
    fn peek_byte(&self) -> u8 {
        self.buf.get(self.pos).copied().unwrap_or(0)
    }

    /// `bytestream2_get_be16u`.
    fn get_be16u(&mut self) -> u16 {
        let hi = self.get_byteu() as u16;
        let lo = self.get_byteu() as u16;
        (hi << 8) | lo
    }

    /// `bytestream2_get_buffer`: copies `min(dst.len(), bytes_left)`.
    fn get_buffer(&mut self, dst: &mut [u8]) -> usize {
        let n = dst.len().min(self.bytes_left());
        dst[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        n
    }
}

/// `av_clip_uint8`.
#[inline]
fn clip_uint8(a: i32) -> u8 {
    a.clamp(0, 255) as u8
}

/// `sign_extend(x, 8)` for an 8-bit value.
#[inline]
fn sign_extend8(x: i32) -> i32 {
    ((x as u32) << 24) as i32 >> 24
}

/// Photo CD decoder state.
#[derive(Debug)]
pub struct PhotocdDecoder {
    lowres: i32,
    thumbnails: i32,
    resolution: usize,
    orientation: i32,
    streampos: usize,
    vlc: [Option<VlcTable>; 3],
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for PhotocdDecoder {
    fn default() -> Self {
        Self {
            lowres: 0,
            thumbnails: 0,
            resolution: 0,
            orientation: 0,
            streampos: 0,
            vlc: [None, None, None],
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl PhotocdDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `lowres` AVOption: lower the decoding resolution by a power of two.
    pub fn set_lowres(&mut self, lowres: i32) {
        self.lowres = lowres.clamp(0, 4);
    }

    /// Last parsed orientation bits (`buf[12] & 3` for thumbnails,
    /// `buf[0x48] & 3` otherwise); kept for parity, unused for output.
    #[must_use]
    pub fn orientation(&self) -> i32 {
        self.orientation
    }

    /// `interp_lowres`: expands the 768x512 base image stored at
    /// `img_info[2].start` to the full output planes by horizontal
    /// averaging. Returns bytes consumed.
    fn interp_lowres(
        gb: &mut ByteReader,
        planes: &mut [Vec<u8>; 3],
        linesize: [usize; 3],
        width: usize,
        height: usize,
    ) {
        /// One `fill/avg` expansion row: `pairs * 2` output bytes.
        fn expand_row(gb: &mut ByteReader, dst: &mut [u8], pairs: usize) {
            let mut d = 0usize;
            for _ in 0..pairs.saturating_sub(1) {
                let fill = gb.get_byte();
                dst[d] = fill;
                dst[d + 1] = ((fill as u16 + gb.peek_byte() as u16 + 1) >> 1) as u8;
                d += 2;
            }
            let fill = gb.get_byte();
            dst[d] = fill;
            dst[d + 1] = fill;
        }

        let start = IMG_INFO[2].start;
        gb.seek(start);
        // ptr/ptr1/ptr2 in the C code each advance two lines per write.
        let mut luma_row = 0usize;
        let mut chroma_row = 0usize;
        for _ in (0..height).step_by(2) {
            expand_row(gb, &mut planes[0][luma_row * linesize[0]..], width);
            luma_row += 2;
            expand_row(gb, &mut planes[0][luma_row * linesize[0]..], width);
            luma_row += 2;
            expand_row(gb, &mut planes[1][chroma_row * linesize[1]..], width >> 1);
            expand_row(gb, &mut planes[2][chroma_row * linesize[2]..], width >> 1);
            chroma_row += 2;
        }
        // `s->streampos += bytestream2_tell(gb) - start` is folded into
        // the caller: tell is start + consumed, streampos was 0.
    }

    /// `interp_lines`: vertical interpolation between even rows.
    fn interp_lines(plane: &mut [u8], linesize: usize, width: usize, height: usize) {
        if width < 2 || height < 2 {
            return;
        }
        let mut y = 0usize;
        while y + 2 < height {
            let row0 = y * linesize;
            let row1 = (y + 1) * linesize;
            let row2 = (y + 2) * linesize;
            let mut x = 0usize;
            while x + 2 < width {
                let s1a = plane[row0 + x] as u32;
                let s1b = plane[row0 + x + 2] as u32;
                let s2a = plane[row2 + x] as u32;
                let s2b = plane[row2 + x + 2] as u32;
                plane[row1 + x] = ((s1a + s2a + 1) >> 1) as u8;
                plane[row1 + x + 1] = ((s1a + s2a + s1b + s2b + 2) >> 2) as u8;
                x += 2;
            }
            plane[row1 + x] = ((plane[row0 + x] as u32 + plane[row2 + x] as u32 + 1) >> 1) as u8;
            plane[row1 + x + 1] = plane[row1 + x];
            y += 2;
        }
        // last pair
        let row0 = y * linesize;
        let row1 = (y + 1) * linesize;
        let mut x = 0usize;
        while x + 2 < width {
            plane[row1 + x] = plane[row0 + x];
            plane[row1 + x + 1] =
                ((plane[row0 + x] as u32 + plane[row0 + x + 2] as u32 + 1) >> 1) as u8;
            x += 2;
        }
        plane[row1 + x] = plane[row0 + x];
        plane[row1 + x + 1] = plane[row0 + x];
    }

    /// `interp_pixels`: horizontal interpolation of the odd columns,
    /// bottom-up from the already decoded half-resolution rows.
    fn interp_pixels(plane: &mut [u8], linesize: usize, width: usize, height: usize) {
        if width < 2 || height < 2 {
            return;
        }
        let mut y = height - 2;
        loop {
            let src_off = (y >> 1) * linesize;
            let dst_off = y * linesize;
            plane[dst_off + width - 2] = plane[src_off + (width >> 1) - 1];
            plane[dst_off + width - 1] = plane[src_off + (width >> 1) - 1];
            let mut x = width as i64 - 4;
            while x >= 0 {
                let xu = x as usize;
                plane[dst_off + xu] = plane[src_off + (xu >> 1)];
                plane[dst_off + xu + 1] = ((plane[src_off + (xu >> 1)] as u32
                    + plane[src_off + (xu >> 1) + 1] as u32
                    + 1)
                    >> 1) as u8;
                x -= 2;
            }
            if y == 0 {
                break;
            }
            y -= 2;
        }
    }

    /// `read_hufftable`: reads one sparse VLC table at `streampos` and
    /// returns the new stream position (`s->streampos = tell`).
    fn read_hufftable(
        gb: &mut ByteReader,
        streampos: usize,
        vlc: &mut Option<VlcTable>,
    ) -> Result<usize, i32> {
        gb.seek(streampos);
        let count = gb.get_byte() as usize + 1;
        if gb.bytes_left() < count * 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut bits = [0u8; 256];
        let mut codes = [0u32; 256];
        let mut syms = [0i32; 256];
        for j in 0..count {
            let bit = gb.get_byteu() as u32 + 1;
            let code = gb.get_be16u();
            let sym = gb.get_byteu();
            if bit > 16 {
                return Err(AVERROR_INVALIDDATA);
            }
            bits[j] = bit as u8;
            codes[j] = (code >> (16 - bit)) as u32;
            syms[j] = sym as i32;
        }
        *vlc = None;
        let table = VlcTable::init_sparse(12, &bits[..count], &codes[..count], Some(&syms[..count]))?;
        *vlc = Some(table);
        Ok(gb.tell())
    }

    /// `decode_huff`: applies Huffman-coded deltas on top of the
    /// interpolated image for one resolution.
    fn decode_huff(
        gb: &mut ByteReader,
        streampos: &mut usize,
        vlc: &[Option<VlcTable>; 3],
        planes: &mut [Vec<u8>; 3],
        linesize: [usize; 3],
        av_width: usize,
        target_res: usize,
        curr_res: usize,
    ) -> Result<(), i32> {
        let start = *streampos;
        gb.seek(start);
        let data_left = &gb.buf[start.min(gb.buf.len())..];
        let mut g = GetBitContext::init_get_bits(data_left);

        let scaling = target_res as i32 - curr_res as i32;
        let type2idx: [usize; 4] = [0, 0xff, 1, 2];
        let height = IMG_INFO[curr_res].height;
        let mut y = 0usize;

        while y < height {
            while g.bits_left() > 0 {
                if g.show_bits(12) == 0xfff {
                    break;
                }
                g.skip_bits(8);
            }

            let mut shiftreg = g.show_bits(24);
            while shiftreg != 0xfffffe {
                if g.bits_left() <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                g.skip_bits(1);
                shiftreg = g.show_bits(24);
            }
            g.skip_bits(24);
            y = (g.show_bits(15) & 0x1fff) as usize;
            if y >= height {
                break;
            }
            let ty = g.get_bits(2) as usize;
            g.skip_bits(14);

            if ty == 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            let idx = type2idx[ty];
            if idx >= 3 {
                return Err(AVERROR_INVALIDDATA);
            }

            let pix_y = y >> usize::from(idx != 0);
            let row = pix_y * linesize[idx];
            let x2 = (av_width as i32 >> (scaling + i32::from(idx != 0))) as usize;
            let table = vlc[idx].as_ref().ok_or(AVERROR_INVALIDDATA)?;
            let data = planes[idx].get_mut(row..).ok_or(AVERROR_INVALIDDATA)?;
            for x in 0..x2 {
                if g.bits_left() <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let m = table.get_vlc2(&mut g, 2);
                if m < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let m = sign_extend8(m);
                if x < data.len() {
                    data[x] = clip_uint8(data[x] as i32 + m);
                }
            }
        }

        *streampos += ((g.get_bits_count() + 7) >> 3) as usize;
        *streampos = (*streampos + 0x6000 + 2047) & !0x7ff;
        Ok(())
    }

    fn decode_frame_inner(&mut self, buf: &[u8]) -> Result<AVFrame, i32> {
        if buf.len() < IMG_INFO[0].start {
            return Err(AVERROR_INVALIDDATA);
        }
        if buf.len() >= 7 && &buf[..7] == b"PCD_OPA" {
            self.thumbnails = u16::from_le_bytes([buf[10], buf[11]]) as i32;
            // upstream logs a warning: thumbnails file, first thumbnail only
        } else if buf.len() < 786432 {
            return Err(AVERROR_INVALIDDATA);
        } else if buf.len() < 0x800 + 7 || &buf[0x800..0x800 + 7] != b"PCD_IPI" {
            return Err(AVERROR_INVALIDDATA);
        }

        self.orientation = if self.thumbnails != 0 {
            (buf[12] & 3) as i32
        } else {
            (buf[0x48] & 3) as i32
        };

        self.resolution = if self.thumbnails != 0 {
            0
        } else if buf.len() <= 788480 {
            2
        } else {
            (4 - self.lowres).clamp(0, 4) as usize
        };

        let info = IMG_INFO[self.resolution];
        let (width, height) = (info.width, info.height);
        let linesize = [width, width / 2, width / 2];

        let mut planes: [Vec<u8>; 3] = [
            vec![0u8; linesize[0] * height],
            vec![0u8; linesize[1] * (height / 2)],
            vec![0u8; linesize[2] * (height / 2)],
        ];

        let mut gb = ByteReader::new(buf);
        if self.resolution < 3 {
            let start = if self.thumbnails != 0 { 10240 } else { info.start };
            gb.seek(start);
            for y in (0..height).step_by(2) {
                let dst = &mut planes[0][y * linesize[0]..y * linesize[0] + width];
                gb.get_buffer(dst);
                let dst = &mut planes[0][(y + 1) * linesize[0]..(y + 1) * linesize[0] + width];
                gb.get_buffer(dst);
                let dst = &mut planes[1][(y / 2) * linesize[1]..(y / 2) * linesize[1] + width / 2];
                gb.get_buffer(dst);
                let dst = &mut planes[2][(y / 2) * linesize[2]..(y / 2) * linesize[2] + width / 2];
                gb.get_buffer(dst);
            }
        } else {
            self.streampos = 0;
            Self::interp_lowres(&mut gb, &mut planes, linesize, IMG_INFO[2].width, IMG_INFO[2].height);
            self.streampos = gb.tell() - IMG_INFO[2].start;

            Self::interp_lines(&mut planes[1], linesize[1], IMG_INFO[2].width, IMG_INFO[2].height);
            Self::interp_lines(&mut planes[2], linesize[2], IMG_INFO[2].width, IMG_INFO[2].height);

            if self.resolution == 4 {
                Self::interp_pixels(&mut planes[1], linesize[1], IMG_INFO[3].width, IMG_INFO[3].height);
                Self::interp_lines(&mut planes[1], linesize[1], IMG_INFO[3].width, IMG_INFO[3].height);
                Self::interp_pixels(&mut planes[2], linesize[2], IMG_INFO[3].width, IMG_INFO[3].height);
                Self::interp_lines(&mut planes[2], linesize[2], IMG_INFO[3].width, IMG_INFO[3].height);
            }

            Self::interp_lines(&mut planes[0], linesize[0], IMG_INFO[3].width, IMG_INFO[3].height);

            self.streampos = 0xc2000;
            for n in 0..3 {
                self.streampos = Self::read_hufftable(&mut gb, self.streampos, &mut self.vlc[n])?;
            }
            self.streampos = (self.streampos + 2047) & !0x3ff;
            Self::decode_huff(
                &mut gb,
                &mut self.streampos,
                &self.vlc,
                &mut planes,
                linesize,
                width,
                self.resolution,
                3,
            )
            .map_err(|_| AVERROR_INVALIDDATA)?;

            if self.resolution == 4 {
                Self::interp_pixels(&mut planes[0], linesize[0], IMG_INFO[4].width, IMG_INFO[4].height);
                Self::interp_lines(&mut planes[0], linesize[0], IMG_INFO[4].width, IMG_INFO[4].height);

                for n in 0..3 {
                    self.streampos = Self::read_hufftable(&mut gb, self.streampos, &mut self.vlc[n])?;
                }
                self.streampos = (self.streampos + 2047) & !0x3ff;
                Self::decode_huff(
                    &mut gb,
                    &mut self.streampos,
                    &self.vlc,
                    &mut planes,
                    linesize,
                    width,
                    4,
                    4,
                )
                .map_err(|_| AVERROR_INVALIDDATA)?;
            }
        }

        // chroma bias correction
        for y in 0..height / 2 {
            for x in 0..width / 2 {
                planes[1][y * linesize[1] + x] = clip_uint8(planes[1][y * linesize[1] + x] as i32 - 28);
                planes[2][y * linesize[2] + x] = clip_uint8(planes[2][y * linesize[2] + x] as i32 - 9);
            }
        }

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV420P;
        frame.width = width as i32;
        frame.height = height as i32;
        for p in 0..3 {
            frame.linesize[p] = linesize[p] as i32;
            frame.buf[p] = Some(AVBuffer::from_bytes(&planes[p]));
        }
        // libavutil/pixfmt.h enum values set by photocd_decode_init.
        const AVCOL_SPC_BT709: i32 = 1;
        const AVCOL_PRI_BT709: i32 = 1;
        const AVCOL_TRC_IEC61966_2_1: i32 = 13;
        const AVCOL_RANGE_JPEG: i32 = 2;
        frame.colorspace = AVCOL_SPC_BT709;
        frame.color_primaries = AVCOL_PRI_BT709;
        frame.color_trc = AVCOL_TRC_IEC61966_2_1;
        frame.color_range = AVCOL_RANGE_JPEG;
        Ok(frame)
    }
}

impl Decoder for PhotocdDecoder {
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
        AV_CODEC_ID_PHOTOCD
    }

    fn name(&self) -> &'static str {
        "photocd"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_and_sign_extend() {
        assert_eq!(clip_uint8(-5), 0);
        assert_eq!(clip_uint8(300), 255);
        assert_eq!(sign_extend8(0x7f), 127);
        assert_eq!(sign_extend8(0x80), -128);
        assert_eq!(sign_extend8(0xff), -1);
    }

    #[test]
    fn byte_reader_clamps() {
        let mut gb = ByteReader::new(&[1, 2, 3]);
        assert_eq!(gb.get_byte(), 1);
        assert_eq!(gb.get_be16u(), 0x0203);
        assert_eq!(gb.get_byte(), 0);
        assert_eq!(gb.tell(), 3);
        gb.seek(100);
        assert_eq!(gb.tell(), 3);
        let mut dst = [9u8; 4];
        assert_eq!(gb.get_buffer(&mut dst), 0);
        assert_eq!(dst, [9, 9, 9, 9]);
    }
}
