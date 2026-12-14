//! BMP decoder — subset port of `libavcodec/bmp.c` (`bmp_decode_frame`).
//!
//! Scope: `BITMAPFILEHEADER` + `BITMAPINFOHEADER` family (`ihsize`
//! 40/56/64/108/124, plus OS/2 v1 12), `BI_RGB` (uncompressed) only,
//! depths 24/32/8-bit paletted (1/4-bit paletted unpacking included,
//! mirroring the upstream switch), bottom-up (`height > 0`) and
//! top-down (`height < 0`) row order. `BMP_BITFIELDS` / `BMP_RLE4` /
//! `BMP_RLE8` and other bit depths are rejected with
//! `AVERROR_INVALIDDATA` (upstream supports them; out of this subset).
//!
//! Output pix_fmt mapping mirrors upstream exactly (verified against
//! system ffmpeg 9.1 `ffprobe`: BMP24 reports `bgr24`, not `rgb24`):
//! 24-bit -> `BGR24`, 32-bit `BI_RGB` -> `BGRA` (downgraded to `BGR0`
//! when every alpha byte is zero, as upstream does), 8/4/1-bit with a
//! palette -> `PAL8` (palette in plane 1 as LE32 `0xFFRRGGBB` words,
//! i.e. `[B,G,R,0xFF]` bytes, exactly as upstream writes them),
//! 8-bit without palette -> `GRAY8`.
//!
//! Linesizes are tight (`av_image_get_linesize` with align 1), like
//! `png.rs`: `width * bytes_per_pixel` with no trailing padding, even
//! though BMP file rows are padded to a multiple of 4 bytes. The file
//! row padding is skipped on copy; the upstream "missing line
//! alignment" fallback (unpadded row size) is replicated too.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::*;
use std::collections::VecDeque;

/// `AV_PIX_FMT_BGR0` (121) — not exported as a const by `rustmpeg-util`.
const AV_PIX_FMT_BGR0: i32 = 121;

/// `BiCompression` values (libavcodec/bmp.h).
pub const BMP_RGB: u32 = 0;
pub const BMP_RLE8: u32 = 1;
pub const BMP_RLE4: u32 = 2;
pub const BMP_BITFIELDS: u32 = 3;

fn le16(data: &[u8], off: usize) -> Result<u16, i32> {
    let b = data.get(off..off + 2).ok_or(AVERROR_INVALIDDATA)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn le32(data: &[u8], off: usize) -> Result<u32, i32> {
    let b = data.get(off..off + 4).ok_or(AVERROR_INVALIDDATA)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn le32s(data: &[u8], off: usize) -> Result<i32, i32> {
    Ok(le32(data, off)? as i32)
}

/// BMP decoder (first frame only, like the PNG still decoder).
#[derive(Debug)]
pub struct BmpDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
    done: bool,
}

impl BmpDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            par: None,
            done: false,
        }
    }

    fn decode_all(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        // bmp_decode_frame, field offsets per BITMAPFILEHEADER layout.
        if data.len() < 14 {
            return Err(AVERROR_INVALIDDATA);
        }
        if &data[0..2] != b"BM" {
            return Err(AVERROR_INVALIDDATA);
        }
        let buf_size = data.len() as u64;
        let mut fsize = le32(data, 2)? as u64;
        if buf_size < fsize {
            // upstream: "not enough data, trying to decode anyway"
            fsize = buf_size;
        }
        let hsize = le32(data, 10)? as u64; // bfOffBits: offset of pixel data
        let ihsize = le32(data, 14)? as u64; // biSize
        if ihsize + 14 > hsize {
            return Err(AVERROR_INVALIDDATA);
        }
        if fsize == 14 || fsize == ihsize + 14 {
            fsize = buf_size - 2;
        }
        if fsize <= hsize {
            return Err(AVERROR_INVALIDDATA);
        }

        // BITMAPINFOHEADER variants (upstream switch on ihsize).
        let (width, height, planes_off): (i32, i32, usize) = match ihsize {
            40 | 56 | 64 | 108 | 124 => (le32s(data, 18)?, le32s(data, 22)?, 26),
            12 => (i32::from(le16(data, 18)?), i32::from(le16(data, 20)?), 22),
            _ => return Err(rustmpeg_util::error::AVERROR_PATCHWELCOME),
        };
        if le16(data, planes_off)? != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let depth = le16(data, planes_off + 2)?;
        let comp: u32 = if ihsize >= 40 {
            le32(data, planes_off + 4)?
        } else {
            BMP_RGB
        };
        if comp != BMP_RGB {
            // Subset: BITFIELDS/RLE4/RLE8 unsupported (upstream decodes them).
            return Err(AVERROR_INVALIDDATA);
        }

        // ff_set_dimensions(avctx, width, abs(height))
        if width <= 0 || height == 0 || height == i32::MIN {
            return Err(AVERROR_INVALIDDATA);
        }
        let height_abs = height.unsigned_abs() as i32;
        let pal_present = hsize > ihsize + 14;

        let pix_fmt: i32 = match depth {
            32 => AV_PIX_FMT_BGRA,
            24 => AV_PIX_FMT_BGR24,
            8 => {
                if pal_present {
                    AV_PIX_FMT_PAL8
                } else {
                    AV_PIX_FMT_GRAY8
                }
            }
            1 | 4 => {
                if pal_present {
                    AV_PIX_FMT_PAL8
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            _ => return Err(AVERROR_INVALIDDATA),
        };

        if hsize > buf_size {
            return Err(AVERROR_INVALIDDATA);
        }
        let hsize_usize = hsize as usize;
        let dsize = buf_size - hsize;

        // File row size: multiple of 4 bytes, with the upstream
        // "assuming missing line alignment" fallback.
        let depth64 = u64::from(depth);
        let mut n = ((u64::from(width as u32) * depth64 + 31) / 8) & !3;
        let h_abs64 = u64::from(height_abs as u32);
        if n.saturating_mul(h_abs64) > dsize {
            n = (u64::from(width as u32) * depth64 + 7) / 8;
            if n.saturating_mul(h_abs64) > dsize {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        let row_stride_file = n as usize;

        // Allocate tight-packed output planes (png.rs convention).
        let linesize0 =
            av_image_get_linesize(pix_fmt, width, 0).map_err(|_| AVERROR_INVALIDDATA)?;
        if linesize0 <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let total0 = (linesize0 as usize)
            .checked_mul(height_abs as usize)
            .ok_or(AVERROR_INVALIDDATA)?;
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height_abs;
        frame.format = pix_fmt;
        frame.linesize[0] = linesize0;
        let mut out = vec![0u8; total0];

        if pix_fmt == AV_PIX_FMT_PAL8 {
            let palette = decode_palette(data, ihsize as usize, hsize_usize, depth)?;
            frame.buf[1] = Some(AVBuffer::from_bytes(&palette));
            frame.linesize[1] = 1024;
            let _ = &palette;
        }

        let top_down = height < 0;
        let w = width as usize;
        let h = height_abs as usize;
        let stride0 = linesize0 as usize;
        for src_row in 0..h {
            let dst_row = if top_down { src_row } else { h - 1 - src_row };
            let src_off = hsize_usize + src_row * row_stride_file;
            let dst_off = dst_row * stride0;
            match depth {
                8 | 24 | 32 => {
                    let row_bytes = w * (usize::from(depth) / 8);
                    let src = data
                        .get(src_off..src_off + row_bytes)
                        .ok_or(AVERROR_INVALIDDATA)?;
                    out[dst_off..dst_off + row_bytes].copy_from_slice(src);
                }
                4 => {
                    for x in 0..w {
                        let b = *data.get(src_off + x / 2).ok_or(AVERROR_INVALIDDATA)?;
                        out[dst_off + x] = if x % 2 == 0 { b >> 4 } else { b & 0xF };
                    }
                }
                1 => {
                    for x in 0..w {
                        let b = *data.get(src_off + x / 8).ok_or(AVERROR_INVALIDDATA)?;
                        out[dst_off + x] = (b >> (7 - (x % 8))) & 1;
                    }
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }
        }
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));

        // Upstream: BGRA with all-zero alpha is downgraded to BGR0.
        if frame.format == AV_PIX_FMT_BGRA && out.chunks_exact(4).all(|px| px[3] == 0) {
            frame.format = AV_PIX_FMT_BGR0;
        }

        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_BMP);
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

/// Palette plane fill, mirroring upstream `AV_PIX_FMT_PAL8` handling:
/// 1024 zeroed bytes, entries written as LE32 `0xFFRRGGBB` (`[B,G,R,FF]`
/// in memory). `biClrUsed` (file offset 46) is honored for `ihsize >= 36`.
fn decode_palette(data: &[u8], ihsize: usize, hsize: usize, depth: u16) -> Result<[u8; 1024], i32> {
    let mut pal = [0u8; 1024];
    let pal_start = 14 + ihsize;
    let pal_avail = hsize - pal_start;
    let max_colors = 1usize << depth;
    let mut colors = max_colors;
    if ihsize >= 36 {
        let t = le32s(data, 46)?;
        if t < 0 || t as usize > max_colors {
            // upstream logs and keeps the default color count
        } else if t > 0 {
            colors = t as usize;
        }
    } else {
        colors = (pal_avail / 3).min(256);
    }
    let mut pos = pal_start;
    if pal_avail < (colors << 2) {
        // OS/2 3-byte entries (B,G,R)
        if pal_avail < colors * 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        for entry in pal[..colors * 4].chunks_exact_mut(4) {
            entry[0] = *data.get(pos).ok_or(AVERROR_INVALIDDATA)?;
            entry[1] = *data.get(pos + 1).ok_or(AVERROR_INVALIDDATA)?;
            entry[2] = *data.get(pos + 2).ok_or(AVERROR_INVALIDDATA)?;
            entry[3] = 0xFF;
            pos += 3;
        }
    } else {
        for entry in pal[..colors * 4].chunks_exact_mut(4) {
            entry[0] = *data.get(pos).ok_or(AVERROR_INVALIDDATA)?;
            entry[1] = *data.get(pos + 1).ok_or(AVERROR_INVALIDDATA)?;
            entry[2] = *data.get(pos + 2).ok_or(AVERROR_INVALIDDATA)?;
            entry[3] = 0xFF; // reserved byte overwritten, as upstream ORs 0xFF<<24
            pos += 4;
        }
    }
    Ok(pal)
}

impl Default for BmpDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for BmpDecoder {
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
        AV_CODEC_ID_BMP
    }

    fn name(&self) -> &'static str {
        "bmp"
    }
}

/// One-shot decode helper (tests/CLI).
pub fn decode_bmp(data: &[u8]) -> Result<AVFrame, i32> {
    let mut d = BmpDecoder::new();
    d.decode_all(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal BI_RGB BMP (BITMAPINFOHEADER, bottom-up unless
    /// `top_down`). `palette` entries are `[B,G,R,res]` quads written
    /// verbatim after the info header; `file_rows` are raw padded rows
    /// in file order (first row in file first).
    fn make_bmp(
        width: i32,
        height: i32,
        depth: u16,
        palette: &[[u8; 4]],
        file_rows: &[&[u8]],
        top_down: bool,
    ) -> Vec<u8> {
        let ihsize: u32 = 40;
        let hsize = 14 + ihsize + (palette.len() as u32) * 4;
        let file_row_bytes = ((width as u32 * u32::from(depth) + 31) / 8) & !3;
        let fsize = hsize + file_row_bytes * (file_rows.len() as u32);
        let mut out = Vec::new();
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&fsize.to_le_bytes());
        out.extend_from_slice(&[0, 0, 0, 0]); // reserved
        out.extend_from_slice(&hsize.to_le_bytes());
        out.extend_from_slice(&ihsize.to_le_bytes());
        out.extend_from_slice(&width.to_le_bytes());
        let signed_h = if top_down { -height } else { height };
        out.extend_from_slice(&signed_h.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // planes
        out.extend_from_slice(&depth.to_le_bytes());
        out.extend_from_slice(&BMP_RGB.to_le_bytes()); // BI_RGB
        out.extend_from_slice(&[0u8; 20]); // size/resolution/colors-used..
        for e in palette {
            out.extend_from_slice(e);
        }
        for row in file_rows {
            let mut padded = row.to_vec();
            padded.resize(file_row_bytes as usize, 0);
            out.extend_from_slice(&padded);
        }
        out
    }

    #[test]
    fn bmp24_bottom_up() {
        // file rows bottom-to-top: row0 = bottom (blue,green), row1 = top (red,white) in BGR bytes
        let bottom = [255u8, 0, 0, 0, 255, 0]; // BGR: blue, green
        let top = [0u8, 0, 255, 255, 255, 255]; // BGR: red, white
        let data = make_bmp(2, 2, 24, &[], &[&bottom, &top], false);
        let f = decode_bmp(&data).unwrap();
        assert_eq!((f.width, f.height, f.format), (2, 2, AV_PIX_FMT_BGR24));
        assert_eq!(f.linesize[0], 6);
        let mut expect = top.to_vec();
        expect.extend_from_slice(&bottom);
        assert_eq!(f.plane(0), &expect[..]);
    }

    #[test]
    fn bmp24_top_down_matches_bottom_up() {
        let bottom = [255u8, 0, 0, 0, 255, 0];
        let top = [0u8, 0, 255, 255, 255, 255];
        let up = make_bmp(2, 2, 24, &[], &[&bottom, &top], false);
        let down = make_bmp(2, 2, 24, &[], &[&top, &bottom], true);
        let a = decode_bmp(&up).unwrap();
        let b = decode_bmp(&down).unwrap();
        assert_eq!(a.plane(0), b.plane(0));
    }

    #[test]
    fn bmp24_odd_width_padding_skipped() {
        // 5 px * 3 = 15 bytes/row, padded to 16 in file.
        let r0 = [1u8; 15];
        let r1 = [2u8; 15];
        let data = make_bmp(5, 2, 24, &[], &[&r0, &r1], false);
        let f = decode_bmp(&data).unwrap();
        assert_eq!(f.linesize[0], 15);
        let mut expect = r1.to_vec();
        expect.extend_from_slice(&r0);
        assert_eq!(f.plane(0), &expect[..]);
    }

    #[test]
    fn bmp32_alpha_downgrade_and_kept() {
        // One file row holding both BGRA pixels (file order B,G,R,A).
        let opaque_row = [10u8, 20, 30, 255, 40, 50, 60, 255];
        let data = make_bmp(2, 1, 32, &[], &[&opaque_row], false);
        let f = decode_bmp(&data).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_BGRA);
        assert_eq!(f.plane(0), &opaque_row[..]);

        let clear_row = [10u8, 20, 30, 0, 40, 50, 60, 0];
        let data = make_bmp(2, 1, 32, &[], &[&clear_row], false);
        let f = decode_bmp(&data).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_BGR0);
    }

    #[test]
    fn bmp8_paletted() {
        let mut palette = vec![[0u8; 4]; 256];
        palette[1] = [10, 20, 30, 99]; // B,G,R,res(res ignored -> 0xFF)
        palette[2] = [1, 2, 3, 0];
        // 3px row padded to 4 bytes
        let row = [1u8, 2, 1];
        let data = make_bmp(3, 1, 8, &palette, &[&row], false);
        let f = decode_bmp(&data).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8);
        assert_eq!(f.linesize[0], 3);
        assert_eq!(f.linesize[1], 1024);
        assert_eq!(f.plane(0), &[1u8, 2, 1][..]);
        let pal = f.plane(1);
        assert_eq!(&pal[4..8], &[10u8, 20, 30, 0xFF][..]);
        assert_eq!(&pal[8..12], &[1u8, 2, 3, 0xFF][..]);
        assert_eq!(&pal[0..4], &[0u8, 0, 0, 0xFF][..]); // entry 0 written too
    }

    #[test]
    fn bmp_rejected_inputs() {
        assert_eq!(decode_bmp(b"BM").unwrap_err(), AVERROR_INVALIDDATA);
        let mut bad = make_bmp(2, 1, 24, &[], &[&[0u8; 6]], false);
        bad[0] = b'X';
        assert_eq!(decode_bmp(&bad).unwrap_err(), AVERROR_INVALIDDATA);
        // RLE8 compression (offset 30) unsupported in this subset
        let mut rle = make_bmp(2, 1, 24, &[], &[&[0u8; 6]], false);
        rle[30..34].copy_from_slice(&BMP_RLE8.to_le_bytes());
        assert_eq!(decode_bmp(&rle).unwrap_err(), AVERROR_INVALIDDATA);
        // truncated pixel data (a 4-byte truncation is still decodable
        // via upstream's unaligned-row fallback; truncate past that)
        let mut trunc = make_bmp(2, 2, 24, &[], &[&[0u8; 6], &[0u8; 6]], false);
        trunc.truncate(trunc.len() - 10);
        assert!(decode_bmp(&trunc).is_err());
    }
}
