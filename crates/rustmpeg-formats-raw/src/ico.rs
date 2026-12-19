//! Microsoft Windows ICO demuxer and muxer - port of
//! `libavformat/icodec.c` (`ff_ico_demuxer`) and `libavformat/icoenc.c`
//! (`ff_ico_muxer`), FFmpeg release/9.1.
//!
//! Layout:
//!
//! ```text
//! 0   u16le reserved (0)
//! 2   u16le type (1 = icon)
//! 4   u16le image count
//! 6   directory entry per image (16 bytes):
//!       u8 width, u8 height, u8 palette count (255 = 0 for the demuxer),
//!       u8 reserved, u16le planes, u16le bits, u32le size, u32le offset
//! ```
//!
//! The demuxer turns every image into a packet: PNG images are passed
//! through, BMP images (starting at a 40-byte BITMAPINFOHEADER) get a
//! 14-byte BITMAPFILEHEADER prepended and their palette/size/height fields
//! fixed up. The muxer reverses that: it strips the file header, doubles the
//! height, appends an all-zero AND mask and back-patches the directory.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational,
    pixfmt::{
        AV_PIX_FMT_BGR24, AV_PIX_FMT_BGRA, AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB555LE, AV_PIX_FMT_RGBA,
    },
    pkt_flag,
};

use crate::muxio::AvioWriteSeek;
use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;
/// `PNG_SIG` first four bytes as a little-endian MKTAG: `MKTAG(0x89,'P','N','G')`.
const PNG_TAG: u32 = 0x474E_5089;

/// `AV_PIX_FMT_RGB32`: native-endian packed RGB with alpha in the high byte
/// (`AV_PIX_FMT_NE(RGB0, 0BGR)`).
#[cfg(target_endian = "little")]
const AV_PIX_FMT_RGB32: i32 = AV_PIX_FMT_BGRA;
#[cfg(target_endian = "big")]
const AV_PIX_FMT_RGB32: i32 = 0; // AV_PIX_FMT_0BGR is not needed on LE targets

/// `IcoImage` (demux).
#[derive(Debug, Clone, Copy, Default)]
struct IcoImage {
    offset: i32,
    size: i32,
    nb_pal: i32,
}

/// `IcoImage` (mux).
#[derive(Debug, Clone, Copy, Default)]
struct IcoMuxImage {
    offset: i32,
    size: i32,
    width: u8,
    height: u8,
    bits: i16,
}

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    lo | (hi << 8)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
}

/// `avio_skip`: seek when possible, otherwise read and discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

/// `avio_w8`.
fn avio_w8(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    io.avio_write(&[v as u8])?;
    Ok(())
}

/// `avio_wl16`.
fn avio_wl16(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    io.avio_write(&(v as u16).to_le_bytes())?;
    Ok(())
}

/// `avio_wl32`.
fn avio_wl32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    io.avio_write(&v.to_le_bytes())?;
    Ok(())
}

/// `ffio_fill(pb, 0, count)`.
fn fill_zero(io: &mut dyn AvioWrite, count: usize) -> Result<(), i32> {
    let zeros = [0u8; 64];
    let mut left = count;
    while left > 0 {
        let n = left.min(zeros.len());
        io.avio_write(&zeros[..n])?;
        left -= n;
    }
    Ok(())
}

/// Microsoft Windows ICO demuxer.
#[derive(Debug, Default)]
pub struct IcoDemuxer {
    current_image: i32,
    nb_images: i32,
    images: Vec<IcoImage>,
}

impl IcoDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for IcoDemuxer {
    /// `probe` from icodec.c, literal port (the probe buffer is zero padded).
    fn probe(&self, data: &[u8]) -> i32 {
        let b = |i: usize| data.get(i).copied().unwrap_or(0);
        let rl16 = |i: usize| u32::from(b(i)) | (u32::from(b(i + 1)) << 8);
        let rl32 = |i: usize| {
            u32::from(b(i))
                | (u32::from(b(i + 1)) << 8)
                | (u32::from(b(i + 2)) << 16)
                | (u32::from(b(i + 3)) << 24)
        };
        let mut checked = 0u32;

        if data.len() < 22 || rl16(0) != 0 || rl16(2) != 1 {
            return 0;
        }
        let frames = rl16(4);
        if frames == 0 {
            return 0;
        }
        let mut i = 0u32;
        while i < frames && (i as usize) * 16 + 22 <= data.len() {
            let entry = 10 + i as usize * 16;
            if rl16(entry) & !1 != 0 {
                return (i as i32).min(AVPROBE_SCORE_MAX / 4);
            }
            if b(13 + i as usize * 16) != 0 {
                return (i as i32).min(AVPROBE_SCORE_MAX / 4);
            }
            if rl32(entry + 4) < 40 {
                return (i as i32).min(AVPROBE_SCORE_MAX / 4);
            }
            let offset = rl32(18 + i as usize * 16) as usize;
            if offset < 22 {
                return (i as i32).min(AVPROBE_SCORE_MAX / 4);
            }
            if offset > data.len().saturating_sub(8) {
                i += 1;
                continue;
            }
            let png = u64::from_be_bytes([
                b(offset),
                b(offset + 1),
                b(offset + 2),
                b(offset + 3),
                b(offset + 4),
                b(offset + 5),
                b(offset + 6),
                b(offset + 7),
            ]);
            if b(offset) != 40 && png != u64::from_be_bytes(*b"\x89PNG\r\n\x1a\n") {
                return (i as i32).min(AVPROBE_SCORE_MAX / 4);
            }
            checked += 1;
            i += 1;
        }

        if checked < frames {
            return AVPROBE_SCORE_MAX / 4 + (checked.min(1) as i32);
        }
        AVPROBE_SCORE_MAX / 2 + 1
    }

    fn name(&self) -> &'static str {
        "ico"
    }

    fn long_name(&self) -> &'static str {
        "Microsoft Windows ICO"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 4);
        self.nb_images = avio_rl16(io) as i32;
        if self.nb_images == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.images = vec![IcoImage::default(); self.nb_images as usize];

        for i in 0..self.nb_images {
            if io.avio_seek(6 + i64::from(i) * 16, 0).is_err() {
                return Err(AVERROR_INVALIDDATA);
            }
            let st = ctx.new_stream();
            st.time_base = AVRational::new(1, 90000);
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.width = avio_r8(io) as i32;
            st.codecpar.height = avio_r8(io) as i32;
            let image = &mut self.images[i as usize];
            image.nb_pal = avio_r8(io) as i32;
            if image.nb_pal == 255 {
                image.nb_pal = 0;
            }
            avio_skip(io, 5);
            image.size = avio_rl32(io) as i32;
            if image.size <= 0 || image.size > i32::MAX - 14 {
                return Err(AVERROR_INVALIDDATA);
            }
            image.offset = avio_rl32(io) as i32;
            if io.avio_seek(i64::from(image.offset), 0).is_err() {
                return Err(AVERROR_INVALIDDATA);
            }
            let codec = avio_rl32(io);
            match codec {
                PNG_TAG => {
                    st.codecpar.codec_id = AV_CODEC_ID_PNG;
                    st.codecpar.width = 0;
                    st.codecpar.height = 0;
                }
                40 => {
                    if image.size < 40 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    st.codecpar.codec_id = AV_CODEC_ID_BMP;
                    let tmp = avio_rl32(io);
                    if tmp != 0 {
                        st.codecpar.width = tmp as i32;
                    }
                    let tmp = avio_rl32(io);
                    if tmp != 0 {
                        st.codecpar.height = tmp as i32 / 2;
                    }
                }
                _ => {
                    // avpriv_request_sample(s, "codec %d", codec);
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }
        ctx.format_name = "ico".to_string();
        ctx.format_long_name = "Microsoft Windows ICO".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.current_image >= self.nb_images {
            return Err(AVERROR_EOF);
        }
        let image = self.images[self.current_image as usize];
        if io.avio_seek(i64::from(image.offset), 0).is_err() {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut pkt;
        if ctx.streams[self.current_image as usize].codecpar.codec_id == AV_CODEC_ID_PNG {
            pkt = av_get_packet(io, image.size)?;
        } else {
            let total = 14 + image.size as usize;
            pkt = AVPacket::with_capacity(total);
            let data = pkt.make_writable();
            // BITMAPFILEHEADER, then the raw image bytes after it.
            data[0] = b'B';
            data[1] = b'M';
            data[2..6].copy_from_slice(&(total as u32).to_le_bytes());
            data[6..8].copy_from_slice(&0u16.to_le_bytes());
            data[8..10].copy_from_slice(&0u16.to_le_bytes());
            data[10..14].copy_from_slice(&0u32.to_le_bytes());
            let mut done = 0usize;
            loop {
                match io.avio_read(&mut data[14 + done..14 + image.size as usize]) {
                    Ok(0) => {
                        if done == 0 {
                            // avio_read returns AVERROR_EOF when nothing was read.
                            return Err(AVERROR_EOF);
                        }
                        break;
                    }
                    Ok(n) => done += n,
                    Err(e) => {
                        if done == 0 {
                            return Err(e);
                        }
                        break;
                    }
                }
                if done == image.size as usize {
                    break;
                }
            }
            if done != image.size as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            let st = &mut ctx.streams[0];
            st.codecpar.bits_per_coded_sample = i32::from(u16::from_le_bytes([data[28], data[29]]));
            let image = &mut self.images[self.current_image as usize];
            let clr_used = u32::from_le_bytes([data[46], data[47], data[48], data[49]]);
            if clr_used != 0 {
                image.nb_pal = clr_used as i32;
            }
            if st.codecpar.bits_per_coded_sample <= 8 && image.nb_pal == 0 {
                image.nb_pal = 1 << st.codecpar.bits_per_coded_sample;
                data[46..50].copy_from_slice(&(image.nb_pal as u32).to_le_bytes());
            }
            // C compares the signed int against an unsigned expression.
            if image.nb_pal as u32 > i32::MAX as u32 / 4 - 14 - 40 {
                return Err(AVERROR_INVALIDDATA);
            }
            let bmp_off = 14 + 40 + image.nb_pal as usize * 4;
            data[10..14].copy_from_slice(&(bmp_off as u32).to_le_bytes());
            let height = u32::from_le_bytes([data[22], data[23], data[24], data[25]]);
            data[22..26].copy_from_slice(&(height / 2).to_le_bytes());
        }

        pkt.stream_index = self.current_image;
        pkt.flags |= pkt_flag::KEY;
        pkt.time_base = ctx.streams[self.current_image as usize].time_base;
        self.current_image += 1;
        Ok(pkt)
    }
}

/// `avio_w8` helper for the muxer directory.
fn entry_palette_byte(bits: i16) -> u32 {
    if bits >= 8 {
        0
    } else {
        // C: 1 << bits (bits < 8 here); wrapping shift avoids a Rust panic
        // for values C would treat as undefined.
        (1i32.wrapping_shl(bits as u32 & 31)) as u32
    }
}

impl OutputFormat for IcoMuxer {
    fn name(&self) -> &'static str {
        "ico"
    }

    fn long_name(&self) -> &'static str {
        "Microsoft Windows ICO"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.current_image = 0;
        self.nb_images = ctx.streams.len() as i32;
        avio_wl16(io, 0)?;
        avio_wl16(io, 1)?;
        avio_wl16(io, 0)?;
        for st in &ctx.streams {
            Self::check_attributes(&st.codecpar)?;
            fill_zero(io, 16)?;
        }
        self.images = vec![IcoMuxImage::default(); self.nb_images as usize];
        // Seekability is a property of the sink; the local AvioWrite trait
        // does not expose it. Use write_header_seekable when the sink can
        // seek (upstream rejects non-seekable output).
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        IcoMuxer::write_packet(self, ctx, io, pkt)
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Non-seekable AvioWrite: use write_trailer_seekable for the
        // directory patch (upstream requires a seekable output).
        io.avio_flush()
    }
}

/// Microsoft Windows ICO muxer.
#[derive(Debug, Default)]
pub struct IcoMuxer {
    current_image: i32,
    nb_images: i32,
    images: Vec<IcoMuxImage>,
}

impl IcoMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `ico_check_attributes`.
    fn check_attributes(
        par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
    ) -> Result<(), i32> {
        if par.codec_id == AV_CODEC_ID_BMP {
            if par.format == AV_PIX_FMT_PAL8 && AV_PIX_FMT_RGB32 != AV_PIX_FMT_BGRA {
                return Err(-22); // AVERROR(EINVAL)
            } else if par.format != AV_PIX_FMT_PAL8
                && par.format != AV_PIX_FMT_RGB555LE
                && par.format != AV_PIX_FMT_BGR24
                && par.format != AV_PIX_FMT_BGRA
            {
                return Err(-22);
            }
        } else if par.codec_id == AV_CODEC_ID_PNG {
            if par.format != AV_PIX_FMT_RGBA {
                return Err(-22);
            }
        } else {
            return Err(-22);
        }

        if par.width > 256 || par.height > 256 {
            return Err(-22);
        }
        Ok(())
    }

    /// `ico_write_header` for a seekable sink. The directory entries are
    /// written as zeros and patched by [`Self::write_trailer_seekable`].
    pub fn write_header_seekable<S: AvioWriteSeek>(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut S,
    ) -> Result<(), i32> {
        self.current_image = 0;
        self.nb_images = ctx.streams.len() as i32;
        avio_wl16(io, 0)?; // reserved
        avio_wl16(io, 1)?; // 1 == icon
        avio_wl16(io, 0)?; // number of images, written in the trailer

        for st in &ctx.streams {
            Self::check_attributes(&st.codecpar)?;
            // Fill in later when writing trailer...
            fill_zero(io, 16)?;
        }

        self.images = vec![IcoMuxImage::default(); self.nb_images as usize];
        Ok(())
    }

    /// `ico_write_packet`.
    pub fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if self.current_image >= self.nb_images {
            return Err(AVERROR_INVALIDDATA);
        }
        let par = &ctx.streams[pkt.stream_index as usize].codecpar;
        let idx = self.current_image as usize;
        self.current_image += 1;
        let image = &mut self.images[idx];

        image.offset = io.avio_tell() as i32;
        image.width = if par.width == 256 {
            0
        } else {
            (par.width & 0xff) as u8
        };
        image.height = if par.height == 256 {
            0
        } else {
            (par.height & 0xff) as u8
        };

        let data = pkt.data();
        if par.codec_id == AV_CODEC_ID_PNG {
            image.bits = par.bits_per_coded_sample as i16;
            image.size = pkt.size() as i32;
            io.avio_write(data)?;
        } else {
            // BMP
            if data.len() < 18 {
                return Err(-22);
            }
            let bi_size = u32::from_le_bytes([data[14], data[15], data[16], data[17]]);
            if bi_size != 40 {
                // must be BITMAPINFOHEADER
                return Err(-22);
            }
            image.bits = u16::from_le_bytes([data[28], data[29]]) as i16;
            image.size = (pkt.size() as i32)
                .wrapping_sub(14)
                .wrapping_add(par.height.wrapping_mul(par.width.wrapping_add(7)) / 8);

            io.avio_write(&data[14..22])?; // Skip the BITMAPFILEHEADER header
            let height = u32::from_le_bytes([data[22], data[23], data[24], data[25]]);
            avio_wl32(io, height.wrapping_mul(2))?; // rewrite height as 2 * height
            io.avio_write(&data[26..])?;

            // Write bitmask (opaque); a negative count makes ffio_fill a no-op.
            let mask = par.height.wrapping_mul(par.width.wrapping_add(7)) / 8;
            if mask > 0 {
                fill_zero(io, mask as usize)?;
            }
        }
        Ok(())
    }

    /// `ico_write_trailer` with a seekable sink.
    pub fn write_trailer_seekable<S: AvioWriteSeek>(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut S,
    ) -> Result<(), i32> {
        io.avio_seek(4, 0)?;
        avio_wl16(io, self.current_image as u32)?;

        for i in 0..self.nb_images as usize {
            let image = self.images[i];
            avio_w8(io, u32::from(image.width))?;
            avio_w8(io, u32::from(image.height))?;

            if ctx.streams[i].codecpar.codec_id == AV_CODEC_ID_BMP
                && ctx.streams[i].codecpar.format == AV_PIX_FMT_PAL8
            {
                avio_w8(io, entry_palette_byte(image.bits))?;
            } else {
                avio_w8(io, 0)?;
            }

            avio_w8(io, 0)?; // reserved
            avio_wl16(io, 1)?; // color planes
            avio_wl16(io, u32::from(image.bits as u16))?;
            avio_wl32(io, image.size as u32)?;
            avio_wl32(io, image.offset as u32)?;
        }
        Ok(())
    }
}
