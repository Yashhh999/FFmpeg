//! BRender PIX image decoder — literal port of `libavcodec/brenderpix.c`.
//!
//! Header chunks (`0x03`/`0x3D`) carry a format byte and 16-bit dimensions;
//! the image chunk (`0x21`) carries raw scanlines in one of seven pixel
//! formats. PAL8 images may embed a 256-entry palette (otherwise BRender's
//! std.pal is used), exactly like upstream.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_BRENDER_PIX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_0RGB, AV_PIX_FMT_ARGB, AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB24, AV_PIX_FMT_YA8,
};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};
use std::collections::VecDeque;

const HEADER1_CHUNK: u32 = 0x03;
const HEADER2_CHUNK: u32 = 0x3D;
const IMAGE_DATA_CHUNK: u32 = 0x21;

// AVPixelFormat values not (yet) exported by rustmpeg-util's pixfmt module.
const AV_PIX_FMT_RGB555BE: i32 = 40;
const AV_PIX_FMT_RGB565BE: i32 = 38;

const STD_PAL_TABLE: [u32; 256] = [
    // gray
    0xFF000000, 0xFF030303, 0xFF060606, 0xFF090909, 0xFF0C0C0C, 0xFF0F0F0F,
    0xFF121212, 0xFF151515, 0xFF181818, 0xFF1B1B1B, 0xFF1E1E1E, 0xFF212121,
    0xFF242424, 0xFF272727, 0xFF2A2A2A, 0xFF2D2D2D, 0xFF313131, 0xFF343434,
    0xFF373737, 0xFF3A3A3A, 0xFF3D3D3D, 0xFF404040, 0xFF434343, 0xFF464646,
    0xFF494949, 0xFF4C4C4C, 0xFF4F4F4F, 0xFF525252, 0xFF555555, 0xFF585858,
    0xFF5B5B5B, 0xFF5E5E5E, 0xFF626262, 0xFF656565, 0xFF686868, 0xFF6B6B6B,
    0xFF6E6E6E, 0xFF717171, 0xFF747474, 0xFF777777, 0xFF7A7A7A, 0xFF7D7D7D,
    0xFF808080, 0xFF838383, 0xFF868686, 0xFF898989, 0xFF8C8C8C, 0xFF8F8F8F,
    0xFF939393, 0xFF999999, 0xFFA0A0A0, 0xFFA7A7A7, 0xFFAEAEAE, 0xFFB4B4B4,
    0xFFBBBBBB, 0xFFC2C2C2, 0xFFC9C9C9, 0xFFCFCFCF, 0xFFD6D6D6, 0xFFDDDDDD,
    0xFFE4E4E4, 0xFFEAEAEA, 0xFFF1F1F1, 0xFFF8F8F8,

    // blue
    0xFF000000, 0xFF020209, 0xFF050513, 0xFF07071D, 0xFF0A0A27, 0xFF0C0C31,
    0xFF0F0F3B, 0xFF111145, 0xFF14144F, 0xFF161659, 0xFF181863, 0xFF1B1B6D,
    0xFF1E1E77, 0xFF202080, 0xFF22228A, 0xFF252594, 0xFF28289E, 0xFF2A2AA8,
    0xFF2D2DB2, 0xFF2F2FBC, 0xFF3131C6, 0xFF3434D0, 0xFF3737DA, 0xFF3939E4,
    0xFF3C3CEE, 0xFF5454F0, 0xFF6C6CF2, 0xFF8585F4, 0xFF9D9DF6, 0xFFB5B5F8,
    0xFFCECEFA, 0xFFE6E6FC,

    // green
    0xFF000000, 0xFF020902, 0xFF051305, 0xFF071D07, 0xFF0A270A, 0xFF0C310C,
    0xFF0F3B0F, 0xFF114511, 0xFF144F14, 0xFF165916, 0xFF186318, 0xFF1B6D1B,
    0xFF1E771E, 0xFF208020, 0xFF228A22, 0xFF259425, 0xFF289E28, 0xFF2AA82A,
    0xFF2DB22D, 0xFF2FBC2F, 0xFF31C631, 0xFF34D034, 0xFF37DA37, 0xFF39E439,
    0xFF3CEE3C, 0xFF54F054, 0xFF6CF26C, 0xFF85F485, 0xFF9DF69D, 0xFFB5F8B5,
    0xFFCEFACE, 0xFFE6FCE6,

    // cyan
    0xFF000000, 0xFF020909, 0xFF051313, 0xFF071D1D, 0xFF0A2727, 0xFF0C3131,
    0xFF0F3B3B, 0xFF114545, 0xFF144F4F, 0xFF165959, 0xFF186363, 0xFF1B6D6D,
    0xFF1E7777, 0xFF208080, 0xFF228A8A, 0xFF259494, 0xFF289E9E, 0xFF2AA8A8,
    0xFF2DB2B2, 0xFF2FBCBC, 0xFF31C6C6, 0xFF34D0D0, 0xFF37DADA, 0xFF39E4E4,
    0xFF3CEEEE, 0xFF54F0F0, 0xFF6CF2F2, 0xFF85F4F4, 0xFF9DF6F6, 0xFFB5F8F8,
    0xFFCEFAFA, 0xFFE6FCFC,

    // red
    0xFF000000, 0xFF090202, 0xFF130505, 0xFF1D0707, 0xFF270A0A, 0xFF310C0C,
    0xFF3B0F0F, 0xFF451111, 0xFF4F1414, 0xFF591616, 0xFF631818, 0xFF6D1B1B,
    0xFF771E1E, 0xFF802020, 0xFF8A2222, 0xFF942525, 0xFF9E2828, 0xFFA82A2A,
    0xFFB22D2D, 0xFFBC2F2F, 0xFFC63131, 0xFFD03434, 0xFFDA3737, 0xFFE43939,
    0xFFEE3C3C, 0xFFF05454, 0xFFF26C6C, 0xFFF48585, 0xFFF69D9D, 0xFFF8B5B5,
    0xFFFACECE, 0xFFFCE6E6,

    // magenta
    0xFF000000, 0xFF090209, 0xFF130513, 0xFF1D071D, 0xFF270A27, 0xFF310C31,
    0xFF3B0F3B, 0xFF451145, 0xFF4F144F, 0xFF591659, 0xFF631863, 0xFF6D1B6D,
    0xFF771E77, 0xFF802080, 0xFF8A228A, 0xFF942594, 0xFF9E289E, 0xFFA82AA8,
    0xFFB22DB2, 0xFFBC2FBC, 0xFFC631C6, 0xFFD034D0, 0xFFDA37DA, 0xFFE439E4,
    0xFFEE3CEE, 0xFFF054F0, 0xFFF26CF2, 0xFFF485F4, 0xFFF69DF6, 0xFFF8B5F8,
    0xFFFACEFA, 0xFFFCE6FC,

    // yellow
    0xFF000000, 0xFF090902, 0xFF131305, 0xFF1D1D07, 0xFF27270A, 0xFF31310C,
    0xFF3B3B0F, 0xFF454511, 0xFF4F4F14, 0xFF595916, 0xFF636318, 0xFF6D6D1B,
    0xFF77771E, 0xFF808020, 0xFF8A8A22, 0xFF949425, 0xFF9E9E28, 0xFFA8A82A,
    0xFFB2B22D, 0xFFBCBC2F, 0xFFC6C631, 0xFFD0D034, 0xFFDADA37, 0xFFE4E439,
    0xFFEEEE3C, 0xFFF0F054, 0xFFF2F26C, 0xFFF4F485, 0xFFF6F69D, 0xFFF8F8B5,
    0xFFFAFACE, 0xFFFCFCE6,
];

#[derive(Debug, Clone, Copy)]
struct PixHeader {
    width: i32,
    height: i32,
    format: u8,
}

/// `GetByteContext` in checked mode: reads past the end return 0 without
/// advancing, skips clamp to the buffer end.
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn get_byte(&mut self) -> u8 {
        match self.data.get(self.pos) {
            Some(&b) => {
                self.pos += 1;
                b
            }
            None => 0,
        }
    }

    fn get_be16(&mut self) -> u16 {
        ((self.get_byte() as u16) << 8) | self.get_byte() as u16
    }

    fn get_be32(&mut self) -> u32 {
        ((self.get_byte() as u32) << 24)
            | ((self.get_byte() as u32) << 16)
            | ((self.get_byte() as u32) << 8)
            | self.get_byte() as u32
    }

    fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.data.len());
    }
}

fn pix_decode_header(gb: &mut ByteReader<'_>) -> Result<PixHeader, i32> {
    let header_len = gb.get_be32();
    let format = gb.get_byte();
    gb.skip(2);
    let width = gb.get_be16() as i32;
    let height = gb.get_be16() as i32;

    // the header is at least 11 bytes long; we read the first 7
    if header_len < 11 {
        return Err(AVERROR_INVALIDDATA);
    }
    gb.skip((header_len - 7) as usize);
    Ok(PixHeader {
        width,
        height,
        format,
    })
}

/// `ff_set_dimensions` / `av_image_check_size` for a video context.
fn set_dimensions(width: i32, height: i32) -> Result<(), i32> {
    if width > 0
        && height > 0
        && ((width as u64) + 128) * ((height as u64) + 128) < (i32::MAX as u64) / 8
    {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// BRender PIX decoder.
#[derive(Debug)]
pub struct BrenderPixDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for BrenderPixDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl BrenderPixDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut gb = ByteReader::new(data);

        let magic = [
            gb.get_be32(),
            gb.get_be32(),
            gb.get_be32(),
            gb.get_be32(),
        ];
        if magic != [0x12, 0x08, 0x02, 0x02] {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut chunk_type = gb.get_be32();
        if chunk_type != HEADER1_CHUNK && chunk_type != HEADER2_CHUNK {
            return Err(AVERROR_INVALIDDATA);
        }

        let hdr = pix_decode_header(&mut gb)?;
        let (pix_fmt, bytes_pp): (i32, usize) = match hdr.format {
            3 => (AV_PIX_FMT_PAL8, 1),
            4 => (AV_PIX_FMT_RGB555BE, 2),
            5 => (AV_PIX_FMT_RGB565BE, 2),
            6 => (AV_PIX_FMT_RGB24, 3),
            7 => (AV_PIX_FMT_0RGB, 4),
            8 => (AV_PIX_FMT_ARGB, 4),
            18 => (AV_PIX_FMT_YA8, 2),
            _ => return Err(AVERROR_PATCHWELCOME),
        };
        let width = hdr.width.max(0) as usize;
        let height = hdr.height.max(0) as usize;
        let bytes_per_scanline = bytes_pp * width;

        if gb.bytes_left() < height * bytes_per_scanline {
            return Err(AVERROR_INVALIDDATA);
        }

        set_dimensions(hdr.width, hdr.height)?;

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = hdr.width;
        frame.height = hdr.height;
        frame.linesize[0] = bytes_per_scanline as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&vec![
            0u8;
            bytes_per_scanline * height
        ]));
        if pix_fmt == AV_PIX_FMT_PAL8 {
            frame.linesize[1] = 1024;
            frame.buf[1] = Some(AVBuffer::from_bytes(&[0u8; 1024]));
        }

        chunk_type = gb.get_be32();

        if pix_fmt == AV_PIX_FMT_PAL8
            && (chunk_type == HEADER1_CHUNK || chunk_type == HEADER2_CHUNK)
        {
            // read palette data from data[1]
            let palhdr = pix_decode_header(&mut gb)?;
            // upstream only logs avpriv_request_sample when format != 7
            let _ = palhdr.format;

            chunk_type = gb.get_be32();
            let data_len = gb.get_be32();
            gb.skip(8);
            if chunk_type != IMAGE_DATA_CHUNK || data_len != 1032 || gb.bytes_left() < 1032 {
                return Err(AVERROR_INVALIDDATA);
            }
            // palette data is surrounded by 8 null bytes (both top and bottom)
            // convert 0RGB to machine endian format (ARGB32)
            let pal = frame.plane_mut(1);
            for i in 0..256 {
                let v = gb.get_be32();
                pal[4 * i..4 * i + 4].copy_from_slice(&(0xFF00_0000u32 | v).to_le_bytes());
            }
            gb.skip(8);

            chunk_type = gb.get_be32();
        } else if pix_fmt == AV_PIX_FMT_PAL8 {
            // no palette supplied, use the default one
            let pal = frame.plane_mut(1);
            for (i, &v) in STD_PAL_TABLE.iter().enumerate() {
                pal[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
            }
        }

        let data_len = gb.get_be32();
        gb.skip(8);

        let bytes_left = gb.bytes_left();

        if chunk_type != IMAGE_DATA_CHUNK
            || data_len as u64 != bytes_left as u64
            || bytes_left / bytes_per_scanline < height
        {
            return Err(AVERROR_INVALIDDATA);
        }

        // av_image_copy_plane: identical stride and byte width on both sides
        let src = &data[gb.pos..gb.pos + bytes_per_scanline * height];
        frame.plane_mut(0)[..src.len()].copy_from_slice(src);

        Ok(frame)
    }
}

impl Decoder for BrenderPixDecoder {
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
        AV_CODEC_ID_BRENDER_PIX
    }

    fn name(&self) -> &'static str {
        "brender_pix"
    }
}
