//! SGI image decoder — port of `libavcodec/sgidec.c` (raw + RLE).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SGI;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const SGI_MAGIC: u16 = 474;
const SGI_HEADER_SIZE: usize = 512;
const SGI_GRAYSCALE: u16 = 1;
const SGI_RGB: u16 = 3;
const SGI_RGBA: u16 = 4;

fn be16(d: &[u8], o: usize) -> u16 {
    u16::from_be_bytes([d[o], d[o + 1]])
}
fn be32(d: &[u8], o: usize) -> u32 {
    u32::from_be_bytes(d[o..o + 4].try_into().unwrap())
}

fn expand_rle_row8(out: &mut [u8], data: &[u8], pos: &mut usize, width: usize) -> Result<usize, i32> {
    let mut written = 0usize;
    while written < width {
        if *pos >= data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let pixel = data[*pos];
        *pos += 1;
        let count = (pixel & 0x7F) as usize;
        if count == 0 {
            break;
        }
        if width - written < count {
            return Err(AVERROR_INVALIDDATA);
        }
        if pixel & 0x80 != 0 {
            for _ in 0..count {
                if *pos >= data.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                out[written] = data[*pos];
                *pos += 1;
                written += 1;
            }
        } else {
            if *pos >= data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let v = data[*pos];
            *pos += 1;
            for _ in 0..count {
                out[written] = v;
                written += 1;
            }
        }
    }
    Ok(written)
}

fn expand_rle_row16(out: &mut [u8], data: &[u8], pos: &mut usize, width: usize) -> Result<usize, i32> {
    // out holds BE byte pairs (GBRP16BE layout); stream value bytes are
    // copied verbatim (upstream get_ne16/write-ne16 round-trips on any host).
    let mut written = 0usize;
    while written < width {
        if *pos + 2 > data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let hdr = be16(data, *pos);
        *pos += 2;
        let count = (hdr & 0x7F) as usize;
        if count == 0 {
            break;
        }
        if width - written < count {
            return Err(AVERROR_INVALIDDATA);
        }
        if hdr & 0x80 != 0 {
            for _ in 0..count {
                if *pos + 2 > data.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                out[written * 2] = data[*pos];
                out[written * 2 + 1] = data[*pos + 1];
                *pos += 2;
                written += 1;
            }
        } else {
            if *pos + 2 > data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let b0 = data[*pos];
            let b1 = data[*pos + 1];
            *pos += 2;
            for _ in 0..count {
                out[written * 2] = b0;
                out[written * 2 + 1] = b1;
                written += 1;
            }
        }
    }
    Ok(written)
}

/// SGI decoder.
#[derive(Debug)]
pub struct SgiDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for SgiDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl SgiDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < SGI_HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        if be16(data, 0) != SGI_MAGIC {
            return Err(AVERROR_INVALIDDATA);
        }
        let rle = data[2] as usize;
        let bpc = data[3] as usize;
        let dimension = be16(data, 4);
        let width = be16(data, 6) as usize;
        let height = be16(data, 8) as usize;
        let ncomp = be16(data, 10);
        if bpc != 1 && bpc != 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if dimension != 2 && dimension != 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        let pix_fmt = match (ncomp, bpc) {
            (SGI_GRAYSCALE, 1) => AV_PIX_FMT_GRAY8,
            (SGI_GRAYSCALE, 2) => 29, // GRAY16BE
            (SGI_RGB, 1) => AV_PIX_FMT_GBRP,
            (SGI_RGB, 2) => 76, // GBRP16BE
            (SGI_RGBA, 1) => AV_PIX_FMT_GBRAP,
            (SGI_RGBA, 2) => 112, // GBRAP16BE
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let nplanes = match ncomp {
            SGI_GRAYSCALE => 1,
            _ => ncomp as usize,
        };
        let mut planes: Vec<Vec<u8>> = vec![vec![0u8; width * height * bpc]; nplanes];
        // stream channel z -> output plane index (GBRA map)
        let chan_map: [usize; 4] = match ncomp {
            SGI_GRAYSCALE => [0, 0, 0, 0],
            SGI_RGB => [2, 0, 1, 0],
            _ => [2, 0, 1, 3],
        };

        if rle != 0 {
            let table_entries = height * nplanes;
            if table_entries * 8 > data.len() - SGI_HEADER_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            for z in 0..nplanes {
                let dst_plane = chan_map[z];
                let mut row = height;
                while row > 0 {
                    row -= 1;
                    // upstream consumes table entries sequentially
                    // (bottom row first): entry k -> output row height-1-k
                    let off_idx = z * height + (height - 1 - row);
                    let start = be32(data, SGI_HEADER_SIZE + off_idx * 4) as usize;
                    let mut pos = start;
                    let row_off = row * width * bpc;
                    let written = if bpc == 1 {
                        expand_rle_row8(&mut planes[dst_plane][row_off..row_off + width], data, &mut pos, width)?
                    } else {
                        expand_rle_row16(&mut planes[dst_plane][row_off..row_off + width * 2], data, &mut pos, width)?
                    };
                    if written != width {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
        } else {
            let rowsize = width * bpc;
            if rowsize * height * nplanes > data.len() - SGI_HEADER_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut pos = SGI_HEADER_SIZE;
            for z in 0..nplanes {
                let dst_plane = chan_map[z];
                for row in (0..height).rev() {
                    let o = row * rowsize;
                    planes[dst_plane][o..o + rowsize].copy_from_slice(&data[pos..pos + rowsize]);
                    pos += rowsize;
                }
            }
        }

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = width as i32;
        frame.height = height as i32;
        for p in 0..nplanes {
            frame.linesize[p] = (width * bpc) as i32;
            frame.buf[p] = Some(AVBuffer::from_bytes(&planes[p]));
        }
        Ok(frame)
    }
}

impl Decoder for SgiDecoder {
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
        AV_CODEC_ID_SGI
    }

    fn name(&self) -> &'static str {
        "sgi"
    }
}
