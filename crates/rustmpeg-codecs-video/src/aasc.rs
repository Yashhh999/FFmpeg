//! Autodesk RLE decoder - port of aasc.c.

use crate::msrle::{decode_msrle_8_16_24_32, ByteReader};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AASC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug)]
pub struct AascDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    depth: i32,
    tag: u32,
    palette: Vec<u8>,
    palette_data: [u8; 1024],
}

impl Default for AascDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            depth: 0,
            tag: 0,
            palette: Vec::new(),
            
            palette_data: [0; 1024],
            
        }
    }
}

impl AascDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn fmt(&self) -> i32 {
        match self.depth {
            8 => 11,  // PAL8 (only when tag logic selects; C sets by depth)
            16 => rustmpeg_util::av_pix_fmt_from_name("rgb555le").unwrap_or(-1),
            24 => 2,  // BGR24
            _ => -1,
        }
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let width = self.width;
        let height = self.height;
        let psize = (self.depth / 8) as usize;
        let compr = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        let body = &data[4..];
        let row_bytes = (width as usize) * psize;
        let mut plane = vec![0u8; row_bytes * height as usize];
        if self.tag == mktag(b'A', b'A', b'S', b'4') as u32 {
            let mut br = ByteReader::new(data);
            decode_msrle_8_16_24_32(&mut plane, row_bytes, self.depth, &mut br, width as usize, height as usize)?;
        } else if self.tag == mktag(b'A', b'A', b'S', b'C') as u32 {
            match compr {
                0 => {
                    let stride = ((width as usize * psize + psize) & !psize) as i64;
                    if (body.len() as i64) < stride * height as i64 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut src = body;
                    for i in (0..height).rev() {
                        plane[(i as usize) * row_bytes..(i as usize) * row_bytes + row_bytes]
                            .copy_from_slice(&src[..row_bytes]);
                        src = &src[stride as usize..];
                    }
                }
                1 => {
                    let mut br = ByteReader::new(body);
                    decode_msrle_8_16_24_32(&mut plane, row_bytes, self.depth, &mut br, width as usize, height as usize)?;
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }
        } else {
            return Err(-1);
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = self.fmt();
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        if self.depth == 8 {
            frame.buf[1] = Some(AVBuffer::from_bytes(&self.palette_data));
            frame.linesize[0] = width;
            frame.linesize[1] = 1024;
        } else {
            frame.linesize[0] = width * psize as i32;
        }
        Ok(frame)
    }
}

impl Decoder for AascDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.depth = par.bits_per_coded_sample;
        self.tag = par.codec_tag;
        match self.depth {
            8 | 16 | 24 => {}
            _ => return Err(-1),
        }
        if self.depth == 8 {
            let n = par.extradata.len().min(1024);
            let mut i = 0;
            while i + 4 <= n {
                let v = 0xFF00_0000u32 | u32::from_le_bytes([par.extradata[i], par.extradata[i + 1], par.extradata[i + 2], par.extradata[i + 3]]);
                self.palette_data[i..i + 4].copy_from_slice(&v.to_le_bytes());
                i += 4;
            }
            // palette_size in C is min(size, AVPALETTE_SIZE=1024) bytes copied verbatim (with alpha OR)
            let sz = n - (n % 4);
            self.palette_data[..sz].iter_mut().enumerate().for_each(|(k, b)| {
                if k % 4 == 3 && sz >= 4 {
                    // already set above
                    let _ = b;
                }
            });
        }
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
        AV_CODEC_ID_AASC
    }
    fn name(&self) -> &'static str {
        "aasc"
    }
}
