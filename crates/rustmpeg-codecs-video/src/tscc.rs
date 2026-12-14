//! TechSmith Camtasia (TSCC) decoder — port of `libavcodec/tscc.c`
//! (release/9.1): zlib-inflated MSRLE picture differences.

use crate::msrle::{decode_msrle_8_16_24_32, ByteReader};
use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TSCC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug)]
pub struct TsccDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    bpp: i32,
    pix_fmt: i32,
    pal: [u32; 256],
    plane: Vec<u8>,
}

impl Default for TsccDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            bpp: 0,
            pix_fmt: -1,
            pal: [0; 256],
            plane: Vec::new(),
        }
    }
}

impl TsccDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        // palette from packet side data (type 5 = AV_PKT_DATA_PALETTE) if any
        let mut palette_changed = false;
        for (ty, bytes) in &pkt.side_data {
            if *ty == 5 && bytes.len() >= 1024 {
                for i in 0..256 {
                    let v = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                    if self.pal[i] != v {
                        self.pal[i] = v;
                        palette_changed = true;
                    }
                }
            }
        }
        let data = pkt.data();
        let plain = inflate_zlib(data);
        let decomp: Vec<u8> = match plain {
            Ok(v) => v,
            Err(_) => {
                if !palette_changed {
                    // Z_DATA_ERROR with unchanged palette: empty picture, no frame
                    return Err(AVERROR_EAGAIN);
                }
                Vec::new()
            }
        };
        let w = self.width as usize;
        let h = self.height as usize;
        let bppx = (self.bpp >> 3) as usize;
        let stride = w * bppx;
        if self.plane.len() != stride * h {
            self.plane = vec![0u8; stride * h];
        }
        let mut plane = std::mem::take(&mut self.plane);
        if !decomp.is_empty() {
            let mut gb = ByteReader::new(&decomp);
            let _ = decode_msrle_8_16_24_32(&mut plane, stride, self.bpp, &mut gb, w, h);
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = self.pix_fmt;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        self.plane = plane;
        frame.linesize[0] = stride as i32;
        if self.pix_fmt == 11 {
            // PAL8: palette plane 1
            let mut pal = vec![0u8; 1024];
            for (i, v) in self.pal.iter().enumerate() {
                pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        }
        Ok(frame)
    }
}

impl Decoder for TsccDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.bpp = par.bits_per_coded_sample;
        self.pix_fmt = match self.bpp {
            8 => 11,  // PAL8
            16 => 39, // RGB555
            24 => 3,  // BGR24
            32 => 118, // 0RGB
            _ => {
                return Err(-mktag(b'P', b'A', b'W', b'E'));
            }
        };
        // palette may also arrive via extradata in some containers
        let ed = &par.extradata;
        if ed.len() >= 1024 {
            for i in 0..256 {
                self.pal[i] = u32::from_le_bytes(ed[i * 4..i * 4 + 4].try_into().unwrap());
            }
        } else if ed.len() >= 4 {
            let n = (ed.len() / 4).min(256);
            for i in 0..n {
                let v = u32::from_le_bytes(ed[i * 4..i * 4 + 4].try_into().unwrap());
                self.pal[i] = 0xFF00_0000 | v;
            }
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
                match self.decode_frame_inner(pkt) {
                    Ok(f) => {
                        self.queue.push_back(f);
                        Ok(())
                    }
                    Err(AVERROR_EAGAIN) => Ok(()),
                    Err(e) => Err(e),
                }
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
        AV_CODEC_ID_TSCC
    }
    fn name(&self) -> &'static str {
        "camtasia"
    }
}
