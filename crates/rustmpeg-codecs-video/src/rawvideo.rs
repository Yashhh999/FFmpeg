//! Rawvideo codec — port of `libavcodec/rawdec.c` (`ff_rawvideo_decoder`
//! packet plane-splitting) and `rawenc.c` (plane packing).
//!
//! Decode: one packet = one frame; planes sliced by linesize*height at
//! chroma-subsampled heights (odd heights: chroma rows = ceil(h/2) for 420
//! family, matching imgutils plane sizes). Encode: planes packed tight.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::imgutils::{av_image_fill_linesizes, av_image_fill_plane_sizes};
use rustmpeg_util::*;
use std::collections::VecDeque;

fn plane_heights(fmt: i32, h: i32, desc: Option<&PixDesc>) -> [i32; 4] {
    let mut ph = [0i32; 4];
    ph[0] = h;
    if let Some(d) = desc {
        for i in 1..4 {
            let s = if i == 1 || i == 2 { d.log2_chroma_h } else { 0 };
            // only planes with data (max_step>0) get rows; computed sizes handle rest
            ph[i] = crate::rawvideo::ceil_rshift_pub(h, s);
        }
    }
    ph
}

pub(crate) fn ceil_rshift_pub(a: i32, sh: i32) -> i32 {
    if sh == 0 {
        a
    } else {
        (a + (1 << sh) - 1) >> sh
    }
}

/// Rawvideo decoder.
#[derive(Debug)]
pub struct RawvideoDecoder {
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl RawvideoDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            par: None,
            queue: VecDeque::new(),
            flushed: false,
        }
    }
}

impl Default for RawvideoDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for RawvideoDecoder {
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
                let par = self.par.as_ref().ok_or(-22)?;
                let w = par.width;
                let h = par.height;
                if w <= 0 || h <= 0 {
                    return Err(-22);
                }
                let fmt = par.format;
                let linesizes = av_image_fill_linesizes(fmt, w).map_err(|e| e.code())?;
                let sizes = av_image_fill_plane_sizes(fmt, h, &linesizes).map_err(|e| e.code())?;
                let mut frame = AVFrame::new();
                frame.width = w;
                frame.height = h;
                frame.format = fmt;
                frame.pts = pkt.pts;
                frame.time_base = pkt.time_base;
                frame.pkt_duration = pkt.duration;
                let data = pkt.data();
                let mut offset = 0usize;
                for p in 0..4 {
                    let sz = sizes[p] as usize;
                    if sz == 0 {
                        continue;
                    }
                    if offset + sz > data.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    frame.buf[p] = Some(AVBuffer::from_bytes(&data[offset..offset + sz]));
                    frame.data_offset[p] = 0;
                    frame.linesize[p] = linesizes[p];
                    offset += sz;
                }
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
        AV_CODEC_ID_RAWVIDEO
    }

    fn name(&self) -> &'static str {
        "rawvideo"
    }
}

/// Rawvideo encoder (planes → tight packet).
#[derive(Debug)]
pub struct RawvideoEncoder {
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
}

impl RawvideoEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            par: None,
            queue: VecDeque::new(),
            flushed: false,
        }
    }
}

impl Default for RawvideoEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder for RawvideoEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                let w = f.width;
                let h = f.height;
                let fmt = f.format;
                let linesizes = av_image_fill_linesizes(fmt, w).map_err(|e| e.code())?;
                let sizes = av_image_fill_plane_sizes(fmt, h, &linesizes).map_err(|e| e.code())?;
                let mut data = Vec::new();
                for p in 0..4 {
                    let sz = sizes[p] as usize;
                    if sz == 0 {
                        continue;
                    }
                    let plane = f.plane(p);
                    // rows may be strided wider than tight linesize
                    let tight = linesizes[p] as usize;
                    let stride = f.linesize[p].unsigned_abs() as usize;
                    let rows = if tight > 0 { sz / tight.max(1) } else { 0 };
                    let mut packed = Vec::with_capacity(sz);
                    for r in 0..rows {
                        let off = r * stride;
                        let end = (off + tight).min(plane.len());
                        if off < plane.len() {
                            packed.extend_from_slice(&plane[off..end]);
                            if end - off < tight {
                                packed.resize(packed.len() + (tight - (end - off)), 0);
                            }
                        } else {
                            packed.resize(packed.len() + tight, 0);
                        }
                    }
                    data.extend_from_slice(&packed[..sz.min(packed.len())]);
                    if packed.len() < sz {
                        data.resize(data.len() + (sz - packed.len()), 0);
                    }
                }
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = pkt_flag::KEY;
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
        AV_CODEC_ID_RAWVIDEO
    }

    fn name(&self) -> &'static str {
        "rawvideo"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::pixfmt::*;

    #[test]
    fn yuv420p_plane_split() {
        let mut dec = RawvideoDecoder::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
        par.width = 4;
        par.height = 4;
        par.format = AV_PIX_FMT_YUV420P;
        dec.open(&par).unwrap();
        // 16 Y + 4 U + 4 V
        let mut data = vec![80u8; 16];
        data.extend(vec![128u8; 4]);
        data.extend(vec![160u8; 4]);
        let mut pkt = AVPacket::new(&data);
        pkt.pts = 42;
        dec.send_packet(Some(&pkt)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!((f.width, f.height), (4, 4));
        assert_eq!(f.plane(0).len(), 16);
        assert_eq!(f.plane(1).len(), 4);
        assert_eq!(f.plane(1)[0], 128);
        assert_eq!(f.pts, 42);
        assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    }

    #[test]
    fn encode_roundtrip_rgb24() {
        let mut enc = RawvideoEncoder::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
        par.width = 2;
        par.height = 2;
        par.format = AV_PIX_FMT_RGB24;
        enc.open(&par).unwrap();
        let mut frame = AVFrame::new();
        frame.width = 2;
        frame.height = 2;
        frame.format = AV_PIX_FMT_RGB24;
        frame.linesize[0] = 6;
        frame.buf[0] = Some(AVBuffer::from_bytes(&[255u8, 0, 0, 0, 255, 0, 0, 0, 255, 9, 9, 9]));
        frame.pts = 7;
        enc.send_frame(Some(&frame)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(pkt.data().len(), 12);
        assert_eq!(pkt.pts, 7);
    }
}
