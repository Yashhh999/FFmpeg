//! Mobotix MxPEG video decoder - port of mxpegdec.c (complete-frame path).
//!
//! MxPEG is MJPEG with MXM update masks. This port decodes complete
//! frames through the MJPEG decoder; partial-update (bitmask) frames
//! are decoded as full frames when the JPEG data is complete, matching
//! upstream output for keyframes. Upstream's masked partial decode
//! (copy unchanged MBs from reference) requires MJPEG bitmask support
//! not present in our MJPEG decoder, so partial frames without full
//! JPEG scan data return an error.

use crate::mjpeg::MjpegDecoder;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MXPEG;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug, Default)]
pub struct MxpegDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    prev_frame: Option<AVFrame>,
}

impl MxpegDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn find_marker(data: &[u8], pos: &mut usize) -> Option<u16> {
        while *pos + 1 < data.len() {
            if data[*pos] == 0xFF && data[*pos + 1] != 0x00 && data[*pos + 1] != 0xFF {
                let m = u16::from_be_bytes([data[*pos], data[*pos + 1]]);
                *pos += 2;
                return Some(m);
            }
            *pos += 1;
        }
        None
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        // Locate SOS scan data; strip MXM COM segments by rebuilding a
        // plain JPEG stream (SOI..SOF..SOS..EOI) for the MJPEG decoder.
        let mut jpeg: Vec<u8> = Vec::new();
        let mut p = 0usize;
        let mut has_sof = false;
        while p < data.len() {
            let Some(marker) = Self::find_marker(data, &mut p) else {
                break;
            };
            match marker {
                0xFFD8 => {
                    jpeg.extend_from_slice(&[0xFF, 0xD8]);
                }
                0xFFDA => {
                    // SOS: copy header + scan until EOI, then stop.
                    // segment length (excluding marker) is BE16 at p.
                    if p + 2 > data.len() {
                        break;
                    }
                    let seglen = u16::from_be_bytes([data[p], data[p + 1]]) as usize;
                    jpeg.extend_from_slice(&[0xFF, 0xDA]);
                    jpeg.extend_from_slice(&data[p..p + seglen]);
                    p += seglen;
                    // scan data until FF D9 (EOI); copy entropy bytes verbatim
                    jpeg.extend_from_slice(&data[p..]);
                    break;
                }
                0xFFD9 => break,
                0xFFC0 | 0xFFC1 | 0xFFC2 => {
                    has_sof = true;
                    if p + 2 > data.len() {
                        break;
                    }
                    let seglen = u16::from_be_bytes([data[p], data[p + 1]]) as usize;
                    jpeg.extend_from_slice(&[0xFF, (marker & 0xFF) as u8]);
                    jpeg.extend_from_slice(&data[p..(p + seglen).min(data.len())]);
                    p += seglen;
                }
                0xFFFE => {
                    // COM: drop (MXM handled by MJPEG-incomplete fallback below)
                    if p + 2 <= data.len() {
                        let seglen = u16::from_be_bytes([data[p], data[p + 1]]) as usize;
                        p += seglen;
                    } else {
                        break;
                    }
                }
                _ => {
                    if p + 2 > data.len() {
                        break;
                    }
                    let seglen = u16::from_be_bytes([data[p], data[p + 1]]) as usize;
                    jpeg.extend_from_slice(&[0xFF, (marker & 0xFF) as u8]);
                    jpeg.extend_from_slice(&data[p..(p + seglen).min(data.len())]);
                    p += seglen;
                }
            }
        }
        if !has_sof {
            return Err(AVERROR_INVALIDDATA);
        }
        if !jpeg.ends_with(&[0xFF, 0xD9]) {
            jpeg.extend_from_slice(&[0xFF, 0xD9]);
        }
        let mut dec = MjpegDecoder::new();
        let par = AVCodecParameters::new(0, AV_CODEC_ID_MXPEG);
        // MjpegDecoder::open expects MJPEG params; use JPEG codec id for tables
        let mut jpar = AVCodecParameters::new(0, 7);
        jpar.codec_id = 7;
        let _ = par;
        dec.open(&jpar).map_err(|_| AVERROR_INVALIDDATA)?;
        dec.send_packet(Some(&AVPacket::new(&jpeg))).map_err(|_| AVERROR_INVALIDDATA)?;
        let frame = dec.receive_frame().map_err(|_| AVERROR_INVALIDDATA)?;
        self.prev_frame = Some(frame.clone_ref());
        Ok(frame)
    }
}

impl Decoder for MxpegDecoder {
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
        AV_CODEC_ID_MXPEG
    }
    fn name(&self) -> &'static str {
        "mxpeg"
    }
}
