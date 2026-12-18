//! Simbiosis Interactive IMX video decoder - literal port of
//! `libavcodec/imx.c`.
//!
//! The codec is a fixed 320x160 paletted stream: a byte-oriented RLE over a
//! persistent frame, a 32 KiB history ring consumed by back-references, and a
//! palette carried in packet side data (`AV_PKT_DATA_PALETTE`).
//!
//! # Documented limits
//! * Like upstream, a palette side-data entry whose size is not 1024 is
//!   ignored (the decoder keeps its previous palette).
//! * No palette or history reset happens between packets (only `flush()`
//!   resets them, exactly as upstream `imx_decode_flush`).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SIMBIOSIS_IMX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::frame_flag;
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `AVPALETTE_SIZE`.
const AVPALETTE_SIZE: usize = 1024;
/// `AV_PKT_DATA_PALETTE` (first entry of `enum AVPacketSideDataType`).
const AV_PKT_DATA_PALETTE: i32 = 0;
const WIDTH: usize = 320;
const HEIGHT: usize = 160;
const HISTORY_SIZE: usize = 32768;

/// `GetByteContext` over a byte slice with checked `bytestream2_*` semantics:
/// reads with too few bytes left return 0 and clamp the position to the end.
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// `bytestream2_get_bytes_left`.
    fn bytes_left(&self) -> i64 {
        self.data.len() as i64 - self.pos as i64
    }

    /// `bytestream2_get_byte`.
    fn get_byte(&mut self) -> u8 {
        if self.data.len().saturating_sub(self.pos) < 1 {
            self.pos = self.data.len();
            return 0;
        }
        let v = self.data[self.pos];
        self.pos += 1;
        v
    }

    /// `bytestream2_get_le16`.
    fn get_le16(&mut self) -> u16 {
        if self.data.len().saturating_sub(self.pos) < 2 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u16::from_le_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        v
    }
}

/// Advance `(x, y)` by `len` pixels in the fixed 320x160 raster.
fn skip_pixels(x: &mut i32, y: &mut i32, mut len: i32) {
    while len > 0 {
        *x += 1;
        len -= 1;
        if *x >= WIDTH as i32 {
            *x = 0;
            *y += 1;
        }
        if *y >= HEIGHT as i32 {
            break;
        }
    }
}

/// IMX decoder (`ff_simbiosis_imx_decoder`).
#[derive(Debug)]
pub struct ImxDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    frame: AVFrame,
    pal: [u8; AVPALETTE_SIZE],
    history: [u8; HISTORY_SIZE],
    pos: usize,
}

impl Default for ImxDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            frame: AVFrame::new(),
            pal: [0; AVPALETTE_SIZE],
            history: [0; HISTORY_SIZE],
            pos: 0,
        }
    }
}

impl ImxDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `ff_reget_buffer`: reuse the persistent frame, copying on write when a
    /// queued output still references the same buffer (modeled by
    /// `AVBuffer`'s copy-on-write).
    fn reget_frame(&mut self) -> AVFrame {
        let mut frame = self.frame.clone();
        if frame.buf[0].is_none() {
            frame.format = AV_PIX_FMT_PAL8;
            frame.width = WIDTH as i32;
            frame.height = HEIGHT as i32;
            frame.linesize[0] = WIDTH as i32;
            frame.buf[0] = Some(AVBuffer::from_bytes(&vec![0u8; WIDTH * HEIGHT]));
        }
        if frame.buf[1].is_none() {
            frame.buf[1] = Some(AVBuffer::from_bytes(&[0u8; AVPALETTE_SIZE]));
        }
        frame
    }

    fn decode_frame(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let mut frame = self.reget_frame();
        let mut key = false;

        // ff_copy_palette(): only exact-size packet side data is honored.
        if let Some((_, pal)) = pkt
            .side_data
            .iter()
            .find(|(t, _)| *t == AV_PKT_DATA_PALETTE)
        {
            if pal.len() == AVPALETTE_SIZE {
                self.pal.copy_from_slice(pal);
                key = true;
            }
        }

        frame.plane_mut(1)[..AVPALETTE_SIZE].copy_from_slice(&self.pal);

        let mut gb = ByteReader::new(pkt.data());
        let mut x = 0i32;
        let mut y = 0i32;

        {
            let plane = frame.plane_mut(0);
            while gb.bytes_left() > 0 && x < WIDTH as i32 && y < HEIGHT as i32 {
                let b = gb.get_byte() as i32;
                let mut len = b & 0x3f;
                let op = b >> 6;

                match op {
                    3 => {
                        len = len * 64 + gb.get_byte() as i32;
                        skip_pixels(&mut x, &mut y, len);
                        key = false;
                    }
                    0 => {
                        skip_pixels(&mut x, &mut y, len);
                        key = false;
                    }
                    1 => {
                        if len == 0 {
                            let offset = gb.get_le16() as i32;
                            if !(0..HISTORY_SIZE as i32).contains(&offset) {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            let mut offset = offset as usize;
                            len = gb.get_byte() as i32;
                            while len > 0 && offset < HISTORY_SIZE {
                                plane[(x + y * WIDTH as i32) as usize] = self.history[offset];
                                offset += 1;
                                x += 1;
                                len -= 1;
                                if x >= WIDTH as i32 {
                                    x = 0;
                                    y += 1;
                                }
                                if y >= HEIGHT as i32 {
                                    break;
                                }
                            }
                            key = false;
                        } else {
                            while len > 0 {
                                let fill = gb.get_byte();
                                plane[(x + y * WIDTH as i32) as usize] = fill;
                                if self.pos < HISTORY_SIZE {
                                    self.history[self.pos] = fill;
                                    self.pos += 1;
                                }
                                x += 1;
                                len -= 1;
                                if x >= WIDTH as i32 {
                                    x = 0;
                                    y += 1;
                                }
                                if y >= HEIGHT as i32 {
                                    break;
                                }
                            }
                        }
                    }
                    _ => {
                        // op == 2: one fill byte painted `len` times.
                        let fill = gb.get_byte();
                        while len > 0 {
                            plane[(x + y * WIDTH as i32) as usize] = fill;
                            x += 1;
                            len -= 1;
                            if x >= WIDTH as i32 {
                                x = 0;
                                y += 1;
                            }
                            if y >= HEIGHT as i32 {
                                break;
                            }
                        }
                    }
                }
            }
        }

        if key {
            frame.flags |= frame_flag::KEY;
        } else {
            frame.flags &= !frame_flag::KEY;
        }
        frame.pict_type = if frame.flags & frame_flag::KEY != 0 {
            rustmpeg_util::frame::picture_type::I
        } else {
            rustmpeg_util::frame::picture_type::P
        };

        self.frame = frame.clone_ref();
        Ok(frame)
    }
}

impl Decoder for ImxDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        // imx_decode_init: fixed geometry, PAL8.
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
                let frame = self.decode_frame(pkt)?;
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
        // imx_decode_flush: unref the frame and reset palette/history.
        self.queue.clear();
        self.flushed = false;
        self.frame = AVFrame::new();
        self.pal = [0; AVPALETTE_SIZE];
        self.history = [0; HISTORY_SIZE];
        self.pos = 0;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SIMBIOSIS_IMX
    }

    fn name(&self) -> &'static str {
        "simbiosis_imx"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_reader_clamps_at_end() {
        let mut r = ByteReader::new(&[1, 2]);
        assert_eq!(r.get_le16(), 0x0201);
        assert_eq!(r.get_byte(), 0);
        assert_eq!(r.get_le16(), 0);
        assert_eq!(r.bytes_left(), 0);
    }

    #[test]
    fn imx_rle_and_history() {
        let mut dec = ImxDecoder::new();
        dec.open(&AVCodecParameters::new(0, AV_CODEC_ID_SIMBIOSIS_IMX))
            .unwrap();
        // op1 fill 3x 0x22 (recorded in history), op1 back-ref offset 0 len 3,
        // op0 skip 4.
        let pkt = AVPacket::new(&[0x43, 0x22, 0x22, 0x22, 0x40, 0x00, 0x00, 0x03, 0x04]);
        let f = dec.decode_frame(&pkt).unwrap();
        let plane = f.plane(0);
        assert_eq!(&plane[..7], &[0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0]);
    }

    #[test]
    fn imx_palette_side_data_and_frame_persistence() {
        let mut dec = ImxDecoder::new();
        dec.open(&AVCodecParameters::new(0, AV_CODEC_ID_SIMBIOSIS_IMX))
            .unwrap();

        let mut pkt = AVPacket::new(&[0x82, 0x7A]); // op2 fill 2 with 0x7A
        let mut pal = [0u8; AVPALETTE_SIZE];
        pal[..4].copy_from_slice(&[1, 2, 3, 4]);
        pkt.side_data.push((AV_PKT_DATA_PALETTE, pal.to_vec()));
        let f = dec.decode_frame(&pkt).unwrap();
        assert_eq!(f.flags & frame_flag::KEY, frame_flag::KEY);
        assert_eq!(&f.plane(1)[..4], &[1, 2, 3, 4]);

        // No side data: palette persists, KEY is cleared, and the canvas is
        // kept across packets (x/y restart at 0, so pixel 0 is repainted and
        // pixel 1 keeps the previous frame's value).
        let pkt2 = AVPacket::new(&[0x81, 0x7B]);
        let f2 = dec.decode_frame(&pkt2).unwrap();
        assert_eq!(f2.flags & frame_flag::KEY, 0);
        assert_eq!(&f2.plane(1)[..4], &[1, 2, 3, 4]);
        assert_eq!(f2.plane(0)[0], 0x7B);
        assert_eq!(f2.plane(0)[1], 0x7A);

        // Wrong-size palette side data is ignored (upstream logs an error).
        let mut pkt3 = AVPacket::new(&[0x81, 0x7C]);
        pkt3.side_data.push((AV_PKT_DATA_PALETTE, vec![9; 10]));
        let f3 = dec.decode_frame(&pkt3).unwrap();
        assert_eq!(f3.flags & frame_flag::KEY, 0);
        assert_eq!(&f3.plane(1)[..4], &[1, 2, 3, 4]);
    }
}
