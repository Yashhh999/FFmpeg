//! Creative YUV (CYUV) / Auravision AURA video decoder - port of `cyuv.c`.
//!
//! Literal port of `libavcodec/cyuv.c` (release/9.1). The packet starts with
//! three 16-byte signed prediction tables (Y, U, V); the payload after them is
//! either a packed 4:1:1 planar stream (`48 + height * width * 3 / 4` bytes)
//! or a raw UYVY422 bitmap (`height * FFALIGN(width, 2) * 2` bytes, stored
//! bottom-up in the file). AURA (`AV_CODEC_ID_AURA`) shares the same code but
//! shifts the table pointers by one (Y<-U, U<-V, V stays V).
//!
//! Decoded output is YUV411P for the packed stream and UYVY422 for the raw
//! stream, exactly like upstream (`avctx->pix_fmt` is chosen per packet).

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AURA, AV_CODEC_ID_CYUV};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_UYVY422, AV_PIX_FMT_YUV411P};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// Which of the two codecs registered by `cyuv.c` this instance decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CyuvKind {
    /// `AV_CODEC_ID_CYUV` (`ff_cyuv_decoder`).
    Cyuv,
    /// `AV_CODEC_ID_AURA` (`ff_aura_decoder`, same code with shifted tables).
    Aura,
}

/// Creative YUV / Auravision AURA decoder.
#[derive(Debug)]
pub struct CyuvDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    kind: CyuvKind,
}

impl Default for CyuvDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            kind: CyuvKind::Cyuv,
        }
    }
}

impl CyuvDecoder {
    /// `ff_cyuv_decoder`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `ff_aura_decoder` (same decode function, different table offsets).
    #[must_use]
    pub fn new_aura() -> Self {
        Self {
            kind: CyuvKind::Aura,
            ..Self::default()
        }
    }

    /// `unsigned char` addition in C: the signed table value is added to the
    /// predictor and the result is truncated back to 8 bits.
    #[inline]
    fn add_pred(pred: u8, delta: i8) -> u8 {
        pred.wrapping_add(delta as u8)
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let width = self.width;
        let height = self.height;
        // const signed char *y_table = buf + 0; u_table = buf + 16; v_table = buf + 32;
        let (y_off, u_off, v_off) = match self.kind {
            CyuvKind::Cyuv => (0usize, 16usize, 32usize),
            // y_table = u_table; u_table = v_table; (v_table unchanged)
            CyuvKind::Aura => (16usize, 32usize, 32usize),
        };
        if data.len() < 48 {
            return Err(AVERROR_INVALIDDATA);
        }
        let y_table = &data[y_off..y_off + 16];
        let u_table = &data[u_off..u_off + 16];
        let v_table = &data[v_off..v_off + 16];
        // Computed in i64: the C decoder uses int arithmetic, which would
        // overflow for absurd codec parameters; the cast back is only done
        // when the value equals the actual packet size.
        let aligned_w = ((width as i64) + 1) & !1;
        let rawsize64 = height as i64 * aligned_w * 2;
        let packed64 = 48i64 + height as i64 * (width as i64 * 3 / 4);

        let buf_size = data.len() as i64;
        let is_raw = if buf_size == packed64 {
            false
        } else if buf_size == rawsize64 {
            true
        } else {
            return Err(AVERROR_INVALIDDATA);
        };
        let rawsize = rawsize64 as usize;
        let linesize = (aligned_w * 2) as i32;

        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;

        if is_raw {
            frame.format = AV_PIX_FMT_UYVY422;
            let mut y_plane = vec![0u8; rawsize];
            // C walks the destination pointer backwards from the end of the
            // frame: the file's first row becomes the frame's last row. Note
            // that upstream resets stream_ptr to 0 here, i.e. the raw stream
            // is copied from the very start of the packet (the 48-byte table
            // area is part of the bitmap).
            let mut dst_row = height as usize;
            let mut sp = 0usize;
            while sp < rawsize {
                dst_row -= 1;
                let dst = dst_row * linesize as usize;
                let src = &data[sp..sp + linesize as usize];
                y_plane[dst..dst + linesize as usize].copy_from_slice(src);
                sp += linesize as usize;
            }
            frame.linesize[0] = linesize;
            frame.buf[0] = Some(AVBuffer::from_bytes(&y_plane));
        } else {
            frame.format = AV_PIX_FMT_YUV411P;
            let mut stream_ptr = 48usize;
            let cw = (width / 4) as usize;
            let (w, h) = (width as usize, height as usize);
            let mut y_plane = vec![0u8; w * h];
            let mut u_plane = vec![0u8; cw * h];
            let mut v_plane = vec![0u8; cw * h];
            let mut y_ptr = 0usize;
            let mut u_ptr = 0usize;
            let mut v_ptr = 0usize;
            for _row in 0..h {
                let mut cur = data[stream_ptr];
                stream_ptr += 1;
                let mut u_pred = cur & 0xF0;
                u_plane[u_ptr] = u_pred;
                u_ptr += 1;
                let mut y_pred = (cur & 0x0F) << 4;
                y_plane[y_ptr] = y_pred;
                y_ptr += 1;

                cur = data[stream_ptr];
                stream_ptr += 1;
                let mut v_pred = cur & 0xF0;
                v_plane[v_ptr] = v_pred;
                v_ptr += 1;
                y_pred = Self::add_pred(y_pred, y_table[(cur & 0x0F) as usize] as i8);
                y_plane[y_ptr] = y_pred;
                y_ptr += 1;

                cur = data[stream_ptr];
                stream_ptr += 1;
                y_pred = Self::add_pred(y_pred, y_table[(cur & 0x0F) as usize] as i8);
                y_plane[y_ptr] = y_pred;
                y_ptr += 1;
                y_pred = Self::add_pred(y_pred, y_table[((cur & 0xF0) >> 4) as usize] as i8);
                y_plane[y_ptr] = y_pred;
                y_ptr += 1;

                // remaining pixel groups (4 pixels each)
                let mut pixel_groups = width / 4 - 1;
                while pixel_groups > 0 {
                    pixel_groups -= 1;

                    cur = data[stream_ptr];
                    stream_ptr += 1;
                    u_pred = Self::add_pred(u_pred, u_table[((cur & 0xF0) >> 4) as usize] as i8);
                    u_plane[u_ptr] = u_pred;
                    u_ptr += 1;
                    y_pred = Self::add_pred(y_pred, y_table[(cur & 0x0F) as usize] as i8);
                    y_plane[y_ptr] = y_pred;
                    y_ptr += 1;

                    cur = data[stream_ptr];
                    stream_ptr += 1;
                    v_pred = Self::add_pred(v_pred, v_table[((cur & 0xF0) >> 4) as usize] as i8);
                    v_plane[v_ptr] = v_pred;
                    v_ptr += 1;
                    y_pred = Self::add_pred(y_pred, y_table[(cur & 0x0F) as usize] as i8);
                    y_plane[y_ptr] = y_pred;
                    y_ptr += 1;

                    cur = data[stream_ptr];
                    stream_ptr += 1;
                    y_pred = Self::add_pred(y_pred, y_table[(cur & 0x0F) as usize] as i8);
                    y_plane[y_ptr] = y_pred;
                    y_ptr += 1;
                    y_pred = Self::add_pred(y_pred, y_table[((cur & 0xF0) >> 4) as usize] as i8);
                    y_plane[y_ptr] = y_pred;
                    y_ptr += 1;
                }
            }
            frame.linesize[0] = width;
            frame.linesize[1] = width / 4;
            frame.linesize[2] = width / 4;
            frame.buf[0] = Some(AVBuffer::from_bytes(&y_plane));
            frame.buf[1] = Some(AVBuffer::from_bytes(&u_plane));
            frame.buf[2] = Some(AVBuffer::from_bytes(&v_plane));
        }
        Ok(frame)
    }
}

impl Decoder for CyuvDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // cyuv_decode_init: width needs to be divisible by 4.
        if par.width & 0x3 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // The raw branch stores a UYVY stride in AVFrame.linesize (i32).
        if par.width > i32::MAX / 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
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

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        match self.kind {
            CyuvKind::Cyuv => AV_CODEC_ID_CYUV,
            CyuvKind::Aura => AV_CODEC_ID_AURA,
        }
    }

    fn name(&self) -> &'static str {
        match self.kind {
            CyuvKind::Cyuv => "cyuv",
            CyuvKind::Aura => "aura",
        }
    }
}
