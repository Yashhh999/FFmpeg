//! Flash Screen Video encoder — port of `libavcodec/flashsvenc.c`.
//!
//! Frame layout: 4-byte bit-packed header (block width/16-1, image width,
//! block height/16-1, image height) followed by one entry per 64x64 block:
//! a big-endian compressed size (0 = predicted from the previous frame)
//! plus a zlib stream of the block's BGR24 bytes. Blocks are stored bottom-up
//! (`image_height - y_pos - k`), matching the decoder.
//!
//! Deviations (documented, safety/ownership only):
//! * Out-of-range plane reads are zero-filled instead of reading out of
//!   bounds.
//! * The previous frame is retained as an owned copy of the plane (the C
//!   encoder keeps an `AVBufferRef`); Rust's copy-on-write buffers make the
//!   observable result identical for well-behaved callers.
//! * `compress2()` is emulated with the workspace deflate: level 0 uses
//!   stored blocks (byte-identical to zlib's level 0), other levels use
//!   fixed-Huffman literals (a valid zlib stream, not zlib's byte stream).
//! * The packet is a growable `Vec` instead of the fixed `packet_size`
//!   buffer (upstream can overrun its own estimate when zlib output is
//!   larger than the input block).

// Dimensions and block coordinates are bounded by open() (<= 4095) and the
// 64x64 block constants, so the C-style i32/usize casts cannot truncate.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use rustmpeg_bitstream::{PutBitContext, deflate_zlib_fixed, deflate_zlib_stored};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FLASHSV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `BLOCK_WIDTH` / `BLOCK_HEIGHT` (hardcoded in upstream).
pub const BLOCK_WIDTH: usize = 4 * 16;
pub const BLOCK_HEIGHT: usize = 4 * 16;

/// `FF_COMPRESSION_DEFAULT`.
pub const FF_COMPRESSION_DEFAULT: i32 = -1;

/// Flash Screen Video encoder (`flashsvenc.c`).
#[derive(Debug)]
pub struct FlashSvEncoder {
    width: i32,
    height: i32,
    packet_size: usize,
    compression_level: i32,
    gop_size: i32,
    frame_num: i64,
    last_key_frame: i64,
    previous_frame: Option<Vec<u8>>,
    previous_linesize: i32,
    tmpblock: Vec<u8>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for FlashSvEncoder {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            packet_size: 0,
            compression_level: FF_COMPRESSION_DEFAULT,
            // AVCodecContext default (`options_table.h`: gop_size = 12).
            gop_size: 12,
            frame_num: 0,
            last_key_frame: 0,
            previous_frame: None,
            previous_linesize: 0,
            tmpblock: vec![0; 3 * 256 * 256],
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl FlashSvEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `avctx->compression_level` (clamped like `flashsv_encode_init`).
    pub fn set_compression_level(&mut self, level: i32) {
        self.compression_level = if level == FF_COMPRESSION_DEFAULT {
            -1 // Z_DEFAULT_COMPRESSION
        } else {
            level.clamp(0, 9)
        };
    }

    /// `avctx->gop_size` (<= 0 disables periodic keyframes).
    pub fn set_gop_size(&mut self, gop: i32) {
        self.gop_size = gop;
    }

    /// `compress2()` emulation: valid zlib stream, byte-identical to zlib
    /// at level 0.
    fn compress2(data: &[u8], level: i32) -> Vec<u8> {
        if level == 0 {
            deflate_zlib_stored(data)
        } else {
            deflate_zlib_fixed(data)
        }
    }

    /// `copy_region_enc()`: copies one block bottom-up into `dptr` and
    /// returns whether any byte differs from the previous frame.
    #[allow(clippy::too_many_arguments)]
    fn copy_region_enc(
        sptr: &[u8],
        dptr: &mut [u8],
        dx: i32,
        dy: i32,
        h: i32,
        w: i32,
        stride: i32,
        pfptr: &[u8],
        pstride: i32,
    ) -> bool {
        let mut diff: u8 = 0;
        let mut d = 0usize;
        let row_bytes = (w * 3) as usize;
        // for (i = dx + h; i > dx; i--)
        let mut i = dx + h;
        while i > dx {
            let col = dy as isize * 3;
            let sbase = i as isize * stride as isize + col;
            let pbase = i as isize * pstride as isize + col;
            for j in 0..row_bytes {
                let j = j as isize;
                let ns = usize::try_from(sbase + j)
                    .ok()
                    .and_then(|k| sptr.get(k))
                    .copied()
                    .unwrap_or(0);
                let np = usize::try_from(pbase + j)
                    .ok()
                    .and_then(|k| pfptr.get(k))
                    .copied()
                    .unwrap_or(0);
                diff |= np ^ ns;
                if d < dptr.len() {
                    dptr[d] = ns;
                }
                d += 1;
            }
            i -= 1;
        }
        diff != 0
    }

    /// `encode_bitstream()`: returns the packet bytes. `i_frame` is updated
    /// exactly like the C pointer argument.
    fn encode_bitstream(&mut self, frame: &AVFrame, i_frame: &mut i32) -> Result<Vec<u8>, i32> {
        let plane = frame.plane(0);
        let stride = frame.linesize[0];
        if stride < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let (prev, prev_stride) = match &self.previous_frame {
            Some(p) => (p.as_slice(), self.previous_linesize),
            None => (plane, stride),
        };

        let mut pb = PutBitContext::with_capacity(self.packet_size);
        pb.put_bits(4, (BLOCK_WIDTH / 16 - 1) as u64);
        pb.put_bits(12, self.width as u64);
        pb.put_bits(4, (BLOCK_HEIGHT / 16 - 1) as u64);
        pb.put_bits(12, self.height as u64);
        pb.flush_put_bits();
        let mut out = pb.output().to_vec();

        let h_blocks = self.width / BLOCK_WIDTH as i32;
        let h_part = self.width % BLOCK_WIDTH as i32;
        let v_blocks = self.height / BLOCK_HEIGHT as i32;
        let v_part = self.height % BLOCK_HEIGHT as i32;
        let mut pred_blocks = 0i32;

        // loop over all block columns
        for j in 0..v_blocks + i32::from(v_part != 0) {
            let y_pos = j * BLOCK_HEIGHT as i32;
            let cur_blk_height = if j < v_blocks {
                BLOCK_HEIGHT as i32
            } else {
                v_part
            };

            // loop over all block rows
            for i in 0..h_blocks + i32::from(h_part != 0) {
                let x_pos = i * BLOCK_WIDTH as i32;
                let cur_blk_width = if i < h_blocks {
                    BLOCK_WIDTH as i32
                } else {
                    h_part
                };

                let res = Self::copy_region_enc(
                    plane,
                    &mut self.tmpblock,
                    self.height - (y_pos + cur_blk_height + 1),
                    x_pos,
                    cur_blk_height,
                    cur_blk_width,
                    stride,
                    prev,
                    prev_stride,
                );

                if res || *i_frame != 0 {
                    let n = 3 * cur_blk_width as usize * cur_blk_height as usize;
                    let zsize = Self::compress2(&self.tmpblock[..n], self.compression_level);
                    out.extend_from_slice(&(zsize.len() as u16).to_be_bytes());
                    out.extend_from_slice(&zsize);
                } else {
                    pred_blocks += 1;
                    out.extend_from_slice(&0u16.to_be_bytes());
                }
            }
        }

        *i_frame = i32::from(pred_blocks == 0);
        Ok(out)
    }

    /// `flashsv_encode_frame()`.
    fn encode_frame(&mut self, pict: &AVFrame) -> Result<AVPacket, i32> {
        let mut i_frame = 0i32;
        if self.previous_frame.is_none() {
            i_frame = 1;
        }
        if self.gop_size > 0 && self.frame_num >= self.last_key_frame + i64::from(self.gop_size) {
            i_frame = 1;
        }

        let pkt_data = self.encode_bitstream(pict, &mut i_frame)?;

        if i_frame != 0 {
            self.last_key_frame = self.frame_num;
        }

        let mut pkt = AVPacket::new(&pkt_data);
        if i_frame != 0 {
            pkt.flags |= rustmpeg_util::pkt_flag::KEY;
        }
        pkt.pts = pict.pts;
        pkt.dts = pict.pts;
        pkt.duration = pict.pkt_duration;
        pkt.time_base = pict.time_base;

        // save the current frame
        self.previous_frame = Some(pict.plane(0).to_vec());
        self.previous_linesize = pict.linesize[0];
        self.frame_num += 1;
        Ok(pkt)
    }
}

impl Encoder for FlashSvEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width > 4095 || par.height > 4095 || par.width < 0 || par.height < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        let h_blocks = (self.width + BLOCK_WIDTH as i32 - 1) / BLOCK_WIDTH as i32;
        let v_blocks = (self.height + BLOCK_HEIGHT as i32 - 1) / BLOCK_HEIGHT as i32;
        let nb_blocks = h_blocks * v_blocks;
        self.packet_size = 4 + nb_blocks as usize * (2 + 3 * BLOCK_WIDTH * BLOCK_HEIGHT);
        self.frame_num = 0;
        self.last_key_frame = 0;
        self.previous_frame = None;
        self.previous_linesize = 0;
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(p) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if p.format != AV_PIX_FMT_BGR24 && p.format != -1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let pkt = self.encode_frame(p)?;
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
        AV_CODEC_ID_FLASHSV
    }

    fn name(&self) -> &'static str {
        "flashsv"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::AVBuffer;

    fn frame(w: i32, h: i32, seed: u8) -> AVFrame {
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_BGR24;
        f.width = w;
        f.height = h;
        f.linesize[0] = w * 3;
        let data: Vec<u8> = (0..w as usize * h as usize * 3)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
            .collect();
        f.buf[0] = Some(AVBuffer::from_bytes(&data));
        f
    }

    #[test]
    fn header_and_blocks_level0() {
        let mut enc = FlashSvEncoder::new();
        enc.set_compression_level(0);
        let mut par = AVCodecParameters::new(0, AV_CODEC_ID_FLASHSV);
        par.width = 64;
        par.height = 64;
        enc.open(&par).unwrap();
        let f = frame(64, 64, 0);
        enc.send_frame(Some(&f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        // Header: 0x3, width, 0x3, height packed big-endian.
        assert_eq!(&pkt.data()[..4], &[0x30, 0x40, 0x30, 0x40]);
        // One block: be16 size + zlib stream, no prediction on the first frame.
        let zsize = u16::from_be_bytes([pkt.data()[4], pkt.data()[5]]) as usize;
        assert_eq!(zsize, 3 * 64 * 64 + 11);
        assert_eq!(pkt.data().len(), 4 + 2 + zsize);
        assert!(pkt.is_key());
    }

    #[test]
    fn partial_blocks_and_prediction() {
        let mut enc = FlashSvEncoder::new();
        enc.set_compression_level(0);
        let mut par = AVCodecParameters::new(0, AV_CODEC_ID_FLASHSV);
        par.width = 70;
        par.height = 40;
        enc.open(&par).unwrap();
        let f = frame(70, 40, 1);
        enc.send_frame(Some(&f)).unwrap();
        let p1 = enc.receive_packet().unwrap();
        enc.send_frame(Some(&f)).unwrap();
        let p2 = enc.receive_packet().unwrap();
        // 2x1 blocks; second frame predicts both blocks.
        assert_eq!(&p2.data()[4..8], &[0, 0, 0, 0]);
        assert!(!p2.is_key());
        assert!(p1.is_key());
    }

    #[test]
    fn oversized_dimensions_rejected() {
        let mut enc = FlashSvEncoder::new();
        let mut par = AVCodecParameters::new(0, AV_CODEC_ID_FLASHSV);
        par.width = 4096;
        par.height = 16;
        assert_eq!(enc.open(&par).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn never_panics_on_short_frame() {
        let mut enc = FlashSvEncoder::new();
        let mut par = AVCodecParameters::new(0, AV_CODEC_ID_FLASHSV);
        par.width = 128;
        par.height = 128;
        enc.open(&par).unwrap();
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_BGR24;
        f.width = 128;
        f.height = 128;
        f.linesize[0] = 128 * 3;
        f.buf[0] = Some(AVBuffer::from_bytes(&[7u8; 5]));
        enc.send_frame(Some(&f)).unwrap();
        assert!(enc.receive_packet().is_ok());
        // Truncated bitstreams are irrelevant here; the encoder output is
        // always a complete stream. Flush behaviour:
        enc.send_frame(None).unwrap();
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
    }
}
