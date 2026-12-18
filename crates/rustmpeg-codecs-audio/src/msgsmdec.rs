//! Microsoft GSM (GSM 06.10 MS variant) decoder - literal port of
//! `libavcodec/msgsmdec.c` on top of the shared GSM block decoder in
//! [`crate::gsm`].
//!
//! Upstream compiles `gsmdec_template.c` twice: once big-endian for plain GSM
//! and once with `BITSTREAM_READER_LE` for the Microsoft variant. A 65-byte
//! MS block carries two 260-bit GSM frames back to back and is read LSB-first;
//! shorter blocks (`block_align` 41..65, step 3) select a different APCM bit
//! allocation table through `mode = (65 - block_align) / 3` (`MSN_12400` ..
//! `MSN_8200`). The last 65 - block_align bytes are simply zero padding in C
//! (`AV_INPUT_BUFFER_PADDING_SIZE`), which our checked bit reader reproduces by
//! zero-filling reads past the end of the slice.

use crate::gsm::GsmDecoder;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_GSM_MS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `GSM_MS_BLOCK_SIZE`: bytes per full Microsoft GSM block.
pub const GSM_MS_BLOCK_SIZE: usize = 65;
/// `MSN_MIN_BLOCK_SIZE`: smallest accepted `block_align`.
pub const MSN_MIN_BLOCK_SIZE: usize = 41;
/// `GSM_FRAME_SIZE`: samples per GSM frame.
pub const GSM_FRAME_SIZE: usize = 160;

/// Microsoft GSM decoder: one packet decodes two GSM frames (320 samples).
#[derive(Debug)]
pub struct MsGsmDecoder {
    gsm: GsmDecoder,
    block_align: usize,
    sample_rate: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for MsGsmDecoder {
    fn default() -> Self {
        Self {
            gsm: GsmDecoder::new(),
            block_align: GSM_MS_BLOCK_SIZE,
            sample_rate: 8000,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl MsGsmDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// APCM mode selected by the block alignment (`gsmdec.c`:
    /// `(GSM_MS_BLOCK_SIZE - avctx->block_align) / 3`).
    #[must_use]
    pub fn mode(&self) -> usize {
        (GSM_MS_BLOCK_SIZE - self.block_align) / 3
    }

    /// `ff_msgsm_decode_block()`: two GSM frames out of one MS block.
    fn decode_block(&mut self, buf: &[u8], mode: usize) -> [i16; 2 * GSM_FRAME_SIZE] {
        // C always initializes the reader with GSM_MS_BLOCK_SIZE * 8 bits; the
        // packet buffer is padded with zeros past block_align.
        let len = buf.len().min(GSM_MS_BLOCK_SIZE);
        let mut gb = GetBitContext::init_get_bits(&buf[..len]);
        let first = self.gsm.decode_block_le(&mut gb, mode);
        let second = self.gsm.decode_block_le(&mut gb, mode);

        let mut out = [0i16; 2 * GSM_FRAME_SIZE];
        out[..GSM_FRAME_SIZE].copy_from_slice(&first);
        out[GSM_FRAME_SIZE..].copy_from_slice(&second);
        out
    }
}

impl Decoder for MsGsmDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let block_align = if par.block_align != 0 {
            par.block_align
        } else {
            GSM_MS_BLOCK_SIZE as i32
        };
        if !(MSN_MIN_BLOCK_SIZE as i32..=GSM_MS_BLOCK_SIZE as i32).contains(&block_align)
            || (block_align - MSN_MIN_BLOCK_SIZE as i32) % 3 != 0
        {
            return Err(AVERROR_INVALIDDATA);
        }
        self.block_align = block_align as usize;
        self.sample_rate = if par.sample_rate != 0 {
            par.sample_rate
        } else {
            8000
        };
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                // gsm_flush(): memset the whole GSM context.
                self.gsm = GsmDecoder::new();
                self.queue.clear();
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = pkt.data();
                if data.len() < self.block_align {
                    return Err(AVERROR_INVALIDDATA);
                }
                let samples = self.decode_block(data, self.mode());
                let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
                let mut frame = AVFrame::new();
                frame.format = 1; // AV_SAMPLE_FMT_S16
                frame.nb_samples = samples.len() as i32;
                frame.sample_rate = self.sample_rate;
                frame.channels = 1;
                frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
                frame.linesize[0] = bytes.len() as i32;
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

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_GSM_MS
    }

    fn name(&self) -> &'static str {
        "gsm_ms"
    }
}
