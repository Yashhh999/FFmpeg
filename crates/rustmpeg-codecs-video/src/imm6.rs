//! Infinity IMM6 decoder - literal port of `libavcodec/imm6.c` (release/9.1).
//!
//! IMM6 is a 24-byte container header wrapped around a raw H.264 payload:
//!
//! ```text
//! offset  size  meaning
//!   0      4     unknown (ignored)
//!   4      4     payload size (LE32) - bytes following the header
//!   8      1     mode (0/1 accepted, anything else is invalid)
//!   9     15     unknown (ignored)
//!  24      n     H.264 Annex B payload
//! ```
//!
//! The upstream decoder owns a nested H.264 decoder context and forwards
//! each payload to it (the wrapper has no pixel work of its own). This port
//! delegates to the crate's [`H264Decoder`] with the same framing rules and
//! error codes.

use crate::h264::H264Decoder;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_IMM6;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};

/// Size of the IMM6 packet header (`imm6.c` has no symbol for it; the
/// checks use the literal 24).
const IMM6_HEADER_SIZE: usize = 24;

/// Infinity IMM6 decoder (`ff_imm6_decoder`).
pub struct Imm6Decoder {
    h264: H264Decoder,
    opened: bool,
}

impl Default for Imm6Decoder {
    fn default() -> Self {
        Self {
            h264: H264Decoder::new(),
            opened: false,
        }
    }
}

impl Imm6Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `imm6_send_packet`: validate the wrapper header and hand the H.264
    /// payload to the nested decoder.
    fn send_payload(&mut self, pkt: &AVPacket) -> Result<(), i32> {
        let data = pkt.data();
        if data.len() < IMM6_HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        if data[8] > 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let payload_size =
            u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        if payload_size > data.len() - IMM6_HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let payload = AVPacket::new(&data[IMM6_HEADER_SIZE..IMM6_HEADER_SIZE + payload_size]);
        match self.h264.send_packet(Some(&payload)) {
            Ok(()) | Err(AVERROR_EAGAIN) => Ok(()),
            Err(e) => Err(e),
        }
    }
}

impl Decoder for Imm6Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // imm6_init() allocates a fresh H.264 context and only copies
        // flags/threading/timebase fields - no dimensions, extradata or
        // pixel format come from the wrapper.
        let _ = par;
        let hp = AVCodecParameters::new(
            0,
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264,
        );
        self.h264.open(&hp)?;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                // Propagate the flush to the nested H.264 decoder. A
                // missing/invalid pending frame is not an error here, the
                // upstream wrapper ignores everything but EAGAIN.
                match self.h264.send_packet(None) {
                    Ok(()) | Err(AVERROR_EAGAIN) => Ok(()),
                    Err(_) => Ok(()),
                }
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.send_payload(pkt)
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.h264.receive_frame() {
            Ok(f) => Ok(f),
            Err(e) if e == AVERROR_EOF => Err(AVERROR_EOF),
            // `imm6_receive_frame` returns EAGAIN while not draining and
            // EAGAIN again once draining without a decoded frame; the
            // send/receive trait collapses both to "need more input".
            Err(_) => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.h264.flush();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_IMM6
    }

    fn name(&self) -> &'static str {
        "imm6"
    }
}
