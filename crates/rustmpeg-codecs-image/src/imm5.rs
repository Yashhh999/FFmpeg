//! Infinity IMM5 decoder - literal port of `libavcodec/imm5.c` (release/9.1).
//!
//! IMM5 wraps H.264/HEVC payloads in a 24-byte header. Each packet may
//! carry an SPS/PPS selector (byte 10 in 1..=12, or 17/18 remapped to 4/5)
//! that is prepended in front of the payload; `codec_type` byte 1 selects
//! HEVC (0x0A) or H.264, and byte 8 must be <= 1. The nested decoders are
//! the crate H.264 and HEVC decoders, exactly like upstream allocates
//! `ff_h264_decoder` / `ff_hevc_decoder` contexts and forwards packets.
//!
//! The upstream table of parameter-set units is H.264-specific and is
//! used even when the payload is HEVC (literal port, see [`IMM5_UNITS`]).

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_HEVC, AV_CODEC_ID_H264, AV_CODEC_ID_IMM5};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::h264::H264Decoder;
use rustmpeg_codecs_video::hevc::HevcDecoder;
use rustmpeg_util::{AVERROR_INVALIDDATA, AVFrame, AVPacket};

/// `IMM5_units[14]`: 12 H.264 SPS variants, then one PPS for
/// `codec_type == 2` and one for the other codec types.
pub struct Imm5Unit {
    pub bits: &'static [u8],
}

const fn unit(bits: &'static [u8]) -> Imm5Unit {
    Imm5Unit { bits }
}

pub const IMM5_UNITS: [Imm5Unit; 14] = [
    unit(&[0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x80, 0x1E, 0xF4, 0x0B, 0x0F, 0x88]),
    unit(&[0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x80, 0x1E, 0xF4, 0x05, 0x83, 0xE2]),
    unit(&[0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x80, 0x1E, 0xF4, 0x05, 0x81, 0xE8, 0x80]),
    unit(&[0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x80, 0x1E, 0xF4, 0x0B, 0x04, 0xA2]),
    unit(&[0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x80, 0x1E, 0xF4, 0x05, 0x81, 0x28, 0x80]),
    unit(&[0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x80, 0x1E, 0xF4, 0x05, 0x80, 0x92, 0x20]),
    unit(&[0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1E, 0x9A, 0x74, 0x0B, 0x0F, 0xC8]),
    unit(&[0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1E, 0x9A, 0x74, 0x05, 0x83, 0xF2]),
    unit(&[0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1E, 0x9A, 0x74, 0x05, 0x81, 0xEC, 0x80]),
    unit(&[0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1E, 0x9A, 0x74, 0x0B, 0x04, 0xB2]),
    unit(&[0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1E, 0x9A, 0x74, 0x05, 0x81, 0x2C, 0x80]),
    unit(&[0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1E, 0x9A, 0x74, 0x05, 0x80, 0x93, 0x20]),
    unit(&[0x00, 0x00, 0x00, 0x01, 0x68, 0xDE, 0x3C, 0x80]),
    unit(&[0x00, 0x00, 0x00, 0x01, 0x68, 0xCE, 0x32, 0x28]),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Which {
    H264,
    Hevc,
}

/// IMM5 decoder (`ff_imm5_decoder`).
pub struct Imm5Decoder {
    h264: H264Decoder,
    hevc: HevcDecoder,
    current: Which,
    opened: bool,
}

impl Default for Imm5Decoder {
    fn default() -> Self {
        Self {
            h264: H264Decoder::new(),
            hevc: HevcDecoder::new(),
            current: Which::H264,
            opened: false,
        }
    }
}

impl Imm5Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn send_to(&mut self, which: Which, pkt: &AVPacket) -> Result<(), i32> {
        self.current = which;
        match which {
            Which::H264 => self.h264.send_packet(Some(pkt)),
            Which::Hevc => self.hevc.send_packet(Some(pkt)),
        }
    }

    /// `imm5_send_packet`: rebuild the parameter-set prefix and forward.
    fn send_payload(&mut self, pkt: &AVPacket) -> Result<(), i32> {
        let data = pkt.data();
        let mut which = Which::H264;
        let mut payload: Vec<u8>;

        if data.len() > 24
            && data[8] <= 1
            && (u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as u64 + 24)
                <= data.len() as u64
        {
            let codec_type = data[1];
            let mut index = usize::from(data[10]);
            let new_size =
                u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;

            if codec_type == 0xA {
                which = Which::Hevc;
            } else if index == 17 {
                index = 4;
            } else if index == 18 {
                index = 5;
            }

            if (1..=12).contains(&index) {
                let idx = index - 1;
                let off = IMM5_UNITS[idx].bits.len();
                let offset = off
                    + if codec_type == 2 {
                        IMM5_UNITS[12].bits.len()
                    } else {
                        IMM5_UNITS[13].bits.len()
                    };
                payload = Vec::with_capacity(offset + new_size);
                payload.extend_from_slice(IMM5_UNITS[idx].bits);
                if codec_type == 2 {
                    payload.extend_from_slice(IMM5_UNITS[12].bits);
                } else {
                    payload.extend_from_slice(IMM5_UNITS[13].bits);
                }
                let end = (24 + new_size).min(data.len());
                payload.extend_from_slice(&data[24..end]);
            } else {
                payload = data[24..].to_vec();
            }
        } else {
            payload = data.to_vec();
        }

        let p = AVPacket::new(&payload);
        self.send_to(which, &p)
    }
}

impl Decoder for Imm5Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let _ = par;
        // imm5_init() allocates fresh nested contexts and copies only
        // flags/threading/max_pixels - no dimensions or extradata.
        self.h264
            .open(&AVCodecParameters::new(0, AV_CODEC_ID_H264))?;
        self.hevc
            .open(&AVCodecParameters::new(0, AV_CODEC_ID_HEVC))?;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                // imm5_receive_frame sends NULL to the current codec when
                // ff_decode_get_packet reports EOF.
                match self.current {
                    Which::H264 => self.h264.send_packet(None),
                    Which::Hevc => self.hevc.send_packet(None),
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
        match self.current {
            Which::H264 => self.h264.receive_frame(),
            Which::Hevc => self.hevc.receive_frame(),
        }
    }

    fn flush(&mut self) {
        self.h264.flush();
        self.hevc.flush();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_IMM5
    }

    fn name(&self) -> &'static str {
        "imm5"
    }
}
