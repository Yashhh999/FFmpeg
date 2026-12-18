//! SMPTE 302M decoder - literal port of `libavcodec/s302m.c`.
//!
//! The AES3 payload is a 4-byte header (frame size, channel count, sample
//! bit depth) followed by byte-interleaved samples stored bit-reversed.
//! Output is `s16` for 16-bit frames and `s32` (left-justified) for 20/24-bit
//! frames. Non-PCM payloads are detected and handled per `non_pcm_mode`
//! (default 3 = reject with `AVERROR_PATCHWELCOME`).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_S302M;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, AVBuffer, AVChannelLayout, AVERROR_EOF,
    AVERROR_INVALIDDATA, AVFrame, AVPacket,
};
use std::collections::VecDeque;

/// `AES3_HEADER_LEN`.
const AES3_HEADER_LEN: usize = 4;

/// `ff_reverse[256]` (`libavutil/reverse.c`).
pub const FF_REVERSE: [u8; 256] = [
    0x00, 0x80, 0x40, 0xC0, 0x20, 0xA0, 0x60, 0xE0, 0x10, 0x90, 0x50, 0xD0, 0x30, 0xB0, 0x70, 0xF0,
    0x08, 0x88, 0x48, 0xC8, 0x28, 0xA8, 0x68, 0xE8, 0x18, 0x98, 0x58, 0xD8, 0x38, 0xB8, 0x78, 0xF8,
    0x04, 0x84, 0x44, 0xC4, 0x24, 0xA4, 0x64, 0xE4, 0x14, 0x94, 0x54, 0xD4, 0x34, 0xB4, 0x74, 0xF4,
    0x0C, 0x8C, 0x4C, 0xCC, 0x2C, 0xAC, 0x6C, 0xEC, 0x1C, 0x9C, 0x5C, 0xDC, 0x3C, 0xBC, 0x7C, 0xFC,
    0x02, 0x82, 0x42, 0xC2, 0x22, 0xA2, 0x62, 0xE2, 0x12, 0x92, 0x52, 0xD2, 0x32, 0xB2, 0x72, 0xF2,
    0x0A, 0x8A, 0x4A, 0xCA, 0x2A, 0xAA, 0x6A, 0xEA, 0x1A, 0x9A, 0x5A, 0xDA, 0x3A, 0xBA, 0x7A, 0xFA,
    0x06, 0x86, 0x46, 0xC6, 0x26, 0xA6, 0x66, 0xE6, 0x16, 0x96, 0x56, 0xD6, 0x36, 0xB6, 0x76, 0xF6,
    0x0E, 0x8E, 0x4E, 0xCE, 0x2E, 0xAE, 0x6E, 0xEE, 0x1E, 0x9E, 0x5E, 0xDE, 0x3E, 0xBE, 0x7E, 0xFE,
    0x01, 0x81, 0x41, 0xC1, 0x21, 0xA1, 0x61, 0xE1, 0x11, 0x91, 0x51, 0xD1, 0x31, 0xB1, 0x71, 0xF1,
    0x09, 0x89, 0x49, 0xC9, 0x29, 0xA9, 0x69, 0xE9, 0x19, 0x99, 0x59, 0xD9, 0x39, 0xB9, 0x79, 0xF9,
    0x05, 0x85, 0x45, 0xC5, 0x25, 0xA5, 0x65, 0xE5, 0x15, 0x95, 0x55, 0xD5, 0x35, 0xB5, 0x75, 0xF5,
    0x0D, 0x8D, 0x4D, 0xCD, 0x2D, 0xAD, 0x6D, 0xED, 0x1D, 0x9D, 0x5D, 0xDD, 0x3D, 0xBD, 0x7D, 0xFD,
    0x03, 0x83, 0x43, 0xC3, 0x23, 0xA3, 0x63, 0xE3, 0x13, 0x93, 0x53, 0xD3, 0x33, 0xB3, 0x73, 0xF3,
    0x0B, 0x8B, 0x4B, 0xCB, 0x2B, 0xAB, 0x6B, 0xEB, 0x1B, 0x9B, 0x5B, 0xDB, 0x3B, 0xBB, 0x7B, 0xFB,
    0x07, 0x87, 0x47, 0xC7, 0x27, 0xA7, 0x67, 0xE7, 0x17, 0x97, 0x57, 0xD7, 0x37, 0xB7, 0x77, 0xF7,
    0x0F, 0x8F, 0x4F, 0xCF, 0x2F, 0xAF, 0x6F, 0xEF, 0x1F, 0x9F, 0x5F, 0xDF, 0x3F, 0xBF, 0x7F, 0xFF,
];

/// Parsed AES3 frame header.
struct S302Header {
    frame_size: usize,
    channels: i32,
    bits: i32,
    ch_layout: AVChannelLayout,
}

/// `s302m_parse_frame_header()`.
fn parse_frame_header(buf: &[u8]) -> Result<S302Header, i32> {
    if buf.len() <= AES3_HEADER_LEN {
        return Err(AVERROR_INVALIDDATA);
    }
    let h = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let frame_size = ((h >> 16) & 0xffff) as usize;
    let channels = (((h >> 14) & 0x0003) * 2 + 2) as i32;
    let bits = (((h >> 4) & 0x0003) * 4 + 16) as i32;

    if AES3_HEADER_LEN + frame_size != buf.len() || bits > 24 {
        return Err(AVERROR_INVALIDDATA);
    }

    let ch_layout = match channels {
        2 => AVChannelLayout {
            order: 1, // AV_CHANNEL_ORDER_NATIVE
            nb_channels: 2,
            mask: 0x3, // AV_CH_LAYOUT_STEREO
            map: Vec::new(),
        },
        4 => AVChannelLayout {
            order: 1,
            nb_channels: 4,
            mask: 0x33, // AV_CH_LAYOUT_QUAD
            map: Vec::new(),
        },
        6 => AVChannelLayout {
            order: 1,
            nb_channels: 6,
            mask: 0x3f, // AV_CH_LAYOUT_5POINT1_BACK
            map: Vec::new(),
        },
        8 => AVChannelLayout {
            order: 1,
            nb_channels: 8,
            // AV_CH_LAYOUT_5POINT1_BACK | AV_CH_LAYOUT_STEREO_DOWNMIX
            mask: 0x6000_003f,
            map: Vec::new(),
        },
        _ => AVChannelLayout {
            order: 0, // AV_CHANNEL_ORDER_UNSPEC
            nb_channels: channels,
            mask: 0,
            map: Vec::new(),
        },
    };

    Ok(S302Header {
        frame_size,
        channels,
        bits,
        ch_layout,
    })
}

/// SMPTE 302M decoder (`ff_s302m_decoder`).
#[derive(Debug)]
pub struct S302mDecoder {
    /// `S302Context.non_pcm_mode` (default 3).
    non_pcm_mode: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for S302mDecoder {
    fn default() -> Self {
        Self {
            non_pcm_mode: 3,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl S302mDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `non_pcm_mode` option: 0 copy, 1 drop, 2 decode_copy, 3 decode_drop.
    #[must_use]
    pub fn with_non_pcm_mode(mode: i32) -> Self {
        Self {
            non_pcm_mode: mode,
            ..Self::default()
        }
    }

    fn decode(&self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        let hdr = parse_frame_header(data)?;

        let mut buf = &data[AES3_HEADER_LEN..AES3_HEADER_LEN + hdr.frame_size];
        let block_size = ((hdr.bits + 4) / 4) as usize;
        let channels = hdr.channels as usize;

        let nb_samples = 2 * (buf.len() / block_size) / channels;
        if nb_samples == 0 {
            // Upstream then divides by nb_samples for bit_rate (undefined
            // behaviour in C); stay panic-free and treat it as invalid.
            return Err(AVERROR_INVALIDDATA);
        }
        let _bit_rate = 48000 * hdr.channels as i64 * i64::from(hdr.bits + 4)
            + 32 * 48000 / nb_samples as i64;

        let mut buf_size = (nb_samples * channels / 2) * block_size;
        let total = nb_samples * channels;

        let mut non_pcm_data_type: i32 = -1;

        // Output samples as 32-bit words; 16-bit frames fill the low half.
        let mut out32: Vec<u32> = vec![0u32; total];
        if hdr.bits == 24 {
            let mut o = 0usize;
            while buf_size > 6 {
                out32[o] = (u32::from(FF_REVERSE[buf[2] as usize]) << 24)
                    | (u32::from(FF_REVERSE[buf[1] as usize]) << 16)
                    | (u32::from(FF_REVERSE[buf[0] as usize]) << 8);
                o += 1;
                out32[o] = (u32::from(FF_REVERSE[(buf[6] & 0xf0) as usize]) << 28)
                    | (u32::from(FF_REVERSE[buf[5] as usize]) << 20)
                    | (u32::from(FF_REVERSE[buf[4] as usize]) << 12)
                    | (u32::from(FF_REVERSE[(buf[3] & 0x0f) as usize]) << 4);
                o += 1;
                buf = &buf[7..];
                buf_size -= 7;
            }
            if channels == 2 {
                let mut i = 0usize;
                while i < total.saturating_sub(6) {
                    if out32[i] != 0 || out32[i + 1] != 0 || out32[i + 2] != 0 || out32[i + 3] != 0
                    {
                        break;
                    }
                    if out32[i + 4] == 0x96F8_7200 && out32[i + 5] == 0xA54E_1F00 {
                        non_pcm_data_type = ((out32[i + 6] >> 16) & 0x1F) as i32;
                        break;
                    }
                    i += 2;
                }
            }
        } else if hdr.bits == 20 {
            let mut o = 0usize;
            while buf_size > 5 {
                out32[o] = (u32::from(FF_REVERSE[(buf[2] & 0xf0) as usize]) << 28)
                    | (u32::from(FF_REVERSE[buf[1] as usize]) << 20)
                    | (u32::from(FF_REVERSE[buf[0] as usize]) << 12);
                o += 1;
                out32[o] = (u32::from(FF_REVERSE[(buf[5] & 0xf0) as usize]) << 28)
                    | (u32::from(FF_REVERSE[buf[4] as usize]) << 20)
                    | (u32::from(FF_REVERSE[buf[3] as usize]) << 12);
                o += 1;
                buf = &buf[6..];
                buf_size -= 6;
            }
            if channels == 2 {
                let mut i = 0usize;
                while i < total.saturating_sub(6) {
                    if out32[i] != 0 || out32[i + 1] != 0 || out32[i + 2] != 0 || out32[i + 3] != 0
                    {
                        break;
                    }
                    if out32[i + 4] == 0x6F87_2000 && out32[i + 5] == 0x54E1_F000 {
                        non_pcm_data_type = ((out32[i + 6] >> 16) & 0x1F) as i32;
                        break;
                    }
                    i += 2;
                }
            }
        } else {
            let mut o = 0usize;
            while buf_size > 4 {
                out32[o] = (u32::from(FF_REVERSE[buf[1] as usize]) << 8)
                    | u32::from(FF_REVERSE[buf[0] as usize]);
                o += 1;
                out32[o] = (u32::from(FF_REVERSE[(buf[4] & 0xf0) as usize]) << 12)
                    | (u32::from(FF_REVERSE[buf[3] as usize]) << 4)
                    | (u32::from(FF_REVERSE[buf[2] as usize]) >> 4);
                o += 1;
                buf = &buf[5..];
                buf_size -= 5;
            }
            if channels == 2 {
                let mut i = 0usize;
                while i < total.saturating_sub(6) {
                    if out32[i] != 0 || out32[i + 1] != 0 || out32[i + 2] != 0 || out32[i + 3] != 0
                    {
                        break;
                    }
                    if out32[i + 4] == 0xF872 && out32[i + 5] == 0x4E1F {
                        non_pcm_data_type = (out32[i + 6] & 0x1F) as i32;
                        break;
                    }
                    i += 2;
                }
            }
        }

        if non_pcm_data_type != -1 {
            if self.non_pcm_mode == 3 {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
            if self.non_pcm_mode & 1 != 0 {
                // Drop: upstream returns the packet size without a frame.
                return Ok(None);
            }
        }

        let mut frame = AVFrame::new();
        frame.sample_rate = 48000;
        frame.ch_layout = hdr.ch_layout.clone();
        frame.nb_samples = nb_samples as i32;

        let bytes: Vec<u8> = if hdr.bits > 16 {
            frame.format = AV_SAMPLE_FMT_S32;
            out32.iter().flat_map(|v| v.to_le_bytes()).collect()
        } else {
            frame.format = AV_SAMPLE_FMT_S16;
            out32
                .iter()
                .flat_map(|v| (*v as u16).to_le_bytes())
                .collect()
        };
        frame.linesize[0] = bytes.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        Ok(Some(frame))
    }
}

impl Decoder for S302mDecoder {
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
                if let Some(f) = self.decode(pkt.data())? {
                    self.queue.push_back(f);
                }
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
        AV_CODEC_ID_S302M
    }

    fn name(&self) -> &'static str {
        "s302m"
    }
}
