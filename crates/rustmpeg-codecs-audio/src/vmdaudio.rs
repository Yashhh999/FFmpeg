//! Sierra VMD audio decoder - literal port of `libavcodec/vmdaudio.c`.
//!
//! Each packet starts with a 16-byte frame-info record (block type at byte
//! 6). Audio chunks are either raw 8-bit (`u8`) or DPCM-compressed 16-bit
//! (`s16`), with the chunk geometry carried in `block_align` /
//! `bits_per_coded_sample`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VMDAUDIO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_U8, AVBuffer, AVChannelLayout, AVERROR_EOF,
    AVERROR_INVALIDDATA, AVFrame, AVPacket,
};
use std::collections::VecDeque;

const BLOCK_TYPE_AUDIO: u8 = 1;
const BLOCK_TYPE_INITIAL: u8 = 2;
const BLOCK_TYPE_SILENCE: u8 = 3;

const VMDAUDIO_TABLE: [u16; 128] = [
    0x0000, 0x0008, 0x0010, 0x0020, 0x0030, 0x0040, 0x0050, 0x0060, 0x0070, 0x0080, 0x0090, 0x00A0,
    0x00B0, 0x00C0, 0x00D0, 0x00E0, 0x00F0, 0x0100, 0x0110, 0x0120, 0x0130, 0x0140, 0x0150, 0x0160,
    0x0170, 0x0180, 0x0190, 0x01A0, 0x01B0, 0x01C0, 0x01D0, 0x01E0, 0x01F0, 0x0200, 0x0208, 0x0210,
    0x0218, 0x0220, 0x0228, 0x0230, 0x0238, 0x0240, 0x0248, 0x0250, 0x0258, 0x0260, 0x0268, 0x0270,
    0x0278, 0x0280, 0x0288, 0x0290, 0x0298, 0x02A0, 0x02A8, 0x02B0, 0x02B8, 0x02C0, 0x02C8, 0x02D0,
    0x02D8, 0x02E0, 0x02E8, 0x02F0, 0x02F8, 0x0300, 0x0308, 0x0310, 0x0318, 0x0320, 0x0328, 0x0330,
    0x0338, 0x0340, 0x0348, 0x0350, 0x0358, 0x0360, 0x0368, 0x0370, 0x0378, 0x0380, 0x0388, 0x0390,
    0x0398, 0x03A0, 0x03A8, 0x03B0, 0x03B8, 0x03C0, 0x03C8, 0x03D0, 0x03D8, 0x03E0, 0x03E8, 0x03F0,
    0x03F8, 0x0400, 0x0440, 0x0480, 0x04C0, 0x0500, 0x0540, 0x0580, 0x05C0, 0x0600, 0x0640, 0x0680,
    0x06C0, 0x0700, 0x0740, 0x0780, 0x07C0, 0x0800, 0x0900, 0x0A00, 0x0B00, 0x0C00, 0x0D00, 0x0E00,
    0x0F00, 0x1000, 0x1400, 0x1800, 0x1C00, 0x2000, 0x3000, 0x4000,
];

fn clip_int16(a: i32) -> i32 {
    a.clamp(i16::MIN as i32, i16::MAX as i32)
}

/// Decode one DPCM chunk into `out` starting at `base`; the C decoder writes
/// `chunk_size - channels` samples (exactly `block_align` for the s16 path).
/// Writes beyond the buffer are dropped here so malformed/edge input cannot
/// panic.
fn decode_audio_s16(out: &mut [i16], base: usize, buf: &[u8], channels: usize) {
    let st = channels - 1;
    let mut predictor = [0i32; 2];
    let mut b = 0usize;
    let mut pos = base;

    // decode initial raw samples
    for ch in 0..channels {
        if b + 2 > buf.len() {
            return;
        }
        predictor[ch] = i32::from(i16::from_le_bytes([buf[b], buf[b + 1]]));
        b += 2;
        if pos < out.len() {
            out[pos] = predictor[ch] as i16;
        }
        pos += 1;
    }

    // decode DPCM samples
    let mut ch = 0usize;
    while b < buf.len() {
        let byte = buf[b];
        b += 1;
        if byte & 0x80 != 0 {
            predictor[ch] -= i32::from(VMDAUDIO_TABLE[(byte & 0x7F) as usize]);
        } else {
            predictor[ch] += i32::from(VMDAUDIO_TABLE[byte as usize]);
        }
        predictor[ch] = clip_int16(predictor[ch]);
        if pos < out.len() {
            out[pos] = predictor[ch] as i16;
        }
        pos += 1;
        ch ^= st;
    }
}

/// Sierra VMD audio decoder (`ff_vmdaudio_decoder`).
#[derive(Debug)]
pub struct VmdAudioDecoder {
    out_bps: i32,
    chunk_size: i32,
    channels: i32,
    block_align: i32,
    sample_fmt: i32,
    sample_rate: i32,
    ch_layout: AVChannelLayout,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for VmdAudioDecoder {
    fn default() -> Self {
        Self {
            out_bps: 1,
            chunk_size: 0,
            channels: 1,
            block_align: 0,
            sample_fmt: AV_SAMPLE_FMT_U8,
            sample_rate: 0,
            ch_layout: AVChannelLayout::EMPTY,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl VmdAudioDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < 16 {
            // C: av_log(... "skipping small junk packet"); *got_frame = 0;
            return Ok(None);
        }
        let block_type = data[6];
        if !(BLOCK_TYPE_AUDIO..=BLOCK_TYPE_SILENCE).contains(&block_type) {
            return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        }
        let mut buf = &data[16..];

        // get number of silent chunks
        let mut silent_chunks: i64 = 0;
        if block_type == BLOCK_TYPE_INITIAL {
            if buf.len() < 4 {
                return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
            }
            let flags = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
            silent_chunks = i64::from(flags.count_ones()); // av_popcount
            buf = &buf[4..];
        } else if block_type == BLOCK_TYPE_SILENCE {
            silent_chunks = 1;
            buf = &[]; // should already be zero but set it just to be sure
        }

        // ensure output buffer is large enough
        let mut buf_size = buf.len();
        let audio_chunks = (buf_size / self.chunk_size as usize) as i64;

        // drop incomplete chunks
        buf_size = (audio_chunks as usize) * self.chunk_size as usize;
        buf = &buf[..buf_size];

        if silent_chunks + audio_chunks >= i64::from(i32::MAX / self.block_align) {
            return Err(AVERROR_INVALIDDATA);
        }

        // get output buffer
        let nb_samples = ((silent_chunks + audio_chunks) * i64::from(self.block_align))
            / i64::from(self.channels);
        let nb_samples = nb_samples as i32;
        let channels = self.channels as usize;

        let mut frame = AVFrame::new();
        frame.format = self.sample_fmt;
        frame.nb_samples = nb_samples;
        frame.sample_rate = self.sample_rate;
        frame.ch_layout = self.ch_layout.clone();

        if self.out_bps == 2 {
            let mut samples = vec![0i16; nb_samples as usize * channels];
            let mut pos = 0usize;

            // decode silent chunks (buffer is already zeroed)
            if silent_chunks > 0 {
                pos += (self.block_align as i64 * silent_chunks) as usize;
            }

            // decode audio chunks
            if audio_chunks > 0 {
                for _ in 0..audio_chunks {
                    decode_audio_s16(
                        &mut samples,
                        pos,
                        &buf[..self.chunk_size as usize],
                        channels,
                    );
                    buf = &buf[self.chunk_size as usize..];
                    pos += self.block_align as usize;
                }
            }

            let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
            frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
            frame.linesize[0] = (nb_samples as usize * channels * 2) as i32;
        } else {
            let mut bytes = vec![0u8; nb_samples as usize * channels];
            let mut pos = 0usize;

            // decode silent chunks
            if silent_chunks > 0 {
                let silent_size = (self.block_align as i64 * silent_chunks) as usize;
                let end = (pos + silent_size).min(bytes.len());
                bytes[pos..end].fill(0x80);
                pos += silent_size;
            }

            // decode audio chunks
            if audio_chunks > 0 {
                for _ in 0..audio_chunks {
                    let chunk = &buf[..self.chunk_size as usize];
                    let n = chunk.len().min(bytes.len().saturating_sub(pos));
                    bytes[pos..pos + n].copy_from_slice(&chunk[..n]);
                    buf = &buf[self.chunk_size as usize..];
                    pos += self.block_align as usize;
                }
            }

            frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
            frame.linesize[0] = (nb_samples as usize * channels) as i32;
        }

        Ok(Some(frame))
    }
}

impl Decoder for VmdAudioDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels;
        if !(1..=2).contains(&channels) {
            return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        }
        if par.block_align < 1
            || par.block_align % channels != 0
            || par.block_align > i32::MAX - channels
        {
            return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        }

        self.channels = channels;
        self.block_align = par.block_align;
        self.sample_rate = par.sample_rate;
        self.ch_layout = match channels {
            2 => AVChannelLayout {
                order: 1, // AV_CHANNEL_ORDER_NATIVE
                nb_channels: 2,
                mask: 0x3, // AV_CH_LAYOUT_STEREO
                map: Vec::new(),
            },
            _ => AVChannelLayout {
                order: 1, // AV_CHANNEL_ORDER_NATIVE
                nb_channels: 1,
                mask: 0x4, // AV_CH_LAYOUT_MONO
                map: Vec::new(),
            },
        };

        if par.bits_per_coded_sample == 16 {
            self.sample_fmt = AV_SAMPLE_FMT_S16;
        } else {
            self.sample_fmt = AV_SAMPLE_FMT_U8;
        }
        self.out_bps = if self.sample_fmt == AV_SAMPLE_FMT_S16 {
            2
        } else {
            1
        };
        self.chunk_size = self.block_align + self.channels * i32::from(self.out_bps == 2);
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
        AV_CODEC_ID_VMDAUDIO
    }

    fn name(&self) -> &'static str {
        "vmdaudio"
    }
}
