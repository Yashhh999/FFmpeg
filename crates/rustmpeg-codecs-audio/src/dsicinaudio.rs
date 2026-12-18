//! Delphine Software International CIN audio decoder - literal port of
//! `libavcodec/dsicinaudio.c`.
//!
//! A delta-coded mono `s16` stream: the first packet starts with a raw
//! little-endian 16-bit sample, and every following byte indexes a geometric
//! delta table. Output is interleaved mono `s16` (one sample per byte after
//! the first packet's two-byte seed).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DSICINAUDIO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AVBuffer, AVChannelLayout, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame,
    AVPacket,
};
use std::collections::VecDeque;

/// `cinaudio_delta16_table`: geometric sequence with multiplier
/// `32767 ^ (1 / 128)`.
const CINAUDIO_DELTA16_TABLE: [i16; 256] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -30210, -27853, -25680, -23677,
    -21829, -20126, -18556, -17108, -15774, -14543, -13408, -12362, -11398, -10508, -9689, -8933,
    -8236, -7593, -7001, -6455, -5951, -5487, -5059, -4664, -4300, -3964, -3655, -3370, -3107,
    -2865, -2641, -2435, -2245, -2070, -1908, -1759, -1622, -1495, -1379, -1271, -1172, -1080,
    -996, -918, -847, -781, -720, -663, -612, -564, -520, -479, -442, -407, -376, -346, -319, -294,
    -271, -250, -230, -212, -196, -181, -166, -153, -141, -130, -120, -111, -102, -94, -87, -80,
    -74, -68, -62, -58, -53, -49, -45, -41, -38, -35, -32, -30, -27, -25, -23, -21, -20, -18, -17,
    -15, -14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    9, 10, 11, 12, 13, 14, 15, 17, 18, 20, 21, 23, 25, 27, 30, 32, 35, 38, 41, 45, 49, 53, 58, 62,
    68, 74, 80, 87, 94, 102, 111, 120, 130, 141, 153, 166, 181, 196, 212, 230, 250, 271, 294, 319,
    346, 376, 407, 442, 479, 520, 564, 612, 663, 720, 781, 847, 918, 996, 1080, 1172, 1271, 1379,
    1495, 1622, 1759, 1908, 2070, 2245, 2435, 2641, 2865, 3107, 3370, 3655, 3964, 4300, 4664, 5059,
    5487, 5951, 6455, 7001, 7593, 8236, 8933, 9689, 10508, 11398, 12362, 13408, 14543, 15774,
    17108, 18556, 20126, 21829, 23677, 25680, 27853, 30210, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0,
];

/// Delphine Software International CIN audio decoder
/// (`ff_dsicinaudio_decoder`).
#[derive(Debug)]
pub struct DsicinAudioDecoder {
    initial_decode_frame: bool,
    delta: i32,
    sample_rate: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for DsicinAudioDecoder {
    fn default() -> Self {
        Self {
            initial_decode_frame: true,
            delta: 0,
            sample_rate: 8000,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl DsicinAudioDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        // C: frame->nb_samples = avpkt->size - cin->initial_decode_frame;
        // ff_get_buffer() fails with AVERROR(EINVAL) on a negative count.
        let nb_samples = data.len() as i64 - i64::from(self.initial_decode_frame);
        if nb_samples < 0 {
            return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        }

        let mut samples: Vec<i16> = Vec::with_capacity(nb_samples as usize);
        let mut delta = self.delta;
        let mut buf = 0usize;
        if self.initial_decode_frame {
            self.initial_decode_frame = false;
            // Safe guard: the C decoder reads 2 bytes unconditionally here.
            if data.len() < 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            delta = i32::from(i16::from_le_bytes([data[0], data[1]]));
            buf += 2;
            samples.push(delta as i16);
        }
        while buf < data.len() {
            delta += i32::from(CINAUDIO_DELTA16_TABLE[data[buf] as usize]);
            delta = delta.clamp(i16::MIN as i32, i16::MAX as i32); // av_clip_int16
            samples.push(delta as i16);
            buf += 1;
        }
        self.delta = delta;

        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_S16;
        frame.nb_samples = samples.len() as i32;
        frame.sample_rate = self.sample_rate;
        frame.ch_layout = AVChannelLayout {
            order: 1, // AV_CHANNEL_ORDER_NATIVE
            nb_channels: 1,
            mask: 0x4, // AV_CH_LAYOUT_MONO
            map: Vec::new(),
        };
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.linesize[0] = bytes.len() as i32;
        Ok(frame)
    }
}

impl Decoder for DsicinAudioDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.initial_decode_frame = true;
        self.delta = 0;
        // C init: if (!avctx->sample_rate) avctx->sample_rate = 8000;
        self.sample_rate = if par.sample_rate != 0 {
            par.sample_rate
        } else {
            8000
        };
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
        AV_CODEC_ID_DSICINAUDIO
    }

    fn name(&self) -> &'static str {
        "dsicinaudio"
    }
}
