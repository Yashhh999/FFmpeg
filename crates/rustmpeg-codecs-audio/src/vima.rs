//! LucasArts VIMA audio decoder - literal port of `libavcodec/vima.c`.
//!
//! Each packet carries a 32-bit sample count (optionally escaped by
//! `0xffffffff` + another 32-bit count), an 8-bit per-channel step-index hint
//! (top bit set = stereo), one 16-bit predictor per channel, and then either
//! a raw `IMA4` ADPCM block or the VIMA variable-width lookup stream.
//! Output is interleaved `s16`.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ADPCM_VIMA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AVBuffer, AVChannelLayout, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame,
    AVPacket,
};
use std::collections::VecDeque;

use crate::adpcm::{ima_qt_expand_nibble, ChanStatus, STEP_TABLE};

/// `size_table[]` (`libavcodec/vima.c`), one entry per step index 0..=88.
const SIZE_TABLE: [u8; 89] = [
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
];

const INDEX_TABLE1: [i8; 4] = [-1, 4, -1, 4];
const INDEX_TABLE2: [i8; 8] = [-1, -1, 2, 6, -1, -1, 2, 6];
const INDEX_TABLE3: [i8; 16] = [
    -1, -1, -1, -1, 1, 2, 4, 6, -1, -1, -1, -1, 1, 2, 4, 6,
];
const INDEX_TABLE4: [i8; 32] = [
    -1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 2, 2, 4, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1,
    2, 2, 4, 5, 6,
];
const INDEX_TABLE5: [i8; 64] = [
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4,
    4, 5, 5, 6, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 2,
    2, 2, 2, 4, 4, 4, 5, 5, 6, 6,
];
const INDEX_TABLE6: [i8; 128] = [
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4,
    4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2,
    2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6,
];

/// `step_index_tables[]`; indexed by `lookup_size - 2` (2..=5).
const STEP_INDEX_TABLES: [&[i8]; 6] = [
    &INDEX_TABLE1,
    &INDEX_TABLE2,
    &INDEX_TABLE3,
    &INDEX_TABLE4,
    &INDEX_TABLE5,
    &INDEX_TABLE6,
];

/// `PREDICT_TABLE_SIZE = 5786 * 2` (the C array is `uint16_t[5786 * 2]`).
const PREDICT_TABLE_SIZE: usize = 5786 * 2;

/// `predict_table_init()`: fill the shared predictor table.
fn predict_table_init() -> Vec<u16> {
    let mut table = vec![0u16; PREDICT_TABLE_SIZE];
    for start_pos in 0..64usize {
        let mut dest_pos = start_pos;
        for &step in STEP_TABLE.iter() {
            let mut put = 0i32;
            let mut table_value = i32::from(step);
            let mut count = 32i32;
            while count != 0 {
                if start_pos as i32 & count != 0 {
                    put += table_value;
                }
                table_value >>= 1;
                count >>= 1;
            }
            table[dest_pos] = put as u16;
            dest_pos += 64;
        }
    }
    table
}

/// LucasArts VIMA decoder (`ff_adpcm_vima_decoder`).
#[derive(Debug)]
pub struct VimaDecoder {
    predict_table: Vec<u16>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    sample_rate: i32,
}

impl Default for VimaDecoder {
    fn default() -> Self {
        Self {
            predict_table: Vec::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            sample_rate: 0,
        }
    }
}

impl VimaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        // C: if (pkt->size < 13) return AVERROR_INVALIDDATA;
        if data.len() < 13 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut gb = GetBitContext::init_get_bits(data);

        let mut samples = gb.get_bits_long(32);
        if samples == 0xffff_ffff {
            gb.skip_bits_long(32);
            samples = gb.get_bits_long(32);
        }

        // C: if (samples > pkt->size * 2) return AVERROR_INVALIDDATA;
        if u64::from(samples) > data.len() as u64 * 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        // Guard the C `int nb_samples = samples` truncation: packets are i32
        // sized upstream, so anything above INT_MAX cannot be represented.
        if samples > i32::MAX as u32 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut channel_hint = [0i8; 2];
        let mut channels = 1i32;

        channel_hint[0] = gb.get_sbits(8) as i8;
        if i32::from(channel_hint[0]) & 0x80 != 0 {
            channel_hint[0] = !channel_hint[0];
            channels = 2;
        }

        let mut pcm_data = [0i32; 2];
        pcm_data[0] = gb.get_sbits(16);
        if channels > 1 {
            channel_hint[1] = gb.get_sbits(8) as i8;
            pcm_data[1] = gb.get_sbits(16);
        }

        let nb_samples = samples as usize;
        let total = nb_samples
            .checked_mul(channels as usize)
            .ok_or(AVERROR_INVALIDDATA)?;
        let mut out: Vec<i16> = Vec::new();
        out.try_reserve_exact(total)
            .map_err(|_| rustmpeg_util::error::averror(12))?; // AVERROR(ENOMEM)
        out.resize(total, 0);

        if gb.show_bits_long(32) == u32::from_be_bytes(*b"IMA4") {
            gb.skip_bits_long(32); // skip the 'IMA4' tag
            let mut cs = ChanStatus::default();
            cs.predictor = i32::from(gb.get_xbits_le(16) as i16);
            cs.step_index = (gb.get_bits(8) as i32).clamp(0, 88);
            let mut pos = 0usize;
            for _ in 0..nb_samples {
                ima_qt_expand_nibble(&mut cs, gb.get_bits(4) as i32);
                for _ in 0..channels {
                    out[pos] = cs.predictor as i16;
                    pos += 1;
                }
            }
        } else {
            for chan in 0..channels as usize {
                let mut step_index = i32::from(channel_hint[chan]);
                let mut output = pcm_data[chan];
                let mut pos = chan;

                for _ in 0..nb_samples {
                    step_index = step_index.clamp(0, 88);
                    let lookup_size = i32::from(SIZE_TABLE[step_index as usize]);
                    let mut lookup = gb.get_bits(lookup_size) as i32;
                    let mut highbit = 1i32 << (lookup_size - 1);
                    let lowbits = highbit - 1;

                    if lookup & highbit != 0 {
                        lookup ^= highbit;
                    } else {
                        highbit = 0;
                    }

                    if lookup == lowbits {
                        output = gb.get_sbits(16);
                    } else {
                        let mut predict_index =
                            (lookup << (7 - lookup_size)) | (step_index << 6);
                        predict_index = predict_index.clamp(0, 5785);
                        let mut diff = i32::from(self.predict_table[predict_index as usize]);
                        if lookup != 0 {
                            diff += i32::from(STEP_TABLE[step_index as usize])
                                >> (lookup_size - 1);
                        }
                        if highbit != 0 {
                            diff = -diff;
                        }
                        output = (output + diff).clamp(i32::from(i16::MIN), i32::from(i16::MAX));
                    }

                    out[pos] = output as i16;
                    pos += channels as usize;

                    step_index +=
                        i32::from(STEP_INDEX_TABLES[(lookup_size - 2) as usize][lookup as usize]);
                }
            }
        }

        let mut bytes = Vec::with_capacity(total * 2);
        for v in &out {
            bytes.extend_from_slice(&v.to_le_bytes());
        }

        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_S16;
        frame.nb_samples = nb_samples as i32;
        frame.sample_rate = self.sample_rate;
        frame.ch_layout = if channels > 1 {
            AVChannelLayout {
                order: 1, // AV_CHANNEL_ORDER_NATIVE
                nb_channels: 2,
                mask: 0x3, // AV_CH_LAYOUT_STEREO
                map: Vec::new(),
            }
        } else {
            AVChannelLayout {
                order: 1, // AV_CHANNEL_ORDER_NATIVE
                nb_channels: 1,
                mask: 0x4, // AV_CH_LAYOUT_MONO
                map: Vec::new(),
            }
        };
        frame.linesize[0] = bytes.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        Ok(Some(frame))
    }
}

impl Decoder for VimaDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.predict_table = predict_table_init();
        self.sample_rate = par.sample_rate;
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
        AV_CODEC_ID_ADPCM_VIMA
    }

    fn name(&self) -> &'static str {
        "adpcm_vima"
    }
}
