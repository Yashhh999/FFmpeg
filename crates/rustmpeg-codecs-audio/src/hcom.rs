//! HCOM audio decoder - literal port of `libavcodec/hcom.c`.
//!
//! HCOM is a tree-dictionary ADPCM-like codec for Macintosh audio: the
//! extradata carries `dict_entries` pairs of 16-bit big-endian words. An
//! entry with a non-negative left word is an internal node (left/right are
//! child indices); an entry with a negative left word is a leaf whose right
//! word is the delta. The packet is read bit by bit (MSB first): 0 descends
//! left, 1 descends right; on a leaf the delta is added (mod 256) to the
//! running sample and the walk restarts at the root. Output is mono `u8`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::derivable_impls
)]

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HCOM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_U8, AVBuffer, AVChannelLayout, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame,
    AVPacket,
};
use std::collections::VecDeque;

/// `HEntry`.
#[derive(Debug, Clone, Copy, Default)]
struct HEntry {
    l: i16,
    r: i16,
}

/// `HCOMContext`.
pub struct HcomDecoder {
    first_sample: u8,
    sample: u8,
    dict_entries: i32,
    dict_entry: i32,
    delta_compression: i32,
    dict: Vec<HEntry>,
    sample_rate: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for HcomDecoder {
    fn default() -> Self {
        Self {
            first_sample: 0,
            sample: 0,
            dict_entries: 0,
            dict_entry: 0,
            delta_compression: 0,
            dict: Vec::new(),
            sample_rate: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl HcomDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `hcom_init()`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.ch_layout.nb_channels != 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        let extradata = &par.extradata;
        if extradata.len() <= 7 {
            return Err(AVERROR_INVALIDDATA);
        }
        let rb16 = |p: &[u8]| i16::from_be_bytes([p[0], p[1]]);
        let rb16u = |p: &[u8]| u16::from_be_bytes([p[0], p[1]]);
        let rb32 = |p: &[u8]| u32::from_be_bytes([p[0], p[1], p[2], p[3]]) as i32;

        // AV_RB16() is unsigned, assigned to `int dict_entries`.
        self.dict_entries = i32::from(rb16u(extradata));
        if extradata.len() < self.dict_entries as usize * 4 + 7 || self.dict_entries == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.delta_compression = rb32(&extradata[2..]);
        self.sample = extradata[extradata.len() - 1];
        self.first_sample = self.sample;

        self.dict = vec![HEntry::default(); self.dict_entries as usize];
        for i in 0..self.dict_entries as usize {
            let l = rb16(&extradata[6 + 4 * i..]);
            let r = rb16(&extradata[6 + 4 * i + 2..]);
            self.dict[i] = HEntry { l, r };
            if l >= 0
                && (i32::from(l) >= self.dict_entries || i32::from(r) >= self.dict_entries || r < 0)
            {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if self.dict[0].l < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.dict_entry = 0;

        Ok(())
    }

    /// `hcom_decode()`.
    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() > i16::MAX as usize {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut gb = GetBitContext::init_get_bits(data);
        let mut out = vec![0u8; data.len() * 8];
        let mut n = 0usize;

        while gb.bits_left() > 0 {
            if gb.get_bits1() != 0 {
                self.dict_entry = i32::from(self.dict[self.dict_entry as usize].r);
            } else {
                self.dict_entry = i32::from(self.dict[self.dict_entry as usize].l);
            }

            if self.dict[self.dict_entry as usize].l < 0 {
                let datum = self.dict[self.dict_entry as usize].r;

                if self.delta_compression == 0 {
                    self.sample = 0;
                }
                self.sample = self.sample.wrapping_add(datum as u8);

                out[n] = self.sample;
                n += 1;

                self.dict_entry = 0;
            }
        }

        let mut frame = AVFrame::new();
        frame.nb_samples = n as i32;
        frame.format = AV_SAMPLE_FMT_U8;
        frame.sample_rate = self.sample_rate;
        frame.ch_layout = AVChannelLayout {
            order: 1, // AV_CHANNEL_ORDER_NATIVE
            nb_channels: 1,
            mask: 0x4, // AV_CH_LAYOUT_MONO
            map: Vec::new(),
        };
        frame.channels = 1;
        frame.channel_layout = 0x4;
        frame.linesize[0] = n as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out[..n]));
        Ok(frame)
    }
}

impl Decoder for HcomDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init(par)?;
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
                let f = self.decode(pkt.data())?;
                self.queue.push_back(f);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_HCOM
    }

    fn name(&self) -> &'static str {
        "hcom"
    }
}
