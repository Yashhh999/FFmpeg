//! DFPWM1a decoder — port of `libavcodec/dfpwmdec.c`
//! (`au_decompress` with fs=140), U8 packed output.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DFPWM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA};

#[derive(Debug, Default, Clone, Copy)]
struct State {
    fq: i32,
    q: i32,
    s: i32,
    lt: i32,
}

/// DFPWM decoder.
#[derive(Debug)]
pub struct DfpwmDecoder {
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    state: State,
    channels: i32,
    sample_rate: i32,
}

impl Default for DfpwmDecoder {
    fn default() -> Self {
        Self {
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            state: State { fq: 0, q: 0, s: 0, lt: -128 },
            channels: 1,
            sample_rate: 0,
        }
    }
}

impl DfpwmDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        let ch = self.channels.max(1) as usize;
        if (data.len() * 8) % ch != 0 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let nb_samples = data.len() * 8 / ch;
        if nb_samples == 0 || nb_samples > i32::MAX as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut out = vec![0u8; data.len() * 8];
        let st = &mut self.state;
        for (i, &d0) in data.iter().enumerate() {
            let mut d = d0 as u32;
            for j in 0..8 {
                let t = if d & 1 != 0 { 127 } else { -128 };
                d >>= 1;
                let mut nq = st.q + ((st.s * (t - st.q) + 512) >> 10);
                if nq == st.q && nq != t {
                    nq += if t == 127 { 1 } else { -1 };
                }
                let lq = st.q;
                st.q = nq;
                let strength_target = if t != st.lt { 0 } else { 1023 };
                let mut ns = st.s;
                if ns != strength_target {
                    ns += if strength_target != 0 { 1 } else { -1 };
                }
                if ns < 8 {
                    ns = 8;
                }
                st.s = ns;
                let mut ov = if t != st.lt { (nq + lq + 1) >> 1 } else { nq };
                st.fq += ((140 * (ov - st.fq) + 0x80) >> 8);
                ov = st.fq;
                out[i * 8 + j] = (ov + 128) as u8;
                st.lt = t;
            }
        }
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::AV_SAMPLE_FMT_U8;
        frame.channels = self.channels;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = nb_samples as i32;
        frame.width = nb_samples as i32;
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        frame.linesize[0] = out.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for DfpwmDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.channels = if par.ch_layout.nb_channels > 0 { par.ch_layout.nb_channels } else { 1 };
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
                self.decode_packet(pkt.data())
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
        self.state = State { fq: 0, q: 0, s: 0, lt: -128 };
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DFPWM
    }

    fn name(&self) -> &'static str {
        "dfpwm"
    }
}
