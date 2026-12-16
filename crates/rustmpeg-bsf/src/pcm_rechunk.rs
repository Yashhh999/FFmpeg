//! `pcm_rechunk` bitstream filter (`libavcodec/bsf/pcm_rechunk.c`,
//! release/9.1).
//!
//! Re-chunks PCM audio into packets of a fixed number of samples (default
//! 1024, option `nb_out_samples`/`n`) or into packets following a frame rate
//! (`frame_rate`/`r`). A partially filled last packet is padded with the
//! codec's silence value (`pad`, default on) or emitted short (`pad=0`).
//!
//! The filter delays: leftovers of an input packet are kept until the next
//! [`BitstreamFilter::filter`] call, and the final partial output packet is
//! only produced at end of input. The shared trait has no EOF signal, so the
//! end-of-stream branch is exposed as the inherent [`PcmRechunkBsf::drain`]
//! (exactly the C `AVERROR_EOF && out_pkt->size` path); call it after the last
//! packet and keep calling it until it returns `None`. Sending an empty packet
//! to `filter` behaves like the C EOF signal (it runs the same branch).
//!
//! One input packet can produce several output packets, exactly like
//! `av_bsf_receive_packet`: keep calling `filter` with the same packet while
//! it returns `Ok(Some(_))` until it returns `Ok(None)` (C
//! `AVERROR(EAGAIN)`) before handing in the next packet.
//!
//! Ported helpers: `av_get_bits_per_sample` / `av_get_exact_bits_per_sample`
//! (libavcodec/utils.c) and `av_packet_rescale_ts` (libavcodec/packet.c).
//!
//! Output packets carry the BSF's `time_base_out` (`1/sample_rate`) in
//! `AVPacket::time_base`, mirroring `AVBSFContext::time_base_out`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    AVPacket, AVRational,
    error::averror,
    mathematics::{AvRounding, av_rescale_q, av_rescale_q_rnd},
};

/// `av_get_exact_bits_per_sample` (libavcodec/utils.c) restricted to the PCM
/// codecs `pcm_rechunk` accepts (all others return 0 upstream too).
fn av_get_exact_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_PCM_ALAW
        | AV_CODEC_ID_PCM_MULAW
        | AV_CODEC_ID_PCM_VIDC
        | AV_CODEC_ID_PCM_S8
        | AV_CODEC_ID_PCM_SGA
        | AV_CODEC_ID_PCM_U8 => 8,
        AV_CODEC_ID_PCM_S16BE | AV_CODEC_ID_PCM_S16LE => 16,
        AV_CODEC_ID_PCM_S24DAUD | AV_CODEC_ID_PCM_S24BE | AV_CODEC_ID_PCM_S24LE => 24,
        AV_CODEC_ID_PCM_S32LE
        | AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_F32LE
        | AV_CODEC_ID_PCM_F32BE
        | AV_CODEC_ID_PCM_F24LE
        | AV_CODEC_ID_PCM_F16LE => 32,
        AV_CODEC_ID_PCM_F64BE
        | AV_CODEC_ID_PCM_F64LE
        | AV_CODEC_ID_PCM_S64BE
        | AV_CODEC_ID_PCM_S64LE => 64,
        _ => 0,
    }
}

/// `av_get_bits_per_sample` (libavcodec/utils.c).
fn av_get_bits_per_sample(codec_id: i32) -> i32 {
    av_get_exact_bits_per_sample(codec_id)
}

/// `av_packet_rescale_ts` (libavcodec/packet.c).
fn av_packet_rescale_ts(pkt: &mut AVPacket, src_tb: AVRational, dst_tb: AVRational) {
    const NOPTS: i64 = i64::MIN;
    if pkt.pts != NOPTS {
        pkt.pts = av_rescale_q(pkt.pts, src_tb, dst_tb);
    }
    if pkt.dts != NOPTS {
        pkt.dts = av_rescale_q(pkt.dts, src_tb, dst_tb);
    }
    if pkt.duration > 0 {
        pkt.duration = av_rescale_q(pkt.duration, src_tb, dst_tb);
    }
}

fn av_make_q(num: i32, den: i32) -> AVRational {
    AVRational::new(num, den)
}

fn av_inv_q(q: AVRational) -> AVRational {
    AVRational::new(q.den, q.num)
}

/// `codec_ids[]`: the PCM codecs the filter accepts.
fn codec_supported(codec_id: i32) -> bool {
    matches!(
        codec_id,
        AV_CODEC_ID_PCM_ALAW
            | AV_CODEC_ID_PCM_F16LE
            | AV_CODEC_ID_PCM_F24LE
            | AV_CODEC_ID_PCM_F32BE
            | AV_CODEC_ID_PCM_F32LE
            | AV_CODEC_ID_PCM_F64BE
            | AV_CODEC_ID_PCM_F64LE
            | AV_CODEC_ID_PCM_MULAW
            | AV_CODEC_ID_PCM_S16BE
            | AV_CODEC_ID_PCM_S16LE
            | AV_CODEC_ID_PCM_S24BE
            | AV_CODEC_ID_PCM_S24DAUD
            | AV_CODEC_ID_PCM_S24LE
            | AV_CODEC_ID_PCM_S32BE
            | AV_CODEC_ID_PCM_S32LE
            | AV_CODEC_ID_PCM_S64BE
            | AV_CODEC_ID_PCM_S64LE
            | AV_CODEC_ID_PCM_S8
            | AV_CODEC_ID_PCM_SGA
            | AV_CODEC_ID_PCM_U8
            | AV_CODEC_ID_PCM_VIDC
    )
}

/// The `pcm_rechunk` bitstream filter.
#[derive(Debug, Clone)]
pub struct PcmRechunkBsf {
    /// `nb_out_samples` option (default 1024).
    nb_out_samples: i32,
    /// `pad` option (default 1).
    pad: bool,
    /// `frame_rate` option (default 0/1).
    frame_rate: AVRational,

    sample_size: i32,
    /// `s->n`: number of packets sent so far.
    n: i64,

    codec_id: i32,
    sample_rate: i32,
    time_base_in: AVRational,
    time_base_out: AVRational,

    /// `s->in_pkt` (empty = None); `offset` models the drained prefix.
    in_pkt: Option<AVPacket>,
    /// Bytes accumulated in `s->out_pkt` (`size`); the C packet buffer is not
    /// modelled beyond the bytes written.
    out_buf: Vec<u8>,
    /// `s->out_pkt` properties, copied from the first input packet of the
    /// chunk (`av_packet_copy_props`).
    out_props: Option<AVPacket>,
    /// Set when a call returned a packet and the input packet was fully
    /// consumed: C's next `av_bsf_receive_packet()` re-enters with an empty
    /// queue and returns `AVERROR(EAGAIN)`. The next [`BitstreamFilter::filter`]
    /// call models exactly that and returns `Ok(None)`.
    input_exhausted: bool,
}

impl Default for PcmRechunkBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl PcmRechunkBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            nb_out_samples: 1024,
            pad: true,
            frame_rate: AVRational::new(0, 1),
            sample_size: 0,
            n: 0,
            codec_id: 0,
            sample_rate: 0,
            time_base_in: AVRational::new(0, 1),
            time_base_out: AVRational::new(0, 1),
            in_pkt: None,
            out_buf: Vec::new(),
            out_props: None,
            input_exhausted: false,
        }
    }

    /// `nb_out_samples`/`n` option.
    #[must_use]
    pub fn nb_out_samples(mut self, nb_out_samples: i32) -> Self {
        self.nb_out_samples = nb_out_samples;
        self
    }

    /// `pad`/`p` option.
    #[must_use]
    pub fn pad(mut self, pad: bool) -> Self {
        self.pad = pad;
        self
    }

    /// `frame_rate`/`r` option.
    #[must_use]
    pub fn frame_rate(mut self, frame_rate: AVRational) -> Self {
        self.frame_rate = frame_rate;
        self
    }

    /// `AVBSFContext.time_base_out` after `init` (`av_inv_q(1/sample_rate)`).
    #[must_use]
    pub fn time_base_out(&self) -> AVRational {
        self.time_base_out
    }

    /// `get_next_nb_samples`.
    fn get_next_nb_samples(&self) -> i32 {
        if self.frame_rate.num != 0 {
            let sr = av_make_q(self.sample_rate, 1);
            (av_rescale_q(self.n + 1, sr, self.frame_rate)
                - av_rescale_q(self.n, sr, self.frame_rate)) as i32
        } else {
            self.nb_out_samples
        }
    }

    /// `set_silence`: the codec's silence byte.
    fn silence_byte(&self) -> u8 {
        match self.codec_id {
            AV_CODEC_ID_PCM_ALAW => 0xd5,
            AV_CODEC_ID_PCM_MULAW | AV_CODEC_ID_PCM_VIDC => 0xff,
            AV_CODEC_ID_PCM_U8 => 0x80,
            _ => 0x00,
        }
    }

    /// `send_packet`: fills duration and bumps the packet counter.
    fn send_packet(&mut self, nb_samples: i32, mut pkt: AVPacket) -> AVPacket {
        pkt.duration = i64::from(nb_samples);
        pkt.time_base = self.time_base_out;
        self.n += 1;
        pkt
    }

    /// Returns the packet to the caller and records whether the input packet
    /// is now exhausted (C's following receive would return EAGAIN).
    fn finish_output(&mut self, nb_samples: i32, out: AVPacket) -> Result<Option<AVPacket>, i32> {
        let out = self.send_packet(nb_samples, out);
        self.input_exhausted = self.in_pkt.as_ref().map_or(true, |p| p.size() == 0);
        Ok(Some(out))
    }

    /// `drain_packet`: drop `drain_data` bytes from the front of `pkt`,
    /// shifting pts/dts by `drain_samples` when set.
    fn drain_packet(pkt: &mut AVPacket, drain_data: usize, drain_samples: i64) {
        pkt.offset += drain_data;
        if pkt.dts != i64::MIN {
            pkt.dts += drain_samples;
        }
        if pkt.pts != i64::MIN {
            pkt.pts += drain_samples;
        }
    }

    /// `av_packet_move_ref(pkt, out_pkt)`.
    fn take_out(&mut self) -> AVPacket {
        let mut out = self.out_props.take().unwrap_or_default();
        out.buf = Some(rustmpeg_util::AVBuffer::from_bytes(&self.out_buf));
        out.offset = 0;
        self.out_buf.clear();
        out
    }

    /// `rechunk_filter`'s `AVERROR_EOF && out_pkt->size` branch: emits the
    /// final partial packet (padded or short). Returns `None` once empty.
    pub fn drain(&mut self) -> Result<Option<AVPacket>, i32> {
        self.in_pkt = None;
        self.input_exhausted = false;
        if self.out_buf.is_empty() {
            return Ok(None);
        }
        let mut nb_samples = self.get_next_nb_samples();
        let data_size = nb_samples as i64 * i64::from(self.sample_size);
        if self.pad {
            let old = self.out_buf.len();
            let target = data_size as usize;
            let c = self.silence_byte();
            self.out_buf.resize(target, 0);
            self.out_buf[old.min(target)..].fill(c);
        } else {
            nb_samples = (self.out_buf.len() / self.sample_size as usize) as i32;
        }
        let out = self.take_out();
        Ok(Some(self.send_packet(nb_samples, out)))
    }

    /// Runs the C `rechunk_filter` loop body until it produces a packet or
    /// runs out of input.
    fn run(&mut self) -> Result<Option<AVPacket>, i32> {
        loop {
            if self.in_pkt.as_ref().is_some_and(|p| p.size() == 0) {
                self.in_pkt = None; // av_packet_unref(in_pkt)
            }
            let in_size = self.in_pkt.as_ref().map_or(0, AVPacket::size);
            if in_size == 0 {
                return Ok(None);
            }
            let nb_samples = self.get_next_nb_samples();
            let data_size = nb_samples as i64 * i64::from(self.sample_size);
            let out_size = self.out_buf.len();
            if out_size > 0 || (in_size as i64) < data_size {
                let drain = in_size.min((data_size - out_size as i64).max(0) as usize);
                if out_size == 0 {
                    // av_new_packet(out_pkt, data_size) + av_packet_copy_props
                    let src = self.in_pkt.as_ref().expect("in_pkt non-empty");
                    let mut props = AVPacket::default();
                    props.pts = src.pts;
                    props.dts = src.dts;
                    props.pos = src.pos;
                    props.duration = src.duration;
                    props.flags = src.flags;
                    props.stream_index = src.stream_index;
                    props.time_base = src.time_base;
                    props.side_data = src.side_data.clone();
                    self.out_props = Some(props);
                    self.out_buf.reserve(data_size as usize);
                }
                let src = self.in_pkt.as_mut().expect("in_pkt non-empty");
                let start = src.offset;
                let bytes = src
                    .buf
                    .as_ref()
                    .expect("packet buffer")
                    .as_slice()
                    .get(start..start + drain)
                    .unwrap_or(&[])
                    .to_vec();
                self.out_buf.extend_from_slice(&bytes);
                Self::drain_packet(src, drain, drain as i64 / i64::from(self.sample_size));
                if src.size() == 0 {
                    self.in_pkt = None;
                }
                if self.out_buf.len() as i64 == data_size {
                    let out = self.take_out();
                    return self.finish_output(nb_samples, out);
                }
                debug_assert!(self.in_pkt.as_ref().map_or(0, AVPacket::size) == 0);
            } else if (in_size as i64) > data_size {
                let mut pkt = self.in_pkt.take().expect("in_pkt");
                let head = pkt.data()[..data_size as usize].to_vec();
                let mut out = AVPacket::new(&head);
                out.pts = pkt.pts;
                out.dts = pkt.dts;
                out.pos = pkt.pos;
                out.duration = pkt.duration;
                out.flags = pkt.flags;
                out.stream_index = pkt.stream_index;
                out.time_base = pkt.time_base;
                out.side_data = pkt.side_data.clone();
                Self::drain_packet(&mut pkt, data_size as usize, i64::from(nb_samples));
                self.in_pkt = Some(pkt);
                return self.finish_output(nb_samples, out);
            } else {
                debug_assert!((in_size as i64) == data_size);
                let pkt = self.in_pkt.take().expect("in_pkt");
                return self.finish_output(nb_samples, pkt);
            }
        }
    }
}

impl BitstreamFilter for PcmRechunkBsf {
    /// `init`: sets the output time base and the per-sample byte size,
    /// validating channels/sample rate exactly like C.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if !codec_supported(par.codec_id) {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        let sr = av_make_q(par.sample_rate, 1);
        let bits_per_sample = av_get_bits_per_sample(par.codec_id);

        if par.ch_layout.nb_channels <= 0
            || par.sample_rate <= 0
            || par.ch_layout.nb_channels > i32::MAX / bits_per_sample
        {
            return Err(averror(22));
        }
        self.time_base_out = av_inv_q(sr);
        self.sample_size = par.ch_layout.nb_channels * bits_per_sample / 8;
        self.codec_id = par.codec_id;
        self.sample_rate = par.sample_rate;

        // C: int64_t min_samples
        let min_samples: i64 = if self.frame_rate.num != 0 {
            av_rescale_q_rnd(1, sr, self.frame_rate, AvRounding::Down)
        } else {
            i64::from(self.nb_out_samples)
        };
        if min_samples <= 0 || min_samples > i64::from(i32::MAX / self.sample_size - 1) {
            return Err(averror(22));
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        if packet.data().is_empty() && packet.side_data.is_empty() {
            // av_bsf_send_packet(NULL): EOF.
            return self.drain();
        }
        if self.input_exhausted {
            // The previous call consumed the whole input packet; C's next
            // receive re-enters with an empty queue and returns EAGAIN.
            self.input_exhausted = false;
            if self.in_pkt.as_ref().map_or(true, |p| p.size() == 0) {
                self.in_pkt = None;
                return Ok(None);
            }
        }
        if self.in_pkt.is_none() {
            self.in_pkt = Some(packet.clone());
            self.time_base_in = packet.time_base;
            av_packet_rescale_ts(
                self.in_pkt.as_mut().expect("just set"),
                self.time_base_in,
                self.time_base_out,
            );
        }
        self.run()
    }

    /// `flush`: unrefs both packets and resets the packet counter.
    fn flush(&mut self) {
        self.in_pkt = None;
        self.out_buf.clear();
        self.out_props = None;
        self.n = 0;
        self.input_exhausted = false;
    }

    fn name(&self) -> &'static str {
        "pcm_rechunk"
    }
}
