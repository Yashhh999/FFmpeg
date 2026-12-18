//! Decoder / Encoder / Parser / Bitstream-filter trait boundaries
//! (libavcodec `AVCodec` function-pointer surface, Rust-idiomatic).
//!
//! Send/receive semantics mirror `avcodec_send_packet` /
//! `avcodec_receive_frame` exactly, including `AVERROR(EAGAIN)` (`-11`)
//! backpressure and `AVERROR_EOF` on flush (`avcodec_send_packet(ctx, NULL)`).

use crate::codec_par::AVCodecParameters;
use rustmpeg_util::{AVFrame, AVPacket};

/// `AVERROR(EAGAIN)` = -11 (errno EAGAIN on Linux/Windows values used by FFmpeg).
pub const AVERROR_EAGAIN: i32 = -11;

/// Decoder trait (send_packet / receive_frame model).
pub trait Decoder {
    /// Open with parameters (analogous to avcodec_open2 + extradata setup).
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32>;
    /// Feed one packet (`None` = flush/EOF signal, C: NULL packet).
    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32>;
    /// Pull next decoded frame. `Err(AVERROR_EAGAIN)` when more input is
    /// needed; `Err(AVERROR_EOF)` when drained after flush.
    fn receive_frame(&mut self) -> Result<AVFrame, i32>;
    /// Flush internal state (avcodec_flush_buffers).
    fn flush(&mut self) {}
    /// Codec ID handled.
    fn codec_id(&self) -> i32;
    /// Name (upstream `AVCodec.name`).
    fn name(&self) -> &'static str;
}

/// Encoder trait (send_frame / receive_packet model).
pub trait Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32>;
    /// Feed one frame (`None` = flush).
    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32>;
    /// Pull next encoded packet (`Err(EAGAIN)` needs more frames).
    fn receive_packet(&mut self) -> Result<AVPacket, i32>;
    /// Flush internal state (avcodec_flush_buffers, AV_CODEC_CAP_ENCODER_FLUSH).
    fn flush(&mut self) {}
    fn codec_id(&self) -> i32;
    fn name(&self) -> &'static str;
}

/// Parser trait (avcodec_parser_parse2 model): splits arbitrarily chunked
/// input into packets, returning consumed bytes and the recovered packet.
pub trait Parser {
    /// Parse `data`; returns `(consumed, Option<packet>)`.
    /// Mirrors C: consumed may be 0 with a packet when buffered bytes
    /// complete a frame; packet pts/dts/size filled by the splitter.
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32>;
    fn codec_id(&self) -> i32;
}

/// Bitstream filter trait (av_bsf): packet-in/packet-out transforms with
/// optional parameter side-data (mirrors `AVBSFContext` + filter functions).
pub trait BitstreamFilter {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32>;
    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32>;
    fn flush(&mut self) {}
    fn name(&self) -> &'static str;
}

/// Global codec registry (upstream: `avcodec_register_all` iteration).
/// Rustmpeg registers decoders/encoders explicitly at startup (CLI wave);
/// the registry stores factory closures so `find_decoder(id)` matches
/// C's `avcodec_find_decoder` first-match semantics.
pub struct CodecRegistry {
    decoders: Vec<(i32, Box<dyn Fn() -> Box<dyn Decoder + Send>>)>,
    encoders: Vec<(i32, Box<dyn Fn() -> Box<dyn Encoder + Send>>)>,
}

impl CodecRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self {
            decoders: Vec::new(),
            encoders: Vec::new(),
        }
    }

    pub fn register_decoder<F>(&mut self, id: i32, factory: F)
    where
        F: Fn() -> Box<dyn Decoder + Send> + 'static,
    {
        self.decoders.push((id, Box::new(factory)));
    }

    pub fn register_encoder<F>(&mut self, id: i32, factory: F)
    where
        F: Fn() -> Box<dyn Encoder + Send> + 'static,
    {
        self.encoders.push((id, Box::new(factory)));
    }

    /// `avcodec_find_decoder` (first match; None = AVERROR_DECODER_NOT_FOUND upstream).
    pub fn find_decoder(&self, id: i32) -> Option<Box<dyn Decoder + Send>> {
        self.decoders
            .iter()
            .find(|(cid, _)| *cid == id)
            .map(|(_, f)| f())
    }

    /// `avcodec_find_encoder` (first match).
    pub fn find_encoder(&self, id: i32) -> Option<Box<dyn Encoder + Send>> {
        self.encoders
            .iter()
            .find(|(cid, _)| *cid == id)
            .map(|(_, f)| f())
    }

    /// `avcodec_find_decoder_by_name` (first match on the instance name).
    pub fn find_decoder_by_name(&self, name: &str) -> Option<Box<dyn Decoder + Send>> {
        self.decoders
            .iter()
            .map(|(_, f)| f())
            .find(|d| d.name() == name)
    }

    /// `avcodec_find_encoder_by_name` (first match on the instance name).
    pub fn find_encoder_by_name(&self, name: &str) -> Option<Box<dyn Encoder + Send>> {
        self.encoders
            .iter()
            .map(|(_, f)| f())
            .find(|e| e.name() == name)
    }
}

impl Default for CodecRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Trivial pass-through decoder used as the registry smoke-test double
/// (PCM identity decoding; real PCM codecs land in codecs-* crates).
pub struct IdentityPcmDecoder {
    par: Option<AVCodecParameters>,
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
    id: i32,
}

impl IdentityPcmDecoder {
    #[must_use]
    pub fn new(id: i32) -> Self {
        Self {
            par: None,
            queue: std::collections::VecDeque::new(),
            flushed: false,
            id,
        }
    }
}

impl Decoder for IdentityPcmDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let par = self.par.as_ref().ok_or(-22)?;
                let mut frame = AVFrame::new();
                frame.format = par.format;
                frame.nb_samples = if par.frame_size > 0 {
                    par.frame_size
                } else {
                    0
                };
                frame.sample_rate = par.sample_rate;
                frame.channels = par.ch_layout.nb_channels;
                frame.pts = pkt.pts;
                frame.time_base = pkt.time_base;
                let bps = rustmpeg_util::av_get_bytes_per_sample(par.format);
                frame.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(pkt.data()));
                frame.linesize[0] = pkt.data().len() as i32;
                if frame.nb_samples == 0 && bps > 0 && frame.channels > 0 {
                    frame.nb_samples =
                        (pkt.data().len() / (bps as usize * frame.channels.max(1) as usize)) as i32;
                }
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
                    Err(rustmpeg_util::AVERROR_EOF)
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
        self.id
    }

    fn name(&self) -> &'static str {
        "pcm_identity_test_double"
    }
}

/// Trivial pass-through encoder (frames become packets unchanged).
pub struct IdentityPcmEncoder {
    par: Option<AVCodecParameters>,
    queue: std::collections::VecDeque<AVPacket>,
    flushed: bool,
    id: i32,
}

impl IdentityPcmEncoder {
    #[must_use]
    pub fn new(id: i32) -> Self {
        Self {
            par: None,
            queue: std::collections::VecDeque::new(),
            flushed: false,
            id,
        }
    }
}

impl Encoder for IdentityPcmEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                let par = self.par.as_ref().ok_or(-22)?;
                let mut pkt = AVPacket::new(f.plane(0));
                pkt.pts = f.pts;
                pkt.time_base = par_sample_rate_tb(par);
                let st = pkt.time_base;
                let _ = st;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => {
                if self.flushed {
                    Err(rustmpeg_util::AVERROR_EOF)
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
        self.id
    }

    fn name(&self) -> &'static str {
        "pcm_identity_test_double"
    }
}

fn par_sample_rate_tb(par: &AVCodecParameters) -> rustmpeg_util::AVRational {
    if par.sample_rate > 0 {
        rustmpeg_util::AVRational::new(1, par.sample_rate)
    } else {
        rustmpeg_util::AVRational::new(0, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec_id::*;
    use crate::codec_par::ChannelLayout;
    use rustmpeg_util::*;

    #[test]
    fn send_receive_eagain_eof_semantics() {
        let mut dec = IdentityPcmDecoder::new(AV_CODEC_ID_PCM_S16LE);
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.format = AV_SAMPLE_FMT_S16;
        par.sample_rate = 48000;
        par.ch_layout = ChannelLayout::from_mask(0x1);
        dec.open(&par).unwrap();
        // no input -> EAGAIN
        assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
        let mut pkt = AVPacket::new(&[1u8, 2, 3, 4]);
        pkt.pts = 1024;
        pkt.time_base = AVRational::new(1, 48000);
        dec.send_packet(Some(&pkt)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.pts, 1024);
        assert_eq!(f.nb_samples, 2);
        assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
        dec.send_packet(None).unwrap();
        assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn registry_first_match() {
        let mut r = CodecRegistry::new();
        r.register_decoder(AV_CODEC_ID_PCM_S16LE, || {
            Box::new(IdentityPcmDecoder::new(AV_CODEC_ID_PCM_S16LE)) as Box<dyn Decoder + Send>
        });
        assert!(r.find_decoder(AV_CODEC_ID_PCM_S16LE).is_some());
        assert!(r.find_decoder(AV_CODEC_ID_H264).is_none());
        let mut e = r.find_decoder(AV_CODEC_ID_PCM_S16LE).unwrap();
        assert_eq!(e.codec_id(), AV_CODEC_ID_PCM_S16LE);
    }

    #[test]
    fn encoder_roundtrip() {
        let mut enc = IdentityPcmEncoder::new(AV_CODEC_ID_PCM_S16LE);
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.format = AV_SAMPLE_FMT_S16;
        par.sample_rate = 44100;
        enc.open(&par).unwrap();
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
        let mut frame = AVFrame::new();
        frame.buf[0] = Some(AVBuffer::from_bytes(b"abcd"));
        frame.pts = 7;
        enc.send_frame(Some(&frame)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(pkt.data(), b"abcd");
        assert_eq!(pkt.pts, 7);
        assert_eq!(pkt.time_base, AVRational::new(1, 44100));
    }
}
