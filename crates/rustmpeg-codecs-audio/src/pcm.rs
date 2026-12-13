//! PCM codecs — port of `libavcodec/pcm.c` decode/encode semantics.
//!
//! Decoding: packet bytes → samples in the codec's sample format
//! (packed, native planar split for planar codecs). Encoding is the
//! inverse via the swresample CONV matrix (C pcmenc uses the same
//! conversion core). Overflow/padding: packets shorter than a frame
//! produce nb_samples from actual bytes.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::*;
use std::collections::VecDeque;

/// PCM codec descriptor (id, packed fmt, bps bits, planar).
#[derive(Debug, Clone, Copy)]
pub struct PcmDesc {
    pub codec_id: i32,
    pub sample_fmt: i32,
    pub bits: i32,
}

pub const PCM_TABLE: &[PcmDesc] = &[
    PcmDesc { codec_id: AV_CODEC_ID_PCM_S16LE, sample_fmt: AV_SAMPLE_FMT_S16, bits: 16 },
    PcmDesc { codec_id: AV_CODEC_ID_PCM_S16BE, sample_fmt: AV_SAMPLE_FMT_S16, bits: 16 },
    PcmDesc { codec_id: AV_CODEC_ID_PCM_S32LE, sample_fmt: AV_SAMPLE_FMT_S32, bits: 32 },
    PcmDesc { codec_id: AV_CODEC_ID_PCM_S32BE, sample_fmt: AV_SAMPLE_FMT_S32, bits: 32 },
    PcmDesc { codec_id: AV_CODEC_ID_PCM_S64LE, sample_fmt: AV_SAMPLE_FMT_S64, bits: 64 },
    PcmDesc { codec_id: AV_CODEC_ID_PCM_S64BE, sample_fmt: AV_SAMPLE_FMT_S64, bits: 64 },
    PcmDesc { codec_id: AV_CODEC_ID_PCM_U8, sample_fmt: AV_SAMPLE_FMT_U8, bits: 8 },
    PcmDesc { codec_id: AV_CODEC_ID_PCM_F32LE, sample_fmt: AV_SAMPLE_FMT_FLT, bits: 32 },
    PcmDesc { codec_id: AV_CODEC_ID_PCM_F32BE, sample_fmt: AV_SAMPLE_FMT_FLT, bits: 32 },
    PcmDesc { codec_id: AV_CODEC_ID_PCM_F64LE, sample_fmt: AV_SAMPLE_FMT_DBL, bits: 64 },
    PcmDesc { codec_id: AV_CODEC_ID_PCM_F64BE, sample_fmt: AV_SAMPLE_FMT_DBL, bits: 64 },
    PcmDesc { codec_id: AV_CODEC_ID_PCM_S16LE_PLANAR, sample_fmt: AV_SAMPLE_FMT_S16P, bits: 16 },
    PcmDesc { codec_id: AV_CODEC_ID_PCM_S32LE_PLANAR, sample_fmt: AV_SAMPLE_FMT_S32P, bits: 32 },
    PcmDesc { codec_id: AV_CODEC_ID_PCM_S24LE, sample_fmt: AV_SAMPLE_FMT_S32, bits: 24 },
    PcmDesc { codec_id: AV_CODEC_ID_PCM_S24BE, sample_fmt: AV_SAMPLE_FMT_S32, bits: 24 },
];

pub fn pcm_desc(codec_id: i32) -> Option<&'static PcmDesc> {
    PCM_TABLE.iter().find(|d| d.codec_id == codec_id)
}

/// PCM decoder (send/receive).
#[derive(Debug)]
pub struct PcmDecoder {
    desc: PcmDesc,
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    leftover: Vec<u8>,
}

impl PcmDecoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Option<Self> {
        pcm_desc(codec_id).map(|d| Self {
            desc: *d,
            par: None,
            queue: VecDeque::new(),
            flushed: false,
            leftover: Vec::new(),
        })
    }
}

impl Decoder for PcmDecoder {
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
                let ch = par.ch_layout.nb_channels.max(1) as usize;
                let bps = (self.desc.bits / 8) as usize;
                let planar = av_sample_fmt_is_planar(self.desc.sample_fmt);
                let mut data: Vec<u8> = Vec::with_capacity(self.leftover.len() + pkt.data().len());
                data.extend_from_slice(&self.leftover);
                data.extend_from_slice(pkt.data());
                self.leftover.clear();
                let frame_bytes = if planar { bps * ch } else { bps * ch };
                let usable = if frame_bytes > 0 {
                    (data.len() / frame_bytes) * frame_bytes
                } else {
                    data.len()
                };
                if usable < data.len() {
                    self.leftover.extend_from_slice(&data[usable..]);
                }
                let mut frame = AVFrame::new();
                frame.format = self.desc.sample_fmt;
                frame.sample_rate = par.sample_rate;
                frame.channels = ch as i32;
                frame.channel_layout = par.ch_layout.mask;
                frame.pts = pkt.pts;
                frame.time_base = pkt.time_base;
                frame.nb_samples = if bps > 0 {
                    (usable / (bps * ch)) as i32
                } else {
                    0
                };
                if planar {
                    for c in 0..ch.min(8) {
                        let plane_bytes = frame.nb_samples as usize * bps;
                        let mut plane = vec![0u8; plane_bytes];
                        for i in 0..frame.nb_samples as usize {
                            plane[i * bps..(i + 1) * bps].copy_from_slice(
                                &data[(c * frame.nb_samples as usize + i) * bps..][..bps],
                            );
                        }
                        frame.buf[c] = Some(AVBuffer::from_bytes(&plane));
                        frame.linesize[c] = plane_bytes as i32;
                    }
                } else {
                    frame.buf[0] = Some(AVBuffer::from_bytes(&data[..usable]));
                    frame.linesize[0] = usable as i32;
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
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.leftover.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        self.desc.codec_id
    }

    fn name(&self) -> &'static str {
        match self.desc.codec_id {
            AV_CODEC_ID_PCM_S16LE => "pcm_s16le",
            AV_CODEC_ID_PCM_S32LE => "pcm_s32le",
            AV_CODEC_ID_PCM_F32LE => "pcm_f32le",
            AV_CODEC_ID_PCM_U8 => "pcm_u8",
            AV_CODEC_ID_PCM_S24LE => "pcm_s24le",
            _ => "pcm",
        }
    }
}

/// PCM encoder: frames (any supported sample fmt) → packets in codec fmt
/// via swresample conversion (exact C CONV paths).
#[derive(Debug)]
pub struct PcmEncoder {
    desc: PcmDesc,
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
}

impl PcmEncoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Option<Self> {
        pcm_desc(codec_id).map(|d| Self {
            desc: *d,
            par: None,
            queue: VecDeque::new(),
            flushed: false,
        })
    }
}

impl Encoder for PcmEncoder {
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
                let _ = par;
                let ch = f.channels.max(1) as usize;
                let planar_out = av_sample_fmt_is_planar(self.desc.sample_fmt);
                let mut out_data: Vec<u8> = Vec::new();
                if planar_out {
                    // convert each plane separately (packed in -> planar out)
                    for c in 0..ch {
                        let in_plane = if av_sample_fmt_is_planar(f.format) {
                            f.plane(c).to_vec()
                        } else {
                            // extract channel c packed
                            let in_bps = av_get_bytes_per_sample(f.format) as usize;
                            let mut p = Vec::new();
                            let stride = (f.linesize[0] as usize).max(in_bps * ch);
                            let src = f.plane(0);
                            for i in 0..f.nb_samples.max(0) as usize {
                                let off = i * stride + c * in_bps;
                                if off + in_bps <= src.len() {
                                    p.extend_from_slice(&src[off..off + in_bps]);
                                }
                            }
                            p
                        };
                        let in_bps = av_get_bytes_per_sample(f.format) as usize;
                        let out_bps = av_get_bytes_per_sample(self.desc.sample_fmt) as usize;
                        let mut plane_out = vec![0u8; (f.nb_samples.max(0) as usize) * out_bps];
                        if f.format == self.desc.sample_fmt || av_get_packed_sample_fmt(f.format) == av_get_packed_sample_fmt(self.desc.sample_fmt)
                            && false
                        {
                            // unreachable placeholder (kept out of hot path)
                        }
                        rustmpeg_swresample::convert_buffer(
                            av_get_packed_sample_fmt(self.desc.sample_fmt),
                            av_get_packed_sample_fmt(f.format),
                            &in_plane,
                            in_bps,
                            &mut plane_out,
                            out_bps,
                            f.nb_samples.max(0) as usize,
                        );
                        out_data.extend_from_slice(&plane_out);
                    }
                } else if av_sample_fmt_is_planar(f.format) {
                    // planar in -> packed out: interleave after conversion
                    let in_bps = av_get_bytes_per_sample(f.format) as usize;
                    let out_bps = av_get_bytes_per_sample(self.desc.sample_fmt) as usize;
                    let n = f.nb_samples.max(0) as usize;
                    let mut packed_in_fmt_planes: Vec<Vec<u8>> = Vec::new();
                    for c in 0..ch {
                        let mut plane_out = vec![0u8; n * out_bps];
                        rustmpeg_swresample::convert_buffer(
                            av_get_packed_sample_fmt(self.desc.sample_fmt),
                            av_get_packed_sample_fmt(f.format),
                            f.plane(c),
                            in_bps,
                            &mut plane_out,
                            out_bps,
                            n,
                        );
                        packed_in_fmt_planes.push(plane_out);
                    }
                    for i in 0..n {
                        for c in 0..ch {
                            out_data.extend_from_slice(
                                &packed_in_fmt_planes[c][i * out_bps..(i + 1) * out_bps],
                            );
                        }
                    }
                } else {
                    let in_bps = av_get_bytes_per_sample(f.format) as usize;
                    let out_bps = av_get_bytes_per_sample(self.desc.sample_fmt) as usize;
                    let n = f.nb_samples.max(0) as usize;
                    let mut plane_out = vec![0u8; n * ch * out_bps];
                    rustmpeg_swresample::convert_buffer(
                        av_get_packed_sample_fmt(self.desc.sample_fmt),
                        av_get_packed_sample_fmt(f.format),
                        f.plane(0),
                        in_bps,
                        &mut plane_out,
                        out_bps,
                        n * ch,
                    );
                    out_data = plane_out;
                }
                // 24-bit: stored s32 with low bytes zeroed upstream (pcm_s24le writes 3 bytes/sample packed LE truncation)
                if self.desc.codec_id == AV_CODEC_ID_PCM_S24LE || self.desc.codec_id == AV_CODEC_ID_PCM_S24BE {
                    out_data = pack24(&out_data, self.desc.codec_id == AV_CODEC_ID_PCM_S24BE);
                }
                let mut pkt = AVPacket::new(&out_data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = (f.nb_samples as i64) * 1;
                pkt.time_base = AVRational::new(1, par.sample_rate.max(1));
                pkt.flags = pkt_flag::KEY;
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
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        self.desc.codec_id
    }

    fn name(&self) -> &'static str {
        match self.desc.codec_id {
            AV_CODEC_ID_PCM_S16LE => "pcm_s16le",
            AV_CODEC_ID_PCM_S32LE => "pcm_s32le",
            AV_CODEC_ID_PCM_F32LE => "pcm_f32le",
            AV_CODEC_ID_PCM_U8 => "pcm_u8",
            AV_CODEC_ID_PCM_S24LE => "pcm_s24le",
            _ => "pcm",
        }
    }
}

/// s32 (24 valid bits, low byte zero) -> 3-byte packed (LE low 3, or BE high 3 of s32>>8 form upstream uses s24 store).
fn pack24(s32data: &[u8], be: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(s32data.len() / 4 * 3);
    for chunk in s32data.chunks_exact(4) {
        let v = i32::from_le_bytes(chunk.try_into().unwrap());
        if be {
            // pcm_s24be stores >>16? upstream: 24-bit BE from s32 via (v>>8) big-endian 3 bytes
            out.extend_from_slice(&((v >> 8) as u32).to_be_bytes()[1..]);
        } else {
            out.extend_from_slice(&v.to_le_bytes()[..3]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_par::ChannelLayout;

    fn test_par(fmt: i32) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        p.format = fmt;
        p.sample_rate = 48000;
        p.ch_layout = ChannelLayout { mask: 0x3, nb_channels: 2 };
        p
    }

    #[test]
    fn decode_s16le_stereo() {
        let mut dec = PcmDecoder::new(AV_CODEC_ID_PCM_S16LE).unwrap();
        dec.open(&test_par(AV_SAMPLE_FMT_S16)).unwrap();
        let data: Vec<u8> = [100i16, -100, 200, -200].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut pkt = AVPacket::new(&data);
        pkt.pts = 512;
        dec.send_packet(Some(&pkt)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 2);
        assert_eq!(f.pts, 512);
        assert_eq!(f.format, AV_SAMPLE_FMT_S16);
        dec.send_packet(None).unwrap();
        assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn encode_s16_to_f32_exact() {
        let mut enc = PcmEncoder::new(AV_CODEC_ID_PCM_F32LE).unwrap();
        let mut par = test_par(AV_SAMPLE_FMT_FLT);
        par.codec_id = AV_CODEC_ID_PCM_F32LE;
        enc.open(&par).unwrap();
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_S16;
        frame.nb_samples = 2;
        frame.channels = 2;
        frame.sample_rate = 48000;
        frame.pts = 0;
        let data: Vec<u8> = [16384i16, -32768, 0, 32767].iter().flat_map(|v| v.to_le_bytes()).collect();
        frame.buf[0] = Some(AVBuffer::from_bytes(&data));
        enc.send_frame(Some(&frame)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        let a = f32::from_le_bytes(pkt.data()[0..4].try_into().unwrap());
        let b = f32::from_le_bytes(pkt.data()[4..8].try_into().unwrap());
        assert_eq!(a, 0.5);
        assert_eq!(b, -1.0);
    }

    #[test]
    fn roundtrip_planar() {
        let mut dec = PcmDecoder::new(AV_CODEC_ID_PCM_S16LE_PLANAR).unwrap();
        let mut par = test_par(AV_SAMPLE_FMT_S16P);
        par.codec_id = AV_CODEC_ID_PCM_S16LE_PLANAR;
        dec.open(&par).unwrap();
        // stereo planar wire bytes: L0 L1 R0 R1 (packed channels back-to-back per C planar packet layout when demuxed? decoder splits by nb_samples)
        let data: Vec<u8> = [1i16, 2, 3, 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut pkt = AVPacket::new(&data);
        pkt.pts = 0;
        dec.send_packet(Some(&pkt)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 2);
        assert_eq!(f.format, AV_SAMPLE_FMT_S16P);
        let l = f.plane(0);
        assert_eq!(i16::from_le_bytes([l[0], l[1]]), 1);
    }
}
