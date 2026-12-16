//! Apple CAF muxer â€” port of `libavformat/cafenc.c`
//! (`codec_flags`, `samples_per_packet`, `caf_write_header`,
//! `caf_write_packet`, `caf_write_trailer`).
//!
//! The port's `AvioWrite` is write-only: `data` chunk size patching is
//! done by `patch_data_size` on the finished buffer (upstream seeks back
//! to `caf->data`). `pakt` chunks for variable-size streams are appended
//! in `write_trailer` through the same `AvioWrite` (upstream seeks to
//! EOF first, which is where we already are).
//!
//! Metadata (`info` chunk) is read from stream 0's metadata list since
//! `AVFormatContext` has no format-level dictionary in this port.

use crate::caf::{bits_per_sample, caf_codec_get_tag, chan_payload, ltag};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{OutputFormat, AVFormatContext};
use rustmpeg_util::{AVPacket, AVERROR_INVALIDDATA};

/// `CAFContext` + linear-write positions.
#[derive(Debug, Default)]
pub struct CafMuxState {
    pub data_pos: i64,
    pub total_duration: i64,
    pub frame_size: u32,
    pub pakt_len: usize,
    pub pakt_buf: Vec<u8>,
    pub started: bool,
}

/// CAF muxer.
#[derive(Debug, Default)]
pub struct CafMuxer {
    state: CafMuxState,
}

impl CafMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn wb16(io: &mut dyn AvioWrite, v: u16) -> Result<(), i32> {
        io.avio_write(&v.to_be_bytes()).map(|_| ())
    }

    fn wb32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
        io.avio_write(&v.to_be_bytes()).map(|_| ())
    }

    fn wb64(io: &mut dyn AvioWrite, v: u64) -> Result<(), i32> {
        io.avio_write(&v.to_be_bytes()).map(|_| ())
    }

    fn wl32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
        io.avio_write(&v.to_le_bytes()).map(|_| ())
    }

    fn fourcc(io: &mut dyn AvioWrite, tag: &[u8; 4]) -> Result<(), i32> {
        io.avio_write(tag).map(|_| ())
    }

    /// `codec_flags`.
    #[must_use]
    pub fn codec_flags(codec_id: i32) -> u32 {
        match codec_id {
            AV_CODEC_ID_PCM_F32BE | AV_CODEC_ID_PCM_F64BE => 1,
            AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S24LE | AV_CODEC_ID_PCM_S32LE => 2,
            AV_CODEC_ID_PCM_F32LE | AV_CODEC_ID_PCM_F64LE => 3,
            _ => 0,
        }
    }

    /// `samples_per_packet`.
    #[must_use]
    pub fn samples_per_packet(
        codec_id: i32,
        block_align: i32,
        frame_size: i32,
        sample_rate: i32,
        channels: i32,
    ) -> u32 {
        match codec_id {
            AV_CODEC_ID_PCM_S8
            | AV_CODEC_ID_PCM_S16LE
            | AV_CODEC_ID_PCM_S16BE
            | AV_CODEC_ID_PCM_S24LE
            | AV_CODEC_ID_PCM_S24BE
            | AV_CODEC_ID_PCM_S32LE
            | AV_CODEC_ID_PCM_S32BE
            | AV_CODEC_ID_PCM_F32LE
            | AV_CODEC_ID_PCM_F32BE
            | AV_CODEC_ID_PCM_F64LE
            | AV_CODEC_ID_PCM_F64BE
            | AV_CODEC_ID_PCM_ALAW
            | AV_CODEC_ID_PCM_MULAW => 1,
            AV_CODEC_ID_MACE3 | AV_CODEC_ID_MACE6 => 6,
            AV_CODEC_ID_ADPCM_IMA_QT => 64,
            AV_CODEC_ID_AMR_NB
            | AV_CODEC_ID_GSM
            | AV_CODEC_ID_ILBC
            | AV_CODEC_ID_QCELP => 160,
            AV_CODEC_ID_GSM_MS => 320,
            AV_CODEC_ID_MP1 => 384,
            AV_CODEC_ID_OPUS => {
                if sample_rate > 0 {
                    (frame_size * 48000 / sample_rate) as u32
                } else {
                    0
                }
            }
            AV_CODEC_ID_MP2 | AV_CODEC_ID_MP3 => 1152,
            AV_CODEC_ID_AC3 => 1536,
            AV_CODEC_ID_QDM2 | AV_CODEC_ID_QDMC => (2048 * channels) as u32,
            AV_CODEC_ID_ALAC => 4096,
            AV_CODEC_ID_ADPCM_IMA_WAV => {
                if channels > 0 {
                    (((block_align - 4 * channels) * 8) / (4 * channels) + 1) as u32
                } else {
                    0
                }
            }
            AV_CODEC_ID_ADPCM_MS => {
                if channels > 0 {
                    (((block_align - 7 * channels) * 2) / channels + 2) as u32
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    /// `put_variable_length_num` (MPEG-4 descriptor length writer).
    fn put_varlen(out: &mut Vec<u8>, num: u32) {
        for j in (1..=4).rev() {
            let top = num >> (j * 7);
            if top != 0 {
                out.push((top | 128) as u8);
            }
        }
        out.push((num & 127) as u8);
    }

    /// Patch the `data` chunk size after the file is complete
    /// (upstream `caf_write_trailer` seek-back).
    pub fn patch_data_size(&self, buf: &mut [u8]) {
        if !self.state.started {
            return;
        }
        let file_size = buf.len() as i64;
        let v = (file_size - self.state.data_pos - 8) as u64;
        let p = self.state.data_pos as usize;
        if p + 8 <= buf.len() {
            buf[p..p + 8].copy_from_slice(&v.to_be_bytes());
        }
    }
}

impl OutputFormat for CafMuxer {
    fn name(&self) -> &'static str {
        "caf"
    }

    fn long_name(&self) -> &'static str {
        "Apple CAF (Core Audio Format)"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(-22);
        }
        let idx = 0usize;
        let codec_id = ctx.streams[idx].codecpar.codec_id;
        let codec_tag = caf_codec_get_tag(codec_id).ok_or(AVERROR_INVALIDDATA)?;
        if codec_id == AV_CODEC_ID_AAC || codec_id == AV_CODEC_ID_OPUS {
            return Err(-0x3f5b_a3a1);
        }
        let mut sample_rate = ctx.streams[idx].codecpar.sample_rate;
        let block_align = ctx.streams[idx].codecpar.block_align;
        let par_frame_size = ctx.streams[idx].codecpar.frame_size;
        let channels = ctx.streams[idx].codecpar.ch_layout.nb_channels;
        let mask = ctx.streams[idx].codecpar.ch_layout.mask;
        let extradata = ctx.streams[idx].codecpar.extradata.clone();
        let metadata = ctx.streams[idx].metadata.clone();

        let mut frame_size = par_frame_size;
        if codec_id != AV_CODEC_ID_MP3 || frame_size != 576 {
            frame_size = Self::samples_per_packet(codec_id, block_align, par_frame_size, sample_rate, channels)
                as i32;
        }
        self.state.frame_size = frame_size as u32;
        if codec_id == AV_CODEC_ID_OPUS {
            sample_rate = 48000;
        }

        Self::fourcc(io, b"caff")?;
        Self::wb16(io, 1)?;
        Self::wb16(io, 0)?;

        Self::fourcc(io, b"desc")?;
        Self::wb64(io, 32)?;
        Self::wb64(io, (f64::from(sample_rate)).to_bits())?;
        Self::wl32(io, codec_tag)?;
        Self::wb32(io, Self::codec_flags(codec_id))?;
        Self::wb32(io, block_align as u32)?;
        Self::wb32(io, frame_size as u32)?;
        Self::wb32(io, channels as u32)?;
        Self::wb32(io, bits_per_sample(codec_id) as u32)?;

        // ff_mov_write_chan is always emitted when the layout has a mask
        // (upstream checks order == NATIVE; this port's ChannelLayout is
        // always native when a mask is set).
        if mask != 0 {
            Self::fourcc(io, b"chan")?;
            Self::wb64(io, 12)?;
            io.avio_write(&chan_payload(mask))?;
        }

        match codec_id {
            AV_CODEC_ID_ALAC => {
                Self::fourcc(io, b"kuki")?;
                Self::wb64(io, 12 + extradata.len() as u64)?;
                io.avio_write(b"\0\0\0\x0cfrmaalac")?;
                io.avio_write(&extradata)?;
            }
            AV_CODEC_ID_AMR_NB => {
                Self::fourcc(io, b"kuki")?;
                Self::wb64(io, 29)?;
                io.avio_write(b"\0\0\0\x0cfrmasamr")?;
                Self::wb32(io, 0x11)?;
                io.avio_write(b"samrFFMP")?;
                io.avio_write(&[0])?;
                Self::wb16(io, 0x81FF)?;
                io.avio_write(&[0x00, 0x01])?;
            }
            AV_CODEC_ID_QDM2 | AV_CODEC_ID_QDMC => {
                Self::fourcc(io, b"kuki")?;
                Self::wb64(io, extradata.len() as u64)?;
                io.avio_write(&extradata)?;
            }
            _ => {}
        }

        if !metadata.is_empty() {
            Self::fourcc(io, b"info")?;
            let mut chunk_size: u64 = 0;
            for (k, v) in &metadata {
                chunk_size += (k.len() + v.len() + 2) as u64;
            }
            Self::wb64(io, chunk_size + 4)?;
            Self::wb32(io, metadata.len() as u32)?;
            for (k, v) in &metadata {
                io.avio_write(k.as_bytes())?;
                io.avio_write(&[0])?;
                io.avio_write(v.as_bytes())?;
                io.avio_write(&[0])?;
            }
        }

        Self::fourcc(io, b"data")?;
        self.state.data_pos = io.avio_tell();
        Self::wb64(io, u64::MAX)?;
        Self::wb32(io, 0)?;
        self.state.total_duration = 0;
        self.state.pakt_len = 0;
        self.state.pakt_buf.clear();
        self.state.started = true;
        let _ = ltag;
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let st = ctx.streams.first_mut().ok_or(-22)?;
        if st.codecpar.block_align == 0 || self.state.frame_size == 0 {
            // Variable size/duration: accumulate pakt entries in memory
            // as (size, duration) varints; write_trailer emits the chunk.
            let mut buf = Vec::with_capacity(10);
            if st.codecpar.block_align == 0 {
                Self::put_varlen(&mut buf, pkt.size() as u32);
            }
            if self.state.frame_size == 0 {
                Self::put_varlen(&mut buf, pkt.duration as u32);
            }
            self.state.pakt_len += buf.len();
            // store varints in stream's unused nb_frames? Use private vec.
            self.state.pakt_buf.extend_from_slice(&buf);
        }
        self.state.total_duration += pkt.duration;
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let (block_align, initial_padding) = ctx
            .streams
            .first()
            .map(|s| (s.codecpar.block_align, s.codecpar.initial_padding))
            .unwrap_or((0, 0));
        let nb_frames = ctx.streams.first().map(|s| s.nb_frames).unwrap_or(0);
        let packets = if block_align == 0 || self.state.frame_size == 0 {
            nb_frames
        } else {
            0
        };
        let mut valid_frames = if self.state.frame_size != 0 {
            nb_frames * i64::from(self.state.frame_size)
        } else {
            self.state.total_duration
        };
        let remainder_frames = if valid_frames > self.state.total_duration {
            (valid_frames - self.state.total_duration) as u32
        } else {
            0
        };
        if block_align == 0 || self.state.frame_size == 0 || initial_padding != 0 || remainder_frames != 0 {
            valid_frames -= i64::from(initial_padding);
            valid_frames -= i64::from(remainder_frames);
            Self::fourcc(io, b"pakt")?;
            Self::wb64(io, 24 + self.state.pakt_buf.len() as u64)?;
            Self::wb64(io, packets as u64)?;
            Self::wb64(io, valid_frames as u64)?;
            Self::wb32(io, initial_padding as u32)?;
            Self::wb32(io, remainder_frames)?;
            io.avio_write(&self.state.pakt_buf)?;
        }
        io.avio_flush()?;
        Ok(())
    }
}

impl CafMuxer {
    /// Buffered `pakt` varint entries for variable-size streams.
    #[must_use]
    pub fn pakt_buf(&self) -> &[u8] {
        &self.state.pakt_buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caf::layout_masks;
    use crate::demux::CafDemuxer;
    use rustmpeg_codec_core::codec_par::{ChannelLayout, AVCodecParameters};
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::InputFormat;

    #[test]
    fn mux_pcm16_be_layout() {
        let mut io = MemoryIo::new_writable();
        let mut mux = CafMuxer::new();
        let mut ctx = AVFormatContext::new("out.caf");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16BE);
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout = ChannelLayout {
                mask: layout_masks::MONO,
                nb_channels: 1,
            };
            st.codecpar.block_align = 2;
            st.codecpar.bits_per_coded_sample = 16;
        }
        mux.write_header(&mut ctx, &mut io).unwrap();
        let payload = [0u8, 1, 255, 254, 0, 3, 255, 252];
        let mut pkt = AVPacket::new(&payload);
        pkt.duration = 4;
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        mux.patch_data_size(&mut bytes);
        assert_eq!(&bytes[0..4], b"caff");
        assert_eq!(bytes.len(), 8 + 12 + 32 + 12 + 12 + 16 + 8);
        // round-trip demux
        let mut d = CafDemuxer::new();
        let mut dctx = AVFormatContext::new("x.caf");
        let mut dio = MemoryIo::from_slice(&bytes);
        d.read_header(&mut dctx, &mut dio).unwrap();
        assert_eq!(dctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PCM_S16BE);
        assert_eq!(dctx.streams[0].codecpar.sample_rate, 8000);
        assert_eq!(dctx.streams[0].nb_frames, 4);
        let p = d.read_packet(&mut dctx, &mut dio).unwrap();
        assert_eq!(p.data(), &payload[..]);
        assert_eq!(p.duration, 4);
        assert_eq!(d.read_packet(&mut dctx, &mut dio).unwrap_err(), rustmpeg_util::AVERROR_EOF);
    }

    #[test]
    fn mux_with_metadata_info() {
        let mut io = MemoryIo::new_writable();
        let mut mux = CafMuxer::new();
        let mut ctx = AVFormatContext::new("out.caf");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout = ChannelLayout {
                mask: layout_masks::STEREO,
                nb_channels: 2,
            };
            st.codecpar.block_align = 4;
            st.metadata.push(("encoder".into(), "test".into()));
        }
        mux.write_header(&mut ctx, &mut io).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        mux.patch_data_size(&mut bytes);
        assert!(bytes.windows(4).any(|w| w == b"info"));
        let info_pos = bytes.windows(4).position(|w| w == b"info").unwrap();
        // info chunk: 'info' + 8-byte size + 4-byte count + "encoder\0test\0"
        // chunk_size counts key+value+2 per entry = 7+4+2 = 13, +4 count = 17
        assert_eq!(u64::from_be_bytes(bytes[info_pos + 4..info_pos + 12].try_into().unwrap()), 4 + 7 + 4 + 2);
        assert_eq!(u32::from_be_bytes(bytes[info_pos + 12..info_pos + 16].try_into().unwrap()), 1);
        assert_eq!(&bytes[info_pos + 16..info_pos + 29], b"encoder\0test\0");
        let _ = mux.pakt_buf();
    }
}
