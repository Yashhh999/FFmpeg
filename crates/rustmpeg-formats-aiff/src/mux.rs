//! AIFF / AIFF-C muxer — port of `libavformat/aiffenc.c`
//! (`aiff_write_header`, `aiff_write_packet`, `aiff_write_trailer`).
//!
//! The port's `AvioWrite` trait is write-only (no seek). Header/trailer
//! capture linear offsets; `patch_sizes` applies upstream's three
//! seek-back fixups (FORM size, COMM frame count, SSND size) to the
//! finished buffer.
//!
//! Scope notes:
//! - `write_id3v2`/picture APIC queuing is not implemented (option
//!   default is off; no ID3v2 writer exists in this workspace yet).
//! - Format metadata (`title`, `author`, `copyright`, `comment`) is read
//!   from the audio stream's metadata list because `AVFormatContext` has
//!   no format-level dictionary in this port.
//! - `CHAN` is emitted for >2 channels using the native layout mask,
//!   matching `ff_mov_write_chan`.

use crate::aiff::{aiff_codec_get_tag, bits_per_sample, chan_payload, tag, TAG_NONE};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{OutputFormat, AVFormatContext};
use rustmpeg_util::intreadwrite::{av_wb16, av_wb32, av_wb64, av_wl32};
use rustmpeg_util::{AVPacket, AVRational};

const TAG_QDM2: u32 = tag(b'Q', b'D', b'M', b'2');
const TAG_QCELP: u32 = tag(b'Q', b'c', b'l', b'p');

/// `AIFFOutputContext` + linear-write positions.
#[derive(Debug, Default)]
pub struct AiffMuxState {
    pub form_pos: i64,
    pub frames_pos: i64,
    pub ssnd_pos: i64,
    pub audio_stream_idx: usize,
    pub block_align: i32,
    pub data_size: Option<i64>,
    pub started: bool,
}

/// AIFF / AIFF-C muxer.
#[derive(Debug, Default)]
pub struct AiffMuxer {
    state: AiffMuxState,
}

impl AiffMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn fourcc(io: &mut dyn AvioWrite, tag: &[u8; 4]) -> Result<(), i32> {
        io.avio_write(tag).map(|_| ())
    }

    fn wb16(io: &mut dyn AvioWrite, v: u16) -> Result<(), i32> {
        let mut b = [0u8; 2];
        av_wb16(&mut b, v);
        io.avio_write(&b).map(|_| ())
    }

    fn wb32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
        let mut b = [0u8; 4];
        av_wb32(&mut b, v);
        io.avio_write(&b).map(|_| ())
    }

    fn wb64(io: &mut dyn AvioWrite, v: u64) -> Result<(), i32> {
        let mut b = [0u8; 8];
        av_wb64(&mut b, v);
        io.avio_write(&b).map(|_| ())
    }

    fn wl32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
        let mut b = [0u8; 4];
        av_wl32(&mut b, v);
        io.avio_write(&b).map(|_| ())
    }

    /// `put_meta`: metadata chunks are zero-padded to an even length.
    fn put_meta(
        io: &mut dyn AvioWrite,
        metadata: &[(String, String)],
        key: &str,
        id: &[u8; 4],
    ) -> Result<(), i32> {
        let value = metadata
            .iter()
            .find(|(k, _)| k == key)
            .or_else(|| metadata.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)))
            .map(|(_, v)| v.as_str());
        if let Some(value) = value {
            let bytes = value.as_bytes();
            let size = (bytes.len() + 1) & !1; // FFALIGN(strlen, 2)
            Self::fourcc(io, id)?;
            Self::wb32(io, size as u32)?;
            io.avio_write(bytes)?;
            if bytes.len() & 1 != 0 {
                io.avio_write(&[0u8])?;
            }
        }
        Ok(())
    }

    fn audio_metadata(ctx: &AVFormatContext, idx: usize) -> Vec<(String, String)> {
        ctx.streams
            .get(idx)
            .map(|s| s.metadata.clone())
            .unwrap_or_default()
    }

    /// Apply the three trailer seek-back fixups to a finished buffer.
    pub fn patch_sizes(&self, buf: &mut [u8]) {
        if !self.state.started {
            return;
        }
        let file_size = buf.len() as i64;
        let data_size = self.state.data_size.unwrap_or(file_size);
        let put = |buf: &mut [u8], pos: i64, v: u32| {
            if pos >= 0 && (pos as usize) + 4 <= buf.len() {
                let p = pos as usize;
                av_wb32(&mut buf[p..p + 4], v);
            }
        };
        put(
            buf,
            self.state.form_pos,
            (file_size - self.state.form_pos - 4) as u32,
        );
        if self.state.block_align > 0 {
            let frames = (data_size - self.state.ssnd_pos - 12) / i64::from(self.state.block_align);
            put(buf, self.state.frames_pos, frames as u32);
        }
        put(
            buf,
            self.state.ssnd_pos,
            (data_size - self.state.ssnd_pos - 4) as u32,
        );
    }
}

impl OutputFormat for AiffMuxer {
    fn name(&self) -> &'static str {
        "aiff"
    }

    fn long_name(&self) -> &'static str {
        "Audio IFF"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(-22);
        }
        let mut audio_idx: Option<usize> = None;
        for (i, st) in ctx.streams.iter().enumerate() {
            if audio_idx.is_none() && st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
                audio_idx = Some(i);
            } else if st.codecpar.codec_type != AVMEDIA_TYPE_VIDEO {
                return Err(-22);
            }
        }
        let idx = audio_idx.ok_or(-22)?;
        if ctx.streams[idx].codecpar.codec_tag == 0 {
            // fftools populates codec_tag from the muxer's tag list before
            // write_header; mirror that for standalone callers.
            let codec_id = ctx.streams[idx].codecpar.codec_id;
            match aiff_codec_get_tag(codec_id) {
                Some(t) => ctx.streams[idx].codecpar.codec_tag = t,
                None => return Err(-22),
            }
        }
        if ctx.streams[idx].codecpar.codec_tag == 0 {
            return Err(-22);
        }
        let aifc = ctx.streams[idx].codecpar.codec_tag != TAG_NONE;
        let metadata = Self::audio_metadata(ctx, idx);
        let sample_rate_i32 = ctx.streams[idx].codecpar.sample_rate;
        let channels_i32 = ctx.streams[idx].codecpar.ch_layout.nb_channels;
        let mask = ctx.streams[idx].codecpar.ch_layout.mask;
        let codec_tag = ctx.streams[idx].codecpar.codec_tag;
        let extradata = ctx.streams[idx].codecpar.extradata.clone();

        // FORM AIFF header.
        Self::fourcc(io, b"FORM")?;
        self.state.form_pos = io.avio_tell();
        Self::wb32(io, 0)?;
        Self::fourcc(io, if aifc { b"AIFC" } else { b"AIFF" })?;

        if aifc {
            if ctx.streams[idx].codecpar.block_align == 0 {
                return Err(-22);
            }
            Self::fourcc(io, b"FVER")?;
            Self::wb32(io, 4)?;
            Self::wb32(io, 0xA280_5140)?;
        }

        Self::put_meta(io, &metadata, "title", b"NAME")?;
        Self::put_meta(io, &metadata, "author", b"AUTH")?;
        Self::put_meta(io, &metadata, "copyright", b"(c) ")?;
        Self::put_meta(io, &metadata, "comment", b"ANNO")?;

        // COMM chunk.
        Self::fourcc(io, b"COMM")?;
        Self::wb32(io, if aifc { 24 } else { 18 })?;
        Self::wb16(io, channels_i32 as u16)?;
        self.state.frames_pos = io.avio_tell();
        Self::wb32(io, 0)?;

        {
            let par = &mut ctx.streams[idx].codecpar;
            if par.bits_per_coded_sample == 0 {
                par.bits_per_coded_sample = bits_per_sample(par.codec_id);
            }
            if par.bits_per_coded_sample == 0 {
                return Err(-22);
            }
            if par.block_align == 0 {
                par.block_align =
                    (par.bits_per_coded_sample.wrapping_mul(par.ch_layout.nb_channels)) >> 3;
            }
            let bits = par.bits_per_coded_sample;
            Self::wb16(io, bits as u16)?;
            let double_bits = f64::from(sample_rate_i32).to_bits();
            let exp = ((double_bits >> 52) as u16).wrapping_add(16383 - 1023);
            Self::wb16(io, exp)?;
            Self::wb64(io, (1u64 << 63) | (double_bits << 11))?;
            self.state.block_align = par.block_align;
        }

        if aifc {
            Self::wl32(io, codec_tag)?;
            Self::wb16(io, 0)?;
        }

        if (codec_tag == TAG_QDM2 || codec_tag == TAG_QCELP) && !extradata.is_empty() {
            Self::fourcc(io, b"wave")?;
            Self::wb32(io, extradata.len() as u32)?;
            io.avio_write(&extradata)?;
        }

        if channels_i32 > 2 {
            Self::fourcc(io, b"CHAN")?;
            Self::wb32(io, 12)?;
            let p = chan_payload(mask);
            io.avio_write(&p)?;
        }

        // SSND chunk.
        Self::fourcc(io, b"SSND")?;
        self.state.ssnd_pos = io.avio_tell();
        Self::wb32(io, 0)?; // patched at trailer
        Self::wb32(io, 0)?; // data offset
        Self::wb32(io, 0)?; // block size

        let sr = ctx.streams[idx].codecpar.sample_rate;
        ctx.streams[idx].time_base = AVRational::new(1, sr);
        self.state.audio_stream_idx = idx;
        self.state.data_size = None;
        self.state.started = true;
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if pkt.stream_index as usize == self.state.audio_stream_idx {
            io.avio_write(pkt.data())?;
        } else if let Some(st) = ctx.streams.get_mut(pkt.stream_index.max(0) as usize) {
            // Picture packets are only used by ID3v2 APIC writing; count
            // them like upstream's nb_frames guard.
            st.nb_frames += 1;
        }
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let data_size = io.avio_tell();
        if data_size & 1 != 0 {
            io.avio_write(&[0u8])?;
        }
        self.state.data_size = Some(data_size);
        io.avio_flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aiff::aiff_codec_get_tag;
    use crate::aiff::layout_masks;
    use crate::demux::AiffDemuxer;
    use rustmpeg_codec_core::codec_par::{ChannelLayout, AVCodecParameters};
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::InputFormat;

    #[test]
    fn mux_known_header_layout() {
        let mut io = MemoryIo::new_writable();
        let mut mux = AiffMuxer::new();
        let mut ctx = AVFormatContext::new("out.aiff");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16BE);
            st.codecpar.codec_tag = aiff_codec_get_tag(AV_CODEC_ID_PCM_S16BE).unwrap();
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout = ChannelLayout {
                mask: layout_masks::MONO,
                nb_channels: 1,
            };
            st.codecpar.bits_per_coded_sample = 16;
        }
        mux.write_header(&mut ctx, &mut io).unwrap();
        let payload = [0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06];
        let mut pkt = AVPacket::new(&payload);
        pkt.pts = 0;
        pkt.duration = 3;
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        mux.patch_sizes(&mut bytes);
        // FORM size, COMM frames=3, SSND size=8+6
        assert_eq!(&bytes[0..4], b"FORM");
        assert_eq!(u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize, bytes.len() - 8);
        assert_eq!(&bytes[8..12], b"AIFF");
        assert_eq!(&bytes[12..16], b"COMM");
        assert_eq!(u32::from_be_bytes(bytes[16..20].try_into().unwrap()), 18);
        assert_eq!(&bytes[38..42], b"SSND");
        assert_eq!(u32::from_be_bytes(bytes[42..46].try_into().unwrap()), 14);
        // 38 bytes before SSND + 16-byte SSND header + 6 sample bytes (even)
        assert_eq!(bytes.len(), 38 + 16 + 6);
        // round-trip header parameters
        let mut d = AiffDemuxer::new();
        let mut dctx = AVFormatContext::new("x.aiff");
        let mut dio = MemoryIo::from_slice(&bytes);
        d.read_header(&mut dctx, &mut dio).unwrap();
        assert_eq!(dctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PCM_S16BE);
        assert_eq!(dctx.streams[0].codecpar.sample_rate, 8000);
        assert_eq!(dctx.streams[0].nb_frames, 3);
        let p = d.read_packet(&mut dctx, &mut dio).unwrap();
        assert_eq!(p.data(), &payload[..]);
        assert_eq!(p.pts, 0);
        assert_eq!(p.duration, 3);
    }

    #[test]
    fn aifc_sowt_metadata_chan() {
        let mut io = MemoryIo::new_writable();
        let mut mux = AiffMuxer::new();
        let mut ctx = AVFormatContext::new("out.aifc");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
            st.codecpar.codec_tag = tag(b's', b'o', b'w', b't');
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout = ChannelLayout {
                mask: layout_masks::FIVE_POINT_ONE_BACK,
                nb_channels: 6,
            };
            st.codecpar.bits_per_coded_sample = 16;
            st.codecpar.block_align = 12;
            st.metadata.push(("title".into(), "hello".into()));
            st.metadata.push(("author".into(), "me".into()));
        }
        mux.write_header(&mut ctx, &mut io).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        mux.patch_sizes(&mut bytes);
        assert_eq!(&bytes[8..12], b"AIFC");
        assert_eq!(&bytes[12..16], b"FVER");
        // metadata NAME size padded even (5 -> 6)
        assert_eq!(&bytes[24..28], b"NAME");
        assert_eq!(u32::from_be_bytes(bytes[28..32].try_into().unwrap()), 6);
        assert_eq!(&bytes[32..38], b"hello\0");
        assert_eq!(&bytes[38..42], b"AUTH");
        assert_eq!(u32::from_be_bytes(bytes[42..46].try_into().unwrap()), 2);
        assert_eq!(&bytes[46..48], b"me");
        // CHAN chunk is present before SSND
        let chan_pos = bytes.windows(4).position(|w| w == b"CHAN").unwrap();
        assert_eq!(
            u32::from_be_bytes(bytes[chan_pos + 4..chan_pos + 8].try_into().unwrap()),
            12
        );
        assert!(bytes.windows(4).any(|w| w == b"SSND"));
    }
}
