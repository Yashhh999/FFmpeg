//! FLAC muxer — port of `libavformat/flacenc.c` / `flacenc_header.c`
//! (`flac_write_header`, `flac_write_packet`, `flac_queue_flush`,
//! `flac_write_trailer`, `flac_finish_header`, `flac_write_picture`,
//! `flac_write_block_comment`, `flac_write_block_padding`,
//! `ff_flac_write_header`, `ff_flac_is_native_layout`).
//!
//! Adaptations forced by the Rust core types:
//! * `AVFormatContext` carries neither a format-level metadata dictionary
//!   nor `metadata_header_padding`, so they live on [`FlacMuxer`]
//!   (`metadata`, `metadata_header_padding`) and are set by the caller the
//!   way fftools sets them on the C context.
//! * The `AvioWrite` trait is write-only, so the C trailer's seek-back
//!   STREAMINFO rewrite is exposed as [`FlacMuxer::write_trailer_seekable`]
//!   (for IO that also implements `AvioRead`) and as
//!   [`FlacMuxer::patch_streaminfo`] for finished buffers. The plain
//!   `OutputFormat::write_trailer` performs the queue flush and then the
//!   non-seekable branch (upstream logs a warning and keeps the old header).
//! * `AVStream` has no `priv_data`/`attached_pic` packet, so queued pictures
//!   are kept in the muxer keyed by stream index.
//! * `ff_flac_write_header` is literal (extradata < 34 is
//!   `AVERROR_INVALIDDATA`); `write_header` first derives a 34-byte
//!   STREAMINFO from codecpar/extradata via [`streaminfo_body`] so a context
//!   without encoder extradata still muxes (existing crate behaviour).
//!
//! `SEEKTABLE` writing is an optional extension (FFmpeg 9.1's FLAC muxer
//! never writes one): [`FlacMuxer::set_seektable`] emits it right after
//! STREAMINFO.

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{disposition, flags, OutputFormat, AVFormatContext};
use rustmpeg_util::{av_pix_fmt_desc_get, AVPacket, AVERROR_INVALIDDATA};

use crate::dict;
use crate::picture::{AV_EF_EXPLODE, ID3V2_MIME_TAGS, ID3V2_PICTURE_TYPES};

/// `LIBAVFORMAT_IDENT` = `"Lavf" LIBAVFORMAT_VERSION` of the reference build.
pub const LIBAVFORMAT_IDENT: &str = "Lavf63.16.100";

/// `AV_PKT_DATA_NEW_EXTRADATA` (libavcodec/packet.h).
pub const AV_PKT_DATA_NEW_EXTRADATA: i32 = 1;

/// `FLAC_STREAMINFO_SIZE`.
pub const FLAC_STREAMINFO_SIZE: usize = 34;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `ff_vorbiscomment_metadata_conv`.
const VORBISCOMMENT_METADATA_CONV: &[(&str, &str)] = &[
    ("ALBUMARTIST", "album_artist"),
    ("TRACKNUMBER", "track"),
    ("DISCNUMBER", "disc"),
    ("DISCSUBTITLE", "disc_subtitle"),
    ("DESCRIPTION", "comment"),
];

fn w8(io: &mut dyn AvioWrite, v: u8) -> Result<(), i32> {
    io.avio_write(&[v]).map(|_| ())
}

fn wb24(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    io.avio_write(&[(v >> 16) as u8, (v >> 8) as u8, v as u8]).map(|_| ())
}

fn wb32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    io.avio_write(&v.to_be_bytes()).map(|_| ())
}

fn wl32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    io.avio_write(&v.to_le_bytes()).map(|_| ())
}

/// `av_clip_uintp2_c`.
fn av_clip_uintp2(a: i32, p: u32) -> u32 {
    if a & !((1i32 << p) - 1) != 0 {
        ((-a) >> 31 & ((1i32 << p) - 1)) as u32
    } else {
        a as u32
    }
}

/// `av_get_bits_per_pixel` (libavutil/pixdesc.c).
fn av_get_bits_per_pixel(fmt: i32) -> i32 {
    let Some(d) = av_pix_fmt_desc_get(fmt) else {
        return 0;
    };
    let log2_pixels = d.log2_chroma_w + d.log2_chroma_h;
    let mut bits = 0;
    for c in 0..d.nb_components as usize {
        let s = if c == 1 || c == 2 { 0 } else { log2_pixels };
        bits += d.comp[c].depth << s;
    }
    bits >> log2_pixels
}

/// One FLAC SEEKTABLE seek point (18 bytes on disk).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SeekPoint {
    /// Sample number of the first sample in the frame (or `u64::MAX` placeholder).
    pub sample_number: u64,
    /// Byte offset of the frame from the first frame byte.
    pub stream_offset: u64,
    /// Number of samples in the frame.
    pub frame_samples: u16,
}

/// Seekable write IO: `AvioWrite` plus the `avio_seek` the FLAC trailer needs
/// to rewrite STREAMINFO. Automatically implemented by types that implement
/// both `AvioWrite` and `AvioRead` (e.g. `MemoryIo`).
pub trait AvioWriteSeek: AvioWrite {
    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32>;
}

impl<T: AvioWrite + AvioRead> AvioWriteSeek for T {
    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        AvioRead::avio_seek(self, offset, whence)
    }
}

/// STREAMINFO 34-byte body from codecpar extradata, or synthesized from the
/// codec parameters when no encoder extradata is present (crate extension;
/// upstream flacenc requires extradata).
pub fn streaminfo_body(par: &AVCodecParameters) -> Vec<u8> {
    if par.extradata.len() >= FLAC_STREAMINFO_SIZE {
        // strip optional "fLaC"+block header (42-byte upstream form)
        if par.extradata.len() >= 42 && &par.extradata[0..4] == b"fLaC" {
            return par.extradata[8..42].to_vec();
        }
        return par.extradata[..34].to_vec();
    }
    // synthesize from codecpar (min/max blocksize 4096, framesize 0, md5 0)
    let mut b = vec![0u8; 34];
    b[0..2].copy_from_slice(&4096u16.to_be_bytes());
    b[2..4].copy_from_slice(&4096u16.to_be_bytes());
    let sr = par.sample_rate.max(0) as u32;
    b[10] = (sr >> 12) as u8;
    b[11] = ((sr >> 4) & 0xFF) as u8;
    let chm1 = ((par.ch_layout.nb_channels.max(1) - 1) & 0x7) as u8;
    let bpsm1 = ((par.bits_per_raw_sample.max(1) - 1) & 0x1F) as u8;
    b[12] = (((sr & 0xF) as u8) << 4) | (chm1 << 1) | (bpsm1 >> 4);
    b[13] = (bpsm1 & 0xF) << 4;
    b
}

/// `ff_flac_write_header`: `fLaC` marker, STREAMINFO block header and the
/// 34-byte STREAMINFO body. `last_block` sets the block-header last flag.
pub fn write_streaminfo(io: &mut dyn AvioWrite, extradata: &[u8], last_block: bool) -> Result<(), i32> {
    if extradata.len() < FLAC_STREAMINFO_SIZE {
        return Err(AVERROR_INVALIDDATA);
    }
    let header = [
        0x66,
        0x4C,
        0x61,
        0x43,
        if last_block { 0x80 } else { 0x00 },
        0x00,
        0x00,
        0x22,
    ];
    io.avio_write(&header)?;
    io.avio_write(&extradata[..FLAC_STREAMINFO_SIZE])?;
    Ok(())
}

/// `ff_flac_is_native_layout`.
pub fn flac_is_native_layout(channel_layout: u64) -> bool {
    matches!(
        channel_layout,
        0x4   | // mono
        0x3   | // stereo
        0x7   | // surround
        0x33  | // quad
        0x37  | // 5.0
        0x3f  | // 5.1
        0x13f | // 6.1
        0x63f   // 7.1
    )
}

/// `ff_vorbiscomment_length` (no chapters in the core context).
fn vorbiscomment_length(meta: &[(String, String)], vendor: &str) -> usize {
    let mut len = 4 + vendor.len() + 4;
    for (key, value) in meta {
        len += 4 + key.len() + 1 + value.len();
    }
    len
}

/// `ff_vorbiscomment_write` (no chapters).
fn write_vorbiscomment(io: &mut dyn AvioWrite, meta: &[(String, String)], vendor: &str) -> Result<(), i32> {
    wl32(io, vendor.len() as u32)?;
    io.avio_write(vendor.as_bytes())?;
    wl32(io, meta.len() as u32)?;
    for (key, value) in meta {
        wl32(io, (key.len() + 1 + value.len()) as u32)?;
        io.avio_write(key.as_bytes())?;
        io.avio_write(b"=")?;
        io.avio_write(value.as_bytes())?;
    }
    Ok(())
}

/// FLAC muxer (`FlacMuxerContext` + the parts of `AVFormatContext` the
/// output side needs that the core context does not carry).
#[derive(Debug)]
pub struct FlacMuxer {
    /// `write_header` AVOption (default true).
    pub write_header: bool,
    /// `AVFormatContext.metadata_header_padding` (fftools `-metadata_header_padding`,
    /// default -1 -> 8192).
    pub metadata_header_padding: i32,
    /// `AVFormatContext.metadata` (format-level tags).
    pub metadata: Vec<(String, String)>,
    /// `AVFormatContext.error_recognition` (used by the picture writer).
    pub error_recognition: i32,
    /// Optional SEEKTABLE points (extension; upstream writes none).
    pub seektable: Option<Vec<SeekPoint>>,

    audio_stream_idx: i32,
    waiting_pics: i32,
    queue: VecDeque<AVPacket>,
    streaminfo: [u8; FLAC_STREAMINFO_SIZE],
    updated_streaminfo: bool,
    attached_types: u32,
    /// `AVStream.priv_data` picture packets, by stream index.
    pictures: Vec<(usize, AVPacket)>,
    initialized: bool,
}

impl Default for FlacMuxer {
    fn default() -> Self {
        Self {
            write_header: true,
            metadata_header_padding: -1,
            metadata: Vec::new(),
            error_recognition: crate::picture::AV_EF_CRCCHECK,
            seektable: None,
            audio_stream_idx: -1,
            waiting_pics: 0,
            queue: VecDeque::new(),
            streaminfo: [0; FLAC_STREAMINFO_SIZE],
            updated_streaminfo: false,
            attached_types: 0,
            pictures: Vec::new(),
            initialized: false,
        }
    }
}

impl FlacMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set SEEKTABLE points (extension; see module docs).
    pub fn set_seektable(&mut self, points: Vec<SeekPoint>) {
        self.seektable = Some(points);
    }

    /// The updated STREAMINFO received from the encoder, if any.
    #[must_use]
    pub fn streaminfo(&self) -> &[u8; FLAC_STREAMINFO_SIZE] {
        &self.streaminfo
    }

    #[must_use]
    pub fn updated_streaminfo(&self) -> bool {
        self.updated_streaminfo
    }

    /// `flac_init`.
    pub fn init(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        self.audio_stream_idx = -1;
        let mut waiting_pics = 0i32;
        for i in 0..ctx.streams.len() {
            let st = &ctx.streams[i];
            if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
                if self.audio_stream_idx >= 0 || st.codecpar.codec_id != AV_CODEC_ID_FLAC {
                    return Err(AVERROR_EINVAL);
                }
                self.audio_stream_idx = i as i32;
            } else if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
                if st.disposition & disposition::ATTACHED_PIC == 0 {
                    continue;
                } else if st.codecpar.codec_id == AV_CODEC_ID_GIF {
                    return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                } else if !self.write_header {
                    return Err(AVERROR_EINVAL);
                }
                waiting_pics += 1;
            } else {
                return Err(AVERROR_EINVAL);
            }
        }
        if self.audio_stream_idx < 0 {
            return Err(AVERROR_EINVAL);
        }
        self.waiting_pics = waiting_pics;

        // add the channel layout tag
        let mask = ctx.streams[self.audio_stream_idx as usize].codecpar.ch_layout.mask;
        // AVChannelLayout.order is not modelled: a non-zero mask is the
        // native representation (a zero mask is treated as unspecified).
        if mask != 0 && mask & !0x3ffffu64 == 0 && !flac_is_native_layout(mask) {
            if dict::get(&self.metadata, "WAVEFORMATEXTENSIBLE_CHANNEL_MASK", None, false).is_none() {
                dict::set(
                    &mut self.metadata,
                    "WAVEFORMATEXTENSIBLE_CHANNEL_MASK",
                    Some(&format!("0x{mask:x}")),
                );
            }
        }

        self.initialized = true;
        Ok(())
    }

    /// `flac_write_block_padding`.
    fn write_block_padding(io: &mut dyn AvioWrite, n_padding_bytes: u32, last_block: bool) -> Result<(), i32> {
        w8(io, if last_block { 0x81 } else { 0x01 })?;
        wb24(io, n_padding_bytes)?;
        let zeros = vec![0u8; n_padding_bytes as usize];
        io.avio_write(&zeros)?;
        Ok(())
    }

    /// `flac_write_block_comment`.
    fn write_block_comment(&mut self, io: &mut dyn AvioWrite, last_block: bool, bitexact: bool) -> Result<(), i32> {
        dict::metadata_conv(&mut self.metadata, VORBISCOMMENT_METADATA_CONV);
        let vendor = if bitexact { "ffmpeg" } else { LIBAVFORMAT_IDENT };
        let len = vorbiscomment_length(&self.metadata, vendor);
        if len >= (1 << 24) - 4 {
            return Err(AVERROR_EINVAL);
        }
        w8(io, if last_block { 0x84 } else { 0x04 })?;
        wb24(io, len as u32)?;
        write_vorbiscomment(io, &self.metadata, vendor)
    }

    /// `flac_write_picture`.
    fn write_picture(
        &mut self,
        ctx: &AVFormatContext,
        stream_index: usize,
        pkt: &AVPacket,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if pkt.buf.is_none() {
            return Ok(());
        }
        let st = &ctx.streams[stream_index];

        let Some((mimetype, _)) = ID3V2_MIME_TAGS
            .iter()
            .find(|(_, id)| *id == st.codecpar.codec_id)
        else {
            return Err(AVERROR_EINVAL);
        };
        let mimelen = mimetype.len();

        // get the picture type
        let mut pic_type = 0usize;
        if let Some(i) = dict::get(&st.metadata, "comment", None, false) {
            let v = &st.metadata[i].1;
            for (t, name) in ID3V2_PICTURE_TYPES.iter().enumerate() {
                if v.eq_ignore_ascii_case(name) {
                    pic_type = t;
                    break;
                }
            }
        }

        if (self.attached_types & (1u32 << pic_type)) & 0x6 != 0 {
            return Err(AVERROR_EINVAL);
        }

        if pic_type == 1
            && (st.codecpar.codec_id != AV_CODEC_ID_PNG
                || st.codecpar.width != 32
                || st.codecpar.height != 32)
        {
            return Err(AVERROR_EINVAL);
        }

        self.attached_types |= 1 << pic_type;

        // get the description
        let desc = dict::get(&st.metadata, "title", None, false)
            .map(|i| st.metadata[i].1.as_str())
            .unwrap_or("");
        let desclen = desc.len();

        let blocklen = 4 + 4 + mimelen + 4 + desclen + 4 + 4 + 4 + 4 + 4 + pkt.size();
        if blocklen >= 1 << 24 {
            return Err(AVERROR_EINVAL);
        }

        w8(io, 0x06)?;
        wb24(io, blocklen as u32)?;

        wb32(io, pic_type as u32)?;

        wb32(io, mimelen as u32)?;
        io.avio_write(mimetype.as_bytes())?;

        wb32(io, desclen as u32)?;
        io.avio_write(desc.as_bytes())?;

        wb32(io, st.codecpar.width as u32)?;
        wb32(io, st.codecpar.height as u32)?;
        wb32(io, av_get_bits_per_pixel(st.codecpar.format).max(0) as u32)?;
        wb32(io, 0)?;
        wb32(io, pkt.size() as u32)?;
        io.avio_write(pkt.data())?;
        Ok(())
    }

    /// `flac_write_block_header` for a seektable (extension).
    fn write_seektable(io: &mut dyn AvioWrite, points: &[SeekPoint]) -> Result<(), i32> {
        let size = (points.len() * 18) as u32;
        w8(io, 0x03)?; // SEEKTABLE, never last
        wb24(io, size)?;
        for p in points {
            io.avio_write(&p.sample_number.to_be_bytes())?;
            io.avio_write(&p.stream_offset.to_be_bytes())?;
            io.avio_write(&p.frame_samples.to_be_bytes())?;
        }
        Ok(())
    }

    /// `flac_finish_header`.
    fn finish_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        let mut padding = self.metadata_header_padding;
        if padding < 0 {
            padding = 8192;
        }
        let padding = av_clip_uintp2(padding, 24);

        if let Some(points) = self.seektable.clone() {
            Self::write_seektable(io, &points)?;
        }

        for i in 0..ctx.streams.len() {
            if let Some(p) = self.pictures.iter().position(|(idx, _)| *idx == i) {
                let (_, pkt) = self.pictures.remove(p);
                if let Err(e) = self.write_picture(ctx, i, &pkt, io) {
                    if self.error_recognition & AV_EF_EXPLODE != 0 {
                        return Err(e);
                    }
                }
            }
        }

        let bitexact = ctx.flags & flags::BITEXACT != 0;
        self.write_block_comment(io, padding == 0, bitexact)?;

        if padding != 0 {
            Self::write_block_padding(io, padding, true)?;
        }
        Ok(())
    }

    /// `flac_write_audio_packet`.
    fn write_audio_packet(&mut self, io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {
        if let Some((_, sd)) = pkt
            .side_data
            .iter()
            .find(|(t, _)| *t == AV_PKT_DATA_NEW_EXTRADATA)
        {
            if sd.len() == FLAC_STREAMINFO_SIZE {
                self.streaminfo.copy_from_slice(sd);
                self.updated_streaminfo = true;
            }
        }
        if pkt.size() != 0 {
            io.avio_write(pkt.data())?;
        }
        Ok(())
    }

    /// `flac_queue_flush`. Returns the last error, like the C `ret`.
    fn queue_flush(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        let first = self.finish_header(ctx, io);
        let mut write = first.is_ok();
        let mut ret = first;
        while let Some(pkt) = self.queue.pop_front() {
            if write {
                match self.write_audio_packet(io, &pkt) {
                    Ok(()) => {}
                    Err(e) => {
                        write = false;
                        ret = Err(e);
                    }
                }
            }
        }
        ret
    }

    /// `flac_write_packet`.
    fn write_packet_inner(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if pkt.stream_index == self.audio_stream_idx {
            if self.waiting_pics != 0 {
                // buffer audio packets until we get all the pictures
                self.queue.push_back(pkt.clone());
                Ok(())
            } else {
                self.write_audio_packet(io, pkt)
            }
        } else {
            let idx = pkt.stream_index as usize;
            let attached = ctx.streams[idx].disposition & disposition::ATTACHED_PIC != 0;
            if self.waiting_pics == 0 || !attached {
                return Ok(());
            }
            // nb_frames is incremented by the generic mux core after each
            // successfully written packet; the first picture sees 0.
            if ctx.streams[idx].nb_frames >= 1 {
                return Ok(());
            }
            self.pictures.push((idx, pkt.clone()));
            self.waiting_pics -= 1;
            if self.waiting_pics == 0 {
                self.queue_flush(ctx, io)?;
            }
            Ok(())
        }
    }

    /// `flac_write_header` (same as `OutputFormat::write_header`).
    pub fn flac_write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        OutputFormat::write_header(self, ctx, io)
    }

    /// `flac_queue_flush`: write the deferred header blocks, then every
    /// queued audio packet. Returns the last error like the C `ret`.
    pub fn flac_queue_flush(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        self.queue_flush(ctx, io)
    }

    /// `flac_write_trailer` (same as `OutputFormat::write_trailer`).
    pub fn flac_write_trailer(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        OutputFormat::write_trailer(self, ctx, io)
    }

    /// Queue flush + the seekable STREAMINFO rewrite of `flac_write_trailer`.
    /// `io` must support seeking (upstream checks
    /// `pb->seekable & AVIO_SEEKABLE_NORMAL`).
    pub fn write_trailer_seekable<S: AvioWriteSeek>(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut S,
    ) -> Result<(), i32> {
        if self.waiting_pics != 0 {
            let _ = self.queue_flush(ctx, io);
        }
        if !self.write_header || !self.updated_streaminfo {
            return Ok(());
        }
        // rewrite the STREAMINFO header block data
        let file_size = io.avio_tell();
        io.avio_seek(8, 0)?;
        io.avio_write(&self.streaminfo)?;
        io.avio_seek(file_size, 0)?;
        Ok(())
    }

    /// Patch a finished buffer's STREAMINFO (offset 8) after the trailer,
    /// mirroring the C seek-back for callers that own the buffer.
    pub fn patch_streaminfo(&self, buf: &mut [u8]) {
        if self.updated_streaminfo && buf.len() >= 8 + FLAC_STREAMINFO_SIZE {
            buf[8..8 + FLAC_STREAMINFO_SIZE].copy_from_slice(&self.streaminfo);
        }
    }
}

impl OutputFormat for FlacMuxer {
    fn name(&self) -> &'static str {
        "flac"
    }
    fn long_name(&self) -> &'static str {
        "raw FLAC"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if !self.initialized {
            self.init(ctx)?;
        }
        if !self.write_header {
            ctx.format_name = "flac".to_string();
            return Ok(());
        }
        let body = streaminfo_body(&ctx.streams[self.audio_stream_idx as usize].codecpar);
        write_streaminfo(io, &body, false)?;
        if self.waiting_pics == 0 {
            self.finish_header(ctx, io)?;
        }
        ctx.format_name = "flac".to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if !self.initialized {
            return Err(AVERROR_EINVAL);
        }
        if pkt.stream_index < 0 || pkt.stream_index as usize >= ctx.streams.len() {
            return Err(AVERROR_EINVAL);
        }
        self.write_packet_inner(ctx, io, pkt)?;
        // if (ret >= 0) st->nb_frames++ (mux.c)
        ctx.streams[pkt.stream_index as usize].nb_frames += 1;
        Ok(())
    }

    fn write_trailer(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if self.waiting_pics != 0 {
            // No packets were sent for some attached pictures.
            let _ = self.queue_flush(ctx, io);
        }
        if !self.write_header || !self.updated_streaminfo {
            return Ok(());
        }
        // Non-seekable AvioWrite: upstream logs a warning and leaves the
        // header unchanged. Use write_trailer_seekable / patch_streaminfo to
        // perform the rewrite.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AV_SAMPLE_FMT_S16P;

    fn audio_ctx() -> AVFormatContext {
        let mut ctx = AVFormatContext::new("t.flac");
        let st = ctx.new_stream();
        st.codecpar.codec_id = AV_CODEC_ID_FLAC;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.sample_rate = 44100;
        st.codecpar.ch_layout.nb_channels = 2;
        st.codecpar.ch_layout.mask = 0x3;
        st.codecpar.bits_per_raw_sample = 16;
        st.codecpar.format = AV_SAMPLE_FMT_S16P;
        st.codecpar.extradata = vec![0xAA; 34];
        ctx
    }

    #[test]
    fn write_streaminfo_literal() {
        let mut io = MemoryIo::new_writable();
        write_streaminfo(&mut io, &[0x11; 34], false).unwrap();
        let b = io.as_bytes();
        assert_eq!(&b[..8], b"fLaC\x00\x00\x00\x22");
        assert_eq!(&b[8..], &[0x11; 34]);
        let mut io = MemoryIo::new_writable();
        write_streaminfo(&mut io, &[0x11; 34], true).unwrap();
        assert_eq!(io.as_bytes()[4], 0x80);
        assert_eq!(
            write_streaminfo(&mut MemoryIo::new_writable(), &[0; 33], false),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn header_default_padding_and_vendor() {
        let mut ctx = audio_ctx();
        let mut mux = FlacMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let b = io.as_bytes();
        // STREAMINFO not last, VORBIS_COMMENT not last, PADDING last 8192.
        assert_eq!(b[4], 0x00);
        assert_eq!(&b[42..46], &[0x04, 0x00, 0x00, (4 + LIBAVFORMAT_IDENT.len() + 4) as u8]);
        let vendor = LIBAVFORMAT_IDENT.as_bytes();
        assert_eq!(&b[46..50], &(vendor.len() as u32).to_le_bytes());
        assert_eq!(&b[50..50 + vendor.len()], vendor);
        let pad = 46 + 4 + vendor.len() + 4;
        assert_eq!(b[pad], 0x81);
        assert_eq!(&b[pad + 1..pad + 4], &[0x00, 0x20, 0x00]);
        assert_eq!(b.len(), pad + 4 + 8192);
    }

    #[test]
    fn header_padding_zero_comment_last() {
        let mut ctx = audio_ctx();
        let mut mux = FlacMuxer::new();
        mux.metadata_header_padding = 0;
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let b = io.as_bytes();
        assert_eq!(b[42], 0x84);
        assert_eq!(b.len(), 42 + 4 + 4 + LIBAVFORMAT_IDENT.len() + 4);
    }

    #[test]
    fn header_padding_clipped_to_24_bits() {
        assert_eq!(av_clip_uintp2(i32::MAX, 24), 0x00ff_ffff);
        // av_clip_uintp2 clips negatives to 0 (flac_finish_header maps -1 to
        // 8192 before clipping).
        assert_eq!(av_clip_uintp2(-1, 24), 0);
        assert_eq!(av_clip_uintp2(1234, 24), 1234);
    }

    #[test]
    fn channel_mask_tag_added_for_non_native_layout() {
        let mut ctx = audio_ctx();
        ctx.streams[0].codecpar.ch_layout.mask = 0xb; // 2.1
        let mut mux = FlacMuxer::new();
        mux.write_header(&mut ctx, &mut MemoryIo::new_writable()).unwrap();
        assert_eq!(
            dict::get(&mux.metadata, "WAVEFORMATEXTENSIBLE_CHANNEL_MASK", None, false)
                .map(|i| mux.metadata[i].1.as_str()),
            Some("0xb")
        );
    }

    #[test]
    fn channel_mask_tag_not_added_for_native_layout() {
        let mut ctx = audio_ctx();
        ctx.streams[0].codecpar.ch_layout.mask = 0x37; // 5.0
        let mut mux = FlacMuxer::new();
        mux.write_header(&mut ctx, &mut MemoryIo::new_writable()).unwrap();
        assert!(mux.metadata.is_empty());

        // Zero mask = unspecified layout: no tag.
        let mut ctx = audio_ctx();
        ctx.streams[0].codecpar.ch_layout.mask = 0;
        let mut mux = FlacMuxer::new();
        mux.write_header(&mut ctx, &mut MemoryIo::new_writable()).unwrap();
        assert!(mux.metadata.is_empty());
    }

    #[test]
    fn init_rejects_invalid_streams() {
        let mut mux = FlacMuxer::new();
        let mut ctx = AVFormatContext::new("x.flac");
        assert_eq!(mux.init(&mut ctx), Err(AVERROR_EINVAL)); // no audio

        let mut ctx = audio_ctx();
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_FLAC;
        assert_eq!(FlacMuxer::new().init(&mut ctx), Err(AVERROR_EINVAL)); // two audio

        let mut ctx = audio_ctx();
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        assert_eq!(FlacMuxer::new().init(&mut ctx), Err(AVERROR_EINVAL));

        let mut ctx = audio_ctx();
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_GIF;
        st.disposition = disposition::ATTACHED_PIC;
        assert_eq!(
            FlacMuxer::new().init(&mut ctx),
            Err(rustmpeg_util::AVERROR_PATCHWELCOME)
        );
    }

    #[test]
    fn seektable_block_bytes() {
        let mut io = MemoryIo::new_writable();
        FlacMuxer::write_seektable(
            &mut io,
            &[
                SeekPoint {
                    sample_number: 1000,
                    stream_offset: 0x1234,
                    frame_samples: 4096,
                },
                SeekPoint {
                    sample_number: u64::MAX,
                    stream_offset: 0,
                    frame_samples: 0,
                },
            ],
        )
        .unwrap();
        let b = io.as_bytes();
        assert_eq!(&b[..4], &[0x03, 0x00, 0x00, 36]);
        assert_eq!(&b[4..12], &1000u64.to_be_bytes());
        assert_eq!(&b[12..20], &0x1234u64.to_be_bytes());
        assert_eq!(&b[20..22], &4096u16.to_be_bytes());
        assert_eq!(&b[22..30], &u64::MAX.to_be_bytes());
        assert_eq!(b.len(), 4 + 36);
    }

    #[test]
    fn trailer_rewrites_streaminfo_when_seekable() {
        let mut ctx = audio_ctx();
        let mut mux = FlacMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let new_info = [0x5Au8; 34];
        let mut pkt = AVPacket::new(b"audio");
        pkt.stream_index = 0;
        pkt.side_data.push((AV_PKT_DATA_NEW_EXTRADATA, new_info.to_vec()));
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        let before = AvioWrite::avio_tell(&mut io);
        mux.write_trailer_seekable(&mut ctx, &mut io).unwrap();
        assert_eq!(AvioWrite::avio_tell(&mut io), before);
        let b = io.as_bytes();
        assert_eq!(&b[8..42], &new_info);
        assert_eq!(&b[b.len() - 5..], b"audio");

        // Plain trailer keeps the old header.
        let mut ctx = audio_ctx();
        let mut mux = FlacMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let mut pkt = AVPacket::new(b"audio");
        pkt.stream_index = 0;
        pkt.side_data.push((AV_PKT_DATA_NEW_EXTRADATA, new_info.to_vec()));
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        assert_eq!(&io.as_bytes()[8..42], &[0xAA; 34]);
        let mut patched = io.into_bytes();
        mux.patch_streaminfo(&mut patched);
        assert_eq!(&patched[8..42], &new_info);
    }

    #[test]
    fn queue_flush_orders_audio_after_picture() {
        let mut ctx = AVFormatContext::new("t.flac");
        let st = ctx.new_stream();
        st.codecpar.codec_id = AV_CODEC_ID_FLAC;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout.nb_channels = 1;
        st.codecpar.ch_layout.mask = 0x4;
        st.codecpar.extradata = vec![0; 34];
        let st = ctx.new_stream();
        st.codecpar.codec_id = AV_CODEC_ID_PNG;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.width = 8;
        st.codecpar.height = 8;
        st.disposition = disposition::ATTACHED_PIC;
        st.metadata.push(("comment".into(), "Other".into()));

        let mut mux = FlacMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        // Audio before the picture is queued.
        let mut a = AVPacket::new(b"AAAA");
        a.stream_index = 0;
        mux.write_packet(&mut ctx, &mut io, &a).unwrap();
        assert!(!io.as_bytes().ends_with(b"AAAA"));
        let mut pic = AVPacket::new(b"PNGPNG");
        pic.stream_index = 1;
        mux.write_packet(&mut ctx, &mut io, &pic).unwrap();
        assert!(io.as_bytes().ends_with(b"AAAA"));
        // Second picture for the same stream is ignored (nb_frames == 1).
        let mut pic2 = AVPacket::new(b"SECOND");
        pic2.stream_index = 1;
        mux.write_packet(&mut ctx, &mut io, &pic2).unwrap();
        assert!(!io.as_bytes().ends_with(b"SECOND"));
        mux.write_trailer(&mut ctx, &mut io).unwrap();
    }

    #[test]
    fn bits_per_pixel_from_pixdesc() {
        assert_eq!(av_get_bits_per_pixel(rustmpeg_util::AV_PIX_FMT_RGB24), 24);
        assert_eq!(av_get_bits_per_pixel(rustmpeg_util::AV_PIX_FMT_GRAY8), 8);
        assert_eq!(av_get_bits_per_pixel(rustmpeg_util::AV_PIX_FMT_YUV420P), 12);
        assert_eq!(av_get_bits_per_pixel(-1), 0);
    }

    fn ctx_with_picture(codec_id: i32, w: i32, h: i32, comment: &str) -> AVFormatContext {
        let mut ctx = audio_ctx();
        let st = ctx.new_stream();
        st.codecpar.codec_id = codec_id;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.width = w;
        st.codecpar.height = h;
        st.disposition = disposition::ATTACHED_PIC;
        st.metadata.push(("comment".into(), comment.into()));
        ctx
    }

    #[test]
    fn picture_type_constraints() {
        // Type 1 (file icon) must be a 32x32 PNG.
        let icon = ID3V2_PICTURE_TYPES[1];
        let mut io = MemoryIo::new_writable();
        let mut mux = FlacMuxer::new();
        let ctx = ctx_with_picture(AV_CODEC_ID_PNG, 32, 32, icon);
        mux.write_picture(&ctx, 1, &AVPacket::new(b"PNG"), &mut io).unwrap();
        assert_ne!(mux.attached_types & (1 << 1), 0);

        let mut mux = FlacMuxer::new();
        let ctx = ctx_with_picture(AV_CODEC_ID_PNG, 16, 16, icon);
        assert_eq!(
            mux.write_picture(&ctx, 1, &AVPacket::new(b"PNG"), &mut io),
            Err(AVERROR_EINVAL)
        );
        let mut mux = FlacMuxer::new();
        let ctx = ctx_with_picture(AV_CODEC_ID_MJPEG, 32, 32, icon);
        assert_eq!(
            mux.write_picture(&ctx, 1, &AVPacket::new(b"JPG"), &mut io),
            Err(AVERROR_EINVAL)
        );

        // Duplicate icon type (1 or 2) is rejected.
        let other = ID3V2_PICTURE_TYPES[2];
        let mut mux = FlacMuxer::new();
        let ctx = ctx_with_picture(AV_CODEC_ID_PNG, 32, 32, other);
        mux.write_picture(&ctx, 1, &AVPacket::new(b"PNG"), &mut io).unwrap();
        assert_eq!(
            mux.write_picture(&ctx, 1, &AVPacket::new(b"PNG"), &mut io),
            Err(AVERROR_EINVAL)
        );

        // Unknown mimetype for the stream codec id.
        let mut mux = FlacMuxer::new();
        let ctx = ctx_with_picture(AV_CODEC_ID_AAC, 1, 1, "Other");
        assert_eq!(
            mux.write_picture(&ctx, 1, &AVPacket::new(b"x"), &mut io),
            Err(AVERROR_EINVAL)
        );
    }

    #[test]
    fn write_header_option_false_writes_nothing() {
        let mut ctx = audio_ctx();
        let mut mux = FlacMuxer::new();
        mux.write_header = false;
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        assert!(io.as_bytes().is_empty());
    }

    #[test]
    fn trailer_flushes_queue_when_picture_missing() {
        let mut ctx = ctx_with_picture(AV_CODEC_ID_PNG, 8, 8, "Other");
        let mut mux = FlacMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let mut a = AVPacket::new(b"AAAA");
        a.stream_index = 0;
        mux.write_packet(&mut ctx, &mut io, &a).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        // Header finished at trailer time and the queued audio was written.
        let b = io.as_bytes();
        assert_eq!(&b[b.len() - 4..], b"AAAA");
        assert_eq!(b[42], 0x04); // no picture: comment first
    }
}
