//! Raw IAMF muxer: literal port of `libavformat/iamfenc.c`
//! (FFmpeg release/9.1).
//!
//! # Mapping onto the workspace model
//!
//! * `AVFormatContext *s` is [`AVFormatContext`]; the stream groups that
//!   upstream carries on it are passed to [`IamfMuxer::new`] because the
//!   workspace context has no stream group field.
//! * `AVIOContext *pb` is an `AVIOContext<DynBuffer>`: the muxer writes into
//!   an in-memory dynamic buffer and flushes new bytes to the [`AvioWrite`]
//!   sink after each call (exactly the bytes C would have written to `pb`).
//! * `iamf_codec_tags` is honoured like `init_muxer()`: a stream without a
//!   codec tag gets the tag of its codec id from the table before the
//!   `iamf_init()` checks.
//!
//! # Two output modes
//!
//! `iamf_write_trailer()` rewrites the descriptor region in place when
//! `update_extradata` was set, which needs a seekable `pb` and therefore a
//! sink that can be seeked. The workspace [`AvioWrite`] trait is write-only,
//! so:
//!
//! * **streaming mode** ([`IamfMuxer::new`]): bytes are flushed after every
//!   call; the trailer rewrite is skipped exactly like C on a non-seekable
//!   `pb` (documented limit).
//! * **buffered mode** ([`IamfMuxer::new_buffered`]): the dynamic buffer is
//!   seekable, the trailer rewrite runs and the complete output is written to
//!   the sink by `write_trailer()` (also available through
//!   [`IamfMuxer::take_output`]).
//!
//! # Documented limits
//!
//! * Interleaving is the caller's: `av_interleaved_write_frame()` lives
//!   outside this muxer, so packets reach `write_packet()` in call order.
//! * `iamf_deinit()` is `Drop` (Rust ownership).

#![allow(non_upper_case_globals)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::aviobuf::{AVIOContext, DynBuffer, avio_get_dyn_buf, avio_open_dyn_buf};
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_util::AVPacket;

use crate::iamf::*;
use crate::isom::AVCodecTag;
use crate::iamf_writer::{
    ff_iamf_add_audio_element, ff_iamf_add_mix_presentation, ff_iamf_write_audio_frame,
    ff_iamf_write_descriptors, ff_iamf_write_parameter_blocks,
};

/// Workspace errno constants.
const EINVAL: i32 = 22;

/// `iamf_codec_tags[]` (`iamfenc.c`).
pub static IAMF_CODEC_TAGS: &[AVCodecTag] = &[
    AVCodecTag {
        id: AV_CODEC_ID_AAC,
        tag: mktag(b'm', b'p', b'4', b'a'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_FLAC,
        tag: mktag(b'f', b'L', b'a', b'C'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_OPUS,
        tag: mktag(b'O', b'p', b'u', b's'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S16LE,
        tag: mktag(b'i', b'p', b'c', b'm'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S16BE,
        tag: mktag(b'i', b'p', b'c', b'm'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S24LE,
        tag: mktag(b'i', b'p', b'c', b'm'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S24BE,
        tag: mktag(b'i', b'p', b'c', b'm'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S32LE,
        tag: mktag(b'i', b'p', b'c', b'm'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_PCM_S32BE,
        tag: mktag(b'i', b'p', b'c', b'm'),
    },
    AVCodecTag {
        id: AV_CODEC_ID_NONE,
        tag: mktag(b'i', b'p', b'c', b'm'),
    },
];

/// `av_codec_get_tag()` (`libavformat/utils.c`): first exact id match.
fn av_codec_get_tag(tags: &[AVCodecTag], id: i32) -> u32 {
    for entry in tags {
        if entry.id == AV_CODEC_ID_NONE {
            break;
        }
        if entry.id == id {
            return entry.tag;
        }
    }
    0
}

/// `IAMFMuxContext` + the IAMF muxer.
pub struct IamfMuxer {
    iamf: IAMFContext,
    descriptors_offset: i64,
    update_extradata: bool,
    first_stream_id: i32,
    stream_groups: Vec<StreamGroup>,
    pb: Option<AVIOContext<DynBuffer>>,
    seekable: bool,
    initialized: bool,
    finished: Option<Vec<u8>>,
}

impl IamfMuxer {
    /// Streaming muxer: output is flushed after every call and the trailer
    /// rewrite is skipped (non-seekable `pb` in C terms).
    #[must_use]
    pub fn new(stream_groups: Vec<StreamGroup>) -> Self {
        Self {
            iamf: IAMFContext::default(),
            descriptors_offset: 0,
            update_extradata: false,
            first_stream_id: 0,
            stream_groups,
            pb: None,
            seekable: false,
            initialized: false,
            finished: None,
        }
    }

    /// Buffered muxer: the output stays in a seekable dynamic buffer so the
    /// trailer can rewrite the descriptors; `write_trailer()` writes the
    /// final bytes to the sink.
    #[must_use]
    pub fn new_buffered(stream_groups: Vec<StreamGroup>) -> Self {
        Self {
            seekable: true,
            ..Self::new(stream_groups)
        }
    }

    /// Parsed IAMF structures (after `write_header`).
    #[must_use]
    pub fn iamf(&self) -> &IAMFContext {
        &self.iamf
    }

    /// Complete output (buffered mode, after `write_trailer`).
    #[must_use]
    pub fn take_output(&self) -> Option<&[u8]> {
        self.finished.as_deref()
    }

    /// `iamf_init()`.
    fn init(&mut self, s: &mut AVFormatContext) -> Result<(), i32> {
        // init_muxer(): streams without a codec tag inherit the muxer table's.
        for st in &mut s.streams {
            if st.codecpar.codec_tag == 0 {
                st.codecpar.codec_tag = av_codec_get_tag(IAMF_CODEC_TAGS, st.codecpar.codec_id);
            }
        }

        for i in 0..s.streams.len() {
            let par = &s.streams[i].codecpar;
            if par.codec_type != AVMEDIA_TYPE_AUDIO
                || (par.codec_tag != mktag(b'm', b'p', b'4', b'a')
                    && par.codec_tag != mktag(b'O', b'p', b'u', b's')
                    && par.codec_tag != mktag(b'f', b'L', b'a', b'C')
                    && par.codec_tag != mktag(b'i', b'p', b'c', b'm'))
            {
                // "Unsupported codec id %s"
                return Err(EINVAL);
            }

            if par.ch_layout.nb_channels > 2 {
                // "Unsupported channel layout on stream #%d"
                return Err(EINVAL);
            }

            for j in 0..i {
                if s.streams[i].id == s.streams[j].id {
                    // "Duplicated stream id %d"
                    return Err(EINVAL);
                }
            }
        }

        if self.stream_groups.len() <= 1 {
            // "There must be at least two stream groups"
            return Err(EINVAL);
        }

        let mut nb_audio_elements = 0;
        let mut nb_mix_presentations = 0;
        for stg in &self.stream_groups {
            if stg.type_ == AV_STREAM_GROUP_PARAMS_IAMF_AUDIO_ELEMENT {
                nb_audio_elements += 1;
            }
            if stg.type_ == AV_STREAM_GROUP_PARAMS_IAMF_MIX_PRESENTATION {
                nb_mix_presentations += 1;
            }
        }
        if !(1..=2).contains(&nb_audio_elements) || nb_mix_presentations < 1 {
            // "There must be >= 1 and <= 2 IAMF_AUDIO_ELEMENT and at least one
            // IAMF_MIX_PRESENTATION stream groups"
            return Err(EINVAL);
        }

        for stg in &self.stream_groups {
            if stg.type_ != AV_STREAM_GROUP_PARAMS_IAMF_AUDIO_ELEMENT {
                continue;
            }
            ff_iamf_add_audio_element(&mut self.iamf, stg, &s.streams)?;
        }

        for stg in &self.stream_groups {
            if stg.type_ != AV_STREAM_GROUP_PARAMS_IAMF_MIX_PRESENTATION {
                continue;
            }
            ff_iamf_add_mix_presentation(&mut self.iamf, stg, &s.streams)?;
        }

        self.first_stream_id = s.streams.first().ok_or(EINVAL)?.id;

        Ok(())
    }

    /// Flush the dynamic buffer to `io` (streaming mode), then reset it so
    /// each call only carries its own bytes (the C muxer writes straight to
    /// the sink; no cross-call position is needed because the trailer rewrite
    /// only exists for seekable output).
    fn flush(&mut self, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if self.seekable {
            return Ok(());
        }
        let pb = self.pb.as_mut().ok_or(EINVAL)?;
        let (size, data) = avio_get_dyn_buf(pb);
        if size < 0 {
            return Err(size);
        }
        io.avio_write(&data[..size as usize])?;
        rustmpeg_format_core::aviobuf::ffio_reset_dyn_buf(pb);
        Ok(())
    }

    /// `iamf_write_header()`.
    pub fn write_header_impl(
        &mut self,
        s: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if !self.initialized {
            self.init(s)?;
            self.initialized = true;
        }

        let mut pb = avio_open_dyn_buf();
        self.descriptors_offset = pb.avio_tell();
        ff_iamf_write_descriptors(&self.iamf, &mut pb)?;
        self.first_stream_id = s.streams.first().ok_or(EINVAL)?.id;
        self.pb = Some(pb);

        self.flush(io)
    }

    /// `iamf_write_packet()`.
    pub fn write_packet_impl(
        &mut self,
        s: &AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let st = s
            .streams
            .get(pkt.stream_index.max(0) as usize)
            .ok_or(EINVAL)?;
        let pb = self.pb.as_mut().ok_or(EINVAL)?;

        if st.id == self.first_stream_id {
            ff_iamf_write_parameter_blocks(&self.iamf, pb, pkt)?;
        }
        ff_iamf_write_audio_frame(&mut self.iamf, pb, st.id as u32, pkt)?;
        if pkt.size() == 0 {
            self.update_extradata = true;
        }

        self.flush(io)
    }

    /// `iamf_write_trailer()`.
    pub fn write_trailer_impl(
        &mut self,
        _s: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let seekable = self.seekable;
        if !self.update_extradata || !seekable {
            // C: `!(s->pb->seekable & AVIO_SEEKABLE_NORMAL)`.
            self.flush(io)?;
            if self.seekable {
                self.close_output(io)?;
            }
            return Ok(());
        }

        let pb = self.pb.as_mut().ok_or(EINVAL)?;
        let pos = pb.avio_tell();
        pb.avio_seek(self.descriptors_offset, 0); // SEEK_SET
        ff_iamf_write_descriptors(&self.iamf, pb)?;
        pb.avio_seek(pos, 0); // SEEK_SET

        self.close_output(io)
    }

    /// Emit the complete buffered output.
    fn close_output(&mut self, io: &mut dyn AvioWrite) -> Result<(), i32> {
        let pb = self.pb.as_mut().ok_or(EINVAL)?;
        let (size, data) = avio_get_dyn_buf(pb);
        if size < 0 {
            return Err(size);
        }
        let size = size as usize;
        io.avio_write(&data[..size])?;
        self.finished = Some(data[..size].to_vec());
        Ok(())
    }
}

impl OutputFormat for IamfMuxer {
    fn name(&self) -> &'static str {
        "iamf"
    }

    fn long_name(&self) -> &'static str {
        "Raw Immersive Audio Model and Formats"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.write_header_impl(ctx, io)
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        self.write_packet_impl(ctx, io, pkt)
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.write_trailer_impl(ctx, io)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codec_tag_table_lookup() {
        assert_eq!(
            av_codec_get_tag(IAMF_CODEC_TAGS, AV_CODEC_ID_PCM_S16LE),
            mktag(b'i', b'p', b'c', b'm')
        );
        assert_eq!(
            av_codec_get_tag(IAMF_CODEC_TAGS, AV_CODEC_ID_OPUS),
            mktag(b'O', b'p', b'u', b's')
        );
        assert_eq!(av_codec_get_tag(IAMF_CODEC_TAGS, AV_CODEC_ID_VORBIS), 0);
    }
}
