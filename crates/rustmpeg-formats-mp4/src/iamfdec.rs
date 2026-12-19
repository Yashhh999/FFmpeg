//! Raw IAMF demuxer: literal port of `libavformat/iamfdec.c`
//! (FFmpeg release/9.1).
//!
//! # Mapping onto the workspace model
//!
//! * `AVFormatContext`/`AVStreamGroup` are the workspace
//!   [`AVFormatContext`] plus the local [`StreamGroup`] model (the workspace
//!   context has no stream group field). The demuxer keeps its stream groups
//!   in [`IamfDemuxer::stream_groups`].
//! * `AVIOContext *pb` is an in-memory `AVIOContext<()>`; the input is read
//!   fully from the [`AvioRead`] sink because the workspace AVIO model is
//!   buffer based (upstream streams it).
//! * `avformat_new_stream()` maps to `AVFormatContext::new_stream()`;
//!   `avcodec_parameters_copy()` is `codecpar.clone()`.
//! * `avpriv_set_pts_info(st, 64, 1, sample_rate)` writes the reduced
//!   `time_base` directly (`av_reduce(1, sample_rate, INT_MAX)`).
//! * `st->discard` is not modelled (no field in the workspace `AVStream`).

#![allow(non_upper_case_globals)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use rustmpeg_codec_core::packet::av_packet_alloc;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::aviobuf::AVIOContext;
use rustmpeg_format_core::context::{
    AVFormatContext, AVStream, InputFormat, disposition, probe_score,
};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVRational};

use crate::iamf::*;
use crate::iamf_parse::{IamfObuHeader, ff_iamf_parse_obu_header};
use crate::iamf_reader::{IAMFDemuxContext, ff_iamf_read_packet};

/// `AVPROBE_SCORE_EXTENSION`.
pub const AVPROBE_SCORE_EXTENSION: i32 = probe_score::DEFAULT;

/// `get_score()` (`iamfdec.c`): returns `< 0` when more data is needed.
fn get_score(buf: &[u8], type_: u32, seq: &mut i32) -> i32 {
    if type_ == IAMF_OBU_IA_SEQUENCE_HEADER {
        if buf.len() < 4 || av_rb32(buf) != mkbetag(b'i', b'a', b'm', b'f') {
            return 0;
        }
        *seq = 1;
        return -1;
    }
    if (IAMF_OBU_IA_CODEC_CONFIG..=IAMF_OBU_IA_TEMPORAL_DELIMITER).contains(&type_) {
        return if *seq != 0 { -1 } else { 0 };
    }
    if (IAMF_OBU_IA_AUDIO_FRAME..=IAMF_OBU_IA_AUDIO_FRAME_ID17).contains(&type_) {
        return if *seq != 0 {
            AVPROBE_SCORE_EXTENSION + 1
        } else {
            0
        };
    }
    0
}

/// `iamf_probe()`.
pub fn iamf_probe(p: &[u8]) -> i32 {
    let mut seq = 0;
    let mut cnt = 0usize;

    loop {
        let mut obu = IamfObuHeader::default();
        let size = match ff_iamf_parse_obu_header(&p[cnt..], (p.len() - cnt) as i32, &mut obu) {
            Ok(size) => size,
            Err(_) => return 0,
        };

        let start = cnt + obu.start_pos as usize;
        let rest: &[u8] = if start <= p.len() { &p[start..] } else { &[] };
        let score = get_score(rest, obu.type_, &mut seq);
        if score >= 0 {
            return score;
        }

        // C loops forever if the header consumes no input; stop instead.
        if size <= 0 || cnt >= p.len() {
            return 0;
        }
        cnt += (size as usize).min(p.len() - cnt);
    }
}

/// Raw IAMF demuxer (`ff_iamf_demuxer`).
#[derive(Default)]
pub struct IamfDemuxer {
    c: IAMFDemuxContext,
    stream_groups: Vec<StreamGroup>,
    pb: Option<AVIOContext<()>>,
}

impl IamfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Parsed stream groups (`s->stream_groups` in C).
    #[must_use]
    pub fn stream_groups(&self) -> &[StreamGroup] {
        &self.stream_groups
    }

    /// Parsed IAMF structures (`IAMFDemuxContext.iamf`).
    #[must_use]
    pub fn iamf(&self) -> &IAMFContext {
        &self.c.iamf
    }

    /// Packet side-data state (`mix`/`demix`/`recon`).
    #[must_use]
    pub fn demux_context(&self) -> &IAMFDemuxContext {
        &self.c
    }

    /// `avpriv_set_pts_info(st, 64, 1, sample_rate)` for a positive rate.
    fn set_pts_info(st: &mut AVStream, sample_rate: i32) {
        if sample_rate > 0 {
            let (num, den, _) = rustmpeg_util::av_reduce(1, i64::from(sample_rate), i64::from(i32::MAX));
            st.time_base = AVRational::new(num, den);
        }
    }

    /// `iamf_read_header()` stream-group creation (after the descriptors).
    fn build_streams(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        let iamf = &self.c.iamf;

        for (i, audio_element) in iamf.audio_elements.iter().enumerate() {
            let index = self.stream_groups.len() as i64;
            let mut stg = StreamGroup::new(
                index,
                AV_STREAM_GROUP_PARAMS_IAMF_AUDIO_ELEMENT,
                StreamGroupParams::IamfAudioElement(audio_element.element.clone()),
            );
            stg.id = i64::from(audio_element.audio_element_id);

            for (j, substream) in audio_element.substreams.iter().enumerate() {
                let st = ctx.new_stream();
                let stream_index = st.index;
                stg.add_stream(stream_index)?;

                st.codecpar = substream.codecpar.clone();

                let first_layer_count = audio_element
                    .layers
                    .first()
                    .map_or(0, |l| l.substream_count);
                if i == 0 && j == 0 && first_layer_count == 1 {
                    st.disposition |= disposition::DEFAULT;
                } else if audio_element.layers.len() > 1 || first_layer_count > 1 {
                    st.disposition |= disposition::DEPENDENT;
                }
                st.id = substream.audio_substream_id as i32;
                let rate = st.codecpar.sample_rate;
                Self::set_pts_info(st, rate);
            }

            self.stream_groups.push(stg);
        }

        for mix_presentation in &iamf.mix_presentations {
            let index = self.stream_groups.len() as i64;
            let mut stg = StreamGroup::new(
                index,
                AV_STREAM_GROUP_PARAMS_IAMF_MIX_PRESENTATION,
                StreamGroupParams::IamfMixPresentation(mix_presentation.mix.clone()),
            );
            stg.id = i64::from(mix_presentation.mix_presentation_id);

            let mix = &mix_presentation.mix;
            for sub_mix in &mix.submixes {
                for submix_element in &sub_mix.elements {
                    let audio_element = self
                        .stream_groups
                        .iter()
                        .find(|g| {
                            g.type_ == AV_STREAM_GROUP_PARAMS_IAMF_AUDIO_ELEMENT
                                && g.id == i64::from(submix_element.audio_element_id)
                        })
                        .ok_or(AVERROR_INVALIDDATA)?;
                    for stream_index in &audio_element.stream_indexes {
                        // avformat_stream_group_add_stream(); EEXIST is ignored
                        let _ = stg.add_stream(*stream_index);
                    }
                }
            }

            self.stream_groups.push(stg);
        }

        if ctx.streams.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }

        Ok(())
    }
}

impl InputFormat for IamfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        iamf_probe(data)
    }

    fn name(&self) -> &'static str {
        "iamf"
    }

    fn long_name(&self) -> &'static str {
        "Raw Immersive Audio Model and Formats"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // The workspace AVIO model is buffer based; upstream streams.
        let mut data = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            let n = io.avio_read(&mut chunk)?;
            if n == 0 {
                break;
            }
            data.extend_from_slice(&chunk[..n]);
        }
        let size = data.len() as i32;
        let mut pb = AVIOContext::ffio_init_read_context(data, size);

        crate::iamf_parse::ff_iamfdec_read_descriptors(&mut self.c.iamf, &mut pb, i32::MAX)?;

        ctx.format_name = "iamf".to_string();
        ctx.format_long_name = "Raw Immersive Audio Model and Formats".to_string();

        self.build_streams(ctx)?;

        self.pb = Some(pb);
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<rustmpeg_util::AVPacket, i32> {
        let pb = self.pb.as_mut().ok_or(AVERROR_INVALIDDATA)?;
        let mut pkt = av_packet_alloc();
        ff_iamf_read_packet(&ctx.streams, &mut self.c, pb, i32::MAX, 0, &mut pkt)?;
        if let Some(st) = ctx.streams.get(pkt.stream_index.max(0) as usize) {
            pkt.time_base = st.time_base;
        }
        Ok(pkt)
    }

    fn read_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.c.read_deinit();
        self.pb = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_sequence_header() {
        // sequence header then a codec config OBU
        let data = [
            0xF8, 0x06, b'i', b'a', b'm', b'f', 0, 0, // sequence header
            0x00, 0x00, // codec config, size 0
        ];
        assert_eq!(iamf_probe(&data), 0); // needs an audio frame to score
        let mut data2 = data.to_vec();
        data2.extend_from_slice(&[0x30, 0x00]); // audio frame id0, size 0
        assert_eq!(iamf_probe(&data2), AVPROBE_SCORE_EXTENSION + 1);
    }

    #[test]
    fn probe_rejects_wrong_magic() {
        let data = [0xF8, 0x06, b'x', b'a', b'm', b'f', 0, 0];
        assert_eq!(iamf_probe(&data), 0);
    }
}
