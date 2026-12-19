//! IAMF demuxing utils: literal port of `libavformat/iamf_reader.c`
//! (FFmpeg release/9.1).
//!
//! # Mapping onto the workspace model
//!
//! * `AVIOContext *pb` is `AVIOContext<()>` over the demuxer's in-memory
//!   input buffer.
//! * `AVFormatContext *s` becomes the stream slice ([`AVStream`]) for
//!   `find_stream_by_id()`; log messages are dropped like in the other
//!   format ports.
//! * `IAMFParamDefinition`/`AVIAMFParamDefinition` pointer fields map to the
//!   structures of [`crate::iamf`]; `mix_size`/`demix_size`/`recon_size` are
//!   `to_side_data().len()` (the side-data serialization is the Rust model of
//!   the raw C struct bytes).
//! * `st->discard == AVDISCARD_ALL` is not modelled: the workspace
//!   `AVStream` has no discard field, so the `AV_PKT_FLAG_DISCARD` marking is
//!   omitted (it never changes packet contents).
//!
//! # Documented traps
//!
//! * `av_assert0(audio_element && audio_element->celement)` in the recon gain
//!   branch would abort the process in C for a malformed stream; the port
//!   returns `AVERROR_INVALIDDATA`.

#![allow(non_upper_case_globals)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use rustmpeg_codec_core::packet::{av_grow_packet, av_packet_new_side_data, av_shrink_packet};
use rustmpeg_format_core::aviobuf::AVIOContext;
use rustmpeg_format_core::context::AVStream;
use rustmpeg_util::error::averror;
use rustmpeg_util::frame::{AVPacket, pkt_flag};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA};

use crate::iamf::*;
use crate::iamf_parse::{IamfObuHeader, ff_iamf_parse_obu_header};

/// `AV_PKT_DATA_IAMF_MIX_GAIN_PARAM` etc. (`libavcodec/packet.h`, via
/// `rustmpeg-codec-core`).
use rustmpeg_codec_core::avcodec::{
    AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM, AV_PKT_DATA_IAMF_MIX_GAIN_PARAM,
    AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM, AV_PKT_DATA_SKIP_SAMPLES,
};

/// `SANE_CHUNK_SIZE` (`libavformat/utils.c`).
const SANE_CHUNK_SIZE: i32 = 50_000_000;

/// `IAMFDemuxContext` (`iamf_reader.h`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IAMFDemuxContext {
    pub iamf: IAMFContext,
    // Packet side data (C: raw AVIAMFParamDefinition pointers + sizes).
    pub mix: Option<AVIAMFParamDefinition>,
    pub demix: Option<AVIAMFParamDefinition>,
    pub recon: Option<AVIAMFParamDefinition>,
}

impl IAMFDemuxContext {
    /// `ff_iamf_read_deinit()`: drop every parsed structure.
    pub fn read_deinit(&mut self) {
        self.iamf.uninit();
        self.mix = None;
        self.demix = None;
        self.recon = None;
    }
}

/// `find_stream_by_id()`: stream index of the stream whose `id` matches.
fn find_stream_by_id(streams: &[AVStream], id: i32, stream_id_offset: i32) -> Option<usize> {
    streams
        .iter()
        .position(|st| st.id == id + stream_id_offset)
}

/// `av_grow_packet()` + read of the appended region: the local packet model
/// derives its size from the buffer, so the port grows, reads and shrinks.
fn append_packet_chunked(pb: &mut AVIOContext<()>, pkt: &mut AVPacket, size: i32) -> i32 {
    let orig_size = pkt.size() as i32;
    let mut size = size;
    let mut ret;
    loop {
        let prev_size = pkt.size() as i32;

        /* When the caller requests a lot of data, limit it to the amount
         * left in file or SANE_CHUNK_SIZE when it is not known. */
        let mut read_size = size;
        if read_size > SANE_CHUNK_SIZE / 10 {
            read_size = pb.ffio_limit(read_size);
            // If filesize/maxsize is unknown, limit to SANE_CHUNK_SIZE
            if pb.maxsize < 0 {
                read_size = read_size.min(SANE_CHUNK_SIZE);
            }
        }

        ret = av_grow_packet(pkt, read_size);
        if ret < 0 {
            break;
        }

        let data = pkt.make_writable();
        ret = pb.avio_read(&mut data[prev_size as usize..]);
        if ret != read_size {
            av_shrink_packet(pkt, prev_size + ret.max(0));
            break;
        }

        size -= read_size;
        if size <= 0 {
            break;
        }
    }
    if size > 0 {
        pkt.flags |= pkt_flag::CORRUPT;
    }

    if pkt.size() == 0 {
        pkt.buf = None;
        pkt.offset = 0;
    }
    if pkt.size() as i32 > orig_size {
        pkt.size() as i32 - orig_size
    } else {
        ret
    }
}

/// `av_get_packet()` (`libavformat/utils.c`) over the local AVIO context.
pub fn av_get_packet(pb: &mut AVIOContext<()>, pkt: &mut AVPacket, size: i32) -> i32 {
    *pkt = AVPacket::default();
    pkt.pts = rustmpeg_util::AV_NOPTS_VALUE;
    pkt.dts = rustmpeg_util::AV_NOPTS_VALUE;
    pkt.pos = -1;
    pkt.pos = pb.avio_tell();

    append_packet_chunked(pb, pkt, size)
}

/// `audio_frame_obu()`.
#[allow(clippy::too_many_arguments)]
fn audio_frame_obu(
    streams: &[AVStream],
    c: &IAMFDemuxContext,
    pb: &mut AVIOContext<()>,
    pkt: &mut AVPacket,
    len: i32,
    type_: u32,
    skip_samples: u32,
    discard_padding: u32,
    stream_id_offset: i32,
    id_in_bitstream: bool,
) -> Result<(), i32> {
    let mut len = len;
    let audio_substream_id = if id_in_bitstream {
        let pos = pb.avio_tell();
        let explicit_audio_substream_id = pb.ffio_read_leb();
        len -= (pb.avio_tell() - pos) as i32;
        explicit_audio_substream_id as i32
    } else {
        (type_ - IAMF_OBU_IA_AUDIO_FRAME_ID0) as i32
    };

    let st_idx = find_stream_by_id(streams, audio_substream_id, stream_id_offset)
        .ok_or(AVERROR_INVALIDDATA)?;

    let ret = av_get_packet(pb, pkt, len);
    if ret < 0 {
        return Err(ret);
    }
    if ret != len {
        return Err(AVERROR_INVALIDDATA);
    }

    if skip_samples != 0 || discard_padding != 0 {
        let side_data = av_packet_new_side_data(pkt, AV_PKT_DATA_SKIP_SAMPLES as i32, 10)
            .ok_or(averror(12))?;
        av_wl32(&mut side_data[0..], skip_samples);
        av_wl32(&mut side_data[4..], discard_padding);
    }
    if let Some(mix) = &c.mix {
        let bytes = mix.to_side_data();
        let side_data =
            av_packet_new_side_data(pkt, AV_PKT_DATA_IAMF_MIX_GAIN_PARAM as i32, bytes.len())
                .ok_or(averror(12))?;
        side_data.copy_from_slice(&bytes);
    }
    if let Some(demix) = &c.demix {
        let bytes = demix.to_side_data();
        let side_data =
            av_packet_new_side_data(pkt, AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM as i32, bytes.len())
                .ok_or(averror(12))?;
        side_data.copy_from_slice(&bytes);
    }
    if let Some(recon) = &c.recon {
        let bytes = recon.to_side_data();
        let side_data =
            av_packet_new_side_data(pkt, AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM as i32, bytes.len())
                .ok_or(averror(12))?;
        side_data.copy_from_slice(&bytes);
    }

    // `st->discard == AVDISCARD_ALL` is not modelled (no discard field).

    pkt.stream_index = st_idx as i32;
    Ok(())
}

/// `parameter_block_obu()`.
fn parameter_block_obu(
    c: &mut IAMFDemuxContext,
    pbc: &mut AVIOContext<()>,
    len: i32,
) -> Result<(), i32> {
    let mut buf = vec![0u8; len.max(0) as usize];

    let ret = pbc.avio_read(&mut buf);
    if ret != len {
        return Err(if ret >= 0 { AVERROR_INVALIDDATA } else { ret });
    }

    let mut pb = AVIOContext::ffio_init_read_context(buf, len);

    let parameter_id = pb.ffio_read_leb();
    let Some(param_definition) = c.iamf.get_param_definition(parameter_id) else {
        // "Non existent parameter_id %d referenced in a parameter block. Ignoring"
        return Ok(());
    };
    let param_definition = param_definition.clone();
    let audio_element = param_definition
        .audio_element
        .and_then(|idx| c.iamf.audio_elements.get(idx).cloned());
    let param = param_definition.param.clone();

    let duration;
    let constant_subblock_duration;
    let nb_subblocks;
    let mut total_duration = 0u32;

    if param_definition.mode == 0 {
        duration = pb.ffio_read_leb();
        if duration == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if let Some(el) = &audio_element {
            let codec_config = c.iamf.require_codec_config(el.codec_config_id)?;
            if i64::from(duration)
                > rustmpeg_util::av_rescale(
                    i64::from(codec_config.nb_samples),
                    i64::from(codec_config.sample_rate),
                    i64::from(param.parameter_rate),
                )
            {
                // "Invalid block duration in parameter_id %u"
                return Err(AVERROR_INVALIDDATA);
            }
        }
        constant_subblock_duration = pb.ffio_read_leb();
        if constant_subblock_duration == 0 {
            nb_subblocks = pb.ffio_read_leb();
        } else {
            if constant_subblock_duration > duration {
                // "Invalid block duration in parameter_id %u"
                return Err(AVERROR_INVALIDDATA);
            }
            nb_subblocks = duration / constant_subblock_duration;
            total_duration = duration;
        }
    } else {
        duration = param.duration;
        constant_subblock_duration = param.constant_subblock_duration;
        nb_subblocks = param.nb_subblocks;
    }

    if nb_subblocks > duration || nb_subblocks > len.max(0) as u32 {
        // "Invalid duration or subblock count in parameter_id %u"
        return Err(AVERROR_INVALIDDATA);
    }

    let mut out_param = av_iamf_param_definition_alloc(param.type_, nb_subblocks)
        .ok_or(averror(12))?;

    out_param.parameter_id = param.parameter_id;
    out_param.type_ = param.type_;
    out_param.parameter_rate = param.parameter_rate;
    out_param.duration = duration;
    out_param.constant_subblock_duration = constant_subblock_duration;
    out_param.nb_subblocks = nb_subblocks;

    for i in 0..nb_subblocks {
        let mut subblock_duration = constant_subblock_duration;

        if param_definition.mode == 0 && constant_subblock_duration == 0 {
            subblock_duration = pb.ffio_read_leb();
            if subblock_duration > duration.wrapping_sub(total_duration) {
                // "Invalid subblock durations in parameter_id %u"
                return Err(AVERROR_INVALIDDATA);
            }
            total_duration = total_duration.wrapping_add(subblock_duration);
        } else if i == nb_subblocks - 1 {
            subblock_duration = duration.wrapping_sub(i.wrapping_mul(constant_subblock_duration));
        }

        match out_param.get_subblock_mut(i) {
            Some(AVIAMFParamSubblock::MixGain(mix)) => {
                mix.animation_type = pb.ffio_read_leb() as i32;
                if mix.animation_type > AV_IAMF_ANIMATION_TYPE_BEZIER as i32 {
                    // C frees the param and returns success.
                    return Ok(());
                }

                mix.start_point_value = av_make_q(sign_extend(pb.avio_rb16() as i32, 16), 1 << 8);
                if mix.animation_type >= AV_IAMF_ANIMATION_TYPE_LINEAR as i32 {
                    mix.end_point_value =
                        av_make_q(sign_extend(pb.avio_rb16() as i32, 16), 1 << 8);
                }
                if mix.animation_type == AV_IAMF_ANIMATION_TYPE_BEZIER as i32 {
                    mix.control_point_value =
                        av_make_q(sign_extend(pb.avio_rb16() as i32, 16), 1 << 8);
                    mix.control_point_relative_time = av_make_q(pb.avio_r8(), 1 << 8);
                }
                mix.subblock_duration = subblock_duration;
            }
            Some(AVIAMFParamSubblock::Demixing(demix)) => {
                demix.dmixp_mode = pb.avio_r8() as u32 >> 5;
                demix.subblock_duration = subblock_duration;
            }
            Some(AVIAMFParamSubblock::ReconGain(recon)) => {
                let element = audio_element
                    .as_ref()
                    .map(|el| &el.element)
                    .ok_or(AVERROR_INVALIDDATA)?;
                for (layer_idx, layer) in element.layers.iter().enumerate() {
                    if layer.flags & AV_IAMF_LAYER_FLAG_RECON_GAIN != 0 {
                        let recon_gain_flags = pb.ffio_read_leb();
                        let bitcount = 7 + 5 * u32::from(recon_gain_flags & 0x80 != 0);
                        let recon_gain_flags =
                            (recon_gain_flags & 0x7F) | ((recon_gain_flags & 0xFF00) >> 1);
                        for j in 0..bitcount {
                            if recon_gain_flags & (1 << j) != 0 {
                                if let Some(row) = recon.recon_gain.get_mut(layer_idx) {
                                    if let Some(v) = row.get_mut(j as usize) {
                                        *v = pb.avio_r8() as u8;
                                    }
                                }
                            }
                        }
                    }
                }
                recon.subblock_duration = subblock_duration;
            }
            None => return Err(AVERROR_INVALIDDATA),
        }
    }

    // Underread warning omitted (logging).

    if param_definition.mode == 0 && constant_subblock_duration == 0 && total_duration != duration
    {
        // "Invalid duration in parameter block"
        return Err(AVERROR_INVALIDDATA);
    }

    match param.type_ {
        AV_IAMF_PARAMETER_DEFINITION_MIX_GAIN => c.mix = Some(out_param),
        AV_IAMF_PARAMETER_DEFINITION_DEMIXING => c.demix = Some(out_param),
        AV_IAMF_PARAMETER_DEFINITION_RECON_GAIN => c.recon = Some(out_param),
        _ => return Err(AVERROR_INVALIDDATA),
    }

    Ok(())
}

/// `ff_iamf_read_packet()`: read OBUs until one audio frame OBU produced a
/// packet. Returns the number of bytes consumed.
pub fn ff_iamf_read_packet(
    streams: &[AVStream],
    c: &mut IAMFDemuxContext,
    pb: &mut AVIOContext<()>,
    max_size: i32,
    stream_id_offset: i32,
    pkt: &mut AVPacket,
) -> Result<i32, i32> {
    let mut max_size = max_size;
    let mut read = 0i32;

    loop {
        let mut header = [0u8; MAX_IAMF_OBU_HEADER_SIZE
            + rustmpeg_codec_core::codec_par::AV_INPUT_BUFFER_PADDING_SIZE];

        let ret = pb.ffio_ensure_seekback(i64::from(
            MAX_IAMF_OBU_HEADER_SIZE.min(max_size.max(0) as usize) as i32,
        ));
        if ret < 0 {
            return Err(ret);
        }
        let want = MAX_IAMF_OBU_HEADER_SIZE.min(max_size.max(0) as usize);
        let size = pb.avio_read(&mut header[..want]);
        if size < 0 {
            return Err(size);
        }
        if size != want as i32 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut obu = IamfObuHeader::default();
        let len = ff_iamf_parse_obu_header(&header, size, &mut obu)?;
        if obu.obu_size > max_size as u32 || len > i32::MAX - read {
            // "Failed to read obu"
            return Err(AVERROR_INVALIDDATA);
        }
        pb.avio_seek(-i64::from(size - obu.start_pos), 1);

        read += len;
        if obu.type_ >= IAMF_OBU_IA_AUDIO_FRAME && obu.type_ <= IAMF_OBU_IA_AUDIO_FRAME_ID17 {
            audio_frame_obu(
                streams,
                c,
                pb,
                pkt,
                obu.obu_size as i32,
                obu.type_,
                obu.skip_samples,
                obu.discard_padding,
                stream_id_offset,
                obu.type_ == IAMF_OBU_IA_AUDIO_FRAME,
            )?;
            return Ok(read);
        } else if obu.type_ == IAMF_OBU_IA_PARAMETER_BLOCK {
            parameter_block_obu(c, pb, obu.obu_size as i32)?;
        } else if obu.type_ == IAMF_OBU_IA_TEMPORAL_DELIMITER {
            c.mix = None;
            c.demix = None;
            c.recon = None;
        } else {
            let offset = pb.avio_skip(i64::from(obu.obu_size));
            if offset < 0 {
                return Err(offset as i32);
            }
        }
        max_size = max_size.wrapping_sub(len);
        if max_size < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if max_size == 0 {
            break;
        }
    }

    Ok(read)
}

/// `ff_iamf_read_deinit()`.
pub fn ff_iamf_read_deinit(c: &mut IAMFDemuxContext) {
    c.read_deinit();
}

/// `AVERROR_EOF` re-export.
pub const EOF: i32 = AVERROR_EOF;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_read_short_at_eof_is_invalid() {
        let data = vec![1u8; 10];
        let mut pb = AVIOContext::ffio_init_read_context(data, 10);
        let mut pkt = AVPacket::default();
        // request 10 bytes: exactly available
        assert_eq!(av_get_packet(&mut pb, &mut pkt, 10), 10);
        assert_eq!(pkt.data(), &[1u8; 10]);
        // next read hits EOF: avio_read returns AVERROR_EOF
        let mut pkt2 = AVPacket::default();
        assert_eq!(av_get_packet(&mut pb, &mut pkt2, 10), AVERROR_EOF);
    }

    #[test]
    fn find_stream_matches_offset() {
        use rustmpeg_format_core::context::AVStream;
        let mut a = AVStream::new(0);
        a.id = 5;
        let mut b = AVStream::new(1);
        b.id = 7;
        let streams = vec![a, b];
        assert_eq!(find_stream_by_id(&streams, 5, 0), Some(0));
        assert_eq!(find_stream_by_id(&streams, 7, 0), Some(1));
        assert_eq!(find_stream_by_id(&streams, 2, 5), Some(1));
        assert_eq!(find_stream_by_id(&streams, 3, 0), None);
    }
}
