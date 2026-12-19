//! MP4 `iamf` mapping: the IAMF-related helpers of `libavformat/mov.c` and
//! `libavformat/movenc.c` (FFmpeg release/9.1).
//!
//! # Scope
//!
//! Upstream the IAMF structures are carried by an `AVStreamGroup` set on the
//! MP4 `iamf` sample entry (`iacb` box) and packetized into IA samples. The
//! workspace `AVFormatContext` has no stream groups and its MOV demuxer/muxer
//! are a reduced port, so this module exposes the self-contained pieces:
//!
//! * [`mov_read_iacb`] - the `iacb` box payload of `mov_read_iacb()`:
//!   `configurationVersion`, the LEB128 descriptor size and
//!   `ff_iamfdec_read_descriptors()`.
//! * [`mov_write_iacb_tag`] - `mov_write_iacb_tag()`: size + `iacb` fourcc +
//!   version + LEB128 `ff_iamf_write_descriptors()` output.
//! * [`MovIamfTrack`] / [`mov_init_iamf_track`] - `mov_init_iamf_track()`:
//!   builds the IAMF context from the stream groups and records the first and
//!   last stream index of the IA sample.
//! * [`mov_build_iamf_packet`] - `mov_build_iamf_packet()`: accumulates one
//!   OBU per stream packet into the IA sample.
//! * [`fix_stream_ids`] - `fix_stream_ids()`: shifts IAMF stream ids so they
//!   cannot collide with non-IAMF ones.
//!
//! # Documented limits
//!
//! * The MOV-level plumbing (`MOVStreamContext.iamf`, `stsd` `iamf` sample
//!   entry fields - channels 0 / sample rate 0 - `mov_update_iamf_streams()`
//!   index-entry copying and the `AVDISCARD_ALL`-aware packet loop) stays in
//!   the existing MOV modules, which do not model stream groups.
//! * `mov_init_iamf_track()` asserts on non-IAMF stream groups; the port
//!   skips them.

#![allow(non_upper_case_globals)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use rustmpeg_format_core::aviobuf::{AVIOContext, DynBuffer, avio_get_dyn_buf, avio_open_dyn_buf};
use rustmpeg_format_core::context::AVStream;
use rustmpeg_util::frame::AVPacket;
use rustmpeg_util::{AVERROR_INVALIDDATA, av_log2};

use crate::iamf::*;
use crate::iamf_parse::ff_iamfdec_read_descriptors;
use crate::iamf_writer::{
    ff_iamf_add_audio_element, ff_iamf_add_mix_presentation, ff_iamf_write_audio_frame,
    ff_iamf_write_descriptors, ff_iamf_write_parameter_blocks,
};

/// Workspace errno constants.
const EAGAIN: i32 = 11;
const EINVAL: i32 = 22;

/// `MKTAG('i','a','m','f')`.
pub const IAMF_TAG: u32 = mktag(b'i', b'a', b'm', b'f');

/// `configurationVersion` of the `iacb` box.
pub const IAMF_BOX_VERSION: u8 = 1;

/// Append `val` as LEB128 (`ffio_write_leb` on a byte vector).
fn append_leb(out: &mut Vec<u8>, val: u32) {
    let len = (av_log2(val) + 7) / 7;
    for i in 0..len {
        let mut byte = ((val >> (7 * i)) & 0x7f) as u8;
        if i < len - 1 {
            byte |= 0x80;
        }
        out.push(byte);
    }
}

/// `mov_read_iacb()` payload part: parse the `iacb` box body (everything
/// after the box header) into an [`IAMFContext`].
pub fn mov_read_iacb(data: &[u8]) -> Result<IAMFContext, i32> {
    if data.len() < 5 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut pb = AVIOContext::ffio_init_read_context(data.to_vec(), data.len() as i32);

    let version = pb.avio_r8();
    if version != i32::from(IAMF_BOX_VERSION) {
        // "%s configurationVersion %d"
        return Err(AVERROR_INVALIDDATA);
    }

    let descriptors_size = pb.ffio_read_leb();
    if descriptors_size == 0 || descriptors_size > i32::MAX as u32 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut descriptors = vec![0u8; descriptors_size as usize];
    let ret = pb.avio_read(&mut descriptors);
    if ret != descriptors_size as i32 {
        return Err(if ret < 0 { ret } else { AVERROR_INVALIDDATA });
    }

    let mut descriptor_pb =
        AVIOContext::ffio_init_read_context(descriptors, descriptors_size as i32);
    let mut iamf = IAMFContext::default();
    ff_iamfdec_read_descriptors(&mut iamf, &mut descriptor_pb, descriptors_size as i32)?;

    Ok(iamf)
}

/// `mov_write_iacb_tag()`: the complete `iacb` box (size + fourcc + version +
/// LEB128 descriptor size + descriptors).
pub fn mov_write_iacb_tag(iamf: &IAMFContext) -> Result<Vec<u8>, i32> {
    let mut dyn_bc = avio_open_dyn_buf();

    ff_iamf_write_descriptors(iamf, &mut dyn_bc)?;

    let (dyn_size, dyn_buf) = avio_get_dyn_buf(&mut dyn_bc);

    let mut body = Vec::with_capacity(dyn_size as usize + 8);
    body.push(IAMF_BOX_VERSION); // configurationVersion
    append_leb(&mut body, dyn_size as u32);
    body.extend_from_slice(&dyn_buf);

    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend_from_slice(&((body.len() + 8) as u32).to_be_bytes());
    out.extend_from_slice(b"iacb");
    out.extend_from_slice(&body);

    Ok(out)
}

/// `MOVTrack` fields used by the IAMF packetization.
pub struct MovIamfTrack {
    pub iamf: IAMFContext,
    pub first_iamf_idx: i32,
    pub last_iamf_idx: i32,
    /// `track->tag` (`iamf`).
    pub tag: u32,
    /// `track->iamf_buf`.
    pub iamf_buf: AVIOContext<DynBuffer>,
}

/// `mov_init_iamf_track()`: `None` when there is no IAMF stream group.
pub fn mov_init_iamf_track(
    stream_groups: &[StreamGroup],
    streams: &[AVStream],
) -> Result<Option<MovIamfTrack>, i32> {
    let mut first_iamf_idx = i32::MAX;
    let mut last_iamf_idx = 0;
    let mut nb_audio_elements = 0;
    let mut nb_mix_presentations = 0;

    for stg in stream_groups {
        if stg.type_ == AV_STREAM_GROUP_PARAMS_IAMF_AUDIO_ELEMENT {
            nb_audio_elements += 1;
        }
        if stg.type_ == AV_STREAM_GROUP_PARAMS_IAMF_MIX_PRESENTATION {
            nb_mix_presentations += 1;
        }
    }

    if nb_audio_elements == 0 && nb_mix_presentations == 0 {
        return Ok(None);
    }

    if !(1..=2).contains(&nb_audio_elements) || nb_mix_presentations < 1 {
        // "There must be >= 1 and <= 2 IAMF_AUDIO_ELEMENT and at least one
        // IAMF_MIX_PRESENTATION stream groups to write a IMAF track"
        return Err(EINVAL);
    }

    let mut iamf = IAMFContext::default();
    for stg in stream_groups {
        match stg.type_ {
            AV_STREAM_GROUP_PARAMS_IAMF_AUDIO_ELEMENT => {
                for idx in &stg.stream_indexes {
                    first_iamf_idx = first_iamf_idx.min(*idx);
                    last_iamf_idx = last_iamf_idx.max(*idx);
                }
                ff_iamf_add_audio_element(&mut iamf, stg, streams)?;
            }
            AV_STREAM_GROUP_PARAMS_IAMF_MIX_PRESENTATION => {
                ff_iamf_add_mix_presentation(&mut iamf, stg, streams)?;
            }
            // C av_assert0(0)s; groups are not IAMF-only locally.
            _ => {}
        }
    }

    let iamf_buf = avio_open_dyn_buf();

    Ok(Some(MovIamfTrack {
        iamf,
        first_iamf_idx,
        last_iamf_idx,
        tag: IAMF_TAG,
        iamf_buf,
    }))
}

/// `mov_build_iamf_packet()`.
///
/// Returns `Err(AVERROR(EAGAIN))` while the IA sample is still incomplete;
/// on the last stream packet the packet payload is replaced by the assembled
/// sample and the accumulator is reset.
pub fn mov_build_iamf_packet(
    track: &mut MovIamfTrack,
    streams: &[AVStream],
    pkt: &mut AVPacket,
) -> Result<(), i32> {
    let stream_index = pkt.stream_index;

    if stream_index == track.first_iamf_idx {
        ff_iamf_write_parameter_blocks(&track.iamf, &mut track.iamf_buf, pkt)?;
    }

    let id = streams
        .get(stream_index.max(0) as usize)
        .ok_or(EINVAL)?
        .id;
    ff_iamf_write_audio_frame(&mut track.iamf, &mut track.iamf_buf, id as u32, pkt)?;

    if stream_index != track.last_iamf_idx {
        return Err(rustmpeg_util::error::averror(EAGAIN));
    }

    let (size, data) = avio_get_dyn_buf(&mut track.iamf_buf);
    if size == 0 {
        if pkt.size() != 0 {
            // Either all or none of the packets for a single IA Sample may be empty.
            return Err(AVERROR_INVALIDDATA);
        }
        return Ok(());
    }

    *pkt = AVPacket::new(&data[..size as usize]);
    pkt.stream_index = track.first_iamf_idx;

    track.iamf_buf = avio_open_dyn_buf();

    Ok(())
}

/// `fix_stream_ids()`: shift the ids of the streams that belong to IAMF audio
/// element groups so they do not collide with other streams. Returns the
/// offset that was applied (`MOVStreamContext.iamf_stream_offset`, 0 when no
/// shift happened).
pub fn fix_stream_ids(streams: &mut [AVStream], stream_groups: &[StreamGroup]) -> i32 {
    let mut is_iamf = vec![false; streams.len()];
    for stg in stream_groups {
        if stg.type_ == AV_STREAM_GROUP_PARAMS_IAMF_AUDIO_ELEMENT {
            for idx in &stg.stream_indexes {
                if let Some(v) = is_iamf.get_mut(*idx as usize) {
                    *v = true;
                }
            }
        }
    }

    let mut highest_id = 0;
    let mut lowest_iamf_id = i32::MAX;

    for (i, st) in streams.iter().enumerate() {
        if !is_iamf[i] {
            highest_id = highest_id.max(st.id);
        }
    }

    for stg in stream_groups {
        if stg.type_ != AV_STREAM_GROUP_PARAMS_IAMF_AUDIO_ELEMENT {
            continue;
        }
        for idx in &stg.stream_indexes {
            if let Some(st) = streams.get(*idx as usize) {
                lowest_iamf_id = lowest_iamf_id.min(st.id);
            }
        }
    }

    if highest_id < lowest_iamf_id {
        return 0;
    }

    highest_id += i32::from(lowest_iamf_id == 0);
    let mut i = 0;
    while highest_id > 1 && i < stream_groups.len() {
        let stg = &stream_groups[i];
        if stg.type_ == AV_STREAM_GROUP_PARAMS_IAMF_AUDIO_ELEMENT {
            for idx in &stg.stream_indexes {
                if let Some(st) = streams.get_mut(*idx as usize) {
                    st.id += highest_id;
                }
            }
        }
        i += 1;
    }

    highest_id
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leb_roundtrip() {
        let mut v = Vec::new();
        append_leb(&mut v, 0);
        assert_eq!(v, vec![0]);
        v.clear();
        append_leb(&mut v, 44100);
        assert_eq!(v, vec![0xC4, 0xD8, 0x02]);
    }

    #[test]
    fn fix_ids_shifts_when_collision() {
        use rustmpeg_format_core::context::AVStream;
        let mut s0 = AVStream::new(0);
        s0.id = 0;
        let mut s1 = AVStream::new(1);
        s1.id = 5;
        let mut streams = vec![s0, s1];
        let mut stg = StreamGroup::new(
            0,
            AV_STREAM_GROUP_PARAMS_IAMF_AUDIO_ELEMENT,
            StreamGroupParams::IamfAudioElement(AVIAMFAudioElement::default()),
        );
        stg.add_stream(0).unwrap();
        let groups = vec![stg];
        // highest non-iamf id = 5, lowest iamf id = 0 -> shift by 6
        assert_eq!(fix_stream_ids(&mut streams, &groups), 6);
        assert_eq!(streams[0].id, 6);
        assert_eq!(streams[1].id, 5);
    }
}
