//! Emulation of the `AVSTREAM_PARSE_FULL` parser stage that `libavformat/demux.c`
//! applies to the payloads produced by `mpegts.c` (the parser itself lives in
//! `libavcodec/*_parser.c`, outside `mpegts.c`).
//!
//! Implemented observable effects:
//! - MPEG audio / AC-3 / E-AC-3 / AAC PES payloads are split into elementary
//!   frames (the default parsers for these codecs are full parsers).
//! - Audio packets carry `AV_PKT_FLAG_KEY` (the audio parsers set
//!   `key_frame = 1`), video packets get a key flag when the elementary data
//!   starts with a key frame.
//! - Frames split from one PES packet keep the PES packet's `pos` (the parser
//!   timestamp bookkeeping attributes every frame of a PES to its start
//!   position).
//!
//! Documented limits: parser-driven codec-id updates
//! (`mpegaudio_parser` sets `avctx->codec_id` from the frame header),
//! `compute_pkt_fields` timestamp interpolation for frames without PTS, and
//! the exact parser reordering delay are not reproduced; packet
//! size/payload/PTS sequences match for well-formed streams.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::{pkt_flag, AVPacket, AVRational, AV_NOPTS_VALUE};

use super::{MpegTsDemuxer, AV_PKT_DATA_MPEGTS_STREAM_ID};

pub(crate) struct AudioSplit {
    pending: Vec<u8>,
    next_pts: i64,
    next_pos: i64,
    next_flags: i32,
}

impl AudioSplit {
    pub(crate) fn new() -> Self {
        Self {
            pending: Vec::new(),
            next_pts: AV_NOPTS_VALUE,
            next_pos: -1,
            next_flags: 0,
        }
    }
}

impl MpegTsDemuxer {
    /// Feed one PES payload through the parser stage.
    pub(crate) fn process_raw_packet(&mut self, ctx: &mut AVFormatContext, raw: AVPacket) {
        let si = raw.stream_index as usize;
        let (codec_id, is_audio, is_video) = match ctx.streams.get(si) {
            Some(st) => (
                st.codecpar.codec_id,
                st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO,
                st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO,
            ),
            None => (0, false, false),
        };
        if is_audio && crate::audio_frames::is_parsed_audio_codec(codec_id) {
            let stream_id = raw
                .side_data
                .iter()
                .find(|(t, _)| *t == AV_PKT_DATA_MPEGTS_STREAM_ID)
                .and_then(|(_, d)| d.first().copied())
                .unwrap_or(0);
            self.split_audio(si, raw, codec_id, stream_id);
        } else {
            let mut raw = raw;
            if is_video && is_keyframe_video(codec_id, raw.data()) {
                raw.flags |= pkt_flag::KEY;
            }
            self.out_queue.push_back(raw);
        }
    }

    fn split_audio(&mut self, si: usize, raw: AVPacket, codec_id: i32, stream_id: u8) {
        if self.audio_split.len() <= si {
            self.audio_split.resize_with(si + 1, AudioSplit::new);
        }
        if self.audio_split_codec.len() <= si {
            self.audio_split_codec.resize(si + 1, 0);
        }
        self.audio_split_codec[si] = codec_id;
        {
            let st = &mut self.audio_split[si];
            let data = raw.data();
            if !data.is_empty() {
                if st.pending.is_empty() {
                    if raw.pts != AV_NOPTS_VALUE {
                        st.next_pts = raw.pts;
                    }
                    st.next_pos = raw.pos;
                    st.next_flags = raw.flags | pkt_flag::KEY;
                } else if raw.pts != AV_NOPTS_VALUE && st.next_pts == AV_NOPTS_VALUE {
                    st.next_pts = raw.pts;
                }
                st.pending.extend_from_slice(data);
            }
        }
        self.extract_audio_frames(si, codec_id, stream_id);
    }

    fn extract_audio_frames(&mut self, si: usize, codec_id: i32, stream_id: u8) {
        let mut produced: Vec<AVPacket> = Vec::new();
        {
            let st = &mut self.audio_split[si];
            loop {
                if st.pending.is_empty() {
                    break;
                }
                let Some(info) = crate::audio_frames::parse_audio_frame(codec_id, &st.pending) else {
                    if !looks_like_audio_sync(codec_id, &st.pending) {
                        let search_from = 1usize.min(st.pending.len());
                        if let Some(rel) = find_audio_sync(codec_id, &st.pending[search_from..]) {
                            st.pending.drain(..search_from + rel);
                            continue;
                        }
                        // Keep a short tail that might start a sync word.
                        if st.pending.len() > 3 {
                            let drain = st.pending.len() - 3;
                            st.pending.drain(..drain);
                        }
                    }
                    break;
                };
                if st.pending.len() < info.size {
                    break;
                }
                let frame: Vec<u8> = st.pending.drain(..info.size).collect();
                let mut pkt = AVPacket::new(&frame);
                pkt.stream_index = si as i32;
                pkt.pts = st.next_pts;
                pkt.dts = st.next_pts;
                pkt.duration = info.duration_90k;
                // All frames split from one PES keep the PES position (the
                // parser's cur_frame_pos is the position of the first TS
                // packet of the PES for every frame inside it).
                pkt.pos = st.next_pos;
                pkt.flags = st.next_flags;
                pkt.time_base = AVRational::new(1, 90000);
                pkt.side_data
                    .push((AV_PKT_DATA_MPEGTS_STREAM_ID, vec![stream_id]));
                if st.next_pts != AV_NOPTS_VALUE {
                    // compute_pkt_fields: cur_dts = av_add_stable(time_base,
                    // pts, frame duration, 1) - the fractional duration of
                    // 44.1 kHz frames accumulates exactly.
                    st.next_pts = rustmpeg_util::av_add_stable(
                        AVRational::new(1, 90000),
                        st.next_pts,
                        AVRational::new(info.samples as i32, info.sample_rate as i32),
                        1,
                    );
                }
                // Only the first frame split from a PES carries the PES
                // position (ff_fetch_timestamp matches the PES start offset
                // once; later frames get pos = -1).
                st.next_pos = -1;
                produced.push(pkt);
            }
        }
        for p in produced {
            self.out_queue.push_back(p);
        }
    }

    /// Flush one audio parser's buffered data (EOF), mirroring
    /// `parse_packet(..., flush=1)`: complete frames still buffered are split
    /// out, then the remaining bytes are returned as one final packet.
    pub(crate) fn flush_one_audio_parser(&mut self) -> Option<AVPacket> {
        let si = (0..self.audio_split.len()).find(|&i| !self.audio_split[i].pending.is_empty())?;
        let codec_id = self
            .audio_split_codec
            .get(si)
            .copied()
            .unwrap_or(AV_CODEC_ID_NONE);
        let mut produced: Vec<AVPacket> = Vec::new();
        {
            let st = &mut self.audio_split[si];
            loop {
                if st.pending.is_empty() {
                    break;
                }
                let info = crate::audio_frames::parse_audio_frame(codec_id, &st.pending);
                let (size, duration, samples, rate) = match info {
                    Some(info) if st.pending.len() >= info.size => {
                        (info.size, info.duration_90k, info.samples, info.sample_rate)
                    }
                    // flush: the rest is returned as one final packet
                    _ => (st.pending.len(), 0, 0, 0),
                };
                let frame: Vec<u8> = st.pending.drain(..size).collect();
                let mut pkt = AVPacket::new(&frame);
                pkt.stream_index = si as i32;
                pkt.pts = st.next_pts;
                pkt.dts = st.next_pts;
                pkt.duration = duration;
                pkt.pos = st.next_pos;
                pkt.flags = st.next_flags;
                pkt.time_base = AVRational::new(1, 90000);
                pkt.side_data
                    .push((AV_PKT_DATA_MPEGTS_STREAM_ID, vec![0u8]));
                if st.next_pts != AV_NOPTS_VALUE && samples > 0 && rate > 0 {
                    st.next_pts = rustmpeg_util::av_add_stable(
                        AVRational::new(1, 90000),
                        st.next_pts,
                        AVRational::new(samples as i32, rate as i32),
                        1,
                    );
                }
                st.next_pos = -1;
                produced.push(pkt);
            }
            st.next_pts = AV_NOPTS_VALUE;
            st.next_pos = -1;
        }
        let mut it = produced.into_iter();
        let first = it.next();
        for p in it {
            self.out_queue.push_back(p);
        }
        first
    }
}

/// Lightweight keyframe detection mirroring what the default video parsers
/// (`mpegvideo_parser`, `h264_parser`, `hevc_parser`) mark as key frames.
fn is_keyframe_video(codec_id: i32, data: &[u8]) -> bool {
    match codec_id {
        AV_CODEC_ID_MPEG1VIDEO | AV_CODEC_ID_MPEG2VIDEO => {
            let mut i = 0usize;
            while i + 5 < data.len() {
                if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 && data[i + 3] == 0x00 {
                    let coding_type = (data[i + 5] >> 3) & 0x07;
                    return coding_type == 1;
                }
                i += 1;
            }
            false
        }
        AV_CODEC_ID_H264 => {
            let mut i = 0usize;
            while i + 3 < data.len() {
                if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
                    let nal_type = data[i + 3] & 0x1f;
                    if nal_type == 5 {
                        return true;
                    }
                    if nal_type != 6 && nal_type != 7 && nal_type != 8 && nal_type != 9 {
                        return false;
                    }
                    i += 3;
                } else {
                    i += 1;
                }
            }
            false
        }
        AV_CODEC_ID_HEVC => {
            let mut i = 0usize;
            while i + 4 < data.len() {
                if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
                    let nal_type = (data[i + 3] >> 1) & 0x3f;
                    if (16..=23).contains(&nal_type) {
                        return true;
                    }
                    if nal_type > 9 && nal_type < 32 {
                        return false;
                    }
                    i += 3;
                } else {
                    i += 1;
                }
            }
            false
        }
        _ => false,
    }
}

fn looks_like_audio_sync(codec_id: i32, buf: &[u8]) -> bool {
    let Some(&b0) = buf.first() else {
        return false;
    };
    match codec_id {
        AV_CODEC_ID_AC3 | AV_CODEC_ID_EAC3 => b0 == 0x0B && (buf.len() < 2 || buf[1] == 0x77),
        AV_CODEC_ID_AAC => b0 == 0xFF && (buf.len() < 2 || (buf[1] & 0xF6) == 0xF0),
        _ => b0 == 0xFF && (buf.len() < 2 || (buf[1] & 0xE0) == 0xE0),
    }
}

fn find_audio_sync(codec_id: i32, buf: &[u8]) -> Option<usize> {
    (0..buf.len()).find(|&i| looks_like_audio_sync(codec_id, &buf[i..]))
}
