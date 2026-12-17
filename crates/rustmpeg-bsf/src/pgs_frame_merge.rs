//! `pgs_frame_merge` bitstream filter
//! (`libavcodec/bsf/pgs_frame_merge.c`, release/9.1).
//!
//! HDMV PGS presentation graphic streams arrive as packets carrying a
//! single segment (palette, object, presentation, window, end-of-display).
//! This filter merges the segments of one display set into a single output
//! packet, which is emitted when the end-of-display-set segment is seen.
//! Packets that already contain a complete display set are passed through
//! unchanged.
//!
//! The packet properties (timestamps, ...) of a merged output come from the
//! packet that carried the presentation-composition segment
//! (`av_packet_copy_props(pkt, in)`); the `KEY` flag is derived from the
//! presentation segment's state field and `CORRUPT` is set when a display
//! set is incomplete or unparsable, exactly like C.
//!
//! Buffering follows the C `AVBSFContext` loop: [`PgsFrameMergeBsf::filter`]
//! consumes one input packet and may return `AVERROR(EAGAIN)` (no output
//! yet), and [`PgsFrameMergeBsf::drain`] runs the filter without new input
//! until the remaining buffered display set is output.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HDMV_PGS_SUBTITLE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{BitstreamFilter, AVERROR_EAGAIN};
use rustmpeg_util::{pkt_flag, AVPacket, AVERROR_EOF};

use crate::rb16;

// `PGSSegmentType`.
#[allow(dead_code)]
const PALETTE_SEGMENT: u8 = 0x14;
#[allow(dead_code)]
const OBJECT_SEGMENT: u8 = 0x15;
const PRESENTATION_SEGMENT: u8 = 0x16;
#[allow(dead_code)]
const WINDOW_SEGMENT: u8 = 0x17;
const END_DISPLAY_SET_SEGMENT: u8 = 0x80;

/// The `pgs_frame_merge` bitstream filter.
#[derive(Debug, Default, Clone)]
pub struct PgsFrameMergeBsf {
    /// Packets queued from `filter` calls (`AVBSFContext` input FIFO).
    fifo: std::collections::VecDeque<AVPacket>,
    /// `ctx->in`: the packet currently being consumed.
    in_pkt: Option<AVPacket>,
    /// `ctx->buffer_pkt`: the display set being assembled.
    buffer_pkt: Option<AVPacket>,
    presentation_found: i32,
    pkt_flags: i32,
}

impl PgsFrameMergeBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `frame_merge_flush`.
    fn flush_state(&mut self) {
        self.presentation_found = 0;
        self.pkt_flags = 0;
        self.in_pkt = None;
        self.buffer_pkt = None;
        self.fifo.clear();
    }

    /// `frame_merge_output`.
    fn frame_merge_output(&mut self, mut src: AVPacket) -> AVPacket {
        if self.presentation_found == 0 {
            self.pkt_flags |= pkt_flag::CORRUPT;
        }
        self.presentation_found = 0;
        src.flags |= self.pkt_flags;
        self.pkt_flags = 0;
        src
    }

    /// One iteration of `frame_merge_filter`.
    fn process(&mut self) -> Result<Option<AVPacket>, i32> {
        if self.in_pkt.is_none() {
            match self.fifo.pop_front() {
                Some(pkt) => self.in_pkt = Some(pkt),
                None => {
                    // ff_bsf_get_packet_ref returned EOF.
                    if self.buffer_pkt.is_some() {
                        // Output remaining data.
                        self.pkt_flags |= pkt_flag::CORRUPT;
                        let pkt = self.buffer_pkt.take().unwrap();
                        return Ok(Some(self.frame_merge_output(pkt)));
                    }
                    return Err(AVERROR_EOF);
                }
            }
        }

        let mut in_pkt = self.in_pkt.take().unwrap();
        if in_pkt.size() == 0 {
            // av_packet_unref(in); return AVERROR(EAGAIN);
            return Err(AVERROR_EAGAIN);
        }
        in_pkt.flags &= !pkt_flag::KEY; // will be detected in the stream

        // Validate packet data and find display_end segment.
        let data = in_pkt.data().to_vec();
        let mut size = data.len();
        let mut i = 0usize;
        let mut display = 0;
        let mut presentation = 0;

        while i + 3 <= data.len() {
            let segment_type = data[i];
            let segment_len = rb16(&data[i + 1..]) as usize + 3;

            if i + segment_len > data.len() {
                break; // Invalid, segments can't span packets
            }
            if segment_type == PRESENTATION_SEGMENT && self.presentation_found != 0 {
                break; // Invalid, there can be only one
            }
            if segment_type == PRESENTATION_SEGMENT {
                if segment_len < 11 {
                    break; // Invalid presentation segment length
                }
                self.presentation_found = 1;
                presentation = 1;
                let state = data[i + 10] & 0xc0;
                if state != 0 {
                    self.pkt_flags |= pkt_flag::KEY;
                } else {
                    self.pkt_flags &= !pkt_flag::KEY;
                }
            }
            i += segment_len;
            if segment_type == END_DISPLAY_SET_SEGMENT {
                size = i;
                display = 1;
                break;
            }
        }

        let buffer_size = self.buffer_pkt.as_ref().map_or(0, AVPacket::size);
        if display != 0 && buffer_size == 0 && size == data.len() {
            // passthrough
            return Ok(Some(self.frame_merge_output(in_pkt)));
        }
        if display == 0 && i != data.len() {
            // "Failed to parse PGS segments." - force output what we have.
            size = data.len();
            display = 1;
            self.pkt_flags |= pkt_flag::CORRUPT;
        }

        if presentation != 0 {
            // av_packet_copy_props(pkt, in);
            let mut buffer = self.buffer_pkt.take().unwrap_or_else(|| AVPacket::new(&[]));
            crate::copy_packet_props(&mut buffer, &in_pkt);
            self.buffer_pkt = Some(buffer);
        }

        // pos = pkt->size; av_grow_packet(pkt, size); memcpy(...)
        {
            let buffer = self.buffer_pkt.take().unwrap_or_else(|| AVPacket::new(&[]));
            let mut out_data = buffer.data().to_vec();
            out_data.extend_from_slice(&data[..size]);
            self.buffer_pkt = Some(crate::packet_with_data(&buffer, out_data));
        }

        if size == data.len() {
            // av_packet_unref(in)
        } else {
            in_pkt.offset += size; // in->data += size; in->size -= size;
            self.in_pkt = Some(in_pkt);
        }

        if display != 0 {
            let pkt = self.buffer_pkt.take().unwrap();
            return Ok(Some(self.frame_merge_output(pkt)));
        }
        Err(AVERROR_EAGAIN)
    }

    /// Runs the filter at end of input: outputs the remaining buffered
    /// display set (if any), then returns `Ok(None)`.
    pub fn drain(&mut self) -> Result<Option<AVPacket>, i32> {
        match self.process() {
            Err(e) if e == AVERROR_EOF => Ok(None),
            other => other,
        }
    }
}

impl BitstreamFilter for PgsFrameMergeBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // codec_ids = { AV_CODEC_ID_HDMV_PGS_SUBTITLE, AV_CODEC_ID_NONE }
        if par.codec_id != AV_CODEC_ID_HDMV_PGS_SUBTITLE {
            return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        }
        self.flush_state();
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        self.fifo.push_back(packet.clone());
        self.process()
    }

    fn flush(&mut self) {
        self.flush_state();
    }

    fn name(&self) -> &'static str {
        "pgs_frame_merge"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_H264};
    use rustmpeg_codec_core::codec_par::AVCodecParameters;

    fn init(bsf: &mut PgsFrameMergeBsf) {
        bsf.init(&AVCodecParameters::new(
            AVMEDIA_TYPE_SUBTITLE,
            AV_CODEC_ID_HDMV_PGS_SUBTITLE,
        ))
        .unwrap();
    }

    /// One PGS segment: type, 16-bit length, payload.
    fn segment(type_: u8, payload: &[u8]) -> Vec<u8> {
        let mut v = vec![type_, (payload.len() >> 8) as u8, payload.len() as u8];
        v.extend_from_slice(payload);
        v
    }

    fn pcs(state: u8) -> Vec<u8> {
        // width, height, frame rate, composition number, state, palette
        // update, palette id, number of objects
        segment(0x16, &[0, 64, 0, 48, 0x10, 0, 0, state, 0, 0, 1])
    }

    fn end() -> Vec<u8> {
        segment(0x80, &[])
    }

    #[test]
    fn complete_display_set_passes_through() {
        let mut bsf = PgsFrameMergeBsf::new();
        init(&mut bsf);
        let mut data = pcs(0x80);
        data.extend_from_slice(&end());
        let mut pkt = AVPacket::new(&data);
        pkt.pts = 7;
        let out = bsf.filter(&pkt).unwrap().expect("passthrough");
        assert_eq!(out.data(), data.as_slice());
        assert_eq!(out.pts, 7);
        assert_eq!(out.flags & pkt_flag::KEY, pkt_flag::KEY);
    }

    #[test]
    fn merges_segments_until_end_of_display_set() {
        let mut bsf = PgsFrameMergeBsf::new();
        init(&mut bsf);
        let p1 = pcs(0x80);
        let p2 = segment(0x14, &[0, 0, 0, 1, 2, 3]);
        let p3 = end();
        let mut first = AVPacket::new(&p1);
        first.pts = 10;
        assert_eq!(bsf.filter(&first).err(), Some(AVERROR_EAGAIN));
        assert_eq!(bsf.filter(&AVPacket::new(&p2)).err(), Some(AVERROR_EAGAIN));
        let out = bsf.filter(&AVPacket::new(&p3)).unwrap().expect("merged");
        let mut expected = p1.clone();
        expected.extend_from_slice(&p2);
        expected.extend_from_slice(&p3);
        assert_eq!(out.data(), expected.as_slice());
        // Properties come from the presentation segment packet.
        assert_eq!(out.pts, 10);
        assert_eq!(out.flags & pkt_flag::KEY, pkt_flag::KEY);
    }

    #[test]
    fn incomplete_display_set_is_flushed_as_corrupt() {
        let mut bsf = PgsFrameMergeBsf::new();
        init(&mut bsf);
        let p1 = pcs(0x00);
        assert_eq!(bsf.filter(&AVPacket::new(&p1)).err(), Some(AVERROR_EAGAIN));
        let out = bsf.drain().unwrap().expect("flushed");
        assert_eq!(out.data(), p1.as_slice());
        assert_eq!(out.flags & pkt_flag::CORRUPT, pkt_flag::CORRUPT);
        // Presentation state 0 clears the key flag.
        assert_eq!(out.flags & pkt_flag::KEY, 0);
        assert!(bsf.drain().unwrap().is_none());
    }

    #[test]
    fn unparsable_segments_are_forced_out_corrupt() {
        let mut bsf = PgsFrameMergeBsf::new();
        init(&mut bsf);
        // A segment whose declared length overruns the packet.
        let bad = vec![0x14, 0x00, 0x10, 1, 2, 3];
        let out = bsf.filter(&AVPacket::new(&bad)).unwrap().expect("forced");
        assert_eq!(out.data(), bad.as_slice());
        assert_eq!(out.flags & pkt_flag::CORRUPT, pkt_flag::CORRUPT);
    }

    #[test]
    fn empty_packet_is_dropped() {
        let mut bsf = PgsFrameMergeBsf::new();
        init(&mut bsf);
        assert_eq!(bsf.filter(&AVPacket::new(&[])).err(), Some(AVERROR_EAGAIN));
    }

    #[test]
    fn wrong_codec_is_rejected() {
        let mut bsf = PgsFrameMergeBsf::new();
        let par = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_H264);
        assert_eq!(bsf.init(&par), Err(rustmpeg_util::error::averror(22)));
    }
}
