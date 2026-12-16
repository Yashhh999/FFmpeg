//! VP8-in-Ogg mapping: the demuxer side (`libavformat/oggparsevp8.c`) and
//! the VP8 parts of the Ogg muxer (`libavformat/oggenc.c`).
//!
//! Demuxer:
//! - `OVP80` stream magic (5 bytes); the first header packet is a 26-byte
//!   `OggVP8` identification header carrying width/height, sample aspect
//!   ratio and the frame rate (converted to the stream time base
//!   `1/framerate` through `avpriv_set_pts_info`). An optional second
//!   header packet (`HDRTYP` 2) carries Vorbis comments.
//! - The page granule packs `pts << 32 | invcnt << 30 | dist << 3`; the
//!   demuxer's granule→timestamp callback unpacks it (subtracting one for
//!   pages ending on an invisible frame) and marks a packet key frame when
//!   the distance field is zero.
//! - Packet durations are the VP8 `show_frame` bit (bit 4 of the frame tag),
//!   and the first packets of a page reconstruct missing timestamps from the
//!   page granule minus the summed show bits of the packets it completes.
//!
//! Muxer: the `OggVP8` header builder (26-byte identification header plus
//! the optional comment header) and the inverse granule packing used by
//! `ogg_write_packet_internal`.
//!
//! Not modelled: `AVSTREAM_PARSE_HEADERS` (`need_parsing`) has no
//! counterpart in this port; it only affects the generic
//! `avformat_find_stream_info` parser, not the packets or codec parameters
//! the demuxer returns. The Ogg demuxer also does not implement the binary
//! search seek (`ogg_read_seek`/`ogg_read_timestamp`); the VP8-specific
//! keyframe marking and `keyframe_seek` filtering it relies on are ported.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP8};
use rustmpeg_format_core::context::{AVFormatContext, AVStream};
use rustmpeg_util::{av_reduce, pkt_flag, AVERROR_INVALIDDATA, AVRational, AV_NOPTS_VALUE};

use crate::demux::{OggDemuxer, OGG_FLAG_EOS};
use crate::mux::OggStreamContext;
use crate::vorbis;

/// `VP8_HEADER_SIZE`: the `OggVP8` identification header length.
pub const VP8_HEADER_SIZE: usize = 26;

fn read_be16(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}

fn read_be24(b: &[u8]) -> u32 {
    u32::from_be_bytes([0, b[0], b[1], b[2]])
}

fn read_be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

fn put_be16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn put_be24(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&[(v >> 16) as u8, (v >> 8) as u8, v as u8]);
}

fn put_be32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_be_bytes());
}

/// Byte at `pos` of the packet buffer, or 0 past the end (C reads the
/// zeroed `AV_INPUT_BUFFER_PADDING_SIZE` padding there).
fn byte_at(buf: &[u8], pos: usize) -> u8 {
    buf.get(pos).copied().unwrap_or(0)
}

/// `avpriv_set_pts_info(st, 64, pts_num, pts_den)`: reduce the time base
/// with `av_reduce(..., INT_MAX)` and ignore invalid (non-positive) values.
fn set_pts_info(st: &mut AVStream, pts_num: u32, pts_den: u32) {
    let (num, den, _exact) = av_reduce(i64::from(pts_num), i64::from(pts_den), i64::from(i32::MAX));
    if num <= 0 || den <= 0 {
        return;
    }
    st.time_base = AVRational::new(num, den);
}

/// `vp8_header` (`ogg_codec.header` for `OVP80`).
///
/// Returns 1 for a parsed header packet (0x01 identification or 0x02
/// comment), 0 when the packet does not look like a header (start of the
/// actual VP8 data).
///
/// # Errors
///
/// `AVERROR_INVALIDDATA` for a malformed `OggVP8` header packet (truncated
/// identification header, unknown version/header type).
pub fn vp8_header(d: &mut OggDemuxer, ctx: &mut AVFormatContext, idx: usize) -> Result<i32, i32> {
    let os = &d.streams[idx];
    if os.psize < 7 || byte_at(&os.buf, os.pstart) != 0x4f {
        return Ok(0);
    }
    let p = &os.buf[os.pstart..os.pstart + os.psize];
    let st = &mut ctx.streams[idx];

    match p[5] {
        // OggVP8 identification header.
        0x01 => {
            if p.len() < VP8_HEADER_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            if p[6] != 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            st.codecpar.width = i32::from(read_be16(&p[8..]));
            st.codecpar.height = i32::from(read_be16(&p[10..]));
            st.sample_aspect_ratio.num = read_be24(&p[12..]) as i32;
            st.sample_aspect_ratio.den = read_be24(&p[15..]) as i32;
            // AVRational fields are int in C; the u32 values wrap into them.
            let framerate = AVRational::new(read_be32(&p[18..]) as i32, read_be32(&p[22..]) as i32);
            set_pts_info(st, framerate.den as u32, framerate.num as u32);
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_VP8;
        }
        // OggVP8 comment header (Vorbis comments after "OVP80\2 ").
        0x02 => {
            if p[6] != 0x20 {
                return Err(AVERROR_INVALIDDATA);
            }
            // ff_vorbis_stream_comment's return value is ignored upstream.
            let _ = vorbis::stream_comment(st, &p[7..]);
        }
        _ => return Err(AVERROR_INVALIDDATA),
    }
    Ok(1)
}

/// `vp8_gptopts`: unpack the VP8 granule.
///
/// `granule = pts << 32 | invcnt << 30 | dist << 3`; `invcnt` is 3 for a
/// page ending on a visible frame and counts invisible frames otherwise.
/// The returned timestamp is the end of the last frame on the page, so one
/// is subtracted when that frame is invisible. `dist == 0` marks a key
/// frame (the packet that starts the page).
pub fn vp8_gptopts(d: &mut OggDemuxer, idx: usize, granule: u64, dts: Option<&mut i64>) -> u64 {
    let invcnt = u64::from((granule >> 30) & 3 == 0);
    let pts = (granule >> 32).wrapping_sub(invcnt);
    let dist = (granule >> 3) & 0x07ff_ffff;

    if dist == 0 {
        d.streams[idx].pflags |= pkt_flag::KEY;
    }
    if let Some(dts) = dts {
        *dts = pts as i64;
    }
    pts
}

/// `vp8_packet` (`ogg_codec.packet` for `OVP80`).
///
/// The duration of a VP8 packet is its `show_frame` bit. When a page
/// completes several packets and the first ones have no timestamp yet, the
/// granule of the page (the end of its last frame) minus the summed show
/// bits reconstructs their PTS/DTS.
///
/// # Errors
///
/// Never fails today (the upstream callback always returns 0); the
/// `Result` keeps the `ogg_codec.packet` callback shape.
pub fn vp8_packet(d: &mut OggDemuxer, ctx: &mut AVFormatContext, idx: usize) -> Result<i32, i32> {
    let (lastpts, flags, segp, nsegs, pstart, psize, granule) = {
        let os = &d.streams[idx];
        (
            os.lastpts,
            os.flags,
            os.segp,
            os.nsegs,
            os.pstart,
            os.psize,
            os.granule,
        )
    };

    if (lastpts == 0 || lastpts == AV_NOPTS_VALUE) && flags & OGG_FLAG_EOS == 0 {
        let duration = {
            let os = &d.streams[idx];
            let mut duration = i64::from((byte_at(&os.buf, pstart) >> 4) & 1);
            // Walk the remaining packets of the page to sum their show bits.
            let mut last_pkt = pstart + psize;
            let mut next_pkt = last_pkt;
            for seg in segp..nsegs {
                let ss = os.segments[seg as usize] as usize;
                if ss < 255 {
                    duration += i64::from((byte_at(&os.buf, last_pkt) >> 4) & 1);
                    last_pkt = next_pkt + ss;
                }
                next_pkt += ss;
            }
            duration
        };
        // C computes `vp8_gptopts(...) - duration` in uint64 then stores it
        // into the int64_t lastpts/lastdts.
        let last = vp8_gptopts(d, idx, granule, None).wrapping_sub(duration as u64) as i64;
        let os = &mut d.streams[idx];
        os.lastpts = last;
        os.lastdts = last;
        let st = &mut ctx.streams[idx];
        if st.start_time == AV_NOPTS_VALUE {
            st.start_time = last;
            if st.duration != 0 && st.duration != AV_NOPTS_VALUE {
                st.duration = st.duration.wrapping_sub(st.start_time);
            }
        }
    }

    let os = &mut d.streams[idx];
    if os.psize > 0 {
        os.pduration = i32::from((byte_at(&os.buf, os.pstart) >> 4) & 1);
    }
    Ok(0)
}

/// `ogg_build_vp8_headers`: the `OggVP8` identification header (and the
/// optional comment header when the stream carries metadata).
///
/// The identification header stores the stream time base as
/// `den/num`. Like upstream, a valid `r_frame_rate` first overrides the
/// stream time base with its inverse (`OggVP8` requires PTS to advance by
/// one per visible frame).
///
/// # Errors
///
/// Never fails today (the upstream builder only fails on allocation); the
/// `Result` keeps `ogg_init`'s error propagation shape.
pub fn build_vp8_headers(
    st: &mut AVStream,
    oggstream: &mut OggStreamContext,
    bitexact: bool,
) -> Result<(), i32> {
    let mut h = Vec::with_capacity(VP8_HEADER_SIZE);
    h.push(0x4f); // HDRID
    h.extend_from_slice(b"VP80"); // Identifier
    h.push(1); // HDRTYP
    h.push(1); // VMAJ
    h.push(0); // VMIN
    put_be16(&mut h, st.codecpar.width as u16);
    put_be16(&mut h, st.codecpar.height as u16);
    put_be24(&mut h, st.sample_aspect_ratio.num as u32);
    put_be24(&mut h, st.sample_aspect_ratio.den as u32);
    if st.r_frame_rate.num > 0 && st.r_frame_rate.den > 0 {
        set_pts_info(st, st.r_frame_rate.den as u32, st.r_frame_rate.num as u32);
    }
    put_be32(&mut h, st.time_base.den as u32);
    put_be32(&mut h, st.time_base.num as u32);
    oggstream.header_len[0] = h.len();
    oggstream.header[0] = Some(h);

    // Optional second packet: VorbisComment.
    if !st.metadata.is_empty() {
        let mut p = crate::mux::write_vorbiscomment(7, bitexact, &st.metadata, false);
        oggstream.header_len[1] = p.len();
        p[..7].copy_from_slice(b"OVP80\x02\x20");
        oggstream.header[1] = Some(p);
    }

    oggstream.isvp8 = true;
    Ok(())
}

/// `ogg_write_packet_internal`'s VP8 granule packing (the inverse of
/// [`vp8_gptopts`]).
#[must_use]
pub fn vp8_granule(oggstream: &OggStreamContext, pkt: &rustmpeg_util::AVPacket) -> i64 {
    let first = pkt.data().first().copied().unwrap_or(0);
    let visible = (first >> 4) & 1;
    let pts = pkt.pts.wrapping_add(pkt.duration);
    let mut invcnt = (oggstream.last_granule >> 30) & 3;
    invcnt = if visible != 0 {
        3
    } else if invcnt == 3 {
        0
    } else {
        invcnt + 1
    };
    let dist = if pkt.flags & pkt_flag::KEY != 0 {
        0
    } else {
        ((oggstream.last_granule >> 3) & 0x07ff_ffff) + 1
    };

    (pts << 32) | (invcnt << 30) | (dist << 3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::OggStream;
    use crate::vorbiscomment;
    use rustmpeg_util::AVPacket;

    fn demux_with_stream() -> OggDemuxer {
        let mut d = OggDemuxer::new();
        d.streams.push(OggStream::new(0));
        d
    }

    /// A demuxer with one stream whose current packet is `pkt`.
    fn demux_with_packet(pkt: &[u8]) -> (OggDemuxer, AVFormatContext) {
        let mut d = OggDemuxer::new();
        let mut os = OggStream::new(0);
        os.buf = pkt.to_vec();
        os.buf.resize(pkt.len() + 64, 0); // AV_INPUT_BUFFER_PADDING_SIZE
        os.pstart = 0;
        os.psize = pkt.len();
        d.streams.push(os);
        let mut ctx = AVFormatContext::new("t.ogg");
        ctx.new_stream();
        (d, ctx)
    }

    fn ovp8_ident() -> Vec<u8> {
        let mut h = vec![0x4f];
        h.extend_from_slice(b"VP80");
        h.extend_from_slice(&[1, 1, 0]);
        h.extend_from_slice(&64u16.to_be_bytes());
        h.extend_from_slice(&48u16.to_be_bytes());
        h.extend_from_slice(&[0, 0, 1]); // sar num
        h.extend_from_slice(&[0, 0, 1]); // sar den
        h.extend_from_slice(&10u32.to_be_bytes()); // framerate num
        h.extend_from_slice(&1u32.to_be_bytes()); // framerate den
        assert_eq!(h.len(), VP8_HEADER_SIZE);
        h
    }

    #[test]
    fn header_parses_identification() {
        let (mut d, mut ctx) = demux_with_packet(&ovp8_ident());
        assert_eq!(vp8_header(&mut d, &mut ctx, 0).unwrap(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_VP8);
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.width, 64);
        assert_eq!(st.codecpar.height, 48);
        assert_eq!(st.sample_aspect_ratio, AVRational::new(1, 1));
        assert_eq!(st.time_base, AVRational::new(1, 10));
        // oggparsevp8.c leaves extradata empty (the VP8 keyframe header is
        // in-band).
        assert!(st.codecpar.extradata.is_empty());
    }

    #[test]
    fn header_rejects_malformed_identification() {
        // Truncated (25 bytes).
        let (mut d, mut ctx) = demux_with_packet(&ovp8_ident()[..25]);
        assert_eq!(vp8_header(&mut d, &mut ctx, 0).unwrap_err(), AVERROR_INVALIDDATA);

        // Unknown VMAJ.
        let mut bad = ovp8_ident();
        bad[6] = 2;
        let (mut d, mut ctx) = demux_with_packet(&bad);
        assert_eq!(vp8_header(&mut d, &mut ctx, 0).unwrap_err(), AVERROR_INVALIDDATA);

        // Unknown header type.
        let mut bad = ovp8_ident();
        bad[5] = 3;
        let (mut d, mut ctx) = demux_with_packet(&bad);
        assert_eq!(vp8_header(&mut d, &mut ctx, 0).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn header_parses_comment_and_passes_data_packets() {
        let mut pkt = vec![0x4f];
        pkt.extend_from_slice(b"VP80");
        pkt.extend_from_slice(&[2, 0x20]);
        vorbiscomment::write_comment(&mut pkt, &[("title".into(), "t".into())], "vendor");
        let (mut d, mut ctx) = demux_with_packet(&pkt);
        assert_eq!(vp8_header(&mut d, &mut ctx, 0).unwrap(), 1);
        assert_eq!(ctx.streams[0].metadata, vec![("title".to_string(), "t".to_string())]);

        // A VP8 data frame is not a header: the callback returns 0.
        let (mut d, mut ctx) = demux_with_packet(&[0x30, 0x00, 0x00, 0x9d, 0x01, 0x2a]);
        assert_eq!(vp8_header(&mut d, &mut ctx, 0).unwrap(), 0);
    }

    #[test]
    fn packet_duration_is_the_show_frame_bit() {
        for (first, expected) in [(0x10u8, 1i32), (0x00, 0)] {
            let (mut d, mut ctx) = demux_with_packet(&[first; 8]);
            d.streams[0].lastpts = 1; // skip granule-based timestamp reconstruction
            vp8_packet(&mut d, &mut ctx, 0).unwrap();
            assert_eq!(d.streams[0].pduration, expected, "first byte {first:#x}");
        }
    }

    #[test]
    fn packet_reconstructs_missing_timestamps_from_page_granule() {
        // Current packet is visible, followed by one visible and one
        // invisible packet in the same page. Page granule pts = 3.
        let mut d = demux_with_stream();
        d.streams[0].buf = vec![0x10, 0x10, 0x00];
        d.streams[0].pstart = 0;
        d.streams[0].psize = 1;
        d.streams[0].segp = 1;
        d.streams[0].nsegs = 3;
        d.streams[0].segments[..3].copy_from_slice(&[1, 1, 1]);
        d.streams[0].granule = (3u64 << 32) | (3 << 30);
        let mut ctx = AVFormatContext::new("t.ogg");
        ctx.new_stream();
        vp8_packet(&mut d, &mut ctx, 0).unwrap();
        // duration = 1 + 1 + 0, granule pts = 3 => first packet pts = 1.
        assert_eq!(d.streams[0].lastpts, 1);
        assert_eq!(d.streams[0].lastdts, 1);
        assert_eq!(ctx.streams[0].start_time, 1);
    }

    #[test]
    fn set_pts_info_reduces_and_rejects_invalid() {
        let mut st = AVStream::new(0);
        st.time_base = AVRational::new(1, 1_000_000);
        set_pts_info(&mut st, 1, 10);
        assert_eq!(st.time_base, AVRational::new(1, 10));
        // 30000/1001 reduces exactly.
        set_pts_info(&mut st, 1001, 30000);
        assert_eq!(st.time_base, AVRational::new(1001, 30000));
        // Invalid time bases are ignored (avpriv_set_pts_info logs).
        let before = st.time_base;
        set_pts_info(&mut st, 0, 10);
        assert_eq!(st.time_base, before);
        set_pts_info(&mut st, 10, 0);
        assert_eq!(st.time_base, before);
    }

    #[test]
    fn gptopts_unpacks_pts_and_marks_keyframes() {
        let mut d = demux_with_stream();
        // Visible last frame: invcnt 3, pts 5, dist 4 (not a keyframe).
        let granule = (5u64 << 32) | (3 << 30) | (4 << 3);
        let mut dts = 0i64;
        assert_eq!(vp8_gptopts(&mut d, 0, granule, Some(&mut dts)), 5);
        assert_eq!(dts, 5);
        assert_eq!(d.streams[0].pflags & pkt_flag::KEY, 0);

        // Keyframe page: dist 0 sets the key flag.
        let granule = (1u64 << 32) | (3 << 30);
        assert_eq!(vp8_gptopts(&mut d, 0, granule, None), 1);
        assert_eq!(d.streams[0].pflags & pkt_flag::KEY, pkt_flag::KEY);
    }

    #[test]
    fn gptopts_subtracts_one_for_invisible_frame() {
        let mut d = demux_with_stream();
        // invcnt 0 => page ends on an invisible frame: pts is one less.
        let granule = 7u64 << 32;
        assert_eq!(vp8_gptopts(&mut d, 0, granule, None), 6);
        // Granule 0 wraps like the C uint64 arithmetic.
        assert_eq!(vp8_gptopts(&mut d, 0, 0, None), u64::MAX);
    }

    #[test]
    fn granule_packing_roundtrips_visible_and_invisible() {
        let mut d = demux_with_stream();
        let mut os = OggStreamContext::new(0);
        os.isvp8 = true;
        // First packet: keyframe, visible, pts 0 duration 1.
        let mut pkt = AVPacket::new(&[0x10]);
        pkt.flags = pkt_flag::KEY;
        pkt.pts = 0;
        pkt.duration = 1;
        let g = vp8_granule(&os, &pkt);
        assert_eq!(g, (1i64 << 32) | (3 << 30));
        assert_eq!(vp8_gptopts(&mut d, 0, g as u64, None), 1);
        os.last_granule = g;

        // Second packet: non-key, visible.
        let mut pkt = AVPacket::new(&[0x10]);
        pkt.pts = 1;
        pkt.duration = 1;
        let g = vp8_granule(&os, &pkt);
        assert_eq!(g, (2i64 << 32) | (3 << 30) | (1 << 3));
        os.last_granule = g;

        // Third packet: invisible frame (show bit 0) increments invcnt.
        let mut pkt = AVPacket::new(&[0x00]);
        pkt.pts = 2;
        pkt.duration = 0;
        let g = vp8_granule(&os, &pkt);
        // Last granule invcnt was 3 -> wraps to 0 for the invisible frame,
        // and dist keeps counting from the previous granule.
        assert_eq!(g, (2i64 << 32) | (2 << 3));
        // gptopts reports the end of the next visible frame: pts 2 - 1 = 1.
        assert_eq!(vp8_gptopts(&mut d, 0, g as u64, None), 1);
        os.last_granule = g;

        // Fourth packet: invisible again -> invcnt 1.
        let mut pkt = AVPacket::new(&[0x00]);
        pkt.pts = 2;
        pkt.duration = 0;
        let g = vp8_granule(&os, &pkt);
        assert_eq!(g, (2i64 << 32) | (1 << 30) | (3 << 3));
        os.last_granule = g;
    }
}
