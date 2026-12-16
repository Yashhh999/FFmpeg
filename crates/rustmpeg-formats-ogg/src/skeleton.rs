//! Ogg Skeleton mapping (`libavformat/oggparseskeleton.c`).
//!
//! The Skeleton stream is a `fishead`-magic metadata stream with
//! `nb_header = 0`. Its header callback is special: it never returns 0, so
//! every Skeleton packet is treated as a header and the stream never ends
//! the header phase by itself (the Ogg demuxer's header loop finishes when
//! another stream does). It handles two packet kinds:
//!
//! - `fishead`: overall presentation start time (`start_num/start_den`,
//!   stored on the skeleton stream as start_time with time base
//!   `1/base_den` after `av_reduce(..., INT_MAX)`), for Skeleton versions 3
//!   and 4 only.
//! - `fisbone`: per-stream header. The target stream is found by its serial
//!   number (offset 12); a non-`-1` start granule (offset 36) is stored in
//!   that stream's `start_granule`, from where `ogg_read_header` turns it into
//!   the stream start time via the codec's granule→PTS callback.
//!
//! The skeleton stream's codec type is set to `AVMEDIA_TYPE_DATA` on every
//! header packet.

use rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_DATA;
use rustmpeg_format_core::context::{AVFormatContext, AVStream};
use rustmpeg_util::{av_reduce, AVRational};

use crate::demux::{OggDemuxer, OGG_FLAG_EOS, OGG_NOGRANULE_VALUE};

/// `ogg_find_stream`: stream index for a serial number, or -1.
fn ogg_find_stream(d: &OggDemuxer, serial: u32) -> i32 {
    d.streams
        .iter()
        .position(|os| os.serial == serial)
        .map_or(-1, |i| i as i32)
}

/// `avpriv_set_pts_info(st, 64, pts_num, pts_den)`.
fn set_pts_info(st: &mut AVStream, pts_num: u32, pts_den: u32) {
    let (num, den, _exact) = av_reduce(i64::from(pts_num), i64::from(pts_den), i64::from(i32::MAX));
    if num <= 0 || den <= 0 {
        return;
    }
    st.time_base = AVRational { num, den };
}

fn read_le16(buf: &[u8], pos: usize) -> u16 {
    u16::from_le_bytes([byte_at(buf, pos), byte_at(buf, pos + 1)])
}

fn read_le32(buf: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes([
        byte_at(buf, pos),
        byte_at(buf, pos + 1),
        byte_at(buf, pos + 2),
        byte_at(buf, pos + 3),
    ])
}

fn read_le64(buf: &[u8], pos: usize) -> u64 {
    u64::from_le_bytes([
        byte_at(buf, pos),
        byte_at(buf, pos + 1),
        byte_at(buf, pos + 2),
        byte_at(buf, pos + 3),
        byte_at(buf, pos + 4),
        byte_at(buf, pos + 5),
        byte_at(buf, pos + 6),
        byte_at(buf, pos + 7),
    ])
}

fn byte_at(buf: &[u8], pos: usize) -> u8 {
    buf.get(pos).copied().unwrap_or(0)
}

fn starts_with(buf: &[u8], magic: &[u8]) -> bool {
    buf.len() >= magic.len() && &buf[..magic.len()] == magic
}

/// What a successfully parsed fishead/fisbone asks the demuxer to store,
/// applied after the packet borrow ends.
enum Update {
    None,
    StartTime { start_time: i32, base_den: i32 },
    StartGranule { idx: usize, granule: u64 },
}

/// `skeleton_header` (`ogg_codec.header` for `fishead`).
///
/// # Errors
///
/// `-1` (upstream's bare negative return) for a packet shorter than 8 bytes,
/// an unknown skeleton version, a truncated fishead/fisbone, exactly like C.
pub fn skeleton_header(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    idx: usize,
) -> Result<i32, i32> {
    ctx.streams[idx].codecpar.codec_type = AVMEDIA_TYPE_DATA;

    let (flags, psize) = {
        let os = &d.streams[idx];
        (os.flags, os.psize)
    };
    if flags & OGG_FLAG_EOS != 0 && psize == 0 {
        return Ok(1);
    }
    if psize < 8 {
        return Err(-1);
    }

    let update = {
        let os = &d.streams[idx];
        let buf = &os.buf[os.pstart..os.pstart + os.psize];
        if starts_with(buf, b"fishead") {
            if psize < 64 {
                return Err(-1);
            }
            let version_major = i32::from(read_le16(buf, 8));
            // version_minor is only logged upstream.
            let _version_minor = i32::from(read_le16(buf, 10));
            if version_major != 3 && version_major != 4 {
                // "Unknown skeleton version %d.%d"
                return Err(-1);
            }
            // This is the overall start time; the skeleton stream is
            // timeless, so leaving it unset would make lavf assume 0.
            let start_num = read_le64(buf, 12) as i64;
            let start_den = read_le64(buf, 20) as i64;
            if start_den > 0 && start_num > 0 {
                // av_reduce(&start_time, &base_den, ..., INT_MAX) with int
                // outputs: the values are truncated exactly like C.
                let (start_time, base_den, _exact) =
                    av_reduce(start_num, start_den, i64::from(i32::MAX));
                Update::StartTime {
                    start_time,
                    base_den,
                }
            } else {
                Update::None
            }
        } else if starts_with(buf, b"fisbone") {
            if psize < 52 {
                return Err(-1);
            }
            let target_idx = ogg_find_stream(d, read_le32(buf, 12));
            let start_granule = read_le64(buf, 36);
            if target_idx < 0 {
                // "Serial number in fisbone doesn't match any stream"
                Update::None
            } else {
                let target_idx = target_idx as usize;
                if d.streams[target_idx].start_granule != OGG_NOGRANULE_VALUE {
                    // "Multiple fisbone for the same stream"
                    Update::None
                } else if start_granule != OGG_NOGRANULE_VALUE {
                    Update::StartGranule {
                        idx: target_idx,
                        granule: start_granule,
                    }
                } else {
                    Update::None
                }
            }
        } else {
            Update::None
        }
    };

    match update {
        Update::None => {}
        Update::StartTime {
            start_time,
            base_den,
        } => {
            set_pts_info(&mut ctx.streams[idx], 1, base_den as u32);
            d.streams[idx].lastpts = i64::from(start_time);
            ctx.streams[idx].start_time = i64::from(start_time);
        }
        Update::StartGranule { idx: target, granule } => {
            d.streams[target].start_granule = granule;
        }
    }

    Ok(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::OggStream;
    use rustmpeg_util::AV_NOPTS_VALUE;

    fn demux_with_packet(pkt: &[u8]) -> (OggDemuxer, AVFormatContext) {
        let mut d = OggDemuxer::new();
        let mut os = OggStream::new(7);
        os.buf = pkt.to_vec();
        os.buf.resize(pkt.len() + 64, 0);
        os.pstart = 0;
        os.psize = pkt.len();
        d.streams.push(os);
        let mut ctx = AVFormatContext::new("t.ogg");
        ctx.new_stream();
        (d, ctx)
    }

    fn fishead(version_major: u16, start_num: u64, start_den: u64) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(b"fishead\0");
        p.extend_from_slice(&version_major.to_le_bytes());
        p.extend_from_slice(&0u16.to_le_bytes());
        // C reads the overall start time directly at offsets 12/20.
        p.extend_from_slice(&start_num.to_le_bytes());
        p.extend_from_slice(&start_den.to_le_bytes());
        p.resize(64, 0);
        p
    }

    #[test]
    fn fishead_sets_stream_start_time() {
        let (mut d, mut ctx) = demux_with_packet(&fishead(4, 1000, 1000));
        assert_eq!(skeleton_header(&mut d, &mut ctx, 0).unwrap(), 1);
        // 1000/1000 reduces to 1/1.
        assert_eq!(ctx.streams[0].time_base, AVRational { num: 1, den: 1 });
        assert_eq!(ctx.streams[0].start_time, 1);
        assert_eq!(d.streams[0].lastpts, 1);
        assert_eq!(
            ctx.streams[0].codecpar.codec_type,
            rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_DATA
        );
    }

    #[test]
    fn fishead_zero_start_leaves_timing_alone() {
        let (mut d, mut ctx) = demux_with_packet(&fishead(3, 0, 1000));
        assert_eq!(skeleton_header(&mut d, &mut ctx, 0).unwrap(), 1);
        assert_eq!(ctx.streams[0].time_base, AVRational { num: 0, den: 1 });
        assert_eq!(ctx.streams[0].start_time, AV_NOPTS_VALUE);
    }

    #[test]
    fn unknown_version_or_short_packet_is_an_error() {
        let (mut d, mut ctx) = demux_with_packet(&fishead(5, 1, 1));
        assert_eq!(skeleton_header(&mut d, &mut ctx, 0), Err(-1));

        let (mut d, mut ctx) = demux_with_packet(b"fishead");
        assert_eq!(skeleton_header(&mut d, &mut ctx, 0), Err(-1));

        let (mut d, mut ctx) = demux_with_packet(&fishead(4, 1, 1)[..63]);
        assert_eq!(skeleton_header(&mut d, &mut ctx, 0), Err(-1));
    }

    #[test]
    fn eos_empty_packet_is_accepted() {
        let (mut d, mut ctx) = demux_with_packet(&[]);
        d.streams[0].flags = OGG_FLAG_EOS;
        assert_eq!(skeleton_header(&mut d, &mut ctx, 0).unwrap(), 1);
    }

    fn fisbone(serial: u32, start_granule: u64) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(b"fisbone\0");
        p.extend_from_slice(&0u32.to_le_bytes()); // offset to message headers
        p.extend_from_slice(&serial.to_le_bytes()); // at offset 12
        p.extend_from_slice(&0u32.to_le_bytes()); // nr header packets
        p.extend_from_slice(&[0u8; 16]); // granule shift/rate, preroll...
        p.extend_from_slice(&start_granule.to_le_bytes()); // at offset 36
        p.resize(52, 0);
        p
    }

    #[test]
    fn fisbone_sets_target_start_granule_once() {
        // Two streams: the skeleton (serial 7) and a target (serial 42).
        let (mut d, mut ctx) = demux_with_packet(&fisbone(42, 1234));
        d.streams.push(OggStream::new(42));
        ctx.new_stream();
        assert_eq!(skeleton_header(&mut d, &mut ctx, 0).unwrap(), 1);
        assert_eq!(d.streams[1].start_granule, 1234);

        // A second fisbone for the same stream is ignored.
        let pkt = fisbone(42, 99);
        d.streams[0].buf[..pkt.len()].copy_from_slice(&pkt);
        d.streams[0].psize = pkt.len();
        assert_eq!(skeleton_header(&mut d, &mut ctx, 0).unwrap(), 1);
        assert_eq!(d.streams[1].start_granule, 1234);
    }

    #[test]
    fn fisbone_unknown_serial_is_ignored() {
        let (mut d, mut ctx) = demux_with_packet(&fisbone(42, 1234));
        assert_eq!(skeleton_header(&mut d, &mut ctx, 0).unwrap(), 1);
        assert_eq!(d.streams.len(), 1);
    }

    #[test]
    fn fisbone_short_is_an_error() {
        let (mut d, mut ctx) = demux_with_packet(&fisbone(42, 1)[..51]);
        assert_eq!(skeleton_header(&mut d, &mut ctx, 0), Err(-1));
    }
}
