//! QOA demuxer - port of `libavformat/qoadec.c` (`ff_qoa_demuxer`), `FFmpeg`
//! release/9.1.
//!
//! Global header (8 bytes, followed by frame headers):
//!
//! ```text
//! [0..4)   "qoaf"
//! [4..8)   total samples (BE32)
//! ```
//!
//! Each frame starts with an 8-byte header read by the demuxer:
//!
//! ```text
//! [0]      channels
//! [1..4)   sample rate (BE24)
//! [4..6)   frame duration (BE16)
//! [6..8)   frame size including this header (BE16)
//! ```
//!
//! `read_header` reads channels/rate from the first frame header and seeks
//! back 4 bytes so packet reads start at the same offset (the port assumes a
//! seekable AVIO; upstream `ffio_ensure_seekback` buffers otherwise). There is
//! no QOA muxer in `FFmpeg` 9.1: fixtures are crafted from the header logic and
//! checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_QOA, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_QOA: i32 = 100;

/// `MKBETAG('q','o','a','f')`.
const QOA_MAGIC: u32 = 0x716F_6166;

/// `AVERROR(EINVAL)`, returned when a frame header declares less than its own
/// 8 bytes (`ffio_read_size` with a negative size).
const AVERROR_EINVAL: i32 = -22;

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
}

/// `avio_rb24`.
fn avio_rb24(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_rb16(io);
    (hi << 16) | lo
}

/// `avio_skip`: seek when possible, otherwise read and discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

/// `ffio_read_size` (libavformat/aviobuf.c): read exactly `buf.len()` bytes.
/// EOF and short reads map to `AVERROR_INVALIDDATA`.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    match io.avio_read(buf) {
        Ok(n) if n == buf.len() => Ok(()),
        Err(e) if e != AVERROR_EOF => Err(e),
        _ => Err(AVERROR_INVALIDDATA),
    }
}

/// `qoa_probe`: "qoaf" magic plus non-zero samples, channels, rate and the two
/// frame-header words (needs 16 probe bytes).
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rb16 = |i: usize| u16::from_be_bytes([b(i), b(i + 1)]);
    let rb24 = |i: usize| u32::from_be_bytes([0, b(i), b(i + 1), b(i + 2)]);
    let rb32 = |i: usize| u32::from_be_bytes([b(i), b(i + 1), b(i + 2), b(i + 3)]);
    if data.len() < 16
        || rb32(0) != QOA_MAGIC
        || rb32(4) == 0
        || b(8) == 0
        || rb24(9) == 0
        || rb16(12) == 0
        || rb16(14) == 0
    {
        return 0;
    }
    AVPROBE_SCORE_QOA
}

/// QOA demuxer (`ff_qoa_demuxer`).
#[derive(Debug, Default)]
pub struct QoaDemuxer;

impl QoaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for QoaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "qoa"
    }

    fn long_name(&self) -> &'static str {
        "QOA"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();

        avio_skip(io, 4);
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_QOA;
        st.duration = i64::from(avio_rb32(io));
        st.start_time = 0;

        // ffio_ensure_seekback(pb, 4) is a no-op for the seekable AVIO
        // abstraction used here (file / in-memory inputs).
        st.codecpar.ch_layout.nb_channels = avio_r8(io) as i32;
        if st.codecpar.ch_layout.nb_channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.sample_rate = avio_rb24(io) as i32;
        if st.codecpar.sample_rate == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // avio_seek(pb, -4, SEEK_CUR): rewind to the first frame header.
        io.avio_seek(-4, 1)?;

        st.time_base = set_pts_info(1, st.codecpar.sample_rate);

        ctx.format_name = "qoa".to_string();
        ctx.format_long_name = "QOA".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }

        let pos = io.avio_tell();
        let mut hdr = [0u8; 8];
        // C: ret = avio_read(pb, hdr, 8); if (ret != 8) return AVERROR_EOF.
        if io.avio_read(&mut hdr).unwrap_or(0) != 8 {
            return Err(AVERROR_EOF);
        }

        let duration = u16::from_be_bytes([hdr[4], hdr[5]]);
        let size = u16::from_be_bytes([hdr[6], hdr[7]]);
        if usize::from(size) < hdr.len() {
            // av_new_packet(size) then ffio_read_size(pb, data + 8, size - 8)
            // with a negative size: avio_read returns AVERROR(EINVAL).
            return Err(AVERROR_EINVAL);
        }
        let mut data = vec![0u8; usize::from(size)];
        data[..hdr.len()].copy_from_slice(&hdr);
        ffio_read_size(io, &mut data[hdr.len()..])?;

        let mut pkt = AVPacket::new(&data);
        pkt.stream_index = 0;
        pkt.pos = pos;
        pkt.duration = i64::from(duration);
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn frame(channels: u8, rate: u32, samples: u16, size: u16, fill: u8) -> Vec<u8> {
        let mut v = vec![channels];
        v.extend_from_slice(&rate.to_be_bytes()[1..]);
        v.extend_from_slice(&samples.to_be_bytes());
        v.extend_from_slice(&size.to_be_bytes());
        v.extend(std::iter::repeat_n(
            fill,
            usize::from(size).saturating_sub(8),
        ));
        v
    }

    fn file(samples: u32, frames: &[Vec<u8>]) -> Vec<u8> {
        let mut v = b"qoaf".to_vec();
        v.extend_from_slice(&samples.to_be_bytes());
        for f in frames {
            v.extend_from_slice(f);
        }
        v
    }

    #[test]
    fn probe_heuristics() {
        assert_eq!(
            probe_bytes(&file(100, &[frame(2, 44100, 20, 64, 0x11)])),
            100
        );
        assert_eq!(probe_bytes(&file(0, &[frame(2, 44100, 20, 64, 0x11)])), 0);
        assert_eq!(probe_bytes(&file(100, &[frame(0, 44100, 20, 64, 0x11)])), 0);
        assert_eq!(probe_bytes(&file(100, &[frame(2, 0, 20, 64, 0x11)])), 0);
        assert_eq!(probe_bytes(&file(100, &[frame(2, 44100, 0, 64, 0x11)])), 0);
        assert_eq!(probe_bytes(&file(100, &[frame(2, 44100, 20, 0, 0x11)])), 0);
        assert_eq!(
            probe_bytes(&file(100, &[frame(2, 44100, 20, 64, 0x11)])[..15]),
            0
        );
        assert_eq!(probe_bytes(b"qoa"), 0);
        assert_eq!(probe_bytes(&[]), 0);
    }

    #[test]
    fn header_and_packets() {
        let data = file(
            1000,
            &[frame(2, 44100, 20, 64, 0x11), frame(2, 44100, 20, 64, 0x22)],
        );
        let mut demux = QoaDemuxer::new();
        let mut ctx = AVFormatContext::new("qoa_basic");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.ch_layout.nb_channels, 2);
        assert_eq!(st.codecpar.sample_rate, 44100);
        assert_eq!(st.duration, 1000);
        assert_eq!(st.time_base, AVRational::new(1, 44100));

        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p0.pos, p0.size(), p0.duration), (8, 64, 20));
        assert_eq!(&p0.data()[8..], &[0x11; 56]);
        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p1.pos, p1.size(), p1.duration), (72, 64, 20));
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );
    }

    #[test]
    fn short_payload_and_small_frame_size() {
        let mut bad = file(100, &[frame(1, 8000, 20, 64, 0x33)]);
        bad.truncate(bad.len() - 10);
        let mut demux = QoaDemuxer::new();
        let mut ctx = AVFormatContext::new("qoa_short");
        let mut io = MemoryIo::from_slice(&bad);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        let small = file(100, &[frame(1, 8000, 20, 4, 0x33)]);
        let mut demux = QoaDemuxer::new();
        let mut ctx = AVFormatContext::new("qoa_small");
        let mut io = MemoryIo::from_slice(&small);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EINVAL
        );
    }
}
