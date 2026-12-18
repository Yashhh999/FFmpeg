//! ACM demuxer - port of `libavformat/acm.c` (`ff_acm_demuxer`), `FFmpeg`
//! release/9.1.
//!
//! The 14-byte "extradata" is read from offset 0 (the probe magic included):
//!
//! ```text
//! [0..4)   magic 0x97280301 (probe only)
//! [4..8)   duration numerator (LE32); st->duration = value / channels
//! [8..10)  channels (LE16, must be > 0)
//! [10..12) sample rate (LE16, must be > 0)
//! [12..14) decoder level/rows
//! ```
//!
//! Packets are `ff_raw_read_partial_packet` reads of 1024 bytes. There is no
//! ACM muxer in `FFmpeg` 9.1: fixtures are crafted from the header logic and
//! checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_INTERPLAY_ACM, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

/// `RAW_PACKET_SIZE` (libavformat/rawdec.c).
const RAW_PACKET_SIZE: i32 = 1024;

/// `AVPROBE_SCORE_MAX / 3 * 2`.
const AVPROBE_SCORE_ACM: i32 = 100 / 3 * 2;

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

/// `ffio_read_size` (libavformat/aviobuf.c): read exactly `buf.len()` bytes.
/// EOF and short reads map to `AVERROR_INVALIDDATA`.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    match io.avio_read(buf) {
        Ok(n) if n == buf.len() => Ok(()),
        Err(e) if e != AVERROR_EOF => Err(e),
        _ => Err(AVERROR_INVALIDDATA),
    }
}

/// `acm_probe`: big-endian magic 0x97280301.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if b(0) != 0x97 || b(1) != 0x28 || b(2) != 0x03 || b(3) != 0x01 {
        return 0;
    }
    AVPROBE_SCORE_ACM
}

/// Interplay ACM demuxer (`ff_acm_demuxer`).
#[derive(Debug, Default)]
pub struct AcmDemuxer;

impl AcmDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for AcmDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "acm"
    }

    fn long_name(&self) -> &'static str {
        "Interplay ACM"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_INTERPLAY_ACM;

        // ff_get_extradata(s, st->codecpar, s->pb, 14).
        let mut extradata = [0u8; 14];
        ffio_read_size(io, &mut extradata)?;
        st.codecpar.extradata = extradata.to_vec();

        st.codecpar.ch_layout.nb_channels =
            i32::from(u16::from_le_bytes([extradata[8], extradata[9]]));
        st.codecpar.sample_rate = i32::from(u16::from_le_bytes([extradata[10], extradata[11]]));
        if st.codecpar.ch_layout.nb_channels <= 0 || st.codecpar.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.start_time = 0;
        st.duration = i64::from(u32::from_le_bytes([
            extradata[4],
            extradata[5],
            extradata[6],
            extradata[7],
        ])) / i64::from(st.codecpar.ch_layout.nb_channels);
        // need_parsing = AVSTREAM_PARSE_FULL_RAW is a demux.c consumer concern:
        // there is no parser for Interplay ACM in FFmpeg 9.1.
        st.time_base = set_pts_info(1, st.codecpar.sample_rate);

        ctx.format_name = "acm".to_string();
        ctx.format_long_name = "Interplay ACM".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // ff_raw_read_partial_packet (libavformat/rawdec.c).
        let pos = io.avio_tell();
        let mut data = vec![0u8; RAW_PACKET_SIZE as usize];
        let n = io.avio_read(&mut data)?;
        if n == 0 {
            // avio_read_partial reports EOF when no byte is left.
            return Err(AVERROR_EOF);
        }
        data.truncate(n);
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_heuristics() {
        assert_eq!(probe_bytes(&[0x97, 0x28, 0x03, 0x01]), 66);
        assert_eq!(probe_bytes(&[0x97, 0x28, 0x03, 0x02]), 0);
        assert_eq!(probe_bytes(&[0x97, 0x28]), 0);
        assert_eq!(probe_bytes(&[]), 0);
    }

    #[test]
    fn header_reads_extradata_from_offset_zero() {
        // magic + LE duration 4000, channels 2, rate 22050, level/rows 0x2100.
        let mut file = vec![0x97, 0x28, 0x03, 0x01];
        file.extend_from_slice(&4000u32.to_le_bytes());
        file.extend_from_slice(&2u16.to_le_bytes());
        file.extend_from_slice(&22050u16.to_le_bytes());
        file.extend_from_slice(&[0x00, 0x21]);
        file.extend_from_slice(&[0xAA; 3000]);

        let mut demux = AcmDemuxer::new();
        let mut ctx = AVFormatContext::new("acm_basic");
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.ch_layout.nb_channels, 2);
        assert_eq!(st.codecpar.sample_rate, 22050);
        assert_eq!(st.duration, 2000);
        assert_eq!(st.start_time, 0);
        assert_eq!(st.time_base, AVRational::new(1, 22050));
        assert_eq!(st.codecpar.extradata, file[..14]);

        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p0.pos, p0.size()), (14, 1024));
        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p1.pos, p1.size()), (1038, 1024));
        let p2 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p2.pos, p2.size()), (2062, 952));
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );
    }

    #[test]
    fn header_rejects_bad_channels_rate_and_short_extradata() {
        let run = |hdr: &[u8]| {
            let mut demux = AcmDemuxer::new();
            let mut ctx = AVFormatContext::new("acm_bad");
            let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(hdr);
            demux.read_header(&mut ctx, &mut io)
        };
        let mut chan0 = vec![0x97, 0x28, 0x03, 0x01, 0, 0, 0, 0, 0, 0, 0x22, 0x56, 0, 0];
        assert_eq!(run(&chan0).unwrap_err(), AVERROR_INVALIDDATA);
        chan0[8] = 2;
        chan0[10] = 0;
        chan0[11] = 0;
        assert_eq!(run(&chan0).unwrap_err(), AVERROR_INVALIDDATA);
        assert_eq!(run(&[0x97; 6]).unwrap_err(), AVERROR_INVALIDDATA);
    }
}
