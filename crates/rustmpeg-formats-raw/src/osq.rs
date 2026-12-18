//! OSQ demuxer - port of `libavformat/osq.c` (`ff_osq_demuxer`,
//! FFmpeg release/9.1).
//!
//! Raw OSQ audio wrapped in a 48-byte header followed by a RIFF/WAVE
//! skeleton:
//!
//! ```text
//! [0..4)    "OSQ "
//! [4..8)    header size (LE32, must be 48)
//! [8..56)   OSQ header (copied verbatim into the codec extradata):
//!             [8..10)   version        (LE16, 1)
//!             [10]      bit depth
//!             [11]      channels
//!             [12..16)  sample rate    (LE32)
//!             [16..18)  frame samples  (LE16)
//!             [24..28)  duration       (LE32, low half of nb_samples)
//! [56..60)  "RIFF"
//! [60..68)  ignored (RIFF size + "WAVE")
//! [68..72)  "fmt "
//! [72..76)  fmt chunk size (LE32), payload skipped
//! [..)      more chunks; skipped until a "data" chunk
//! [..)      payload, read as 1024-byte `ff_raw_read_partial_packet`s
//! ```
//!
//! There is no OSQ muxer in FFmpeg 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag};

/// `RAW_PACKET_SIZE` (rawdec.c): `raw_packet_size` option default.
const RAW_PACKET_SIZE: i32 = 1024;

/// `MKTAG('O','S','Q',' ')`.
const OSQ_TAG: u32 = mktag(b'O', b'S', b'Q', b' ') as u32;
/// `MKTAG('R','I','F','F')`.
const RIFF_TAG: u32 = mktag(b'R', b'I', b'F', b'F') as u32;
/// `MKTAG('f','m','t',' ')`.
const FMT_TAG: u32 = mktag(b'f', b'm', b't', b' ') as u32;
/// `MKTAG('d','a','t','a')`.
const DATA_TAG: u32 = mktag(b'd', b'a', b't', b'a') as u32;

/// Byte at `off`, zero when past the end (the C probe buffer is padded).
fn b(data: &[u8], off: usize) -> u8 {
    data.get(off).copied().unwrap_or(0)
}

/// `AV_RL16` over the (zero-padded) probe buffer.
fn rl16(data: &[u8], off: usize) -> u16 {
    u16::from(b(data, off)) | (u16::from(b(data, off + 1)) << 8)
}

/// `AV_RL32` over the (zero-padded) probe buffer.
fn rl32(data: &[u8], off: usize) -> u32 {
    u32::from(rl16(data, off)) | (u32::from(rl16(data, off + 2)) << 16)
}

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    lo | (hi << 8)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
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

/// `avio_read` (loops until the buffer is full or EOF/error).
fn avio_read_full(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// `ffio_read_size` (aviobuf.c): short reads are `AVERROR_INVALIDDATA`.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    match avio_read_full(io, buf) {
        Ok(n) if n == buf.len() => Ok(()),
        Ok(_) => Err(AVERROR_INVALIDDATA),
        Err(e) if e != AVERROR_EOF => Err(e),
        Err(_) => Err(AVERROR_INVALIDDATA),
    }
}

/// `avpriv_set_pts_info(st, 64, num, den)`.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `osq_probe`: validates the magic, the 48-byte size, version 1 and the
/// nonzero fields the decoder needs.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if rl32(data, 0) != OSQ_TAG {
        return 0;
    }
    if rl32(data, 4) != 48 {
        return 0;
    }
    if rl16(data, 8) != 1 {
        return 0;
    }
    if b(data, 10) == 0 {
        return 0;
    }
    if b(data, 11) == 0 {
        return 0;
    }
    if rl32(data, 12) == 0 {
        return 0;
    }
    if rl16(data, 16) == 0 {
        return 0;
    }
    100 // AVPROBE_SCORE_MAX
}

/// OSQ demuxer (`ff_osq_demuxer`).
#[derive(Debug)]
pub struct OsqDemuxer {
    /// The `raw_packet_size` AVOption (rawdec.c, default 1024).
    pub raw_packet_size: i32,
}

impl Default for OsqDemuxer {
    fn default() -> Self {
        Self {
            raw_packet_size: RAW_PACKET_SIZE,
        }
    }
}

impl OsqDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for OsqDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "osq"
    }

    fn long_name(&self) -> &'static str {
        "raw OSQ"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let t = avio_rl32(io);
        if t != OSQ_TAG {
            return Err(AVERROR_INVALIDDATA);
        }
        let size = avio_rl32(io);
        if size != 48 {
            return Err(AVERROR_INVALIDDATA);
        }

        let st = ctx.new_stream();
        // ff_get_extradata reads the 48-byte OSQ header into codecpar.
        let mut extradata = vec![0u8; size as usize];
        ffio_read_size(io, &mut extradata)?;

        let t = avio_rl32(io);
        if t != RIFF_TAG {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 8);

        let t = avio_rl32(io);
        if t != FMT_TAG {
            return Err(AVERROR_INVALIDDATA);
        }
        let size = avio_rl32(io);
        avio_skip(io, i64::from(size));

        let mut t = avio_rl32(io);
        let mut size = avio_rl32(io);
        while t != DATA_TAG {
            avio_skip(io, i64::from(size));
            t = avio_rl32(io);
            size = avio_rl32(io);
            if io.avio_eof() {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_OSQ;
        let rate =
            u32::from_le_bytes([extradata[4], extradata[5], extradata[6], extradata[7]]) as i32;
        st.codecpar.sample_rate = rate;
        if st.codecpar.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // ch_layout.order = AV_CHANNEL_ORDER_UNSPEC; nb_channels direct.
        st.codecpar.ch_layout.nb_channels = i32::from(extradata[3]);
        if st.codecpar.ch_layout.nb_channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.start_time = 0;
        st.duration = i64::from(u32::from_le_bytes([
            extradata[16],
            extradata[17],
            extradata[18],
            extradata[19],
        ]));
        st.time_base = set_pts_info(1, st.codecpar.sample_rate);
        st.codecpar.extradata = extradata;

        ctx.format_name = "osq".to_string();
        ctx.format_long_name = "raw OSQ".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // ff_raw_read_partial_packet (libavformat/rawdec.c).
        let size = self.raw_packet_size;
        if size < 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        let pos = io.avio_tell();
        let mut data = vec![0u8; size as usize];
        let ret = io.avio_read(&mut data)?;
        if ret == 0 {
            // avio_read_partial() reports AVERROR_EOF when no byte is left.
            return Err(AVERROR_EOF);
        }
        data.truncate(ret);

        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        // Local harness convention: the packet carries the stream time base.
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_probe_buffer() -> Vec<u8> {
        let mut d = vec![0u8; 24];
        d[0..4].copy_from_slice(b"OSQ ");
        d[4..8].copy_from_slice(&48u32.to_le_bytes());
        d[8..10].copy_from_slice(&1u16.to_le_bytes());
        d[10] = 16;
        d[11] = 1;
        d[12..16].copy_from_slice(&8000u32.to_le_bytes());
        d[16..18].copy_from_slice(&256u16.to_le_bytes());
        d
    }

    #[test]
    fn probe_checks_each_field() {
        let d = valid_probe_buffer();
        assert_eq!(probe_bytes(&d), 100);
        for range in [0usize..4, 4..8, 8..10, 10..12, 12..16, 16..18] {
            let mut x = d.clone();
            x[range.clone()].fill(0);
            assert_eq!(probe_bytes(&x), 0, "zeroed {range:?}");
        }
        assert_eq!(probe_bytes(&[]), 0);
    }
}
