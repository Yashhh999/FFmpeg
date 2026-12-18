//! HCOM demuxer - port of `libavformat/hcom.c` (`ff_hcom_demuxer`,
//! FFmpeg release/9.1).
//!
//! Macintosh HCOM is a tree-dictionary ADPCM codec. The container is a
//! classic Macintosh file with an `FSSD` marker at offset 65 and the
//! `HCOM` magic at offset 128; the header carries the compression type, a
//! sample-rate divisor and the dictionary, which is copied verbatim into
//! the codec extradata:
//!
//! ```text
//! [0..65)   Macintosh header (ignored by the demuxer)
//! [65..69)  "FSSD"                         (probed)
//! [69..83)  ignored
//! [83..87)  data size      (BE32, unused)
//! [87..91)  resource size  (BE32, unused)
//! [91..128) ignored
//! [128..132) "HCOM"                        (probed)
//! [132..136) huffman count (BE32, unused)
//! [136..140) ignored
//! [140..144) compression type (BE32, 0 or 1)
//! [144..148) sample-rate divisor (BE32, 1..4)
//! [148..150) dictionary entries (BE16)
//! [150..)   dictionary (4 bytes per entry), one byte skipped,
//!           final byte = initial sample
//! ```
//!
//! The payload is read through `ff_pcm_read_packet` (block_align 4).
//! There is no HCOM muxer in FFmpeg 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::pcm::pcm_read_packet;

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
        Err(e) if e != rustmpeg_util::AVERROR_EOF => Err(e),
        Err(_) => Err(AVERROR_INVALIDDATA),
    }
}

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

/// `hcom_probe`: `FSSD` at 65 and `HCOM` at 128 (a probe buffer shorter than
/// 132 bytes never matches).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 132 {
        return 0;
    }
    if &data[65..69] == b"FSSD" && &data[128..132] == b"HCOM" {
        100 // AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// HCOM demuxer (`ff_hcom_demuxer`).
#[derive(Debug, Default)]
pub struct HcomDemuxer;

impl HcomDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for HcomDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "hcom"
    }

    fn long_name(&self) -> &'static str {
        "Macintosh HCOM"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 83);
        let _data_size = avio_rb32(io);
        let _rsrc_size = avio_rb32(io);
        avio_skip(io, 128 - 91 + 4);
        let _huffcount = avio_rb32(io);
        avio_skip(io, 4);
        let compresstype = avio_rb32(io);
        if compresstype > 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let divisor = avio_rb32(io);
        if divisor == 0 || divisor > 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let dict_entries = avio_rb16(io);

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        // Upstream assigns nb_channels directly, so the mask stays 0.
        st.codecpar.ch_layout.nb_channels = 1;
        st.codecpar.sample_rate = (22050 / divisor) as i32;
        st.codecpar.codec_id = AV_CODEC_ID_HCOM;
        st.codecpar.bits_per_coded_sample = 8;
        st.codecpar.block_align = 4;

        // ff_alloc_extradata(dict_entries * 4 + 7), zero-filled.
        let dict_bytes = dict_entries as usize * 4;
        let mut extradata = vec![0u8; dict_bytes + 7];
        extradata[0..2].copy_from_slice(&(dict_entries as u16).to_be_bytes());
        extradata[2..6].copy_from_slice(&compresstype.to_be_bytes());
        ffio_read_size(io, &mut extradata[6..6 + dict_bytes])?;
        avio_skip(io, 1);
        extradata[dict_bytes + 6] = avio_r8(io) as u8;
        st.codecpar.extradata = extradata;

        st.time_base = set_pts_info(1, st.codecpar.sample_rate);

        ctx.format_name = "hcom".to_string();
        ctx.format_long_name = "Macintosh HCOM".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        pcm_read_packet(ctx, io)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_requires_132_bytes_and_magics() {
        let mut d = vec![0u8; 132];
        d[65..69].copy_from_slice(b"FSSD");
        d[128..132].copy_from_slice(b"HCOM");
        assert_eq!(probe_bytes(&d), 100);
        // buf_size < 132 short-circuits before the magic compares.
        assert_eq!(probe_bytes(&d[..131]), 0);
        d[65] = b'X';
        assert_eq!(probe_bytes(&d), 0);
        d[65] = b'F';
        d[128] = b'X';
        assert_eq!(probe_bytes(&d), 0);
        assert_eq!(probe_bytes(&[]), 0);
    }
}
