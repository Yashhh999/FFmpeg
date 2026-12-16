//! DSF (DSD Stream File) demuxer — port of `libavformat/dsfdec.c`
//! (`dsf_probe`, `dsf_read_header`, `dsf_read_packet`, `read_id3`).
//!
//! Container layout: a 28-byte `DSD ` chunk (chunk size 28, file size,
//! ID3 pointer), a 52-byte `fmt ` chunk (version, format id, channel type,
//! channel count, DSD sample rate, bit order, sample count, block size,
//! reserved), then the `data` chunk.  `sample_rate` is the DSD bit rate
//! divided by 8 (bytes per channel), `block_align` is the per-channel
//! block size times the channel count, and packets are one interleaved
//! channel block each.
//!
//! Scope notes:
//! - ID3v2 tags at the ID3 pointer are located and skipped exactly like
//!   `ff_id3v2_read`, but their metadata is not exposed and attached-picture
//!   streams are not created: this port has no ID3v2 module.  The upstream
//!   demuxer seeks back to offset 28 afterwards, so packets are unaffected.
//! - The last-packet path (data chunk larger than the audio described by
//!   `sample count`, i.e. padded final block and/or trailing tag bytes)
//!   follows the C per-channel read/skip loop literally.

#![forbid(unsafe_code)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_util::{AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational};

fn rl32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
fn rl64(d: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([
        d[o],
        d[o + 1],
        d[o + 2],
        d[o + 3],
        d[o + 4],
        d[o + 5],
        d[o + 6],
        d[o + 7],
    ])
}

fn read_up_to(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut off = 0usize;
    while off < buf.len() {
        let n = io.avio_read(&mut buf[off..])?;
        if n == 0 {
            break;
        }
        off += n;
    }
    Ok(off)
}

fn read_exact(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    if read_up_to(io, buf)? == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

fn read_rl32(io: &mut dyn AvioRead) -> Result<u32, i32> {
    let mut b = [0u8; 4];
    read_exact(io, &mut b)?;
    Ok(rl32(&b, 0))
}

fn read_rl64(io: &mut dyn AvioRead) -> Result<u64, i32> {
    let mut b = [0u8; 8];
    read_exact(io, &mut b)?;
    Ok(rl64(&b, 0))
}

/// `avio_skip`: seek forward when possible, else read and discard.
fn skip(io: &mut dyn AvioRead, n: i64) -> Result<(), i32> {
    if n <= 0 {
        return Ok(());
    }
    let pos = io.avio_tell();
    if io.avio_seek(pos.saturating_add(n), 0).is_ok() {
        return Ok(());
    }
    let mut left = n as u64;
    let mut buf = [0u8; 512];
    while left > 0 {
        let want = (left as usize).min(buf.len());
        let got = io.avio_read(&mut buf[..want])?;
        if got == 0 {
            return Err(AVERROR_EOF);
        }
        left -= got as u64;
    }
    Ok(())
}

/// `dsf_channel_layout[]` masks (avutil/channel_layout.h), indexed by the
/// DSF channel-type field: UNSPEC, MONO, STEREO, SURROUND, QUAD, 4POINT0,
/// 5POINT0_BACK, 5POINT1_BACK.
pub const DSF_CHANNEL_LAYOUT_MASKS: [u64; 8] = [0, 0x4, 0x3, 0x7, 0x33, 0x107, 0x37, 0x3F];

/// `dsf_probe`: `DSD ` magic and a 28-byte DSD chunk.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 12 || &data[0..4] != b"DSD " || rl64(data, 4) != 28 {
        return 0;
    }
    100
}

/// `read_id3`: locate the ID3v2 tag at `id3pos` and skip it (plus a v2.4
/// footer when flagged).  Metadata extraction is not ported; the caller
/// seeks back to offset 28, so this only mirrors the C reads/seek.
fn read_id3(io: &mut dyn AvioRead, id3pos: u64) {
    if id3pos > i64::MAX as u64 || io.avio_seek(id3pos as i64, 0).is_err() {
        return;
    }
    loop {
        let mut hdr = [0u8; 10];
        let n = match read_up_to(io, &mut hdr) {
            Ok(n) => n,
            Err(_) => return,
        };
        if n != 10 || &hdr[0..3] != b"ID3" {
            return;
        }
        // Syncsafe tag size; v2.4 footer flag adds 10 bytes after the tag.
        let size = u32::from(hdr[6]) << 21
            | u32::from(hdr[7]) << 14
            | u32::from(hdr[8]) << 7
            | u32::from(hdr[9]);
        let footer = hdr[3] == 4 && hdr[5] & 0x10 != 0;
        let total = i64::from(size) + 10 + if footer { 10 } else { 0 };
        let pos = io.avio_tell();
        if io.avio_seek(pos.saturating_add(total), 0).is_err() {
            return;
        }
    }
}

/// DSF demuxer state (`DSFContext`).
#[derive(Debug, Default)]
pub struct DsfDemuxer {
    data_end: u64,
    audio_size: u64,
    data_size: u64,
    data_offset: i64,
    started: bool,
}

impl DsfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for DsfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "dsf"
    }

    fn long_name(&self) -> &'static str {
        "DSD Stream File (DSF)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        skip(io, 4)?; // "DSD " (probe already matched it)
        if read_rl64(io)? != 28 {
            return Err(AVERROR_INVALIDDATA);
        }

        // Primary stream is created before any ID3 cover-art streams.
        ctx.new_stream();

        skip(io, 8)?; // file size
        let id3pos = read_rl64(io)?;
        read_id3(io, id3pos);
        let _ = io.avio_seek(28, 0);

        // fmt chunk
        if read_rl32(io)? != u32::from_le_bytes(*b"fmt ") || read_rl64(io)? != 52 {
            return Err(AVERROR_INVALIDDATA);
        }
        if read_rl32(io)? != 1 {
            return Err(AVERROR_INVALIDDATA); // unknown format version
        }
        if read_rl32(io)? != 0 {
            return Err(AVERROR_INVALIDDATA); // unknown format id
        }
        let channel_type = read_rl32(io)?;
        let st = &mut ctx.streams[0];
        if (channel_type as usize) < DSF_CHANNEL_LAYOUT_MASKS.len() {
            let mask = DSF_CHANNEL_LAYOUT_MASKS[channel_type as usize];
            st.codecpar.ch_layout.mask = mask;
            st.codecpar.ch_layout.nb_channels = mask.count_ones() as i32;
        }
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        let channels = read_rl32(io)? as i32;
        if st.codecpar.ch_layout.nb_channels == 0 {
            st.codecpar.ch_layout.nb_channels = channels;
        } else if channels != st.codecpar.ch_layout.nb_channels {
            return Err(-22); // AVERROR(EINVAL): channel count mismatch
        }
        let sample_rate = (read_rl32(io)? / 8) as i32;
        st.codecpar.sample_rate = sample_rate;
        if st.codecpar.ch_layout.nb_channels <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        match read_rl32(io)? {
            1 => st.codecpar.codec_id = AV_CODEC_ID_DSD_LSBF_PLANAR,
            8 => st.codecpar.codec_id = AV_CODEC_ID_DSD_MSBF_PLANAR,
            _ => return Err(AVERROR_INVALIDDATA), // unknown most significant bit
        }
        st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_DSD;

        let channels = st.codecpar.ch_layout.nb_channels;
        self.audio_size = read_rl64(io)?
            .wrapping_div(8)
            .wrapping_mul(channels as u64);
        let block_align = read_rl32(io)? as i32;
        if block_align <= 0 || block_align > i32::MAX / channels {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.block_align = block_align * channels;
        st.codecpar.bit_rate = i64::from(channels) * 8 * i64::from(sample_rate);
        if sample_rate > 0 {
            // avpriv_set_pts_info(st, 64, 1, sample_rate); den 0 leaves the
            // stream time base untouched (av_reduce rejects it).
            st.time_base = AVRational::new(1, sample_rate);
        }
        skip(io, 4)?; // reserved

        // data chunk
        self.data_end = io.avio_tell() as u64;
        if read_rl32(io)? != u32::from_le_bytes(*b"data") {
            return Err(AVERROR_INVALIDDATA);
        }
        self.data_size = read_rl64(io)?.wrapping_sub(12);
        self.data_end = self
            .data_end
            .wrapping_add(self.data_size)
            .wrapping_add(12);
        self.data_offset = io.avio_tell();
        self.started = true;
        ctx.format_name = "dsf".to_string();
        ctx.format_long_name = "DSD Stream File (DSF)".to_string();
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        if !self.started {
            return Err(AVERROR_INVALIDDATA);
        }
        let pos = io.avio_tell();
        let channels = ctx.streams[0].codecpar.ch_layout.nb_channels;
        let block_align = ctx.streams[0].codecpar.block_align;
        if pos as u64 >= self.data_end {
            return Err(AVERROR_EOF);
        }

        if self.data_size > self.audio_size
            && pos as u64 == self.data_end.wrapping_sub(block_align as u64)
        {
            let data_pos = pos - self.data_offset;
            let packet_size =
                self.audio_size.wrapping_sub(data_pos as u64) as i64;
            let skip_size = self
                .data_size
                .wrapping_sub(data_pos as u64)
                .wrapping_sub(packet_size as u64);
            if packet_size <= 0 || skip_size <= 0 || packet_size > i64::from(i32::MAX) {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut data = vec![0u8; packet_size as usize];
            let per_ch = packet_size / i64::from(channels);
            let skip_ch = skip_size / channels as u64;
            let mut dst = 0usize;
            for _ in 0..channels {
                let n = read_up_to(io, &mut data[dst..dst + per_ch as usize])?;
                if (n as i64) < per_ch {
                    return Err(AVERROR_EOF);
                }
                dst += n;
                skip(io, skip_ch as i64)?;
            }
            let mut pkt = AVPacket::new(&data);
            pkt.pos = pos;
            pkt.stream_index = 0;
            pkt.pts = (pos - self.data_offset) / i64::from(channels);
            pkt.dts = pkt.pts;
            pkt.duration = packet_size / i64::from(channels);
            if let Some(st) = ctx.streams.first() {
                pkt.time_base = st.time_base;
            }
            return Ok(pkt);
        }

        // av_get_packet(pb, pkt, FFMIN(data_end - pos, block_align)).
        let size = (self.data_end.wrapping_sub(pos as u64)).min(block_align as u64) as usize;
        let mut data = vec![0u8; size];
        let n = read_up_to(io, &mut data)?;
        data.truncate(n);
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        pkt.pts = (pos - self.data_offset) / i64::from(channels);
        pkt.dts = pkt.pts;
        pkt.duration = i64::from(block_align) / i64::from(channels);
        if let Some(st) = ctx.streams.first() {
            pkt.time_base = st.time_base;
        }
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_requires_magic_and_chunk_size() {
        let mut d = vec![0u8; 12];
        d[0..4].copy_from_slice(b"DSD ");
        d[4..12].copy_from_slice(&28u64.to_le_bytes());
        assert_eq!(probe_bytes(&d), 100);
        d[4..12].copy_from_slice(&29u64.to_le_bytes());
        assert_eq!(probe_bytes(&d), 0);
        let mut bad = vec![0u8; 12];
        bad[0..4].copy_from_slice(b"DSF ");
        bad[4..12].copy_from_slice(&28u64.to_le_bytes());
        assert_eq!(probe_bytes(&bad), 0);
        assert_eq!(probe_bytes(b"DSD "), 0);
    }

    #[test]
    fn channel_layout_table_matches_avutil() {
        assert_eq!(DSF_CHANNEL_LAYOUT_MASKS[1].count_ones(), 1); // mono
        assert_eq!(DSF_CHANNEL_LAYOUT_MASKS[2].count_ones(), 2); // stereo
        assert_eq!(DSF_CHANNEL_LAYOUT_MASKS[3].count_ones(), 3); // surround
        assert_eq!(DSF_CHANNEL_LAYOUT_MASKS[4].count_ones(), 4); // quad
        assert_eq!(DSF_CHANNEL_LAYOUT_MASKS[5].count_ones(), 4); // 4.0
        assert_eq!(DSF_CHANNEL_LAYOUT_MASKS[6].count_ones(), 5); // 5.0 back
        assert_eq!(DSF_CHANNEL_LAYOUT_MASKS[7].count_ones(), 6); // 5.1 back
    }
}
