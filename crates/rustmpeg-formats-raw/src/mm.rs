//! American Laser Games MM demuxer - port of `libavformat/mm.c`
//! (`ff_mm_demuxer`), FFmpeg release/9.1.
//!
//! The file is a sequence of chunks: `[type:u16le][length:u16le][2 unknown
//! bytes][payload:length]`. The first chunk is a type-0 header:
//!
//! ```text
//! [0..2)   header chunk type (0)
//! [2..6)   header chunk length (0x16 video only, 0x18 video+audio, 0x1a)
//! [6..8)   total number of chunks
//! [8..10)  frame rate
//! [10..12) IBM-PC video BIOS mode
//! [12..14) width
//! [14..16) height
//! [16..)   unknown (length - 10 bytes)
//! ```
//!
//! Video chunks (raw, inter, intra, palette...) are emitted as
//! `MMVIDEO` packets containing the 6-byte preamble plus the payload;
//! audio chunks are raw `PCM_U8` mono 8 kHz bytes on stream 1. Everything
//! else is skipped. `pkt->pos` is captured once per `read_packet` call,
//! before the chunk scan (upstream quirk), and only `RAW`/`INTRA` video
//! chunks are marked key frames.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, pkt_flag};

use crate::pcm::av_get_packet;

/// `MM_PREAMBLE_SIZE`.
pub const MM_PREAMBLE_SIZE: usize = 6;
/// `MM_TYPE_HEADER`.
pub const MM_TYPE_HEADER: u32 = 0x0;
/// `MM_TYPE_RAW`.
pub const MM_TYPE_RAW: u32 = 0x2;
/// `MM_TYPE_INTER`.
pub const MM_TYPE_INTER: u32 = 0x5;
/// `MM_TYPE_INTRA`.
pub const MM_TYPE_INTRA: u32 = 0x8;
/// `MM_TYPE_INTRA_HH`.
pub const MM_TYPE_INTRA_HH: u32 = 0xc;
/// `MM_TYPE_INTER_HH`.
pub const MM_TYPE_INTER_HH: u32 = 0xd;
/// `MM_TYPE_INTRA_HHV`.
pub const MM_TYPE_INTRA_HHV: u32 = 0xe;
/// `MM_TYPE_INTER_HHV`.
pub const MM_TYPE_INTER_HHV: u32 = 0xf;
/// `MM_TYPE_AUDIO2`.
pub const MM_TYPE_AUDIO2: u32 = 0x14;
/// `MM_TYPE_AUDIO`.
pub const MM_TYPE_AUDIO: u32 = 0x15;
/// `MM_TYPE_PALETTE`.
pub const MM_TYPE_PALETTE: u32 = 0x31;
/// `MM_HEADER_LEN_V`.
pub const MM_HEADER_LEN_V: u32 = 0x16;
/// `MM_HEADER_LEN_AV`.
pub const MM_HEADER_LEN_AV: u32 = 0x18;
/// `MM_HEADER_LEN_AV2`.
pub const MM_HEADER_LEN_AV2: u32 = 0x1a;
/// `MM_PALETTE_COUNT`.
pub const MM_PALETTE_COUNT: usize = 128;
/// `MM_PALETTE_SIZE`.
pub const MM_PALETTE_SIZE: usize = MM_PALETTE_COUNT * 3;

/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `AV_CHANNEL_LAYOUT_MONO` mask (FC).
const CH_LAYOUT_MONO: u64 = 0x4;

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

/// `ffio_read_size` (aviobuf.c): exact read, else `AVERROR_INVALIDDATA`
/// (also for a plain EOF short read).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    match io.avio_read(buf) {
        Ok(n) if n == buf.len() => Ok(()),
        Ok(_) => Err(AVERROR_INVALIDDATA),
        Err(e) if e == AVERROR_EOF => Err(AVERROR_INVALIDDATA),
        Err(e) => Err(e),
    }
}

/// `avpriv_set_pts_info()` (avformat.c): reduce `num/den` bounded by
/// `INT_MAX`; an invalid result leaves the stream time base unchanged.
/// Upstream demuxer streams start at the MPEG-like default 1/90000
/// (`avformat_new_stream`), while the local `AVStream` default is 0/1, so
/// the unchanged value is returned as 1/90000.
fn set_pts_info(num: u32, den: u32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n as i32, d as i32)
    } else {
        AVRational::new(1, 90000)
    }
}

/// Little-endian u16 from a slice at `off` (0 past the end).
fn rl16(buf: &[u8], off: usize) -> u32 {
    u32::from(buf.get(off).copied().unwrap_or(0))
        | (u32::from(buf.get(off + 1).copied().unwrap_or(0)) << 8)
}

/// Little-endian u32 from a slice at `off` (0 past the end).
fn rl32(buf: &[u8], off: usize) -> u32 {
    rl16(buf, off) | (rl16(buf, off + 2) << 16)
}

/// `probe` (mm.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < (MM_HEADER_LEN_AV + MM_PREAMBLE_SIZE as u32) as usize {
        return 0;
    }
    // the first chunk is always the header
    if rl16(data, 0) != MM_TYPE_HEADER {
        return 0;
    }
    let len = rl32(data, 2);
    if len != MM_HEADER_LEN_V && len != MM_HEADER_LEN_AV && len != MM_HEADER_LEN_AV2 {
        return 0;
    }
    let fps = rl16(data, 8);
    let w = rl16(data, 12);
    let h = rl16(data, 14);
    if fps == 0 || fps > 60 || w == 0 || w > 2048 || h == 0 || h > 2048 {
        return 0;
    }
    let chunk_type = rl16(data, len as usize);
    if chunk_type == 0 || chunk_type > 0x31 {
        return 0;
    }
    AVPROBE_SCORE_EXTENSION
}

/// American Laser Games MM demuxer (`ff_mm_demuxer`).
#[derive(Debug, Default)]
pub struct MmDemuxer;

impl MmDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for MmDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mm"
    }

    fn long_name(&self) -> &'static str {
        "American Laser Games MM"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let chunk_type = avio_rl16(io);
        let length = avio_rl32(io);
        if chunk_type != MM_TYPE_HEADER || length < 10 {
            return Err(AVERROR_INVALIDDATA);
        }

        // header
        let _total_chunks = avio_rl16(io);
        let frame_rate = avio_rl16(io);
        let _bios_mode = avio_rl16(io);
        let width = avio_rl16(io);
        let height = avio_rl16(io);
        avio_skip(io, i64::from(length) - 10); // unknown data

        // video stream
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_MMVIDEO;
            st.codecpar.codec_tag = 0; // no fourcc
            st.codecpar.width = width as i32;
            st.codecpar.height = height as i32;
            st.time_base = set_pts_info(1, frame_rate);
        }

        // audio stream
        if length >= MM_HEADER_LEN_AV {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_tag = 0; // no fourcc
            st.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
            st.codecpar.ch_layout = ChannelLayout::from_mask(CH_LAYOUT_MONO);
            st.codecpar.sample_rate = 8000;
            st.time_base = set_pts_info(1, 8000); // 8000 Hz
        }

        ctx.format_name = "mm".to_string();
        ctx.format_long_name = "American Laser Games MM".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let pos = io.avio_tell();
        loop {
            if io.avio_eof() {
                return Err(AVERROR_EOF);
            }

            let mut preamble = [0u8; MM_PREAMBLE_SIZE];
            ffio_read_size(io, &mut preamble)?;

            let chunk_type = rl16(&preamble, 0);
            let length = rl16(&preamble, 2) as usize;

            match chunk_type {
                MM_TYPE_RAW | MM_TYPE_PALETTE | MM_TYPE_INTER | MM_TYPE_INTRA
                | MM_TYPE_INTRA_HH | MM_TYPE_INTER_HH | MM_TYPE_INTRA_HHV | MM_TYPE_INTER_HHV => {
                    // output preamble + data
                    let mut pkt = AVPacket::new(&vec![0u8; length + MM_PREAMBLE_SIZE]);
                    pkt.make_writable()[..MM_PREAMBLE_SIZE].copy_from_slice(&preamble);
                    ffio_read_size(io, &mut pkt.make_writable()[MM_PREAMBLE_SIZE..])?;
                    pkt.stream_index = 0;
                    if chunk_type != MM_TYPE_PALETTE {
                        pkt.duration = 1;
                    }
                    if chunk_type == MM_TYPE_RAW || chunk_type == MM_TYPE_INTRA {
                        pkt.flags |= pkt_flag::KEY;
                    }
                    pkt.pos = pos;
                    pkt.time_base = ctx
                        .streams
                        .first()
                        .map_or(AVRational::new(0, 1), |st| st.time_base);
                    return Ok(pkt);
                }

                MM_TYPE_AUDIO => {
                    if ctx.streams.len() < 2 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut pkt = av_get_packet(io, length as i32)?;
                    pkt.stream_index = 1;
                    pkt.duration = length as i64;
                    pkt.pos = pos;
                    pkt.time_base = ctx
                        .streams
                        .get(1)
                        .map_or(AVRational::new(0, 1), |st| st.time_base);
                    return Ok(pkt);
                }

                _ => {
                    // unknown chunk type: logged then treated like AUDIO2
                    avio_skip(io, length as i64);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn header(length: u32, fps: u32, width: u32, height: u32, first_type: u32) -> Vec<u8> {
        let mut payload = vec![0u8; length as usize];
        payload[0..2].copy_from_slice(&1u16.to_le_bytes());
        payload[2..4].copy_from_slice(&(fps as u16).to_le_bytes());
        payload[6..8].copy_from_slice(&(width as u16).to_le_bytes());
        payload[8..10].copy_from_slice(&(height as u16).to_le_bytes());
        let off = length as usize - 6;
        payload[off..off + 2].copy_from_slice(&(first_type as u16).to_le_bytes());
        let mut out = Vec::new();
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&length.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    fn chunk(kind: u32, payload: &[u8]) -> Vec<u8> {
        let mut c = Vec::new();
        c.extend_from_slice(&(kind as u16).to_le_bytes());
        c.extend_from_slice(&(payload.len() as u16).to_le_bytes());
        c.extend_from_slice(&[0, 0]);
        c.extend_from_slice(payload);
        c
    }

    #[test]
    fn probe_and_streams() {
        let mut data = header(0x18, 15, 320, 200, MM_TYPE_INTRA);
        data.extend_from_slice(&chunk(MM_TYPE_INTRA, b"VID1"));
        assert_eq!(probe_bytes(&data), 50);
        assert_eq!(probe_bytes(&data[..20]), 0);

        let mut demux = MmDemuxer::new();
        let mut ctx = AVFormatContext::new("x");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams.len(), 2);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 15));
        assert_eq!(ctx.streams[0].codecpar.width, 320);
        assert_eq!(ctx.streams[0].codecpar.height, 200);
        assert_eq!(ctx.streams[1].codecpar.sample_rate, 8000);
        assert_eq!(ctx.streams[1].codecpar.ch_layout.mask, CH_LAYOUT_MONO);
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(pkt.stream_index, 0);
        assert_eq!(pkt.duration, 1);
        assert_eq!(pkt.flags & pkt_flag::KEY, pkt_flag::KEY);
        assert_eq!(pkt.pos, 30);
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );
    }

    #[test]
    fn audio_chunk_needs_audio_stream() {
        let mut data = header(0x16, 15, 320, 200, MM_TYPE_AUDIO);
        data.extend_from_slice(&chunk(MM_TYPE_AUDIO, b"AUD"));
        let mut demux = MmDemuxer::new();
        let mut ctx = AVFormatContext::new("x");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }
}
