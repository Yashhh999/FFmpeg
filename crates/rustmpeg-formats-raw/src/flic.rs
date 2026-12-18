//! FLI/FLC/FLX animation demuxer - port of `libavformat/flic.c`
//! (`ff_flic_demuxer`), FFmpeg release/9.1.
//!
//! The 128-byte header carries the animation magic at offset 4
//! (0xAF11 FLI, 0xAF12 FLC, 0xAF44 FLX), width/height at 8/10 and the speed at
//! 0x10. The whole header is stored as video extradata. Chunks follow:
//! `[size:u32le][magic:u16le][payload]`; 0xF1FA/0xF5FA chunks become video
//! packets (preamble included in the payload), 0xAAAA chunks are the
//! X-COM: Terror from the Deep raw audio stream, everything else is skipped.
//!
//! Quirks ported literally:
//! * Magic Carpet files are detected by a 0xF1FA chunk magic at offset 0x10;
//!   the demuxer then rewinds to offset 12 and keeps only 12 bytes of
//!   extradata.
//! * `pkt->pos` is captured once per `read_packet` call, before the chunk
//!   scan, so a packet found after skipped chunks reports the earlier
//!   position.
//! * TFTD audio sets `bit_rate` from the *video* stream's sample rate (0),
//!   an upstream bug kept 1:1.
//!
//! The local `MemoryIo` reports EOF at the end of the file while upstream's
//! `avio_feof` latches only after a failed read; a packet read exactly up to
//! EOF is therefore returned here (upstream would return it too, since the
//! final successful read does not refill the buffer).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, pkt_flag};

/// `FLIC_FILE_MAGIC_1`.
pub const FLIC_FILE_MAGIC_1: u32 = 0xAF11;
/// `FLIC_FILE_MAGIC_2`.
pub const FLIC_FILE_MAGIC_2: u32 = 0xAF12;
/// `FLIC_FILE_MAGIC_3`.
pub const FLIC_FILE_MAGIC_3: u32 = 0xAF44;
/// `FLIC_CHUNK_MAGIC_1`.
pub const FLIC_CHUNK_MAGIC_1: u32 = 0xF1FA;
/// `FLIC_CHUNK_MAGIC_2`.
pub const FLIC_CHUNK_MAGIC_2: u32 = 0xF5FA;
/// `FLIC_MC_SPEED`.
pub const FLIC_MC_SPEED: u32 = 5;
/// `FLIC_DEFAULT_SPEED`.
pub const FLIC_DEFAULT_SPEED: u32 = 5;
/// `FLIC_TFTD_CHUNK_AUDIO`.
pub const FLIC_TFTD_CHUNK_AUDIO: u32 = 0xAAAA;
/// `FLIC_TFTD_SAMPLE_RATE`.
pub const FLIC_TFTD_SAMPLE_RATE: u32 = 22050;
/// `FLIC_HEADER_SIZE`.
pub const FLIC_HEADER_SIZE: usize = 128;
/// `FLIC_PREAMBLE_SIZE`.
pub const FLIC_PREAMBLE_SIZE: usize = 6;

/// `AV_CHANNEL_LAYOUT_MONO` mask (FC).
const CH_LAYOUT_MONO: u64 = 0x4;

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

/// `flic_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < FLIC_HEADER_SIZE {
        return 0;
    }
    let magic_number = rl16(data, 4);
    if magic_number != FLIC_FILE_MAGIC_1
        && magic_number != FLIC_FILE_MAGIC_2
        && magic_number != FLIC_FILE_MAGIC_3
    {
        return 0;
    }
    if rl16(data, 0x10) != FLIC_CHUNK_MAGIC_1 && rl32(data, 0x10) > 2000 {
        return 0;
    }
    if rl16(data, 0x08) > 4096 || rl16(data, 0x0A) > 4096 {
        return 0;
    }
    99 // AVPROBE_SCORE_MAX - 1
}

/// FLI/FLC demuxer (`ff_flic_demuxer`).
#[derive(Debug, Default)]
pub struct FlicDemuxer {
    /// `FlicDemuxContext.video_stream_index`.
    video_stream_index: i32,
    /// `FlicDemuxContext.audio_stream_index`.
    audio_stream_index: i32,
    /// `FlicDemuxContext.frame_number`.
    frame_number: i64,
    /// Single-entry index of the first video packet (`av_add_index_entry`
    /// is only called for frame 0).
    first_frame: Option<(i64, i64)>,
}

impl FlicDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for FlicDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "flic"
    }

    fn long_name(&self) -> &'static str {
        "FLI/FLC/FLX animation"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut header = [0u8; FLIC_HEADER_SIZE];
        ffio_read_size(io, &mut header)?;

        let magic_number = rl16(&header, 4);
        let mut speed = rl32(&header, 0x10);
        if speed == 0 {
            speed = FLIC_DEFAULT_SPEED;
        }

        // video stream
        {
            let st = ctx.new_stream();
            self.video_stream_index = st.index;
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_FLIC;
            st.codecpar.codec_tag = 0; // no fourcc
            st.codecpar.width = rl16(&header, 0x08) as i32;
            st.codecpar.height = rl16(&header, 0x0A) as i32;
            if st.codecpar.width == 0 || st.codecpar.height == 0 {
                // "File with no specified width/height. Trying 640x480."
                st.codecpar.width = 640;
                st.codecpar.height = 480;
            }
            // the whole 128-byte FLIC header is the extradata
            st.codecpar.extradata = header.to_vec();
        }

        // peek at the preamble to detect TFTD videos
        let mut preamble = [0u8; FLIC_PREAMBLE_SIZE];
        ffio_read_size(io, &mut preamble)?;
        io.avio_seek(-(FLIC_PREAMBLE_SIZE as i64), 1)?;

        if rl16(&preamble, 4) == FLIC_TFTD_CHUNK_AUDIO {
            // X-COM: Terror from the Deep has an extra 22050 Hz 8-bit mono
            // audio stream.
            let video_rate = ctx.streams[0].codecpar.sample_rate;
            let ast = ctx.new_stream();
            self.audio_stream_index = ast.index;
            ast.codecpar.block_align = rl32(&preamble, 0) as i32;
            ast.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            ast.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
            ast.codecpar.codec_tag = 0;
            ast.codecpar.sample_rate = FLIC_TFTD_SAMPLE_RATE as i32;
            // Upstream reads st->codecpar->sample_rate (the video stream), an
            // int that is 0 here: the resulting bit_rate is 0.
            ast.codecpar.bit_rate = i64::from(video_rate * 8);
            ast.codecpar.bits_per_coded_sample = 8;
            ast.codecpar.ch_layout = ChannelLayout::from_mask(CH_LAYOUT_MONO);
            ast.codecpar.extradata.clear();
            ast.time_base = set_pts_info(1, FLIC_TFTD_SAMPLE_RATE);
            ctx.streams[0].time_base =
                set_pts_info(ast.codecpar.block_align as u32, FLIC_TFTD_SAMPLE_RATE);
        } else if rl16(&header, 0x10) == FLIC_CHUNK_MAGIC_1 {
            // Magic Carpet
            ctx.streams[0].time_base = set_pts_info(FLIC_MC_SPEED, 70);
            io.avio_seek(12, 0)?;
            // abbreviated FLIC header chunk
            ctx.streams[0].codecpar.extradata = header[..12].to_vec();
        } else if magic_number == FLIC_FILE_MAGIC_1 {
            ctx.streams[0].time_base = set_pts_info(speed, 70);
        } else if magic_number == FLIC_FILE_MAGIC_2 || magic_number == FLIC_FILE_MAGIC_3 {
            ctx.streams[0].time_base = set_pts_info(speed, 1000);
        } else {
            // "Invalid or unsupported magic chunk in file"
            return Err(AVERROR_INVALIDDATA);
        }

        ctx.format_name = "flic".to_string();
        ctx.format_long_name = "FLI/FLC/FLX animation".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut ret: i32 = 0;
        let pos = io.avio_tell();
        let mut packet: Option<AVPacket> = None;

        while packet.is_none() && !io.avio_eof() {
            let mut preamble = [0u8; FLIC_PREAMBLE_SIZE];
            if let Err(e) = ffio_read_size(io, &mut preamble) {
                ret = e;
                break;
            }
            let size = rl32(&preamble, 0);
            let magic = rl16(&preamble, 4);

            if (magic == FLIC_CHUNK_MAGIC_1 || magic == FLIC_CHUNK_MAGIC_2) && size > 6 {
                if size > i32::MAX as u32 {
                    return Err(-22); // av_new_packet: AVERROR(EINVAL)
                }
                let size = size as usize;
                let mut pkt = AVPacket::new(&vec![0u8; size]);
                pkt.stream_index = self.video_stream_index;
                pkt.pos = pos;
                pkt.make_writable()[..FLIC_PREAMBLE_SIZE].copy_from_slice(&preamble);
                if let Err(e) = ffio_read_size(io, &mut pkt.make_writable()[FLIC_PREAMBLE_SIZE..]) {
                    ret = e;
                    break;
                }
                pkt.flags = if self.frame_number == 0 {
                    pkt_flag::KEY
                } else {
                    0
                };
                pkt.pts = self.frame_number;
                if self.frame_number == 0 {
                    self.first_frame = Some((pos, pkt.pts));
                }
                self.frame_number += 1;
                packet = Some(pkt);
            } else if magic == FLIC_TFTD_CHUNK_AUDIO {
                if size > i32::MAX as u32 {
                    return Err(-22); // av_new_packet: AVERROR(EINVAL)
                }
                let size = size as usize;
                let mut pkt = AVPacket::new(&vec![0u8; size]);
                // skip the useless 10-byte sub-header
                avio_skip(io, 10);
                pkt.stream_index = self.audio_stream_index;
                pkt.pos = pos;
                pkt.flags = pkt_flag::KEY;
                if let Err(e) = ffio_read_size(io, pkt.make_writable()) {
                    ret = e;
                    break;
                }
                packet = Some(pkt);
            } else {
                // not interested in this chunk
                avio_skip(io, i64::from(size) - 6);
            }
        }

        if let Some(pkt) = packet {
            return Ok(pkt);
        }
        if io.avio_eof() {
            Err(AVERROR_EOF)
        } else {
            Err(ret)
        }
    }

    /// `flic_read_seek`: only the first video frame was ever indexed, so with
    /// an index present the backward fallback always selects entry 0.
    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        _ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        let Some((pos, ts)) = self.first_frame else {
            return Err(-1);
        };
        self.frame_number = ts;
        io.avio_seek(pos, 0)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn fli_file(extra: &[u8]) -> Vec<u8> {
        let mut h = vec![0u8; FLIC_HEADER_SIZE];
        h[4..6].copy_from_slice(&(FLIC_FILE_MAGIC_1 as u16).to_le_bytes());
        h[8..10].copy_from_slice(&320u16.to_le_bytes());
        h[10..12].copy_from_slice(&200u16.to_le_bytes());
        h[0x10..0x14].copy_from_slice(&FLIC_DEFAULT_SPEED.to_le_bytes());
        h.extend_from_slice(extra);
        h
    }

    fn video_chunk(payload: &[u8]) -> Vec<u8> {
        let mut c = Vec::new();
        c.extend_from_slice(&((6 + payload.len()) as u32).to_le_bytes());
        c.extend_from_slice(&(FLIC_CHUNK_MAGIC_1 as u16).to_le_bytes());
        c.extend_from_slice(payload);
        c
    }

    #[test]
    fn probe_accepts_fli_header() {
        let data = fli_file(&[]);
        assert_eq!(probe_bytes(&data), 99);
        assert_eq!(probe_bytes(&data[..64]), 0);
        let mut bad = data.clone();
        bad[4] = 0x99;
        assert_eq!(probe_bytes(&bad), 0);
    }

    #[test]
    fn packet_fields_and_seek() {
        let data = fli_file(&video_chunk(&[1, 2, 3, 4]));
        let mut demux = FlicDemuxer::new();
        let mut ctx = AVFormatContext::new("x");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 14));
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(pkt.pts, 0);
        assert_eq!(pkt.pos, 128);
        assert_eq!(pkt.flags & pkt_flag::KEY, pkt_flag::KEY);
        assert_eq!(pkt.size(), 10);
        // Only frame 0 is indexed, so any timestamp seeks there.
        demux.read_seek(&mut ctx, &mut io, 12345, false).unwrap();
        assert_eq!(io.avio_tell(), 128);
        assert_eq!(demux.frame_number, 0);
    }

    #[test]
    fn seek_without_index_fails() {
        let data = fli_file(&video_chunk(&[9]));
        let mut demux = FlicDemuxer::new();
        let mut ctx = AVFormatContext::new("x");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(demux.read_seek(&mut ctx, &mut io, 0, false), Err(-1));
    }
}
