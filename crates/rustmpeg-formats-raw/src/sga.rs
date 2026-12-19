//! Digital Pictures SGA game demuxer - port of `libavformat/sga.c`
//! (`ff_sga_demuxer`), FFmpeg release/9.1.
//!
//! The stream is a sequence of 2048-byte CD-style sectors. With sector
//! headers, each sector starts with a 16-bit big-endian value: a non-zero
//! value below 0x8000 is a sector header (the remaining 2046 bytes carry
//! packet data), 0 marks padding and a value with bit 15 set means raw data
//! (the demuxer rewinds and reads all 2048 bytes). Without sector headers
//! (`sector_headers == 0`) the data is a plain packet stream read in
//! 2048-byte chunks.
//!
//! Packets are carved out of the sector buffer:
//!
//! ```text
//! video: [type][stream][u16be payload_size][...] + payload_size bytes
//!        returned whole (payload_size + 4 bytes), duration 1
//! audio: same 12-byte header, then payload_size - 8 data bytes
//!        [8..10) = Sega CD PCM clock, duration = data size
//! ```
//!
//! Video types: C1 C6 C7 C8 C9 CB CD E7; audio types: A1 A2 A3 AA.
//! The sample rate is `clock * 12500000 / 786432`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, av_rescale, pkt_flag,
};

/// `SEGA_CD_PCM_NUM`.
pub const SEGA_CD_PCM_NUM: i64 = 12_500_000;
/// `SEGA_CD_PCM_DEN`.
pub const SEGA_CD_PCM_DEN: i64 = 786_432;
/// `AVERROR(EAGAIN)` on the POSIX errno FFmpeg assumes.
const AVERROR_EAGAIN: i32 = -11;
/// Size of the C `sector[65536 * 2]` buffer.
const SECTOR_BUF_SIZE: usize = 65536 * 2;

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

/// `avio_skip`: seek forward when possible, else read and discard.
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

/// `AV_RB16`.
fn rb16(data: &[u8], off: usize) -> u16 {
    (u16::from(data.get(off).copied().unwrap_or(0)) << 8)
        | u16::from(data.get(off + 1).copied().unwrap_or(0))
}

/// `av_clip(score, 0, 100)`.
fn av_clip100(a: i32) -> i32 {
    a.clamp(0, 100)
}

/// `sga_probe` (sga.c), literal port over the supplied buffer.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let buf_size = data.len();
    let mut score: i32 = 0;
    let mut sectors = true;
    let mut last_left: i32 = 0;
    let mut sample_rate: i32 = -1;

    if buf_size < 2048 {
        return 0;
    }

    let mut i = 0usize;
    while i + 2 < buf_size {
        let header = i32::from(rb16(data, i));
        if (header > 0x07FE && header < 0x8100)
            || (header > 0x8200 && header < 0xA100)
            || (header > 0xA200 && header < 0xC100)
        {
            sectors = false;
            break;
        }
        i += 2048;
    }

    let mut i = 0usize;
    while i + 4 < buf_size {
        let mut header = i32::from(rb16(data, i));
        let mut left = i32::from(rb16(data, i + 2));
        let mut offset: usize;

        if last_left < 0 {
            return 0;
        }
        if sectors && header != 0 && last_left == 0 {
            if header >> 12 != 0 {
                last_left = left;
            } else {
                last_left = header;
                left = header;
            }
        } else if sectors && header != 0 {
            left = header;
            last_left -= left;
            if header != 0x7FE && left < 7 {
                return 0;
            }
        } else if sectors {
            if left <= 8 {
                return 0;
            }
            i += 2048;
            last_left = 0;
            continue;
        }

        if sectors && i > 0 && left < 0x7fe && (i as i64 + i64::from(left) + 14) < buf_size as i64 {
            offset = (i as i64 + i64::from(left) + 2) as usize;
        } else if sectors && i > 0 {
            i += 2048;
            last_left -= last_left.min(2046);
            continue;
        } else {
            offset = 0;
            last_left = left;
        }

        header = i32::from(rb16(data, offset));
        let mut size = i32::from(rb16(data, offset + 2)) + 4;

        while (header & 0xFF00) == 0 {
            offset += 1;
            if offset + 4 >= buf_size {
                break;
            }
            header = i32::from(rb16(data, offset));
            size = i32::from(rb16(data, offset + 2)) + 4;
        }

        if offset + 12 >= buf_size {
            break;
        }
        if (header & 0xFF) > 1 {
            return 0;
        }
        let packet_type = header >> 8;

        if packet_type == 0xAA || packet_type == 0xA1 || packet_type == 0xA2 || packet_type == 0xA3
        {
            if size <= 12 {
                return 0;
            }
            let new_rate = i32::from(rb16(data, offset + 8));
            if sample_rate < 0 {
                sample_rate = new_rate;
            }
            if sample_rate == 0 || new_rate != sample_rate {
                return 0;
            }
            if data[offset + 10] != 1 {
                return 0;
            }
            score += 10;
        } else if matches!(
            packet_type,
            0xC1 | 0xC6 | 0xC7 | 0xC8 | 0xC9 | 0xCB | 0xCD | 0xE7
        ) {
            let nb_pals = i32::from(data[offset + 9]);
            let tiles_w = i32::from(data[offset + 10]);
            let tiles_h = i32::from(data[offset + 11]);

            if size <= 12 {
                return 0;
            }
            if nb_pals == 0 || nb_pals > 4 {
                return 0;
            }
            if tiles_w == 0 || tiles_w > 80 {
                return 0;
            }
            if tiles_h == 0 || tiles_h > 60 {
                return 0;
            }
            score += 10;
        } else if header == 0x7FE {
            // Padding sector header.
        } else {
            return 0;
        }

        i += if sectors { 2048 } else { (size + 4) as usize };
        last_left -= last_left.min(2046);

        if score < 0 {
            break;
        }
    }

    av_clip100(score)
}

/// Digital Pictures SGA demuxer.
#[derive(Debug)]
pub struct SgaDemuxer {
    video_stream_index: i32,
    audio_stream_index: i32,
    sector: Vec<u8>,
    sector_headers: bool,
    sample_rate: i32,
    first_audio_size: i32,
    payload_size: i32,
    packet_type: u8,
    flags: i32,
    idx: i32,
    left: i32,
    pkt_pos: i64,
}

impl Default for SgaDemuxer {
    fn default() -> Self {
        Self {
            video_stream_index: -1,
            audio_stream_index: -1,
            sector: vec![0u8; SECTOR_BUF_SIZE],
            sector_headers: true,
            sample_rate: 0,
            first_audio_size: 0,
            payload_size: 0,
            packet_type: 0,
            flags: 0,
            idx: 0,
            left: 2048,
            pkt_pos: 0,
        }
    }
}

impl SgaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `update_type_size`.
    fn update_type_size(&mut self) {
        if self.idx >= 4 {
            self.packet_type = self.sector[0];
            self.payload_size = i32::from(rb16(&self.sector, 2));
        } else {
            self.packet_type = 0;
            self.payload_size = 0;
        }
    }

    /// `sga_video_packet`.
    fn sga_video_packet(&mut self, ctx: &mut AVFormatContext) -> Result<AVPacket, i32> {
        if self.payload_size <= 8 {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.video_stream_index == -1 {
            let frame_rate = if self.first_audio_size > 0 && self.sample_rate > 0 {
                AVRational::new(self.sample_rate, self.first_audio_size)
            } else {
                AVRational::new(15, 1)
            };
            let st = ctx.new_stream();
            st.start_time = 0;
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_tag = 0;
            st.codecpar.codec_id = AV_CODEC_ID_SGA_VIDEO;
            self.video_stream_index = st.index;
            // avpriv_set_pts_info(st, 64, frame_rate.den, frame_rate.num).
            let (num, den, _) = av_reduce(
                i64::from(frame_rate.den),
                i64::from(frame_rate.num),
                i64::from(i32::MAX),
            );
            if num > 0 && den > 0 {
                st.time_base = AVRational::new(num, den);
            }
        }

        let total = (self.payload_size + 4) as usize;
        let mut pkt = AVPacket::new(&self.sector[..total]);
        self.sector.copy_within(total..self.idx as usize, 0);

        pkt.stream_index = self.video_stream_index;
        pkt.duration = 1;
        pkt.pos = self.pkt_pos;
        pkt.flags |= self.flags;
        self.idx -= self.payload_size + 4;
        self.flags = 0;
        self.update_type_size();
        if let Some(st) = ctx.streams.get(pkt.stream_index as usize) {
            pkt.time_base = st.time_base;
        }
        Ok(pkt)
    }

    /// `sga_audio_packet`.
    fn sga_audio_packet(&mut self, ctx: &mut AVFormatContext) -> Result<AVPacket, i32> {
        if self.payload_size <= 8 {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.audio_stream_index == -1 {
            let st = ctx.new_stream();
            st.start_time = 0;
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_tag = 0;
            st.codecpar.codec_id = AV_CODEC_ID_PCM_SGA;
            st.codecpar.ch_layout = ChannelLayout {
                mask: 0x4,
                nb_channels: 1,
            }; // AV_CHANNEL_LAYOUT_MONO
            let rate = av_rescale(
                i64::from(rb16(&self.sector, 8)),
                SEGA_CD_PCM_NUM,
                SEGA_CD_PCM_DEN,
            ) as i32;
            st.codecpar.sample_rate = rate;
            self.audio_stream_index = st.index;
            // avpriv_set_pts_info(st, 64, 1, sample_rate).
            let (num, den, _) = av_reduce(1, i64::from(rate), i64::from(i32::MAX));
            if num > 0 && den > 0 {
                st.time_base = AVRational::new(num, den);
            }
        }

        let len = (self.payload_size - 8) as usize;
        let mut pkt = AVPacket::new(&self.sector[12..12 + len]);
        self.sector
            .copy_within((self.payload_size + 4) as usize..self.idx as usize, 0);

        pkt.stream_index = self.audio_stream_index;
        pkt.duration = pkt.size() as i64;
        pkt.pos = self.pkt_pos;
        pkt.flags |= self.flags;
        self.idx -= self.payload_size + 4;
        self.flags = 0;
        self.update_type_size();
        if let Some(st) = ctx.streams.get(pkt.stream_index as usize) {
            pkt.time_base = st.time_base;
        }
        Ok(pkt)
    }

    /// `sga_packet`: `AVERROR(EAGAIN)` is reported through `Err`.
    fn sga_packet(&mut self, ctx: &mut AVFormatContext) -> Result<AVPacket, i32> {
        match self.packet_type {
            0xCD | 0xCB | 0xC9 | 0xC8 | 0xC7 | 0xC6 | 0xC1 | 0xE7 => self.sga_video_packet(ctx),
            0xA1 | 0xA2 | 0xA3 | 0xAA => self.sga_audio_packet(ctx),
            _ => {
                if self.idx == 0 {
                    return Err(AVERROR_EOF);
                }
                if self.sector[0] != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.sector.copy_within(1..self.idx as usize, 0);
                self.idx -= 1;
                Err(AVERROR_EAGAIN)
            }
        }
    }

    /// `try_packet`: `None` is `AVERROR(EAGAIN)`.
    fn try_packet(&mut self, ctx: &mut AVFormatContext) -> Result<Option<AVPacket>, i32> {
        self.update_type_size();
        if self.idx >= self.payload_size + 4 {
            match self.sga_packet(ctx) {
                Ok(pkt) => return Ok(Some(pkt)),
                Err(AVERROR_EAGAIN) => {}
                Err(e) => return Err(e),
            }
        }
        // return idx < payload_size + 4 ? AVERROR(EAGAIN) : ret;
        Ok(None)
    }
}

impl InputFormat for SgaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "sga"
    }

    fn long_name(&self) -> &'static str {
        "Digital Pictures SGA"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.sector_headers = true;
        self.first_audio_size = 0;
        self.video_stream_index = -1;
        self.audio_stream_index = -1;
        self.left = 2048;
        self.idx = 0;

        // s->ctx_flags |= AVFMTCTX_NOHEADER: no analogue in the local context.

        // pb->seekable & AVIO_SEEKABLE_NORMAL: the local AvioRead has no
        // seekable flag; a successful seek to the current position stands in.
        if io.avio_seek(0, 1).is_ok() {
            while !io.avio_eof() {
                let header = avio_rb16(io);
                let ty = header >> 8;
                let mut skip: i32 = 2046;

                if self.first_audio_size == 0 && matches!(ty, 0xAA | 0xA1 | 0xA2 | 0xA3) {
                    self.first_audio_size = avio_rb16(io) as i32;
                    avio_skip(io, 4);
                    let clock = avio_rb16(io);
                    self.sample_rate =
                        av_rescale(i64::from(clock), SEGA_CD_PCM_NUM, SEGA_CD_PCM_DEN) as i32;
                    skip -= 8;
                }
                if (header > 0x07FE && header < 0x8100)
                    || (header > 0x8200 && header < 0xA100)
                    || (header > 0xA200 && header < 0xC100)
                {
                    self.sector_headers = false;
                    break;
                }
                avio_skip(io, i64::from(skip));
            }
            let _ = io.avio_seek(0, 0);
        }

        ctx.format_name = "sga".to_string();
        ctx.format_long_name = "Digital Pictures SGA".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        self.pkt_pos = io.avio_tell();

        loop {
            self.update_type_size();

            if io.avio_eof() && (self.payload_size == 0 || self.idx < self.payload_size + 4) {
                return Err(AVERROR_EOF);
            }

            if self.idx < self.payload_size + 4 {
                // ffio_ensure_seekback(pb, 2) is a no-op on seekable IO.
                let header = avio_rb16(io);
                if header == 0 {
                    avio_skip(io, 2046);
                    self.left = 0;
                } else if !io.avio_eof() && ((header >> 15) != 0 || !self.sector_headers) {
                    // C ignores the avio_seek() return value.
                    let _ = io.avio_seek(-2, 1);
                    self.flags = pkt_flag::KEY;
                    self.left = 2048;
                } else {
                    self.left = 2046;
                }

                // av_assert0(idx + left < sizeof(sector)) holds: idx is
                // bounded by 65539 and left by 2048.
                let start = self.idx.max(0) as usize;
                let end = (start + self.left.max(0) as usize).min(self.sector.len());
                match io.avio_read(&mut self.sector[start..end]) {
                    Ok(n) => self.idx += n as i32,
                    Err(e) if e == AVERROR_EOF => {}
                    Err(e) => return Err(e),
                }
                self.update_type_size();
            }

            match self.try_packet(ctx)? {
                Some(pkt) => return Ok(pkt),
                // AVERROR(EAGAIN): retry from the top of the C loop.
                None => {}
            }
        }
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        _ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // sga_seek always fails after resetting the sector state.
        self.packet_type = 0;
        self.payload_size = 0;
        self.idx = 0;
        self.sector.fill(0);
        Err(-1)
    }
}
