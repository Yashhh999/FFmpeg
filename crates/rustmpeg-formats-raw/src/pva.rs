//! TechnoTrend PVA demuxer - port of `libavformat/pva.c` (`ff_pva_demuxer`),
//! FFmpeg release/9.1.
//!
//! Each PVA packet is an 8-byte big-endian header followed by `length`
//! payload bytes:
//!
//! ```text
//! 0   2  "AV" magic (0x4156)
//! 2   1  stream id (1 = video, 2 = audio)
//! 3   1  counter (ignored)
//! 4   1  reserved (0x55, only warned about)
//! 5   1  flags (bit 4: video carries a 32-bit PTS)
//! 6   2  payload length (<= 0x17f8)
//! ```
//!
//! Video payloads with the PTS flag start with a 32-bit PTS. Audio
//! payloads that start a PES packet carry a 9-byte PES header plus the
//! optional PES header data (PTS parsed from it when present); later audio
//! packets are continuations of the same PES packet.
//!
//! Not modelled by the local traits: `need_parsing` and the per-packet
//! `av_add_index_entry` calls. `pva_read_timestamp` (the generic-seek
//! `read_timestamp` callback) is provided as an inherent method since the
//! local `InputFormat` trait has no pos/pos_limit seek hook.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce,
};

use crate::pcm::av_get_packet;

/// `PVA_MAX_PAYLOAD_LENGTH` (pva.c).
const PVA_MAX_PAYLOAD_LENGTH: i32 = 0x17f8;
/// `PVA_VIDEO_PAYLOAD`.
const PVA_VIDEO_PAYLOAD: i32 = 0x01;
/// `PVA_AUDIO_PAYLOAD`.
const PVA_AUDIO_PAYLOAD: i32 = 0x02;
/// `PVA_MAGIC` = ('A' << 8) + 'V'.
const PVA_MAGIC: u32 = 0x4156;
/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;
/// `AVPROBE_SCORE_EXTENSION`.
const AVPROBE_SCORE_EXTENSION: i32 = 50;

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

/// `avio_skip`: `avio_seek(s, offset, SEEK_CUR)`, return value ignored.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    let _ = io.avio_seek(offset, 1);
}

/// `ffio_read_size` (aviobuf.c): fill the buffer or fail.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e != AVERROR_EOF => return Err(e),
            Err(_) => break,
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `ff_parse_pes_pts` (mpeg.h).
#[must_use]
pub fn parse_pes_pts(buf: &[u8]) -> i64 {
    let b = |i: usize| i64::from(buf.get(i).copied().unwrap_or(0));
    ((b(0) & 0x0e) << 29) | (((b(1) << 8) | b(2)) >> 1) << 15 | (((b(3) << 8) | b(4)) >> 1)
}

/// `avpriv_set_pts_info`: reduced time base, left untouched when invalid.
fn set_pts_info(st: &mut AVStream, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// `pva_check`: returns `length + 8` for a valid packet header, else -1.
#[must_use]
pub fn pva_check(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let length = (u32::from(b(6)) << 8) | u32::from(b(7));
    if ((u32::from(b(0)) << 8) | u32::from(b(1))) != PVA_MAGIC
        || b(2) == 0
        || b(2) > 2
        || b(4) != 0x55
        || (b(5) & 0xe0) != 0
        || length > PVA_MAX_PAYLOAD_LENGTH as u32
    {
        return -1;
    }
    length as i32 + 8
}

/// `pva_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let len = pva_check(data);
    if len < 0 {
        return 0;
    }
    if data.len() >= len as usize + 8 && pva_check(&data[len as usize..]) >= 0 {
        return AVPROBE_SCORE_EXTENSION;
    }
    AVPROBE_SCORE_MAX / 4
}

/// PVA demuxer (`ff_pva_demuxer`).
#[derive(Debug, Default)]
pub struct PvaDemuxer {
    /// `PVAContext.continue_pes`: bytes left in the current audio PES packet.
    continue_pes: i32,
}

impl PvaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `read_part_of_packet`: consumes one PVA header (and the video PTS or
    /// audio PES header) and returns `(pts, payload length, stream id)`.
    fn read_part_of_packet(
        &mut self,
        io: &mut dyn AvioRead,
        read_packet: bool,
    ) -> Result<(i64, i32, i32), i32> {
        'recover: loop {
            let streamid;
            let mut length;
            let mut pva_pts = AV_NOPTS_VALUE;

            let syncword = avio_rb16(io);
            streamid = avio_r8(io) as i32;
            avio_r8(io); // counter not used
            let reserved = avio_r8(io);
            let flags = avio_r8(io);
            length = avio_rb16(io) as i32;

            let pts_flag = flags & 0x10;

            if syncword != PVA_MAGIC {
                return Err(AVERROR_INVALIDDATA);
            }
            if streamid != PVA_VIDEO_PAYLOAD && streamid != PVA_AUDIO_PAYLOAD {
                return Err(AVERROR_INVALIDDATA);
            }
            if reserved != 0x55 {
                // pva_log(s, AV_LOG_WARNING, "expected reserved byte ...")
            }
            if length > PVA_MAX_PAYLOAD_LENGTH {
                return Err(AVERROR_INVALIDDATA);
            }

            if streamid == PVA_VIDEO_PAYLOAD && pts_flag != 0 {
                pva_pts = i64::from(avio_rb32(io));
                length = length.wrapping_sub(4);
            } else if streamid == PVA_AUDIO_PAYLOAD {
                if self.continue_pes == 0 {
                    let pes_signal = avio_rb24(io);
                    avio_r8(io);
                    let mut pes_packet_length = avio_rb16(io) as i32;
                    let pes_flags = avio_rb16(io);
                    let pes_header_data_length = avio_r8(io) as i32;

                    if io.avio_eof() {
                        return Err(AVERROR_EOF);
                    }

                    if pes_signal != 1 || pes_header_data_length == 0 {
                        avio_skip(io, i64::from(length.wrapping_sub(9)));
                        if !read_packet {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        continue 'recover;
                    }

                    let mut pes_header_data = vec![0u8; pes_header_data_length as usize];
                    ffio_read_size(io, &mut pes_header_data)?;
                    length = length.wrapping_sub(9 + pes_header_data_length);

                    pes_packet_length = pes_packet_length.wrapping_sub(3 + pes_header_data_length);

                    self.continue_pes = pes_packet_length;

                    if pes_flags & 0x80 != 0 && (pes_header_data[0] & 0xf0) == 0x20 {
                        if pes_header_data_length < 5 {
                            avio_skip(io, i64::from(length));
                            return Err(AVERROR_INVALIDDATA);
                        }
                        pva_pts = parse_pes_pts(&pes_header_data);
                    }
                }

                self.continue_pes = self.continue_pes.wrapping_sub(length);

                if self.continue_pes < 0 {
                    self.continue_pes = 0;
                }
            }

            return Ok((pva_pts, length, streamid));
        }
    }

    /// `pva_read_timestamp`: the generic-seek helper (`read_timestamp`
    /// callback), returning the timestamp of `stream_index` at or after
    /// `*pos`, or `AV_NOPTS_VALUE`.
    pub fn read_timestamp(
        &mut self,
        io: &mut dyn AvioRead,
        stream_index: i32,
        pos: &mut i64,
        pos_limit: i64,
    ) -> i64 {
        // pos_limit = FFMIN(*pos + PVA_MAX_PAYLOAD_LENGTH * 8,
        //                     (uint64_t)*pos + pos_limit);
        let a = pos.wrapping_add(i64::from(PVA_MAX_PAYLOAD_LENGTH) * 8);
        let b = (*pos as u64).wrapping_add(pos_limit as u64);
        let pos_limit = if (a as u64) < b { a } else { b as i64 };

        let mut res = AV_NOPTS_VALUE;
        while *pos < pos_limit {
            res = AV_NOPTS_VALUE;
            let _ = io.avio_seek(*pos, 0);
            self.continue_pes = 0;
            match self.read_part_of_packet(io, false) {
                Err(_) => {
                    *pos += 1;
                    continue;
                }
                Ok((pkt_ts, length, streamid)) => {
                    res = pkt_ts;
                    if streamid - 1 != stream_index || res == AV_NOPTS_VALUE {
                        *pos = io.avio_tell() + i64::from(length);
                        continue;
                    }
                    break;
                }
            }
        }
        self.continue_pes = 0;
        res
    }
}

impl InputFormat for PvaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "pva"
    }

    fn long_name(&self) -> &'static str {
        "TechnoTrend PVA"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_MPEG2VIDEO;
            // avpriv_set_pts_info(st, 32, 1, 90000) and the index entry seed
            // (the local AVStream has no index).
            set_pts_info(st, 1, 90000);
        }
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_MP2;
            set_pts_info(st, 1, 90000);
        }
        ctx.format_name = "pva".to_string();
        ctx.format_long_name = "TechnoTrend PVA".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let Ok((pva_pts, length, streamid)) = self.read_part_of_packet(io, true) else {
            return Err(AVERROR_INVALIDDATA);
        };
        let mut pkt = match av_get_packet(io, length) {
            Ok(p) if p.size() > 0 => p,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        pkt.stream_index = streamid - 1;
        pkt.pts = pva_pts;
        pkt.time_base = ctx
            .streams
            .get(pkt.stream_index as usize)
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
