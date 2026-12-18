//! LucasArts Smush demuxer - port of `libavformat/smush.c` (`ff_smush_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! Two container variants share one demuxer:
//!
//! * `ANIM`/`AHDR` (version 0): 16-bit frame count, 256-entry big-endian
//!   palette in the header, optionally a frame rate / sample rate extension
//!   when the subversion is > 1. Packets are `FRME` chunks.
//! * `SANM`/`SHDR` (version 1): 32-bit frame count, width/height, followed by
//!   a `FLHD` chunk list that may carry a `Wave` header (or `Bl16`/`ANNO`
//!   chunks to skip). Packets are `Bl16` video and `Wave` audio chunks.
//!
//! `Wave` packets get their duration from the first 32-bit big-endian word of
//! the payload (or the word at offset 8 when the first is 0xFFFFFFFF).
//!
//! There is no Smush muxer in `FFmpeg` 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag, pkt_flag,
};

use crate::pcm::av_get_packet;

/// `MKBETAG`: big-endian fourcc packing (for `avio_rb32` comparisons).
const fn mkbetag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    ((a as u32) << 24) | ((b as u32) << 16) | ((c as u32) << 8) | (d as u32)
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

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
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

/// `avpriv_set_pts_info(st, wrap, num, den)`.
fn set_pts_info(st: &mut rustmpeg_format_core::context::AVStream, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// `smush_read_probe`.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| {
        u32::from(b(off))
            | (u32::from(b(off + 1)) << 8)
            | (u32::from(b(off + 2)) << 16)
            | (u32::from(b(off + 3)) << 24)
    };
    let sanm = mktag(b'S', b'A', b'N', b'M') as u32;
    let shdr = mktag(b'S', b'H', b'D', b'R') as u32;
    let anim = mktag(b'A', b'N', b'I', b'M') as u32;
    let ahdr = mktag(b'A', b'H', b'D', b'R') as u32;
    if (rl32(0) == sanm && rl32(8) == shdr) || (rl32(0) == anim && rl32(8) == ahdr) {
        return 100; // AVPROBE_SCORE_MAX
    }
    0
}

/// `SMUSHContext`.
#[derive(Debug, Default)]
pub struct SmushDemuxer {
    version: i32,
    audio_stream_index: i32,
    video_stream_index: i32,
}

impl SmushDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for SmushDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "smush"
    }

    fn long_name(&self) -> &'static str {
        "LucasArts Smush"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut width: u32 = 0;
        let mut height: u32 = 0;
        let mut got_audio: u32 = 0;
        let mut read: u32 = 0;
        let mut sample_rate: u32 = 0;
        let mut channels: u32 = 0;
        let mut palette = [0u32; 256];
        let mut frame_rate: u32 = 15;
        let subversion: u32;
        let nframes: u32;

        let magic = avio_rb32(io);
        avio_skip(io, 4); // skip movie size

        if magic == mkbetag(b'A', b'N', b'I', b'M') as u32 {
            if avio_rb32(io) != mkbetag(b'A', b'H', b'D', b'R') as u32 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut size = avio_rb32(io);
            if size < 3 * 256 + 6 {
                return Err(AVERROR_INVALIDDATA);
            }
            size -= 3 * 256 + 6;

            self.version = 0;
            subversion = avio_rl16(io);
            nframes = avio_rl16(io);
            if nframes == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            avio_skip(io, 2); // skip pad

            for p in &mut palette {
                *p = avio_rb24(io);
            }

            if subversion > 1 {
                if size < 12 {
                    return Err(AVERROR_INVALIDDATA);
                }
                size -= 12;
                frame_rate = avio_rl32(io);
                avio_skip(io, 4); // max size of FRME chunk in file
                sample_rate = avio_rl32(io);
                if frame_rate < 1 || frame_rate > 70 {
                    frame_rate = 12;
                }
            }
            avio_skip(io, i64::from(size));
        } else if magic == mkbetag(b'S', b'A', b'N', b'M') as u32 {
            if avio_rb32(io) != mkbetag(b'S', b'H', b'D', b'R') as u32 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut size = avio_rb32(io);
            if size < 14 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.version = 1;
            subversion = avio_rl16(io);
            nframes = avio_rl32(io);
            if nframes == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            avio_skip(io, 2); // skip pad
            width = avio_rl16(io);
            height = avio_rl16(io);
            avio_skip(io, 2); // skip pad
            avio_skip(io, i64::from(size - 14));

            if avio_rb32(io) != mkbetag(b'F', b'L', b'H', b'D') as u32 {
                return Err(AVERROR_INVALIDDATA);
            }
            size = avio_rb32(io);
            while got_audio == 0 && read.wrapping_add(8) < size {
                if io.avio_eof() {
                    return Err(AVERROR_EOF);
                }
                let sig = avio_rb32(io);
                let chunk_size = avio_rb32(io);
                read = read.wrapping_add(8);
                match sig {
                    s if s == mkbetag(b'W', b'a', b'v', b'e') as u32 => {
                        got_audio = 1;
                        sample_rate = avio_rl32(io);
                        if sample_rate == 0 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        channels = avio_rl32(io);
                        if channels == 0 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        avio_skip(io, i64::from(chunk_size.wrapping_sub(8)));
                        read = read.wrapping_add(chunk_size);
                    }
                    s if s == mkbetag(b'B', b'l', b'1', b'6') as u32
                        || s == mkbetag(b'A', b'N', b'N', b'O') as u32 =>
                    {
                        avio_skip(io, i64::from(chunk_size));
                        read = read.wrapping_add(chunk_size);
                    }
                    _ => return Err(AVERROR_INVALIDDATA),
                }
            }
            avio_skip(io, i64::from(size.wrapping_sub(read)));
        } else {
            // av_log(ctx, AV_LOG_ERROR, "Wrong magic\n");
            return Err(AVERROR_INVALIDDATA);
        }

        // vst = avformat_new_stream(ctx, 0)
        ctx.new_stream();
        self.video_stream_index = 0;
        {
            let vst = &mut ctx.streams[0];
            set_pts_info(vst, 1, frame_rate);
            vst.start_time = 0;
            vst.duration = i64::from(nframes);
            vst.nb_frames = i64::from(nframes);
            vst.avg_frame_rate = vst.time_base.inv_q();
            vst.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            vst.codecpar.codec_id = AV_CODEC_ID_SANM;
            vst.codecpar.codec_tag = 0;
            vst.codecpar.width = width as i32;
            vst.codecpar.height = height as i32;

            if self.version == 0 {
                // ff_alloc_extradata(vst->codecpar, 1024 + 2)
                let mut extradata = vec![0u8; 1024 + 2];
                extradata[0..2].copy_from_slice(&(subversion as u16).to_le_bytes());
                for (i, p) in palette.iter().enumerate() {
                    extradata[2 + i * 4..2 + i * 4 + 4].copy_from_slice(&p.to_le_bytes());
                }
                vst.codecpar.extradata = extradata;
            }
        }

        if got_audio != 0 {
            ctx.new_stream();
            self.audio_stream_index = 1;
            let ast = &mut ctx.streams[1];
            ast.start_time = 0;
            ast.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            ast.codecpar.codec_id = AV_CODEC_ID_ADPCM_VIMA;
            ast.codecpar.codec_tag = 0;
            ast.codecpar.sample_rate = sample_rate as i32;
            ast.codecpar.ch_layout.nb_channels = channels as i32;
            let rate = ast.codecpar.sample_rate as u32;
            set_pts_info(ast, 1, rate);
        }

        ctx.format_name = "smush".to_string();
        ctx.format_long_name = "LucasArts Smush".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        loop {
            if io.avio_eof() {
                return Err(AVERROR_EOF);
            }
            let sig = avio_rb32(io);
            let size = avio_rb32(io);
            match sig {
                s if s == mkbetag(b'F', b'R', b'M', b'E') as u32 => {
                    if self.version != 0 {
                        continue;
                    }
                    let mut pkt = av_get_packet(io, size as i32)?;
                    pkt.stream_index = self.video_stream_index;
                    pkt.time_base = ctx
                        .streams
                        .get(self.video_stream_index as usize)
                        .map_or(AVRational::new(0, 1), |st| st.time_base);
                    return Ok(pkt);
                }
                s if s == mkbetag(b'B', b'l', b'1', b'6') as u32 => {
                    let mut pkt = av_get_packet(io, size as i32)?;
                    pkt.stream_index = self.video_stream_index;
                    pkt.time_base = ctx
                        .streams
                        .get(self.video_stream_index as usize)
                        .map_or(AVRational::new(0, 1), |st| st.time_base);
                    pkt.duration = 1;
                    return Ok(pkt);
                }
                s if s == mkbetag(b'W', b'a', b'v', b'e') as u32 => {
                    if size < 13 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    // C: if (av_get_packet(...) < 13) return AVERROR_INVALIDDATA;
                    // a negative av_get_packet error is discarded the same way.
                    let mut pkt = match av_get_packet(io, size as i32) {
                        Ok(p) => p,
                        Err(_) => return Err(AVERROR_INVALIDDATA),
                    };
                    if pkt.size() < 13 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    pkt.stream_index = self.audio_stream_index;
                    pkt.time_base = ctx
                        .streams
                        .get(self.audio_stream_index as usize)
                        .map_or(AVRational::new(0, 1), |st| st.time_base);
                    pkt.flags |= pkt_flag::KEY;
                    let d = &pkt.data();
                    let mut duration = i64::from(u32::from_be_bytes([d[0], d[1], d[2], d[3]]));
                    if duration == 0xFFFF_FFFF {
                        duration = i64::from(u32::from_be_bytes([d[8], d[9], d[10], d[11]]));
                    }
                    pkt.duration = duration;
                    return Ok(pkt);
                }
                _ => avio_skip(io, i64::from(size)),
            }
        }
    }
}
