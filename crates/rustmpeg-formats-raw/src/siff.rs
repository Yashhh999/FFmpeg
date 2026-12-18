//! Beam Software SIFF demuxer - port of `libavformat/siff.c`
//! (`ff_siff_demuxer`, FFmpeg release/9.1).
//!
//! Two container flavours share the `SIFF` magic:
//!
//! * `VBV1` - video (`VB` codec, `VBHD` header) optionally followed by a
//!   mono PCM U8 audio stream (`SOUN`-style `SHDR` header inside the video
//!   header's block-align fields).
//! * `SOUN` - audio only (`SHDR` header).
//!
//! After the header chunks a `BODY` tag precedes the interleaved payload.
//! `VBV1` payload frames are `u32 pktsize, u16 flags, [4-byte GMC],
//! [u32 audio size], video bytes..., audio bytes...`; the demuxer splits the
//! video chunk (prefixed with the 16-bit flags and GMC bytes) and the audio
//! chunk into separate packets.
//!
//! No SIFF muxer exists in FFmpeg 9.1. The FATE suite has a real sample
//! (`SIFF/INTRO_B.VB`); it was used as a development oracle but is too large
//! to embed, so the committed fixtures are crafted from the header logic and
//! checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag};

use crate::pcm::{av_get_packet, ffio_limit};

const TAG_SIFF: u32 = mktag(b'S', b'I', b'F', b'F') as u32;
const TAG_BODY: u32 = mktag(b'B', b'O', b'D', b'Y') as u32;
const TAG_VBHD: u32 = mktag(b'V', b'B', b'H', b'D') as u32;
const TAG_SHDR: u32 = mktag(b'S', b'H', b'D', b'R') as u32;
const TAG_VBV1: u32 = mktag(b'V', b'B', b'V', b'1') as u32;
const TAG_SOUN: u32 = mktag(b'S', b'O', b'U', b'N') as u32;

const VB_HAS_GMC: u32 = 0x01;
const VB_HAS_AUDIO: u32 = 0x04;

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

/// `SIFFContext`.
#[derive(Debug, Default)]
pub struct SiffDemuxer {
    frames: i32,
    cur_frame: i32,
    rate: i32,
    bits: i32,
    block_align: i32,
    has_video: bool,
    has_audio: bool,
    curstrm: i32,
    pktsize: u32,
    gmcsize: i32,
    sndsize: u32,
    flags: u32,
    gmc: [u8; 4],
    /// Sticky `AVIOContext.eof_reached` (the local `AvioRead` is stateless).
    /// Set when a read runs out of data, cleared by a successful seek.
    eof_reached: bool,
}

impl SiffDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// `siff_probe`: SIFF magic and a VBV1/SOUN tag at offset 8.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| u32::from_le_bytes([b(off), b(off + 1), b(off + 2), b(off + 3)]);
    let tag = rl32(8);
    if rl32(0) != TAG_SIFF || (tag != TAG_VBV1 && tag != TAG_SOUN) {
        return 0;
    }
    100
}

/// `create_audio_stream`.
fn create_audio_stream(ctx: &mut AVFormatContext, rate: i32) -> Result<(), i32> {
    let ast = ctx.new_stream();
    ast.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    ast.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
    ast.codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
        mask: 0x4, // AV_CHANNEL_LAYOUT_MONO
        nb_channels: 1,
    };
    ast.codecpar.bits_per_coded_sample = 8;
    ast.codecpar.sample_rate = rate;
    let (num, den, _exact) = av_reduce(1, i64::from(rate), i64::from(i32::MAX));
    if num > 0 && den > 0 {
        ast.time_base = AVRational::new(num, den);
    }
    ast.start_time = 0;
    Ok(())
}

impl SiffDemuxer {
    /// `siff_parse_vbv1`.
    fn parse_vbv1(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        if avio_rl32(io) != TAG_VBHD {
            return Err(AVERROR_INVALIDDATA);
        }
        if avio_rb32(io) != 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if avio_rl16(io) != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let width = avio_rl16(io) as i32;
        let height = avio_rl16(io) as i32;
        avio_skip(io, 4);
        self.frames = avio_rl16(io) as i32;
        if self.frames == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.bits = avio_rl16(io) as i32;
        self.rate = avio_rl16(io) as i32;
        self.block_align = self.rate.wrapping_mul(self.bits >> 3);

        avio_skip(io, 16); // zeroes

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_VB;
        st.codecpar.codec_tag = mktag(b'V', b'B', b'V', b'1') as u32;
        st.codecpar.width = width;
        st.codecpar.height = height;
        st.codecpar.format = AV_PIX_FMT_PAL8;
        st.nb_frames = i64::from(self.frames);
        st.duration = i64::from(self.frames);
        let (num, den, _exact) = av_reduce(1, 12, i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }

        self.cur_frame = 0;
        self.has_video = true;
        self.has_audio = self.rate != 0;
        self.curstrm = -1;
        if self.has_audio {
            create_audio_stream(ctx, self.rate)?;
        }
        Ok(())
    }

    /// `siff_parse_soun`.
    fn parse_soun(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        if avio_rl32(io) != TAG_SHDR {
            return Err(AVERROR_INVALIDDATA);
        }
        if avio_rb32(io) != 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 4); // unknown value
        self.rate = avio_rl16(io) as i32;
        self.bits = avio_rl16(io) as i32;
        self.block_align = self.rate.wrapping_mul(self.bits >> 3);
        create_audio_stream(ctx, self.rate)
    }

    fn has_video(&self) -> bool {
        self.has_video
    }

    /// `avio_read` with the sticky `eof_reached` flag: returns the number of
    /// bytes read, or a negative error. A zero-length read at EOF yields
    /// `AVERROR_EOF` (aviobuf.c checks `avio_feof(s)` even when size is 0).
    fn read_eof(&mut self, io: &mut dyn AvioRead, buf: &mut [u8]) -> i32 {
        if buf.is_empty() {
            return if self.eof_reached { AVERROR_EOF } else { 0 };
        }
        let mut filled = 0usize;
        while filled < buf.len() {
            match io.avio_read(&mut buf[filled..]) {
                Ok(0) => {
                    self.eof_reached = true;
                    break;
                }
                Ok(n) => filled += n,
                Err(e) => {
                    self.eof_reached = true;
                    return if filled > 0 { filled as i32 } else { e };
                }
            }
        }
        filled as i32
    }
}

impl InputFormat for SiffDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "siff"
    }

    fn long_name(&self) -> &'static str {
        "Beam Software SIFF"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.eof_reached = false;
        if avio_rl32(io) != TAG_SIFF {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 4); // ignore size
        let tag = avio_rl32(io);
        if tag != TAG_VBV1 && tag != TAG_SOUN {
            return Err(AVERROR_INVALIDDATA);
        }
        if tag == TAG_VBV1 {
            self.parse_vbv1(ctx, io)?;
        }
        if tag == TAG_SOUN {
            self.parse_soun(ctx, io)?;
        }
        if avio_rl32(io) != TAG_BODY {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 4); // ignore size

        ctx.format_name = "siff".to_string();
        ctx.format_long_name = "Beam Software SIFF".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let video_tb = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        let audio_tb = ctx.streams.get(1).map_or(video_tb, |st| st.time_base);
        if self.has_video() {
            if self.cur_frame >= self.frames {
                return Err(AVERROR_EOF);
            }
            if self.curstrm == -1 {
                let pktsize = avio_rl32(io);
                if pktsize < 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.pktsize = pktsize - 4;
                self.flags = avio_rl16(io);
                if self.flags & VB_HAS_AUDIO != 0 && !self.has_audio {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.gmcsize = if self.flags & VB_HAS_GMC != 0 { 4 } else { 0 };
                if self.gmcsize != 0 {
                    let mut gmc = self.gmc;
                    let _ = self.read_eof(io, &mut gmc);
                    self.gmc = gmc;
                }
                self.sndsize = if self.flags & VB_HAS_AUDIO != 0 {
                    avio_rl32(io)
                } else {
                    0
                };
                self.curstrm = i32::from(self.flags & VB_HAS_AUDIO != 0);
            }

            let mut pkt;
            if self.curstrm == 0 {
                if i64::from(self.pktsize) < 2 + i64::from(self.sndsize) + i64::from(self.gmcsize) {
                    return Err(AVERROR_INVALIDDATA);
                }
                let size = self
                    .pktsize
                    .wrapping_sub(self.sndsize)
                    .wrapping_sub(self.gmcsize as u32)
                    .wrapping_sub(2);
                let size = ffio_limit(io, size as i32);
                // av_new_packet(pkt, size + gmcsize + 2)
                let alloc = size.wrapping_add(self.gmcsize).wrapping_add(2);
                if alloc < 0 || alloc >= i32::MAX - 64 {
                    return Err(-22); // AVERROR(EINVAL)
                }
                let mut payload: Vec<u8> = Vec::new();
                if payload.try_reserve_exact(alloc as usize).is_err() {
                    return Err(-12); // AVERROR(ENOMEM)
                }
                payload.resize(alloc as usize, 0);
                payload[0..2].copy_from_slice(&(self.flags as u16).to_le_bytes());
                if self.gmcsize != 0 {
                    payload[2..2 + self.gmcsize as usize].copy_from_slice(&self.gmc);
                }
                if size < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let got = self.read_eof(
                    io,
                    &mut payload
                        [2 + self.gmcsize as usize..2 + self.gmcsize as usize + size as usize],
                );
                if got != size {
                    return Err(AVERROR_INVALIDDATA);
                }
                pkt = AVPacket::new(&payload);
                pkt.stream_index = 0;
                pkt.time_base = video_tb;
                self.curstrm = -1;
            } else {
                let snd = self.sndsize.wrapping_sub(4) as i32;
                if snd == 0 && self.eof_reached {
                    // avio_read(0) at sticky EOF returns AVERROR_EOF, which
                    // av_get_packet propagates; siff maps it to INVALIDDATA.
                    return Err(AVERROR_INVALIDDATA);
                }
                match av_get_packet(io, snd) {
                    Err(_) => return Err(AVERROR_INVALIDDATA),
                    Ok(p) => {
                        let pktsize = p.size() as i32;
                        if p.flags & rustmpeg_util::pkt_flag::CORRUPT != 0 {
                            // The short read hit EOF/error in the AVIO layer.
                            self.eof_reached = true;
                        }
                        pkt = p;
                        pkt.stream_index = 1;
                        pkt.duration = i64::from(pktsize);
                        pkt.time_base = audio_tb;
                        self.curstrm = 0;
                    }
                }
            }
            if self.cur_frame == 0 || self.curstrm != 0 {
                pkt.flags |= rustmpeg_util::pkt_flag::KEY;
            }
            if self.curstrm == -1 {
                self.cur_frame += 1;
            }
            Ok(pkt)
        } else {
            match av_get_packet(io, self.block_align) {
                Ok(p) if p.size() == 0 => Err(AVERROR_EOF),
                Ok(p) => {
                    let pktsize = p.size() as i32;
                    let mut pkt = p;
                    pkt.duration = i64::from(pktsize);
                    pkt.time_base = audio_tb;
                    Ok(pkt)
                }
                Err(_) => Err(AVERROR_INVALIDDATA),
            }
        }
    }
}
