//! 4X Technologies .4xm demuxer - port of `libavformat/4xm.c`
//! (`ff_fourxm_demuxer`, `FFmpeg` release/9.1).
//!
//! File layout (little-endian):
//!
//! ```text
//! [0..12)   RIFF size 4XMV magic (only the magic at [8] is probed)
//! [12..20)  LIST size
//! [20..24)  "HEAD"
//! [24..)    header payload (size - 4 bytes), scanned for:
//!             "std_" + float fps at +12
//!             "vtrk" + 0x44-byte video track descriptor
//!             "strk" + 0x28-byte audio track descriptor
//! then      LIST size "MOVI", followed by chunks:
//!             "LIST" -> bump video pts, skip the inner tag
//!             ifrm/pfrm/cfrm/ifr2/pfr2/cfr2 -> video packet (8-byte tag+size
//!               prefix included in the payload)
//!             snd_ + track number + 4 bytes + audio payload
//! ```
//!
//! There is no 4xm muxer in `FFmpeg` 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, probe_score};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_d2q, av_reduce};

use crate::pcm::av_get_packet;

const RIFF_TAG: u32 = u32::from_le_bytes(*b"RIFF");
const FOURXMV_TAG: u32 = u32::from_le_bytes(*b"4XMV");
const LIST_TAG: u32 = u32::from_le_bytes(*b"LIST");
const HEAD_TAG: u32 = u32::from_le_bytes(*b"HEAD");
const MOVI_TAG: u32 = u32::from_le_bytes(*b"MOVI");
const VTRK_TAG: u32 = u32::from_le_bytes(*b"vtrk");
const STRK_TAG: u32 = u32::from_le_bytes(*b"strk");
const STD__TAG: u32 = u32::from_le_bytes(*b"std_");
const IFRM_TAG: u32 = u32::from_le_bytes(*b"ifrm");
const PFRM_TAG: u32 = u32::from_le_bytes(*b"pfrm");
const CFRM_TAG: u32 = u32::from_le_bytes(*b"cfrm");
const IFR2_TAG: u32 = u32::from_le_bytes(*b"ifr2");
const PFR2_TAG: u32 = u32::from_le_bytes(*b"pfr2");
const CFR2_TAG: u32 = u32::from_le_bytes(*b"cfr2");
const SND__TAG: u32 = u32::from_le_bytes(*b"snd_");

/// `vtrk_SIZE`.
const VTRK_SIZE: u32 = 0x44;
/// `strk_SIZE`.
const STRK_SIZE: u32 = 0x28;
/// `FF_SANE_NB_CHANNELS` (libavcodec/internal.h).
const FF_SANE_NB_CHANNELS: i32 = 512;
/// `AVFormatContext.max_streams` default (libavformat/options_table.h).
const MAX_STREAMS: u32 = 1000;
/// `AV_INPUT_BUFFER_PADDING_SIZE`.
const AV_INPUT_BUFFER_PADDING_SIZE: u32 = 64;
/// `sizeof(AudioTrack)` on the 64-bit C ABI (5 ints + int64 with 8-byte
/// alignment).
const SIZEOF_AUDIO_TRACK: u32 = 32;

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

/// `avio_read` (aviobuf.c): loop until the buffer is full or EOF.
///
/// Returns the bytes read; an immediate EOF is `AVERROR_EOF`, like C.
fn avio_read(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    if buf.is_empty() || filled > 0 {
        Ok(filled)
    } else {
        Err(AVERROR_EOF)
    }
}

/// `ffio_read_size` (aviobuf.c): read exactly `size` bytes, else the error
/// (a short read or EOF becomes `AVERROR_INVALIDDATA`).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => return Err(AVERROR_INVALIDDATA),
            Ok(n) => filled += n,
            Err(AVERROR_EOF) => return Err(AVERROR_INVALIDDATA),
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `avpriv_set_pts_info`: reduced time base (0/1 when invalid).
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// Little-endian u32 read from a byte slice (C `AV_RL32`).
fn rl32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// `AudioTrack`.
#[derive(Debug, Default, Clone)]
struct AudioTrack {
    sample_rate: i32,
    bits: i32,
    channels: i32,
    stream_index: i32,
    adpcm: i32,
    audio_pts: i64,
}

/// 4X Technologies demuxer.
#[derive(Debug, Default)]
pub struct FourxmDemuxer {
    video_stream_index: i32,
    track_count: usize,
    tracks: Vec<AudioTrack>,
    video_pts: i64,
    fps: AVRational,
}

impl FourxmDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            video_stream_index: -1,
            track_count: 0,
            tracks: Vec::new(),
            video_pts: 0,
            fps: AVRational::new(1, 1),
        }
    }

    /// `parse_vtrk`.
    fn parse_vtrk(
        &mut self,
        ctx: &mut AVFormatContext,
        buf: &[u8],
        size: u32,
        left: i32,
    ) -> Result<(), i32> {
        if size != VTRK_SIZE || i64::from(left) < i64::from(size) + 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let st = ctx.new_stream();
        st.time_base = set_pts_info(i64::from(self.fps.den), i64::from(self.fps.num));
        self.video_stream_index = st.index;

        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_4XM;
        // AV_WL32(extradata, AV_RL32(buf + 16)): value written back
        // little-endian == the source bytes.
        st.codecpar.extradata = buf[16..20].to_vec();
        st.codecpar.width = rl32(buf, 36) as i32;
        st.codecpar.height = rl32(buf, 40) as i32;
        Ok(())
    }

    /// `parse_strk`.
    fn parse_strk(
        &mut self,
        ctx: &mut AVFormatContext,
        buf: &[u8],
        size: u32,
        left: i32,
    ) -> Result<(), i32> {
        if size != STRK_SIZE || i64::from(left) < i64::from(size) + 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let track = rl32(buf, 8);
        if track >= u32::MAX / SIZEOF_AUDIO_TRACK - 1 || track >= MAX_STREAMS {
            return Err(AVERROR_INVALIDDATA);
        }
        let track = track as usize;
        if track + 1 > self.track_count {
            self.tracks.resize(track + 1, AudioTrack::default());
            self.track_count = track + 1;
        } else if self.tracks[track].bits != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.tracks[track].adpcm = rl32(buf, 12) as i32;
        self.tracks[track].channels = rl32(buf, 36) as i32;
        self.tracks[track].sample_rate = rl32(buf, 40) as i32;
        self.tracks[track].bits = rl32(buf, 44) as i32;
        self.tracks[track].audio_pts = 0;

        let t = &self.tracks[track];
        if t.channels <= 0
            || t.channels > FF_SANE_NB_CHANNELS
            || t.sample_rate <= 0
            || t.bits <= 0
            || t.bits > i32::MAX / FF_SANE_NB_CHANNELS
        {
            return Err(AVERROR_INVALIDDATA);
        }
        if t.adpcm == 0 && t.bits < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        if i64::from(t.sample_rate) > i64::MAX / i64::from(t.bits) / i64::from(t.channels) {
            return Err(AVERROR_INVALIDDATA);
        }
        let (channels, sample_rate, bits, adpcm) = (t.channels, t.sample_rate, t.bits, t.adpcm);

        let st = ctx.new_stream();
        st.id = track as i32;
        st.time_base = set_pts_info(1, i64::from(sample_rate));
        self.tracks[track].stream_index = st.index;

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_tag = 0;
        // The C demuxer only sets ch_layout.nb_channels; the mask stays 0
        // (av_channel_layout_default is applied by the decoder side).
        st.codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
            mask: 0,
            nb_channels: channels,
        };
        st.codecpar.sample_rate = sample_rate;
        st.codecpar.bits_per_coded_sample = bits;
        st.codecpar.bit_rate = i64::from(channels) * i64::from(sample_rate) * i64::from(bits);
        st.codecpar.block_align = channels.wrapping_mul(bits);

        if adpcm != 0 {
            st.codecpar.codec_id = AV_CODEC_ID_ADPCM_4XM;
        } else if bits == 8 {
            st.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
        } else {
            st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
        }
        Ok(())
    }

    /// `GET_LIST_HEADER`: returns the LIST size and the tag following it.
    fn get_list_header(io: &mut dyn AvioRead) -> Result<(u32, u32), i32> {
        let fourcc = avio_rl32(io);
        let size = avio_rl32(io);
        if fourcc != LIST_TAG {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok((size, avio_rl32(io)))
    }

    fn read_packet_inner(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut header = [0u8; 8];
        loop {
            let n = avio_read(io, &mut header)?;
            if n < 8 {
                // C leaves the tail of `header` indeterminate; the port
                // zero-fills and reports the short read as invalid data
                // (avio_feof() is set after a short read).
                return Err(AVERROR_INVALIDDATA);
            }
            let fourcc_tag = rl32(&header, 0);
            let mut size = rl32(&header, 4);
            match fourcc_tag {
                LIST_TAG => {
                    // a good time to bump the video pts
                    self.video_pts = self.video_pts.wrapping_add(1);
                    // skip the LIST-* tag and move on to the next fourcc
                    let _ = avio_rl32(io);
                }
                IFRM_TAG | PFRM_TAG | CFRM_TAG | IFR2_TAG | PFR2_TAG | CFR2_TAG => {
                    if size > i32::MAX as u32 - AV_INPUT_BUFFER_PADDING_SIZE - 8 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if self.video_stream_index < 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut data = vec![0u8; size as usize + 8];
                    data[..8].copy_from_slice(&header);
                    let pos = io.avio_tell();
                    match avio_read(io, &mut data[8..]) {
                        Err(_) => continue, // packet unref'd, keep scanning
                        Ok(ret) => {
                            data.truncate(ret + 8);
                            let mut pkt = AVPacket::new(&data);
                            pkt.stream_index = self.video_stream_index;
                            pkt.pts = self.video_pts;
                            pkt.pos = pos;
                            pkt.time_base = ctx
                                .streams
                                .get(pkt.stream_index as usize)
                                .map_or(AVRational::new(0, 1), |st| st.time_base);
                            return Ok(pkt);
                        }
                    }
                }
                SND__TAG => {
                    let track_number = avio_rl32(io);
                    avio_skip(io, 4);
                    size = size.wrapping_sub(8);
                    let track = track_number as usize;
                    if track < self.track_count && self.tracks[track].channels > 0 {
                        let mut pkt = av_get_packet(io, size as i32)?;
                        pkt.stream_index = self.tracks[track].stream_index;
                        pkt.pts = self.tracks[track].audio_pts;
                        pkt.time_base = ctx
                            .streams
                            .get(pkt.stream_index as usize)
                            .map_or(AVRational::new(0, 1), |st| st.time_base);

                        // pts accounting
                        let t = &mut self.tracks[track];
                        let mut audio_frame_count = i64::from(size);
                        if t.adpcm != 0 {
                            audio_frame_count -= 2 * i64::from(t.channels);
                        }
                        audio_frame_count /= i64::from(t.channels);
                        if t.adpcm != 0 {
                            audio_frame_count *= 2;
                        } else {
                            audio_frame_count /= i64::from(t.bits / 8);
                        }
                        t.audio_pts = t.audio_pts.wrapping_add(audio_frame_count);
                        return Ok(pkt);
                    }
                    avio_skip(io, i64::from(size));
                }
                _ => avio_skip(io, i64::from(size)),
            }
        }
    }
}

impl InputFormat for FourxmDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        let b = |i: usize| data.get(i).copied().unwrap_or(0);
        let rl = |off: usize| {
            u32::from(b(off))
                | (u32::from(b(off + 1)) << 8)
                | (u32::from(b(off + 2)) << 16)
                | (u32::from(b(off + 3)) << 24)
        };
        if rl(0) != RIFF_TAG || rl(8) != FOURXMV_TAG {
            return 0;
        }
        probe_score::MAX
    }

    fn name(&self) -> &'static str {
        "4xm"
    }

    fn long_name(&self) -> &'static str {
        "4X Technologies"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.track_count = 0;
        self.tracks.clear();
        self.fps = AVRational::new(1, 1);
        self.video_stream_index = -1;

        avio_skip(io, 12);
        let (size, mut fourcc_tag) = Self::get_list_header(io)?;
        let header_size = size.wrapping_sub(4) as i32;
        if fourcc_tag != HEAD_TAG || header_size < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut header = vec![0u8; header_size as usize];
        ffio_read_size(io, &mut header)?;

        let mut i: i32 = 0;
        while i < header_size.wrapping_sub(8) {
            let idx = i as usize;
            fourcc_tag = rl32(&header, idx);
            let size = rl32(&header, idx + 4);
            if i64::from(size) > i64::from(header_size - i - 8)
                && (fourcc_tag == VTRK_TAG || fourcc_tag == STRK_TAG)
            {
                return Err(AVERROR_INVALIDDATA);
            }
            if fourcc_tag == STD__TAG {
                if header_size - i < 16 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.fps = av_d2q(f64::from(f32::from_bits(rl32(&header, idx + 12))), 10000);
            } else if fourcc_tag == VTRK_TAG {
                self.parse_vtrk(ctx, &header[idx..], size, header_size - i)?;
                i = i.wrapping_add(8).wrapping_add(size as i32);
            } else if fourcc_tag == STRK_TAG {
                self.parse_strk(ctx, &header[idx..], size, header_size - i)?;
                i = i.wrapping_add(8).wrapping_add(size as i32);
            }
            i = i.wrapping_add(1);
        }

        // skip over the LIST-MOVI chunk, where the stream data starts
        let (_size, tag) = Self::get_list_header(io)?;
        if tag != MOVI_TAG {
            return Err(AVERROR_INVALIDDATA);
        }

        self.video_pts = -1; // first frame pushes to 0

        ctx.format_name = "4xm".to_string();
        ctx.format_long_name = "4X Technologies".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        self.read_packet_inner(ctx, io)
    }
}
