//! LAF demuxer - port of `libavformat/lafdec.c` (`ff_laf_demuxer`,
//! FFmpeg release/9.1).
//!
//! Limitless Audio Format: a header describing up to 4096 mono streams
//! (channel position stored as horizontal/vertical float coordinates), the
//! sample rate and a duration, followed by interleaved data blocks. Each
//! block starts with a bitmask byte-per-8-streams: bit N says stream N is
//! stored in this block, then the stored streams' samples are interleaved
//! sample-by-sample. The demuxer deinterleaves them back into one packet per
//! stream per block.
//!
//! ```text
//! 0   9 bytes  "LIMITLESS"
//! 9   u32be    MKBETAG('H','E','A','D')
//! 13  u8       quality (0 = u8, 1 = s16le, 2 = f32le, 3 = s24le)
//! 14  u8       mode (0/1)
//! 15  u32le    stream count
//!     per stream:
//!       f32le    vertical
//!       f32le    horizontal
//!       u8       lfe
//!     u32le    sample rate
//!     u64le    duration (divided by the stream count)
//! ```
//!
//! There is no LAF muxer in FFmpeg 9.1, so fixtures are crafted from this
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational};

/// `MAX_STREAMS`.
const MAX_STREAMS: u32 = 4096;

/// `AV_CH_*` speaker masks used by lafdec.c.
const AV_CH_FRONT_LEFT: u64 = 0x1;
const AV_CH_FRONT_RIGHT: u64 = 0x2;
const AV_CH_FRONT_CENTER: u64 = 0x4;
const AV_CH_LOW_FREQUENCY: u64 = 0x8;
const AV_CH_SIDE_LEFT: u64 = 0x200;
const AV_CH_SIDE_RIGHT: u64 = 0x400;

/// One entry of `StreamParams`.
#[derive(Debug, Clone, Copy, Default)]
struct StreamParams {
    layout: ChannelLayout,
    horizontal: f32,
    vertical: f32,
    lfe: i32,
    stored: i32,
}

/// `av_int2float`: reinterpret little-endian bits as an IEEE-754 float.
fn int2float(v: u32) -> f32 {
    f32::from_bits(v)
}

/// `AV_CHANNEL_LAYOUT_MASK(nb, mask)` for a single-channel mask.
fn channel_layout_mask(mask: u64) -> ChannelLayout {
    ChannelLayout::from_mask(mask)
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

/// `avio_rl64`.
fn avio_rl64(io: &mut dyn AvioRead) -> u64 {
    let lo = u64::from(avio_rl32(io));
    let hi = u64::from(avio_rl32(io));
    lo | (hi << 32)
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let mut v = 0u32;
    for _ in 0..4 {
        v = (v << 8) | avio_r8(io);
    }
    v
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

/// `avio_read`: fill the whole buffer when possible. Returns the number of
/// bytes read, or a negative error when nothing could be read (C returns the
/// partial count when an error hits after some bytes).
fn avio_read_full(io: &mut dyn AvioRead, buf: &mut [u8]) -> i32 {
    let mut total = 0usize;
    while total < buf.len() {
        match io.avio_read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) => {
                if total == 0 {
                    return e;
                }
                break;
            }
        }
    }
    if total == 0 && !buf.is_empty() {
        return AVERROR_EOF;
    }
    total as i32
}

/// `ffio_read_size`: full read or error (`AVERROR_INVALIDDATA` on a short
/// read, the `avio_read` error when nothing was read).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let ret = avio_read_full(io, buf);
    if ret < 0 {
        return Err(ret);
    }
    if ret as usize != buf.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `AVIOContext` wrapper reproducing C's sticky `eof_reached`: `avio_feof`
/// only turns true after a read actually returned EOF, not at an exact end
/// of file. `avio_seek` clears it.
struct EofTracked<'a> {
    io: &'a mut dyn AvioRead,
    eof: &'a mut bool,
}

impl AvioRead for EofTracked<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let r = self.io.avio_read(buf);
        if matches!(r, Ok(0) | Err(_)) {
            *self.eof = true;
        }
        r
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let r = self.io.avio_read_line(buf);
        if matches!(r, Ok(0) | Err(_)) {
            *self.eof = true;
        }
        r
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let r = self.io.avio_seek(offset, whence);
        if r.is_ok() {
            *self.eof = false;
        }
        r
    }

    fn avio_tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    fn avio_size(&self) -> i64 {
        self.io.avio_size()
    }

    fn avio_eof(&self) -> bool {
        *self.eof
    }
}

/// LAF demuxer.
pub struct LafDemuxer {
    data: Vec<u8>,
    nb_stored: u32,
    stored_index: u32,
    index: u32,
    bpp: u32,
    params: Vec<StreamParams>,
    header_len: usize,
    header: Vec<u8>,
    eof: bool,
}

impl Default for LafDemuxer {
    fn default() -> Self {
        Self {
            data: Vec::new(),
            nb_stored: 0,
            stored_index: 0,
            index: 0,
            bpp: 0,
            params: Vec::new(),
            header_len: 0,
            header: Vec::new(),
            eof: false,
        }
    }
}

impl LafDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for LafDemuxer {
    /// `laf_probe`: "LIMITLESS" + "HEAD" (probe buffer zero padded).
    fn probe(&self, data: &[u8]) -> i32 {
        let b = |i: usize| data.get(i).copied().unwrap_or(0);
        let limit = b"LIMITLESS";
        let head = b"HEAD";
        if (0..9).all(|i| b(i) == limit[i]) && (0..4).all(|i| b(9 + i) == head[i]) {
            100 // AVPROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn name(&self) -> &'static str {
        "laf"
    }

    fn long_name(&self) -> &'static str {
        "LAF (Limitless Audio Format)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut eof = false;
        let mut io = EofTracked { io, eof: &mut eof };

        avio_skip(&mut io, 9);
        if avio_rb32(&mut io) != u32::from_be_bytes(*b"HEAD") {
            return Err(AVERROR_INVALIDDATA);
        }

        let quality = avio_r8(&mut io);
        if quality > 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mode = avio_r8(&mut io);
        if mode > 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let st_count = avio_rl32(&mut io);
        if st_count == 0 || st_count > MAX_STREAMS {
            return Err(AVERROR_INVALIDDATA);
        }

        self.params = vec![StreamParams::default(); st_count as usize];
        for stp in &mut self.params {
            stp.vertical = int2float(avio_rl32(&mut io));
            stp.horizontal = int2float(avio_rl32(&mut io));
            stp.lfe = avio_r8(&mut io) as i32;
            stp.layout = if stp.lfe != 0 {
                channel_layout_mask(AV_CH_LOW_FREQUENCY)
            } else if stp.vertical == 0.0 && stp.horizontal == 0.0 {
                channel_layout_mask(AV_CH_FRONT_CENTER)
            } else if stp.vertical == 0.0 && stp.horizontal == -30.0 {
                channel_layout_mask(AV_CH_FRONT_LEFT)
            } else if stp.vertical == 0.0 && stp.horizontal == 30.0 {
                channel_layout_mask(AV_CH_FRONT_RIGHT)
            } else if stp.vertical == 0.0 && stp.horizontal == -110.0 {
                channel_layout_mask(AV_CH_SIDE_LEFT)
            } else if stp.vertical == 0.0 && stp.horizontal == 110.0 {
                channel_layout_mask(AV_CH_SIDE_RIGHT)
            } else {
                ChannelLayout::from_mask(0x4) // AV_CHANNEL_LAYOUT_MONO
            };
        }

        let sample_rate = avio_rl32(&mut io);
        let duration = (avio_rl64(&mut io) / u64::from(st_count)) as i64;

        if io.avio_eof() {
            return Err(AVERROR_INVALIDDATA);
        }

        let (codec_id, bpp) = match quality {
            0 => (AV_CODEC_ID_PCM_U8, 1u32),
            1 => (AV_CODEC_ID_PCM_S16LE, 2),
            2 => (AV_CODEC_ID_PCM_F32LE, 4),
            3 => (AV_CODEC_ID_PCM_S24LE, 3),
            _ => return Err(AVERROR_INVALIDDATA),
        };

        self.index = 0;
        self.stored_index = 0;
        self.bpp = bpp;
        let total = i64::from(bpp) * i64::from(st_count) * i64::from(sample_rate);
        if total >= i64::from(i32::MAX) || total == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.data = vec![0u8; (st_count * sample_rate) as usize * bpp as usize];

        for stp in &self.params {
            let st = ctx.new_stream();
            let par = &mut st.codecpar;
            par.codec_id = codec_id;
            par.codec_type = AVMEDIA_TYPE_AUDIO;
            par.ch_layout.nb_channels = 1;
            par.ch_layout = stp.layout;
            par.sample_rate = sample_rate as i32;
            st.duration = duration;
            // avpriv_set_pts_info(st, 64, 1, sample_rate): 1/rate is already
            // reduced (sample_rate > 0 is guaranteed by the size check).
            st.time_base = AVRational::new(1, sample_rate as i32);
        }

        self.header_len = (ctx.streams.len() + 7) / 8;
        self.header = vec![0u8; self.header_len];
        self.eof = false;
        ctx.format_name = "laf".to_string();
        ctx.format_long_name = "LAF (Limitless Audio Format)".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut eof = self.eof;
        let mut io = EofTracked { io, eof: &mut eof };
        let nb_streams = ctx.streams.len() as u32;
        let pos = io.avio_tell();

        let result = 'again: loop {
            if io.avio_eof() {
                break Err(AVERROR_EOF);
            }

            if self.index >= nb_streams {
                let header_len = self.header_len;
                if let Err(e) = ffio_read_size(&mut io, &mut self.header[..header_len]) {
                    break Err(e);
                }
                let mut cur_st = 0u32;
                let mut st_count = 0u32;
                let mut st_index = 0u32;
                for i in 0..header_len {
                    let mut val = self.header[i];
                    let mut j = 0;
                    while j < 8 && cur_st < nb_streams {
                        self.params[st_index as usize].stored = i32::from(val & 1);
                        st_count += u32::from(val & 1);
                        val >>= 1;
                        st_index += 1;
                        cur_st += 1;
                        j += 1;
                    }
                }

                self.index = 0;
                self.stored_index = 0;
                self.nb_stored = st_count;
                if st_count == 0 {
                    break Err(AVERROR_INVALIDDATA);
                }
                // avio_rl64-style reads use stream 0's sample rate here.
                let sample_rate = ctx.streams[0].codecpar.sample_rate as usize;
                let need = st_count as usize * sample_rate * self.bpp as usize;
                if let Err(e) = ffio_read_size(&mut io, &mut self.data[..need]) {
                    break Err(e);
                }
            }

            loop {
                if self.index >= nb_streams {
                    continue 'again;
                }
                if self.params[self.index as usize].stored != 0 {
                    break;
                }
                self.index += 1;
            }

            let st = &ctx.streams[self.index as usize];
            let sample_rate = st.codecpar.sample_rate as usize;
            let bpp = self.bpp as usize;
            let mut pkt = AVPacket::with_capacity(sample_rate * bpp);
            {
                let dst = pkt.make_writable();
                for n in 0..sample_rate {
                    let src = (n * self.nb_stored as usize + self.stored_index as usize) * bpp;
                    dst[n * bpp..(n + 1) * bpp].copy_from_slice(&self.data[src..src + bpp]);
                }
            }
            pkt.stream_index = self.index as i32;
            pkt.pos = pos;
            pkt.time_base = st.time_base;
            self.index += 1;
            self.stored_index += 1;
            break Ok(pkt);
        };

        self.eof = eof;
        result
    }

    /// `laf_read_seek`: clear the block cursor and fail (the format has no
    /// seek index here).
    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        _ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        self.stored_index = 0;
        self.index = 0;
        self.nb_stored = 0;
        Err(-1)
    }
}
