//! Brute Force & Ignorance (BFI) demuxer - port of `libavformat/bfi.c`
//! (`ff_bfi_demuxer`, `FFmpeg` release/9.1).
//!
//! Header (little-endian):
//!
//! ```text
//! [0..4)   "BF&I"
//! [4..8)   unused
//! [8..12)  chunk header offset (chunks start at chunk_header - 3)
//! [12..16) frame count (video packets)
//! [16..28) unused
//! [28..32) fps (video time base = 1/fps)
//! [32..44) unused
//! [44..48) width
//! [48..52) height
//! [52..60) unused
//! [60..828) palette (768 bytes -> video extradata)
//! [828..832) audio sample rate
//! ```
//!
//! Data chunks are scanned byte-wise for the magic `IVAS` on disk (the C
//! accumulator compares against `MKTAG('S','A','V','I')`), followed by five
//! u32: chunk size, unused, audio offset, unused, video offset. The audio
//! packet is `video_offset - audio_offset` bytes, the video packet is
//! `chunk_size - video_offset` bytes. Packets alternate audio/video, one
//! video packet per frame count.
//!
//! There is no BFI muxer in `FFmpeg` 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_codec_core::traits::AVERROR_EAGAIN;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, probe_score};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag};

use crate::pcm::av_get_packet;

/// `MKTAG('B','F','&','I')`.
const BFI_TAG: u32 = mktag(b'B', b'F', b'&', b'I') as u32;
/// `MKTAG('S','A','V','I')`: the scan accumulator is big-endian, so this
/// matches the bytes `IVAS` on disk.
const SAVI_TAG: u32 = mktag(b'S', b'A', b'V', b'I') as u32;

/// `avpriv_set_pts_info(st, wrap, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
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

/// `ffio_read_size` (aviobuf.c): read exactly `size` bytes, else
/// `AVERROR_INVALIDDATA` (the underlying error is preserved when it is
/// neither EOF nor a short read).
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

/// `ff_get_extradata`: read exactly `size` bytes into freshly allocated
/// extradata; on failure the extradata stays empty and the error propagates.
fn get_extradata(io: &mut dyn AvioRead, size: usize) -> Result<Vec<u8>, i32> {
    let mut data = vec![0u8; size];
    ffio_read_size(io, &mut data)?;
    Ok(data)
}

/// `AVIOContext` wrapper reproducing C's `eof_reached` semantics: `avio_feof`
/// is false until a read actually returns EOF (the local `MemoryIo::avio_eof`
/// instead reports `pos >= size`, which would return EOF one iteration early
/// at an exact end of file). The flag persists across `read_packet` calls like
/// the `AVIOContext` field, and a successful seek clears it, like `avio_seek`.
struct EofTracked<'a> {
    io: &'a mut dyn AvioRead,
    eof: &'a mut bool,
}

impl AvioRead for EofTracked<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read(buf);
        // C's fill_buffer sets eof_reached on a short read as well.
        if matches!(ret, Ok(n) if n < buf.len()) {
            *self.eof = true;
        }
        ret
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read_line(buf);
        if matches!(ret, Ok(0)) {
            *self.eof = true;
        }
        ret
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let ret = self.io.avio_seek(offset, whence);
        if ret.is_ok() {
            *self.eof = false;
        }
        ret
    }

    fn avio_tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    fn avio_size(&self) -> i64 {
        self.io.avio_size()
    }

    fn avio_eof(&self) -> bool {
        // `avio_feof()`: C's sticky eof_reached flag.
        *self.eof
    }
}

/// `bfi_probe`: "BF&I" magic, full score.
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
    if rl32(0) == BFI_TAG {
        probe_score::MAX
    } else {
        0
    }
}

/// Brute Force & Ignorance demuxer.
#[derive(Debug, Default)]
pub struct BfiDemuxer {
    /// Remaining video packets.
    nframes: i32,
    audio_frame: i32,
    video_frame: i32,
    video_size: i32,
    /// 0 = next chunk is due (audio first), 1 = the chunk's video packet.
    avflag: i32,
    /// `AVIOContext.eof_reached` (sticky until a successful seek).
    eof: bool,
}

impl BfiDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for BfiDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "bfi"
    }

    fn long_name(&self) -> &'static str {
        "Brute Force & Ignorance"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 8);
        let chunk_header = avio_rl32(io) as i32;
        if chunk_header < 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.nframes = avio_rl32(io) as i32;
        if self.nframes < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let _ = avio_rl32(io);
        let _ = avio_rl32(io);
        let _ = avio_rl32(io);
        let fps = avio_rl32(io) as i32;
        avio_skip(io, 12);

        let (width, height, palette, sample_rate) = {
            let width = avio_rl32(io) as i32;
            let height = avio_rl32(io) as i32;
            avio_skip(io, 8);
            let palette = get_extradata(io, 768)?;
            let sample_rate = avio_rl32(io) as i32;
            (width, height, palette, sample_rate)
        };
        if sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let video = ctx.new_stream();
        video.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        video.codecpar.codec_id = AV_CODEC_ID_BFI;
        video.codecpar.format = AV_PIX_FMT_PAL8;
        video.codecpar.width = width;
        video.codecpar.height = height;
        video.codecpar.extradata = palette;
        video.time_base = set_pts_info(1, i64::from(fps));
        video.nb_frames = i64::from(self.nframes);
        video.duration = i64::from(self.nframes);

        let audio = ctx.new_stream();
        audio.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        audio.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
        audio.codecpar.ch_layout = ChannelLayout {
            mask: 0x4, // AV_CHANNEL_LAYOUT_MONO
            nb_channels: 1,
        };
        audio.codecpar.bits_per_coded_sample = 8;
        audio.codecpar.sample_rate = sample_rate;
        audio.codecpar.bit_rate = i64::from(sample_rate) * 8;

        // Upstream ignores the seek error (and an invalid offset would have
        // been caught by the chunk_header check above).
        let _ = io.avio_seek(i64::from(chunk_header) - 3, 0);
        audio.time_base = set_pts_info(1, i64::from(sample_rate));

        ctx.format_name = "bfi".to_string();
        ctx.format_long_name = "Brute Force & Ignorance".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut tracked = EofTracked {
            io,
            eof: &mut self.eof,
        };
        if self.nframes == 0 || tracked.avio_eof() {
            return Err(AVERROR_EOF);
        }

        if self.avflag == 0 {
            // Scan for the chunk magic (IVAS on disk, SAVI in the C
            // accumulator).
            let mut state: u32 = 0;
            while state != SAVI_TAG {
                if tracked.avio_eof() {
                    return Err(AVERROR_INVALIDDATA);
                }
                state = state.wrapping_mul(256).wrapping_add(avio_r8(&mut tracked));
            }
            let chunk_size = avio_rl32(&mut tracked) as i32;
            let _ = avio_rl32(&mut tracked);
            let audio_offset = avio_rl32(&mut tracked) as i32;
            let _ = avio_rl32(&mut tracked);
            let video_offset = avio_rl32(&mut tracked) as i32;
            if audio_offset < 0 || video_offset < audio_offset || chunk_size < video_offset {
                return Err(AVERROR_INVALIDDATA);
            }
            let audio_size = video_offset.wrapping_sub(audio_offset);
            self.video_size = chunk_size.wrapping_sub(video_offset);

            let mut pkt = av_get_packet(&mut tracked, audio_size)?;
            pkt.pts = i64::from(self.audio_frame);
            self.audio_frame = self.audio_frame.wrapping_add(pkt.size() as i32);
            self.avflag = i32::from(self.avflag == 0);
            pkt.stream_index = self.avflag;
            pkt.time_base = ctx
                .streams
                .get(pkt.stream_index as usize)
                .map_or(AVRational::new(0, 1), |st| st.time_base);
            Ok(pkt)
        } else if self.video_size > 0 {
            let mut pkt = av_get_packet(&mut tracked, self.video_size)?;
            pkt.pts = i64::from(self.video_frame);
            // C: bfi->video_frame += ret / bfi->video_size; (video_size > 0)
            self.video_frame = self
                .video_frame
                .wrapping_add((pkt.size() as i32).wrapping_div(self.video_size));
            self.nframes -= 1;
            self.avflag = i32::from(self.avflag == 0);
            pkt.stream_index = self.avflag;
            pkt.time_base = ctx
                .streams
                .get(pkt.stream_index as usize)
                .map_or(AVRational::new(0, 1), |st| st.time_base);
            Ok(pkt)
        } else {
            // Empty video packet: ff_read_packet retries EAGAIN.
            self.avflag = i32::from(self.avflag == 0);
            Err(AVERROR_EAGAIN)
        }
    }
}
