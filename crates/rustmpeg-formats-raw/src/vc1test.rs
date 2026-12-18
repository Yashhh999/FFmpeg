//! VC-1 test bitstream demuxer and muxer - port of `libavformat/vc1test.c`
//! (`ff_vc1t_demuxer`) and `libavformat/vc1testenc.c` (`ff_vc1t_muxer`),
//! FFmpeg release/9.1.
//!
//! Header (little-endian, 36 bytes):
//!
//! ```text
//! [0..3)   frame count (24 bit; written at trailer time by the muxer)
//! [3]      0xC5 magic
//! [4..8)   size of the following extradata block (must be >= 4)
//! [8..12)  extradata (the muxer always writes exactly 4 bytes: the VC-1
//!          sequence header bits the WMV3 decoder parses)
//! [12..16) height
//! [16..20) width
//! [20..24) 0xC marker
//! [24..27) hrd_buffer (24 bit)
//! [27]     level | cbr | reserved (0x80)
//! [28..32) hrd_rate
//! [32..36) fps, or 0xFFFFFFFF for variable frame rate
//! ```
//!
//! Each frame is `[size:u24][flags:u8][pts:u32][payload:size]`; bit 31 of the
//! combined size/flags word (i.e. the high bit of the flags byte) marks a key
//! frame, and the packet position points at the frame header.
//!
//! `avpriv_set_pts_info()` reduces the time base: `1/fps` (or `1/1000` for a
//! variable frame rate). Only in the `1/1000` case does the demuxer copy the
//! frame pts into the packet.
//!
//! The muxer patches the frame count at offset 0 in `write_trailer`; because
//! `AvioWrite` is write-only that seek-back is exposed as
//! [`Vc1tMuxer::write_trailer_seekable`] (same pattern as the RSO muxer).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::muxio::AvioWriteSeek;

/// `VC1_EXTRADATA_SIZE` (vc1test.c).
pub const VC1_EXTRADATA_SIZE: usize = 4;

/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;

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

/// `avio_rl24`.
fn avio_rl24(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_r8(io);
    lo | (hi << 16)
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

/// `ffio_read_size` (aviobuf.c): read exactly `buf.len()` bytes, else
/// `AVERROR_INVALIDDATA` (also for a plain EOF short read).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    match io.avio_read(buf) {
        Ok(n) if n == buf.len() => Ok(()),
        Ok(_) => Err(AVERROR_INVALIDDATA),
        Err(e) if e == AVERROR_EOF => Err(AVERROR_INVALIDDATA),
        Err(e) => Err(e),
    }
}

/// `avpriv_set_pts_info()` (avformat.c): reduce `num/den` bounded by
/// `INT_MAX`; an invalid result leaves the stream default time base (0/1).
fn set_pts_info(num: u32, den: u32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n as i32, d as i32)
    } else {
        AVRational::new(0, 1)
    }
}

/// `vc1t_probe`: magic, a sane extradata size and the 0xC marker at
/// `size + 16`. The C probe buffer is zero padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 24 {
        return 0;
    }
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| {
        u32::from(b(off))
            | (u32::from(b(off + 1)) << 8)
            | (u32::from(b(off + 2)) << 16)
            | (u32::from(b(off + 3)) << 24)
    };
    let size = rl32(4);
    if b(3) != 0xC5
        || size < 4
        || size > (data.len() - 20) as u32
        || rl32(size as usize + 16) != 0xC
    {
        return 0;
    }
    AVPROBE_SCORE_EXTENSION
}

/// VC-1 test bitstream demuxer (`ff_vc1t_demuxer`).
#[derive(Debug, Default)]
pub struct Vc1tDemuxer;

impl Vc1tDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for Vc1tDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "vc1test"
    }

    fn long_name(&self) -> &'static str {
        "VC-1 test bitstream"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let frames = avio_rl24(io) as i32;
        let magic = avio_r8(io);
        let size = avio_rl32(io);
        if magic != 0xC5 || size < 4 {
            return Err(AVERROR_INVALIDDATA);
        }

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_WMV3;

        // ff_get_extradata(s, st->codecpar, pb, 4): exact read or INVALIDDATA.
        let mut extradata = [0u8; VC1_EXTRADATA_SIZE];
        if let Err(e) = ffio_read_size(io, &mut extradata) {
            return Err(e);
        }
        st.codecpar.extradata = extradata.to_vec();

        avio_skip(io, i64::from(size) - 4);
        st.codecpar.height = avio_rl32(io) as i32;
        st.codecpar.width = avio_rl32(io) as i32;
        if avio_rl32(io) != 0xC {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 8);
        let mut fps = avio_rl32(io);
        let time_base = if fps == 0xFFFF_FFFF {
            set_pts_info(1, 1000)
        } else {
            if fps == 0 {
                // "Zero FPS specified, defaulting to 1 FPS"
                fps = 1;
            }
            st.duration = i64::from(frames);
            set_pts_info(1, fps)
        };
        st.time_base = time_base;

        ctx.format_name = "vc1test".to_string();
        ctx.format_long_name = "VC-1 test bitstream".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // `avio_feof`: the local MemoryIo reports EOF at the end of the file
        // (upstream sets eof_reached only after a read attempt, but every
        // path below yields AVERROR_EOF for a headerless tail either way).
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }

        let frame_size = avio_rl24(io) as i32;
        let keyframe = avio_r8(io) & 0x80 != 0;
        let pts = avio_rl32(io);
        let mut pkt = crate::pcm::av_get_packet(io, frame_size).map_err(|_| AVERROR_INVALIDDATA)?;
        let time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        if time_base.den == 1000 {
            pkt.pts = i64::from(pts);
        }
        if keyframe {
            pkt.flags |= rustmpeg_util::pkt_flag::KEY;
        }
        pkt.pos -= 8;
        pkt.time_base = time_base;
        Ok(pkt)
    }
}

/// VC-1 test bitstream muxer (`ff_vc1t_muxer`).
#[derive(Debug, Default)]
pub struct Vc1tMuxer {
    /// `RCVContext.frames`.
    frames: i32,
}

impl Vc1tMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `vc1test_write_trailer` with a seekable sink: patch the 24-bit frame
    /// count at the start of the file.
    pub fn write_trailer_seekable<S: AvioWriteSeek>(&mut self, io: &mut S) -> Result<(), i32> {
        io.avio_seek(0, 0)?;
        if io.avio_write(&(self.frames as u32).to_le_bytes()[..3])? != 3 {
            return Err(-5);
        }
        Ok(())
    }
}

/// Write the whole slice or fail with `AVERROR(EIO)` (avio_write analogue).
fn write_all(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
    if io.avio_write(data)? == data.len() {
        Ok(())
    } else {
        Err(-5)
    }
}

/// `avio_w8`.
fn w8(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    write_all(io, &[v as u8])
}

/// `avio_wl24`.
fn wl24(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    write_all(io, &v.to_le_bytes()[..3])
}

impl OutputFormat for Vc1tMuxer {
    fn name(&self) -> &'static str {
        "vc1test"
    }

    fn long_name(&self) -> &'static str {
        "VC-1 test bitstream"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first_mut() else {
            return Err(-22); // upstream dereferences stream 0 unconditionally
        };
        let par = &st.codecpar;

        wl24(io, 0)?; // frames count is patched in the trailer
        w8(io, 0xC5)?;
        crate::muxio::wl32(io, VC1_EXTRADATA_SIZE as u32)?;
        // avio_write(pb, par->extradata, 4): C reads 4 bytes blindly; pad
        // short extradata with zeros instead of reading out of bounds.
        let mut extra = [0u8; VC1_EXTRADATA_SIZE];
        for (dst, src) in extra.iter_mut().zip(par.extradata.iter()) {
            *dst = *src;
        }
        write_all(io, &extra)?;
        crate::muxio::wl32(io, par.height as u32)?;
        crate::muxio::wl32(io, par.width as u32)?;
        crate::muxio::wl32(io, 0xC)?;
        wl24(io, 0)?; // hrd_buffer
        w8(io, 0x80)?; // level | cbr | res1
        crate::muxio::wl32(io, 0)?; // hrd_rate
        let fr = st.avg_frame_rate;
        if fr.den != 0 && fr.num == 1 {
            crate::muxio::wl32(io, fr.den as u32)?;
        } else {
            crate::muxio::wl32(io, 0xFFFF_FFFF)?; // variable framerate
        }
        st.time_base = set_pts_info(1, 1000);
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if pkt.size() == 0 {
            return Ok(());
        }
        let key = if pkt.flags & rustmpeg_util::pkt_flag::KEY != 0 {
            0x8000_0000u32
        } else {
            0
        };
        crate::muxio::wl32(io, pkt.size() as u32 | key)?;
        // avio_wl32(pb, pkt->pts): the int64 pts is truncated to 32 bits.
        crate::muxio::wl32(io, pkt.pts as u32)?;
        write_all(io, pkt.data())?;
        self.frames = self.frames.wrapping_add(1);
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Upstream patches the frame count only when the sink is seekable;
        // see `write_trailer_seekable`.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::pkt_flag;

    fn header(fps: u32) -> Vec<u8> {
        let mut d = Vec::new();
        d.extend_from_slice(&[2, 0, 0]); // frames
        d.push(0xC5);
        d.extend_from_slice(&4u32.to_le_bytes());
        d.extend_from_slice(&[0xC2, 0x00, 0x01, 0xF0]);
        d.extend_from_slice(&48u32.to_le_bytes()); // height
        d.extend_from_slice(&64u32.to_le_bytes()); // width
        d.extend_from_slice(&0xCu32.to_le_bytes());
        d.extend_from_slice(&[0, 0, 0, 0x80]);
        d.extend_from_slice(&0u32.to_le_bytes());
        d.extend_from_slice(&fps.to_le_bytes());
        d
    }

    #[test]
    fn probe_and_demux() {
        let mut data = header(25);
        assert_eq!(probe_bytes(&data), 50);
        assert_eq!(probe_bytes(&data[..23]), 0);

        data.extend_from_slice(&[3, 0, 0, 0x80]);
        data.extend_from_slice(&100u32.to_le_bytes());
        data.extend_from_slice(&[9, 9, 9]);
        let mut demux = Vc1tDemuxer::new();
        let mut ctx = AVFormatContext::new("x");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 25));
        assert_eq!(ctx.streams[0].duration, 2);
        assert_eq!(ctx.streams[0].codecpar.width, 64);
        assert_eq!(ctx.streams[0].codecpar.height, 48);
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(pkt.size(), 3);
        assert_eq!(pkt.pos, 36);
        assert_eq!(pkt.flags & pkt_flag::KEY, pkt_flag::KEY);
        // 1/25 time base: the frame pts is not copied.
        assert_eq!(pkt.pts, rustmpeg_util::AV_NOPTS_VALUE);
    }

    #[test]
    fn mux_header_and_trailer_patch() {
        let mut ctx = AVFormatContext::new("x");
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_WMV3;
            st.codecpar.extradata = vec![0xC2, 0x00, 0x01, 0xF0];
            st.codecpar.width = 64;
            st.codecpar.height = 48;
        }
        let mut mux = Vc1tMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let pkt = AVPacket {
            pts: 100,
            flags: pkt_flag::KEY,
            ..AVPacket::new(&[1, 2, 3])
        };
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        mux.write_trailer_seekable(&mut io).unwrap();
        let out = io.into_bytes();
        assert_eq!(&out[..4], &[1, 0, 0, 0xC5]);
        assert_eq!(&out[4..8], &4u32.to_le_bytes());
        assert_eq!(&out[8..12], &[0xC2, 0x00, 0x01, 0xF0]);
        assert_eq!(&out[12..16], &48u32.to_le_bytes());
        assert_eq!(&out[16..20], &64u32.to_le_bytes());
        assert_eq!(&out[20..24], &0xCu32.to_le_bytes());
        assert_eq!(&out[32..36], &0xFFFF_FFFFu32.to_le_bytes());
        assert_eq!(&out[36..40], &(3u32 | 0x8000_0000).to_le_bytes());
        assert_eq!(&out[40..44], &100u32.to_le_bytes());
        assert_eq!(&out[44..], &[1, 2, 3]);
    }
}
