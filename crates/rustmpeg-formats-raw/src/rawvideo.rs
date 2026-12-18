//! Rawvideo demuxer/muxer — ports of `ff_rawvideo_demuxer`
//! (`libavformat/rawdec.c`) and `ff_rawvideo_muxer` (`rawenc.c`).
//!
//! Demuxer reads fixed-size packets (av_image_get_buffer_size), assigns
//! incrementing PTS in stream time_base (1/fps when framerate known,
//! else 1/25 default like upstream `rawdec` fps fallback via options).
//! Muxer writes packets unchanged (tight packed planes upstream: the
//! rawenc muxer writes packet data verbatim).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::imgutils::av_image_get_buffer_size;
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational};

/// Rawvideo demuxer state.
#[derive(Debug)]
pub struct RawvideoDemuxer {
    pub pix_fmt: i32,
    pub width: i32,
    pub height: i32,
    pub fps: AVRational,
    pts: i64,
    frame_size: i64,
}

impl RawvideoDemuxer {
    #[must_use]
    pub fn new(pix_fmt: i32, width: i32, height: i32, fps: AVRational) -> Self {
        Self {
            pix_fmt,
            width,
            height,
            fps,
            pts: 0,
            frame_size: av_image_get_buffer_size(pix_fmt, width, height, 1).unwrap_or(0),
        }
    }
}

impl Default for RawvideoDemuxer {
    fn default() -> Self {
        Self::new(
            rustmpeg_util::AV_PIX_FMT_YUV420P,
            0,
            0,
            AVRational::new(25, 1),
        )
    }
}

impl InputFormat for RawvideoDemuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        0 // rawvideo never probes (upstream: no read_probe)
    }

    fn name(&self) -> &'static str {
        "rawvideo"
    }

    fn long_name(&self) -> &'static str {
        "rawvideo"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        if self.width <= 0 || self.height <= 0 || self.pix_fmt < 0 {
            return Err(-22);
        }
        self.frame_size = av_image_get_buffer_size(self.pix_fmt, self.width, self.height, 1)
            .map_err(|e| e.code())?;
        self.pts = 0;
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
        st.codecpar.format = self.pix_fmt;
        st.codecpar.width = self.width;
        st.codecpar.height = self.height;
        st.codecpar.framerate = self.fps;
        st.time_base = if self.fps.den != 0 && self.fps.num != 0 {
            AVRational::new(self.fps.den, self.fps.num)
        } else {
            AVRational::new(1, 25)
        };
        st.avg_frame_rate = self.fps;
        ctx.format_name = "rawvideo".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.frame_size <= 0 {
            return Err(AVERROR_EOF);
        }
        let mut buf = vec![0u8; self.frame_size as usize];
        let n = io.avio_read(&mut buf)?;
        if n < self.frame_size as usize {
            if n == 0 {
                return Err(AVERROR_EOF);
            }
            buf.truncate(n);
        }
        let mut pkt = AVPacket::new(&buf);
        pkt.stream_index = 0;
        pkt.pts = self.pts;
        pkt.dts = self.pts;
        pkt.duration = 1;
        pkt.time_base = ctx.streams[0].time_base;
        pkt.flags = rustmpeg_util::pkt_flag::KEY;
        self.pts += 1;
        Ok(pkt)
    }
}

impl std::fmt::Debug for RawvideoMuxer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RawvideoMuxer").finish_non_exhaustive()
    }
}

/// Rawvideo muxer (passthrough).
#[derive(Default)]
pub struct RawvideoMuxer;

impl RawvideoMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for RawvideoMuxer {
    fn name(&self) -> &'static str {
        "rawvideo"
    }

    fn long_name(&self) -> &'static str {
        "rawvideo"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(-22);
        }
        ctx.format_name = "rawvideo".to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        io.avio_flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::traits::Decoder;
    use rustmpeg_codecs_video::RawvideoDecoder;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;

    #[test]
    fn demux_two_frames_and_decode() {
        let frame_size = 64 * 48 * 3 / 2; // yuv420p 64x48
        let mut data = vec![100u8; frame_size];
        data.extend(vec![200u8; frame_size]);
        let mut demux = RawvideoDemuxer::new(AV_PIX_FMT_YUV420P, 64, 48, AVRational::new(10, 1));
        let mut ctx = AVFormatContext::new("test.yuv");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 10));
        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p0.pts, p1.pts), (0, 1));
        // decode first packet through rawvideo decoder
        let mut dec = RawvideoDecoder::new();
        dec.open(&ctx.streams[0].codecpar).unwrap();
        dec.send_packet(Some(&p0)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!((f.width, f.height, f.format), (64, 48, AV_PIX_FMT_YUV420P));
        assert_eq!(f.plane(0)[0], 100);
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );
    }
}
