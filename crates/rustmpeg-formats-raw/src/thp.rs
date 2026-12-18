//! THP demuxer - port of `libavformat/thp.c` (`ff_thp_demuxer`, FFmpeg
//! release/9.1).
//!
//! Header (big-endian u32 fields):
//!
//! ```text
//! "THP\0", version, max buffer size, max samples,
//! fps (IEEE-754 f32 bits), frame count, first frame size, max size,
//! component table offset, data offset, first frame offset, last frame offset
//! ```
//!
//! At the component table offset: component count, 16 component type bytes,
//! then per component the fields it describes - video: width, height
//! (+ an unknown word for version 0x11000); audio: channels, sample rate,
//! duration. Frames are chained from `first frame offset`: each frame starts
//! with its total size followed by the previous total size, the video packet
//! size and (with audio) the audio packet size, then the payloads.
//!
//! There is no THP muxer in `FFmpeg` 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{probe_score, AVFormatContext, InputFormat};
use rustmpeg_util::{
    av_d2q, av_reduce, mktag, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational,
};

use crate::pcm::av_get_packet;

/// `MKTAG('T','H','P','\0')`.
const THP_TAG: u32 = mktag(b'T', b'H', b'P', 0) as u32;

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

/// `av_int2float` (intfloat.h): reinterpret the bits as an IEEE-754 float.
fn int2float(v: u32) -> f64 {
    f64::from(f32::from_bits(v))
}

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

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_rb16(io);
    (hi << 16) | lo
}

/// `avio_read` into a buffer, looping until full or EOF (C semantics).
fn avio_read_full(io: &mut dyn AvioRead, buf: &mut [u8]) -> usize {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) | Err(_) => break,
            Ok(n) => filled += n,
        }
    }
    filled
}

/// `thp_probe`: THP magic and a plausible fps float at offset 16.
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
    let rb32 = |off: usize| {
        (u32::from(b(off)) << 24)
            | (u32::from(b(off + 1)) << 16)
            | (u32::from(b(off + 2)) << 8)
            | u32::from(b(off + 3))
    };
    if rl32(0) != THP_TAG {
        return 0;
    }
    let d = int2float(rb32(16));
    if d.is_nan() || d < 0.1 || d > 1000.0 {
        return probe_score::MAX / 4;
    }
    probe_score::MAX
}

/// THP demuxer.
#[derive(Debug)]
pub struct ThpDemuxer {
    version: i32,
    first_frame: u32,
    first_framesz: u32,
    #[allow(dead_code)] // thp->last_frame is read but unused upstream too
    last_frame: u32,
    compoff: i32,
    framecnt: u32,
    fps: AVRational,
    frame: u32,
    next_frame: i64,
    next_framesz: u32,
    video_stream_index: i32,
    audio_stream_index: i32,
    compcount: i32,
    components: [u8; 16],
    has_video: bool,
    has_audio: bool,
    audiosize: u32,
}

impl Default for ThpDemuxer {
    fn default() -> Self {
        Self {
            version: 0,
            first_frame: 0,
            first_framesz: 0,
            last_frame: 0,
            compoff: 0,
            framecnt: 0,
            fps: AVRational::new(0, 1),
            frame: 0,
            next_frame: 0,
            next_framesz: 0,
            video_stream_index: 0,
            audio_stream_index: 0,
            compcount: 0,
            components: [0; 16],
            has_video: false,
            has_audio: false,
            audiosize: 0,
        }
    }
}

impl ThpDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for ThpDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "thp"
    }

    fn long_name(&self) -> &'static str {
        "THP"
    }

    #[allow(clippy::too_many_lines)] // mirrors the upstream component loop
    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let fsize = io.avio_size();

        avio_rb32(io); // magic
        self.version = avio_rb32(io) as i32;
        avio_rb32(io); // max buffer size
        avio_rb32(io); // max samples

        self.fps = av_d2q(int2float(avio_rb32(io)), i32::MAX);
        if self.fps.den <= 0 || self.fps.num < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.framecnt = avio_rb32(io);
        self.first_framesz = avio_rb32(io);
        let maxsize = avio_rb32(io);
        // ffiocontext(pb)->maxsize = fsize; the local ffio_limit derives it
        // from avio_size() on demand instead.
        let _ = if fsize > 0 && (maxsize == 0 || fsize < i64::from(maxsize)) {
            fsize
        } else {
            i64::from(maxsize)
        };

        self.compoff = avio_rb32(io) as i32;
        avio_rb32(io); // offsetDataOffset
        self.first_frame = avio_rb32(io);
        self.last_frame = avio_rb32(io);

        self.next_framesz = self.first_framesz;
        self.next_frame = i64::from(self.first_frame);

        // avio_seek return is ignored upstream.
        let _ = io.avio_seek(i64::from(self.compoff), 0);
        self.compcount = avio_rb32(io) as i32;
        if self.compcount > 16 {
            return Err(AVERROR_INVALIDDATA);
        }

        // avio_read(pb, components, 16): partial reads leave zeros.
        avio_read_full(io, &mut self.components);

        let components = self.components;
        let mut i: i32 = 0;
        while i < self.compcount {
            let idx = i as usize;
            if components[idx] == 0 {
                if self.has_video {
                    break;
                }
                let st = ctx.new_stream();
                // 1/fps is required: num/den are switched.
                st.time_base = set_pts_info(i64::from(self.fps.den), i64::from(self.fps.num));
                st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
                st.codecpar.codec_id = AV_CODEC_ID_THP;
                st.codecpar.codec_tag = 0;
                st.codecpar.width = avio_rb32(io) as i32;
                st.codecpar.height = avio_rb32(io) as i32;
                st.codecpar.sample_rate = (f64::from(self.fps.num) / f64::from(self.fps.den)) as i32;
                st.nb_frames = i64::from(self.framecnt);
                st.duration = i64::from(self.framecnt);
                self.video_stream_index = st.index;
                self.has_video = true;
                if self.version == 0x11000 {
                    avio_rb32(io); // unknown
                }
            } else if components[idx] == 1 {
                if self.has_audio {
                    break;
                }
                let st = ctx.new_stream();
                st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                st.codecpar.codec_id = AV_CODEC_ID_ADPCM_THP;
                st.codecpar.codec_tag = 0;
                st.codecpar.ch_layout.nb_channels = avio_rb32(io) as i32;
                st.codecpar.sample_rate = avio_rb32(io) as i32;
                st.duration = i64::from(avio_rb32(io));
                st.time_base = set_pts_info(1, i64::from(st.codecpar.sample_rate));
                self.audio_stream_index = st.index;
                self.has_audio = true;
            }
            i += 1;
        }

        if !self.has_video {
            return Err(AVERROR_INVALIDDATA);
        }

        ctx.format_name = "thp".to_string();
        ctx.format_long_name = "THP".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.audiosize == 0 {
            if self.frame >= self.framecnt {
                return Err(AVERROR_EOF);
            }

            // avio_seek return is ignored upstream.
            let _ = io.avio_seek(self.next_frame, 0);

            self.next_frame += i64::from(self.next_framesz.max(1));
            self.next_framesz = avio_rb32(io);
            avio_rb32(io); // previous total size
            let size = avio_rb32(io); // total size of this frame
            if self.has_audio {
                self.audiosize = avio_rb32(io);
            } else {
                self.frame += 1;
            }

            let mut pkt = av_get_packet(io, size as i32)?;
            if pkt.size() != size as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            // av_get_packet() unrefs an empty packet: pos resets to -1.
            if pkt.size() == 0 {
                pkt.pos = -1;
            }
            pkt.stream_index = self.video_stream_index;
            pkt.time_base = ctx
                .streams
                .get(self.video_stream_index.max(0) as usize)
                .map_or(AVRational::new(0, 1), |st| st.time_base);
            Ok(pkt)
        } else {
            let audiosize = self.audiosize;
            let mut pkt = av_get_packet(io, audiosize as i32)?;
            if pkt.size() != audiosize as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            pkt.stream_index = self.audio_stream_index;
            if audiosize >= 8 {
                let d = pkt.data();
                pkt.duration =
                    i64::from(u32::from_be_bytes([d[4], d[5], d[6], d[7]]));
            }
            self.audiosize = 0;
            self.frame += 1;
            pkt.time_base = ctx
                .streams
                .get(self.audio_stream_index.max(0) as usize)
                .map_or(AVRational::new(0, 1), |st| st.time_base);
            Ok(pkt)
        }
    }
}
