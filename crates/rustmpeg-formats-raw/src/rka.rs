//! RKA (RK Audio) demuxer - port of `libavformat/rka.c` (`ff_rka_demuxer`,
//! FFmpeg release/9.1).
//!
//! Layout (little-endian):
//!
//! ```text
//! [0..16)   16-byte "extradata": "RKA7", nb_samples u32, sample_rate u32,
//!           channels u8, bits u8, 2 flag bytes
//! [16..20) size table offset
//! [20..)   audio frames (131072 samples each)
//! [table)   one u24 frame size per frame; a zero size means "last frame:
//!           everything up to the table"
//! [end)    optional APE tag
//! ```
//!
//! There is no RKA muxer in FFmpeg 9.1, so fixtures are crafted from the C
//! header logic and checked against ffprobe 9.1. The APE tag reader is the
//! literal `libavformat/apetag.c` port already used by the TAK demuxer.
//!
//! Harness limits (documented like the other small demuxers): `read_seek`
//! has no `flags`/`stream_index` argument, so it searches with flags = 0.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_RKA, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::avio_ext::{EofTracked, avio_rl24, avio_rl32};
use crate::idx::{AVINDEX_KEYFRAME, StreamIndex};
use crate::pcm::av_get_packet;
use crate::tak::ape_parse_tag;

/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `avpriv_set_pts_info(st, 64, num, den)`: the reduced rational replaces the
/// stream's time base only when it is valid (otherwise the 1/90000 default
/// installed by `avformat_new_stream` for inputs stays).
fn set_pts_info(st: &mut AVStream, num: i64, den: i64) {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// `ffio_read_size` (aviobuf.c): exactly `size` bytes or an error.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => return Err(AVERROR_INVALIDDATA),
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `rka_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| u32::from_le_bytes([b(off), b(off + 1), b(off + 2), b(off + 3)]);
    if rl32(0) == u32::from_le_bytes(*b"RKA7")
        && rl32(4) > 0
        && rl32(8) > 0
        && b(12) > 0
        && b(12) <= 2
        && (b(13) == 8 || b(13) == 16)
        && b(15) & 2 != 0
    {
        return AVPROBE_SCORE_EXTENSION + 30;
    }
    0
}

/// RKA demuxer (`ff_rka_demuxer`).
#[derive(Debug, Default)]
pub struct RkaDemuxer {
    /// `RKAContext.total_frames`.
    total_frames: i32,
    /// `RKAContext.currentframe`.
    currentframe: i32,
    /// `RKAContext.frame_size` (fixed at 131072 by `read_header`).
    frame_size: i32,
    /// `RKAContext.last_frame_size`.
    last_frame_size: i32,
    /// `AVStream.index_entries`.
    index: StreamIndex,
    /// APE tag items (`AVFormatContext.metadata` analogue).
    pub metadata: Vec<(String, String)>,
    /// Sticky `AVIOContext.eof_reached`.
    eof: bool,
}

impl RkaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for RkaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "rka"
    }

    fn long_name(&self) -> &'static str {
        "RKA (RK Audio)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.total_frames = 0;
        self.currentframe = 0;
        self.frame_size = 0;
        self.last_frame_size = 0;
        self.index = StreamIndex::default();
        self.metadata.clear();
        self.eof = false;
        let mut tr = EofTracked::new(io, &mut self.eof);

        let st = ctx.new_stream();
        // avformat_new_stream() for inputs: MPEG-like default.
        st.time_base = AVRational::new(1, 90000);

        let mut extradata = [0u8; 16];
        ffio_read_size(&mut tr, &mut extradata)?;
        let nb_samples = i64::from(u32::from_le_bytes([
            extradata[4],
            extradata[5],
            extradata[6],
            extradata[7],
        ]));
        let samplerate =
            i32::from_le_bytes([extradata[8], extradata[9], extradata[10], extradata[11]]);
        let channels = i32::from(extradata[12]);
        if channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let bps = i32::from(extradata[13]);
        if bps < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let size_offset = i64::from(avio_rl32(&mut tr));
        let mut framepos = tr.avio_tell();
        self.frame_size = 131072;

        set_pts_info(st, 1, i64::from(samplerate));
        st.start_time = 0;

        let _ = tr.avio_seek(size_offset, 0);
        self.total_frames =
            ((nb_samples + i64::from(self.frame_size) - 1) / i64::from(self.frame_size)) as i32;
        self.last_frame_size = (nb_samples % i64::from(self.frame_size)) as i32;

        for i in 0..self.total_frames {
            if tr.avio_eof() {
                break;
            }

            let mut size = i64::from(avio_rl24(&mut tr));
            let mut end = false;
            if size == 0 {
                end = true;
                size = size_offset - framepos;
                if size <= 0 {
                    break;
                }
            }

            self.index.add(
                framepos,
                i64::from(i) * i64::from(self.frame_size) / i64::from(channels * (bps >> 3)),
                size as i32,
                0,
                AVINDEX_KEYFRAME,
            );
            framepos += size;

            if end {
                break;
            }
        }

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_RKA;
        st.codecpar.ch_layout.nb_channels = channels;
        st.codecpar.sample_rate = samplerate;
        st.codecpar.bits_per_raw_sample = bps;
        st.codecpar.extradata = extradata.to_vec();
        st.duration = 8 * nb_samples / i64::from(channels * bps);

        // pb->seekable & AVIO_SEEKABLE_NORMAL: the local IO is seekable, so
        // parse the APE tag (which leaves the position at the tag).
        let _ = ape_parse_tag(&mut tr, &mut self.metadata);

        let _ = tr.avio_seek(20, 0);

        ctx.format_name = "rka".to_string();
        ctx.format_long_name = "RKA (RK Audio)".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut tr = EofTracked::new(io, &mut self.eof);

        if tr.avio_eof() {
            return Err(AVERROR_EOF);
        }

        if self.currentframe >= self.index.entries().len() as i32 {
            return Err(AVERROR_EOF);
        }

        let entry = *self.index.get(self.currentframe).unwrap();
        let size = entry.size;

        let res = av_get_packet(&mut tr, size);
        self.currentframe += 1;
        let duration = if self.currentframe == self.total_frames {
            i64::from(self.last_frame_size)
        } else {
            131072
        };
        let mut pkt = res?;
        pkt.dts = entry.timestamp;
        pkt.duration = duration;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // rka_read_seek(s, stream_index, timestamp, flags): the trait carries
        // no flags, so search with flags = 0.
        let index = self.index.search(ts, 0);
        if index < 0 {
            return Err(-1);
        }
        let pos = self.index.get(index).unwrap().pos;
        if io.avio_seek(pos, 0).is_err() {
            return Err(-1);
        }
        self.currentframe = index;
        Ok(())
    }
}
